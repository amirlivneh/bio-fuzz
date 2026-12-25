#!/usr/bin/env python3
"""Fuzz ``chemprop hpopt``, the hyperparameter search command.

The command asks Ray Tune to try several settings and keeps the best one. A Ray cluster is too slow
to start for every input, so this target replaces Ray's scheduler with a small one that runs in
this process. It draws every trial from chemprop's own search space, runs chemprop's own trial
function (``train_model``), and gives chemprop the results in the form Ray returns them. All of
chemprop's code for the command runs for real: the flags, the search space, the trial setup, the
training of each trial, and the files that the command saves.

Each input picks a dataset (one molecule, two molecules, mol-atom-bond with or without
constraints), the parameters to search, the search algorithm, the trial scheduler, the number of
trials and epochs, and a tracking metric.

1. The command finishes without an error for a valid combination of flags.
2. It saves ``best_config.toml``, ``best_checkpoint.ckpt`` and ``all_progress.csv`` with one row
   per trial.
3. ``best_config.toml`` holds the values of the best trial.
4. The best checkpoint is a model with the size of the best trial.
5. ``chemprop train --config-path best_config.toml`` trains a model, as chemprop's documentation
   says.
"""

import contextlib
import json
import logging
import shutil
import sys
import tempfile
import warnings
from argparse import ArgumentError
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import pandas as pd
    import torch
    from lightning.fabric.plugins.environments import LightningEnvironment
    from lightning.pytorch.callbacks import Callback

    import chemprop
    from chemprop.cli import hpopt
    from chemprop.cli.main import construct_parser
    from chemprop.cli.utils import pop_attr

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

TESTS = harness.upstream("tests", "data") or Path(chemprop.__path__[0]).resolve().parent / "tests" / "data"
MAB = TESTS / "mol_atom_bond"
WORK = Path(tempfile.mkdtemp(prefix="fuzz_hpopt_"))
WHY = "The command finished without an error, so a user would train the final model from these files."
MAB_FLAGS = ["--smiles-columns", "smiles", "--keep-h", "--reorder-atoms"]
MAB_TARGETS = ["--mol-target-columns", "mol_y1", "mol_y2", "--atom-target-columns", "atom_y1", "atom_y2", "--bond-target-columns", "bond_y1", "bond_y2"]
KEYWORDS = ["basic", "learning_rate", "all", "init_lr", "final_lr", "activation", "dropout", "message_hidden_dim", "depth", "aggregation", "aggregation_norm",
            "ffn_hidden_dim", "ffn_num_layers", "atom_ffn_hidden_dim", "atom_ffn_num_layers", "bond_ffn_hidden_dim", "bond_ffn_num_layers",
            "atom_constrainer_ffn_hidden_dim", "bond_constrainer_ffn_num_layers", "batch_size", "max_lr", "warmup_epochs"]
_state = {"rng": None, "reports": [], "trials": [], "ddp": False}
_data = {}


def small(name, source, rows):
    """The first ``rows`` data rows of a chemprop test file: a trial trains on them in well under a second."""
    if name not in _data:
        folder = WORK / "data"
        folder.mkdir(parents=True, exist_ok=True)
        pd.read_csv(source).head(rows).to_csv(folder / name, index=False)
        _data[name] = folder / name
    return _data[name]


# --- the stand-in for the Ray runtime ---------------------------------------------------------------------------------


class ReportCallback(Callback):
    """What Ray's RayTrainReportCallback does: after each epoch, save a checkpoint and report the metrics."""

    def on_train_epoch_end(self, trainer, pl_module):
        folder = Path(tempfile.mkdtemp(prefix="trial_", dir=WORK / "run"))
        trainer.save_checkpoint(folder / "checkpoint.ckpt")
        metrics = {k: float(v) for k, v in trainer.callback_metrics.items()}
        metrics["epoch"] = trainer.current_epoch
        _state["reports"].append((metrics, hpopt.Checkpoint.from_directory(folder)))


class Result:
    def __init__(self, config, metrics, checkpoint):
        self.config, self.metrics, self.checkpoint = config, metrics, checkpoint


class Trainer:
    """Ray's TorchTrainer, in this process: run the training loop once and return the last report."""

    def __init__(self, train_loop, scaling_config=None, run_config=None, train_loop_config=None):
        self.train_loop, self.config = train_loop, train_loop_config

    def fit(self):
        _state["reports"] = []
        self.train_loop(self.config)
        metrics, checkpoint = _state["reports"][-1]
        return Result(self.config, metrics, checkpoint)


class Results:
    def __init__(self, trials, metric, mode):
        self.trials, self.metric, self.mode = trials, metric, mode

    def get_best_result(self):
        scored = [t for t in self.trials if self.metric in t.metrics and np.isfinite(t.metrics[self.metric])]
        if not scored:
            raise RuntimeError(f"No trial reported the metric {self.metric!r}")
        return (max if self.mode == "max" else min)(scored, key=lambda t: t.metrics[self.metric])

    def get_dataframe(self):
        return pd.DataFrame([{**t.metrics, **{f"config/{k}": v for k, v in t.config.items()}} for t in self.trials])


class Tuner:
    """Ray's Tuner, in this process: draw each trial from the search space and run it."""

    def __init__(self, trainable, param_space=None, tune_config=None):
        self.trainable, self.space, self.tune_config = trainable, param_space, tune_config

    def fit(self):
        _state["trials"] = []
        for _ in range(self.tune_config.num_samples):
            config = {}
            for key, domain in self.space.items():
                value = domain.sample(random_state=_state["rng"])
                value = value.item() if hasattr(value, "item") else value
                if key.endswith("hidden_dim"):
                    value = min(value, 300)  # chemprop searches up to 2,400, which takes seconds per trial
                config[key] = value
            _state["reported"] = None
            self.trainable(config)
            metrics, checkpoint = _state["reported"]
            _state["trials"].append(Result(config, metrics, checkpoint))
        return Results(_state["trials"], self.tune_config.metric, self.tune_config.mode)


class TuneProxy:
    """ray.tune with the scheduler replaced."""

    Tuner = Tuner

    @staticmethod
    def report(metrics=None, checkpoint=None):
        _state["reported"] = (metrics, checkpoint)

    def __getattr__(self, name):
        return getattr(_TUNE, name)


class RayProxy:
    @staticmethod
    def is_initialized():
        return True

    @staticmethod
    def shutdown():
        return None


def _strategy():
    if _state["ddp"]:
        return "auto"
    raise ValueError("no Ray runtime in this fuzz target")  # chemprop then uses plain Lightning on the CPU


harness.check(not hpopt.NO_RAY, "The hpopt target needs ray[tune]: chemprop could not import it", check="ray is installed")
_TUNE = hpopt.tune
hpopt.tune = TuneProxy()
hpopt.ray = RayProxy()
hpopt.TorchTrainer = Trainer
hpopt.RayTrainReportCallback = ReportCallback
hpopt.RayDDPStrategy = _strategy
hpopt.RayLightningEnvironment = LightningEnvironment
hpopt.prepare_trainer = lambda trainer: trainer


# --- the command ------------------------------------------------------------------------------------------------------


def run_cli(argv, cwd):
    args = construct_parser().parse_args(argv)
    for attr in ("logfile", "v", "q", "mode"):
        pop_attr(args, attr)
    func = pop_attr(args, "func")
    old = sys.argv
    sys.argv = ["chemprop", *[str(a) for a in argv]]  # hpopt reads the command line a second time when it saves the best settings
    try:
        # real files, not StringIO: some code paths call sys.stdout.fileno()
        # cwd: each trial writes lightning_logs/, with a checkpoint, to the current folder. Ray gives every trial its own folder.
        # Without one, the logs fill the disk, and two fuzzing processes take the same version number and get a FileExistsError.
        with contextlib.chdir(cwd), tempfile.TemporaryFile("w+") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            func(args)
    finally:
        sys.argv = old


def shown(argv):
    return "chemprop " + " ".join(str(a).replace(str(TESTS), "tests/data").replace(str(WORK), "out") for a in argv)


def build_argv(p, out):
    kind = p.pick(["mol", "mol", "two", "mab", "mab", "constrained", "classification"])
    if kind == "mol":
        argv = ["-i", str(small("mol.csv", TESTS / "regression" / "mol" / "mol.csv", 24)), "--smiles-columns", "smiles", "--target-columns", "lipo"]
    elif kind == "two":
        argv = ["-i", str(small("mol+mol.csv", TESTS / "regression" / "mol+mol" / "mol+mol.csv", 24)), "--smiles-columns", "smiles", "solvent"]
    elif kind == "classification":
        argv = ["-i", str(small("classification.csv", TESTS / "classification" / "mol.csv", 24)), "--smiles-columns", "smiles", "--task-type", "classification"]
    elif kind == "mab":
        which = p.pick([7, 7, 1, 2, 4, 3, 6])
        argv = ["-i", str(MAB / "regression.csv"), *MAB_FLAGS, *[x for bit, part in ((1, MAB_TARGETS[:3]), (2, MAB_TARGETS[3:6]), (4, MAB_TARGETS[6:])) if which & bit for x in part]]
    else:
        argv = ["-i", str(MAB / "constrained_regression.csv"), *MAB_FLAGS, "--mol-target-columns", "mol_y", *MAB_TARGETS[3:],
                "--constraints-path", str(MAB / "constrained_regression_constraints.csv"), "--constraints-to-targets", "atom_y1", "atom_y2", "bond_y2"]
    epochs = p.pick([1, 2, 6])
    keywords = [k for k in KEYWORDS if p.int(0, 5) == 0] or [p.pick(KEYWORDS)]
    if epochs < 6:  # chemprop needs six epochs to search the warmup length
        keywords = [k for k in keywords if k not in ("warmup_epochs", "learning_rate", "all")] or ["depth"]
    samples = p.int(1, 3)
    argv = ["hpopt", *argv, "-o", str(out / "train"), "--hpopt-save-dir", str(out / "hpopt"), "--num-workers", "0", "--epochs", str(epochs),
            "--split-sizes", "0.5", "0.3", "0.2", "--data-seed", str(p.int(0, 3)), "--pytorch-seed", str(p.int(0, 3)),
            "--search-parameter-keywords", *keywords, "--raytune-num-samples", str(samples)]
    if epochs < 6:
        argv += ["--warmup-epochs", "0"]
    algorithm = p.pick(["random", "hyperopt", "optuna"])
    argv += ["--raytune-search-algorithm", algorithm]
    if algorithm == "hyperopt" and p.bool():
        argv += ["--hyperopt-n-initial-points", str(p.int(1, 3)), "--hyperopt-random-state-seed", str(p.int(0, 3))]
    scheduler = p.pick(["FIFO", "AsyncHyperBand"])
    argv += ["--raytune-trial-scheduler", scheduler]
    if scheduler == "AsyncHyperBand" and p.bool():
        argv += ["--raytune-grace-period", str(p.int(1, 8)), "--raytune-reduction-factor", str(p.pick([2, 4]))]
    if p.bool():
        argv += ["--raytune-num-cpus", str(p.int(1, 4)), "--raytune-max-concurrent-trials", str(p.int(1, 2))]
    if p.bool():
        argv += ["--raytune-num-checkpoints-to-keep", str(p.int(1, 3))]
    if p.bool():
        argv += ["--raytune-num-workers", str(p.int(1, 2))]
    if kind in ("mol", "two") and p.bool():
        metric = p.pick(["rmse", "mae", "r2", "mse"])
        argv += ["--tracking-metric", metric, "--metrics", metric]
    if kind == "mol" and p.int(0, 3) == 0:
        argv += ["--from-foundation", str(TESTS / "example_model_v2_regression_mol.pt")]
    if kind == "mol" and p.int(0, 3) == 0:
        argv += ["--molecule-featurizers", "morgan_binary"]
    if p.int(0, 3) == 0:
        argv += ["--patience", str(p.int(1, 3))]
    return argv, kind, samples


def read_config(path):
    """chemprop's settings file: ``key = value`` lines, with strings unquoted outside lists."""
    out = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition(" = ")
        if not sep:
            continue
        try:
            out[key.strip()] = json.loads(value)
        except ValueError:
            out[key.strip()] = value.strip()
    return out


def as_list(value):
    return list(value) if isinstance(value, (list, tuple)) else [value]


def check_best_config(saved, best, args_hint):
    """best_config.toml holds the values of the best trial, in the form chemprop train reads."""
    flat = {k.replace("-", "_"): v for k, v in saved.items()}
    max_lr = best.get("max_lr", flat.get("max_lr"))
    for key, value in best.items():
        if key in ("init_lr_ratio", "final_lr_ratio"):
            name, want = key[:-6], value * max_lr
        else:
            name, want = key, value
        harness.check(name in flat, f"best_config.toml does not hold the searched parameter {name}", check="best config holds the searched parameters",
                      expected=name, got=sorted(flat), why=WHY)
        got = flat[name]
        if isinstance(want, float):
            same = len(as_list(got)) == 1 and abs(float(as_list(got)[0]) - want) <= 1e-6 * max(1.0, abs(want))
        else:
            same = [str(x) for x in as_list(got)] in ([str(want)], [str(want).lower()]) or (name.endswith("hidden_dim") and set(as_list(got)) == {want})
        harness.check(same, f"best_config.toml holds another value for {name} than the best trial used", check="best config matches the best trial",
                      expected=want, got=got, why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    out = WORK / "run"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    hpopt.SEARCH_SPACE["warmup_epochs"] = None  # chemprop fills this in once per process; every command is a new process for a user
    argv, kind, samples = build_argv(p, out)
    _state["rng"] = np.random.RandomState(p.int(0, 255))
    _state["ddp"] = p.int(0, 3) == 0
    harness.note("command", shown(argv), limit=1500)
    harness.code(f"# {shown(argv)}", "# The fuzz target runs the trials in its own process in place of a Ray cluster.")
    harness.feature("hpopt", kind, samples)
    cwd = out / "cwd"
    cwd.mkdir()
    run_cli(argv, cwd)
    folder = out / "hpopt"
    present = sorted(f.name for f in folder.iterdir() if f.is_file())
    for name in ("best_config.toml", "best_checkpoint.ckpt", "all_progress.csv"):
        harness.check(name in present, f"chemprop hpopt finished without writing {name}", check="hpopt output files", expected=name, got=present, why=WHY)
    progress = pd.read_csv(folder / "all_progress.csv")
    harness.check(len(progress) == samples, f"all_progress.csv holds {len(progress)} rows for {samples} trials", check="one progress row per trial",
                  expected=samples, got=len(progress), why=WHY)
    metric = next((c for c in ("val_loss", "val/rmse", "val/mae", "val/r2", "val/mse") if f"--tracking-metric {c.split('/')[-1]}" in " ".join(argv)), "val_loss")
    higher = metric == "val/r2"
    scored = [t for t in _state["trials"] if metric in t.metrics and np.isfinite(t.metrics[metric])]
    best = (max if higher else min)(scored, key=lambda t: t.metrics[metric])
    harness.note("best trial", best.config)
    saved = read_config(folder / "best_config.toml")
    check_best_config(saved, best.config, argv)
    state = torch.load(folder / "best_checkpoint.ckpt", map_location="cpu", weights_only=False)
    harness.check("state_dict" in state, "best_checkpoint.ckpt is not a model checkpoint", check="best checkpoint is a model", got=sorted(state)[:8], why=WHY)
    if "message_hidden_dim" in best.config and "--from-foundation" not in argv:
        widths = {v.shape[0] for k, v in state["state_dict"].items() if k.endswith("W_h.weight")}
        harness.check(widths == {best.config["message_hidden_dim"]}, "best_checkpoint.ckpt is not the model of the best trial",
                      check="best checkpoint matches the best trial", expected=best.config["message_hidden_dim"], got=sorted(widths), why=WHY)
    if p.bool():
        return
    train = ["train", "--config-path", str(folder / "best_config.toml"), "-o", str(out / "final"), "--epochs", "1", "--warmup-epochs", "0"]
    harness.note("train command", shown(train))
    harness.code(f"# {shown(train)}")
    refused = None
    try:
        run_cli(train, cwd)
    except ArgumentError as exc:
        refused = str(exc)
    harness.check(refused is None, "chemprop train refuses the best_config.toml that chemprop hpopt wrote", check="training from the best config",
                  expected="the settings file is accepted", got=refused, why="chemprop's documentation says to train the final model with --config-path best_config.toml.")
    models = sorted(str(f) for f in (out / "final").rglob("best.pt"))
    harness.check(len(models) == 1, "chemprop train with the saved best settings finished without saving a model", check="training from the best config",
                  expected=1, got=models, why="chemprop's documentation says to train the final model with --config-path best_config.toml.")


def seeds():
    return [bytes([(5 * k + 11 * j + 7 * k * j) % 256 for j in range(48)]) for k in range(80)]


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
