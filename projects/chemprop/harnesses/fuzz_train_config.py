#!/usr/bin/env python3
"""Fuzz chemprop's training and prediction configuration through its command line.

Each input picks a small dataset and a combination of ``chemprop train`` flags, trains for one or
two epochs, then runs ``chemprop predict`` on the trained model with fuzzed prediction flags.

Only valid configurations are generated: every flag value comes from the choices chemprop
documents, and flags are combined only where chemprop supports them (loss functions and metrics
that match the task type, reaction modes only for reaction data, class balance only for
classification, uncertainty and calibration methods that match the model, and so on). So any
exception is a finding.

The datasets are small slices of chemprop's own test data, found next to the installed package.
"""

import contextlib
import logging
import os
import shutil
import tempfile
import warnings
from pathlib import Path

from biofuzz import harness as _common
import atheris

with _common.instrumented_imports("chemprop"):
    import numpy as np
    import pandas as pd
    import torch
    from astartes.utils.exceptions import InvalidConfigurationError

    import chemprop
    from chemprop.cli.main import construct_parser
    from chemprop.cli.utils import pop_attr

_common.quiet_rdkit()


def _CTX_reset_code() -> None:
    _common._CTX.code.clear()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

TEST_DATA = _common.upstream("tests", "data") or Path(chemprop.__file__).resolve().parent.parent / "tests" / "data"
WORK = Path(tempfile.mkdtemp(prefix="fuzz_train_config_"))
N_ROWS = 40

# TEMPORARY KNOWN ISSUES (2026-12-13), already fixed by open upstream PRs. Delete each switch once
# chemprop main has the fix.
# chemprop/chemprop#1430: chemprop's model builder drops the spectral predictor's input size and
# task count, so spectral training crashes or predicts the wrong number of columns. Spectral runs
# are skipped. Set FUZZ_FAIL_ON_SPECTRAL=1 to fuzz them again.
SKIP_SPECTRAL = os.environ.get("FUZZ_FAIL_ON_SPECTRAL") != "1"
# chemprop/chemprop#1445: plain `chemprop predict` (no uncertainty method) on a
# classification-dirichlet model crashes when saving. Set FUZZ_FAIL_ON_DIRICHLET_PREDICT=1.
SKIP_DIRICHLET_PREDICT = os.environ.get("FUZZ_FAIL_ON_DIRICHLET_PREDICT") != "1"
# chemprop/chemprop#1450: multiclass conformal calibration and coverage crash on float targets.
# Set FUZZ_FAIL_ON_MULTICLASS_CONFORMAL=1.
SKIP_MULTICLASS_CONFORMAL = os.environ.get("FUZZ_FAIL_ON_MULTICLASS_CONFORMAL") != "1"

ACTIVATIONS = [
    "RELU", "CELU", "ELU", "GELU", "HARDSHRINK", "HARDSIGMOID", "HARDSWISH", "HARDTANH",
    "LEAKYRELU", "LOGSIGMOID", "MISH", "PRELU", "RRELU", "RELU6", "SILU", "SIGMOID", "SOFTPLUS",
    "SOFTSHRINK", "SOFTSIGN", "TANH", "TANHSHRINK",
]  # fmt: skip
AGGREGATIONS = ["mean", "sum", "norm"]
ATOM_MODES = ["V1", "V2", "ORGANIC", "RIGR"]
RXN_MODES = [
    "REAC_PROD", "REAC_PROD_BALANCE", "REAC_DIFF", "REAC_DIFF_BALANCE", "PROD_DIFF",
    "PROD_DIFF_BALANCE",
]  # fmt: skip
MOL_FEATURIZERS = ["morgan_binary", "morgan_count", "charge", "v1_rdkit_2d_normalized"]
SPLITS = ["RANDOM", "SCAFFOLD_BALANCED", "RANDOM_WITH_REPEATED_SMILES", "KENNARD_STONE", "KMEANS"]

REGRESSION_METRICS = ["mse", "mae", "rmse", "r2"]
BOUNDED_METRICS = ["bounded-mse", "bounded-mae", "bounded-rmse"]
CLASSIFICATION_METRICS = ["roc", "prc", "accuracy", "f1", "binary-mcc"]

# task type -> (loss functions, metrics, uncertainty estimators that fit it)
TASKS = {
    "regression": (
        ["mse", "mae", "rmse", "quantile-point"],
        REGRESSION_METRICS,
        ["none", "dropout", "ensemble"],
    ),
    "regression-mve": (["mve"], REGRESSION_METRICS, ["none", "mve"]),
    "regression-evidential": (
        ["evidential"],
        REGRESSION_METRICS,
        ["none", "evidential-total", "evidential-epistemic", "evidential-aleatoric"],
    ),
    "regression-quantile": (["quantile"], REGRESSION_METRICS, ["none", "quantile-regression"]),
    "classification": (
        ["bce", "binary-mcc"],
        CLASSIFICATION_METRICS,
        ["none", "classification", "dropout", "ensemble"],
    ),
    "classification-dirichlet": (
        ["dirichlet"],
        CLASSIFICATION_METRICS,
        ["none", "classification-dirichlet"],
    ),
    "multiclass": (["ce", "multiclass-mcc"], ["multiclass-mcc"], ["none", "classification"]),
    "multiclass-dirichlet": (["dirichlet"], ["multiclass-mcc"], ["none", "multiclass-dirichlet"]),
    "spectral": (["sid", "wasserstein"], [], ["none"]),
}

# uncertainty estimator -> (calibrators, evaluators) that accept its output
CALIBRATED_TASKS = {
    "regression",
    "regression-mve",
    "regression-quantile",
    "classification",
    "multiclass",
}

CALIBRATION = {
    "regression": (
        ["zscaling", "zelikman-interval"],
        ["nll-regression", "miscalibration_area", "ence", "spearman"],
    ),
    "regression-conformal": (["conformal-regression"], ["conformal-coverage-regression"]),
    "classification": (["platt", "isotonic"], ["nll-classification"]),
    "classification-conformal": (["conformal-multilabel"], ["conformal-coverage-classification"]),
    "multiclass": (["isotonic-multiclass"], ["nll-multiclass"]),
    "multiclass-conformal": (
        ["conformal-multiclass", "conformal-adaptive"],
        ["conformal-coverage-multiclass"],
    ),
}

# name -> (source file, input-column flags, target-column flags, task families it supports)
DATASETS = {
    "mol": ("regression/mol/mol.csv", [], [], ["regression"]),
    "multitask": (
        "regression/mol_multitask.csv",
        [],
        ["--target-columns", "mu", "alpha", "homo"],
        ["regression"],
    ),
    "bounded": ("regression/bounded.csv", [], [], ["bounded"]),
    "rxn": ("regression/rxn/rxn.csv", ["--reaction-columns", "smiles"], [], ["regression"]),
    "rxn+mol": (
        "regression/rxn+mol/rxn+mol.csv",
        ["--reaction-columns", "rxn_smiles", "--smiles-columns", "solvent_smiles"],
        [],
        ["regression"],
    ),
    "mol+mol": (
        "regression/mol+mol/mol+mol.csv",
        ["--smiles-columns", "smiles", "solvent"],
        [],
        ["regression"],
    ),
    "cls": ("classification/mol.csv", [], [], ["classification"]),
    "cls+cls": (
        "classification/mol+mol.csv",
        ["--smiles-columns", "mol a smiles", "mol b Smiles"],
        [],
        ["classification"],
    ),
    "multiclass": ("classification/mol_multiclass.csv", [], [], ["multiclass"]),
    "spectra": ("spectra.csv", [], [], ["spectral"]),
}


def _slice(name: str, src: str) -> Path:
    df = pd.read_csv(TEST_DATA / src)
    if name == "multiclass":
        rare = df[df.iloc[:, 1] != 0].head(8)
        df = pd.concat([df[df.iloc[:, 1] == 0].head(N_ROWS - len(rare)), rare])
        df = df.sample(frac=1, random_state=0)
    else:
        df = df.head(N_ROWS)
    path = WORK / "data" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    rng = np.random.default_rng(0)
    for k in DESCRIPTOR_WIDTHS:
        np.savez(WORK / "data" / f"{name}_x{k}.npz", rng.normal(size=(len(df), k)))
    return path


def _n_tasks(name: str) -> int:
    _, input_flags, target_flags, _ = DATASETS[name]
    if target_flags:
        return len(target_flags) - 1
    columns = list(pd.read_csv(DATA_PATHS[name], nrows=0).columns)
    inputs = {f for f in input_flags if not f.startswith("--")} or {columns[0]}
    return len([c for c in columns if c not in inputs])


DESCRIPTOR_WIDTHS = [1, 5]
DATA_PATHS = {name: _slice(name, src) for name, (src, *_) in DATASETS.items()}
N_DATA_ROWS = {name: len(pd.read_csv(path)) for name, path in DATA_PATHS.items()}
PARSER = construct_parser()
_TRAIN = next(a.choices["train"] for a in PARSER._actions if isinstance(a.choices, dict) and "train" in a.choices)
HAS_DATA_SPLITS = "--save-data-splits" in _TRAIN._option_string_actions  # False only in old versions, which bisecting runs


def _subset(fdp, items, max_n=None):
    chosen = [x for x in items if fdp.ConsumeBool()]
    return chosen[:max_n] if max_n else chosen


def _pick(fdp, items):
    return items[fdp.ConsumeIntInRange(0, len(items) - 1)]


def build_train_argv(fdp, out_dir: Path):
    name = _pick(fdp, [n for n in DATASETS if not (n == "spectra" and SKIP_SPECTRAL)])
    src, input_flags, target_flags, families = DATASETS[name]
    family = families[0]
    is_rxn = "--reaction-columns" in input_flags
    n_components = 2 if name in ("rxn+mol", "mol+mol", "cls+cls") else 1

    if family == "bounded":
        task = "regression"
        loss = _pick(fdp, ["bounded-mse", "bounded-mae", "bounded-rmse"])
        metrics_pool = REGRESSION_METRICS + BOUNDED_METRICS
    else:
        task = _pick(fdp, [t for t in TASKS if t.split("-")[0] == family])
        losses, metrics_pool, _ = TASKS[task]
        loss = _pick(fdp, losses)

    argv = ["train", "-i", str(DATA_PATHS[name]), "-o", str(out_dir), *input_flags, *target_flags]
    argv += ["--task-type", task, "--loss-function", loss]
    argv += ["--epochs", str(fdp.ConsumeIntInRange(1, 2)), "--warmup-epochs", "0"]
    batch_norm = fdp.ConsumeBool()
    argv += ["--batch-size", "4" if batch_norm else str(_pick(fdp, [4, 8, 64]))]
    if batch_norm:
        argv.append("--batch-norm")
    split = "RANDOM" if batch_norm else _pick(fdp, SPLITS)
    argv += ["--split", split, "--split-sizes", "0.6", "0.2", "0.2"]
    argv += ["--data-seed", str(fdp.ConsumeIntInRange(0, 3))]
    argv += ["--pytorch-seed", str(fdp.ConsumeIntInRange(0, 3))]

    metrics = _subset(fdp, metrics_pool, 3)
    if metrics:
        if split != "RANDOM":  # another split can leave one test row, and r2 needs two
            metrics = [m for m in metrics if m != "r2"] or ["mse"]
        argv += ["--metrics", *metrics]
        if fdp.ConsumeBool():
            argv += ["--tracking-metric", _pick(fdp, metrics)]
    if task == "multiclass" or task == "multiclass-dirichlet":
        argv += ["--multiclass-num-classes", "3"]
    if task == "classification" and fdp.ConsumeBool():
        argv += ["--class-balance"]
    if loss in ("evidential", "dirichlet") and fdp.ConsumeBool():
        argv += ["--v-kl", str(_pick(fdp, [0.0, 0.2, 1.0]))]
    if loss in ("quantile", "quantile-point") and fdp.ConsumeBool():
        argv += ["--alpha", str(_pick(fdp, [0.05, 0.1, 0.5]))]

    featurization = ["--multi-hot-atom-featurizer-mode", _pick(fdp, ATOM_MODES)]
    if is_rxn:
        featurization += ["--rxn-mode", _pick(fdp, RXN_MODES)]
    for flag in ("--keep-h", "--add-h", "--ignore-stereo", "--reorder-atoms"):
        if fdp.ConsumeBool():
            featurization.append(flag)
    if not is_rxn or n_components > 1:
        featurizers = _subset(fdp, MOL_FEATURIZERS, 2)
        if featurizers:
            featurization += ["--molecule-featurizers", *featurizers]
    if fdp.ConsumeBool():
        k = _pick(fdp, DESCRIPTOR_WIDTHS)
        featurization += ["--descriptors-path", str(WORK / "data" / f"{name}_x{k}.npz")]
        if fdp.ConsumeBool():
            featurization.append("--no-descriptor-scaling")
    argv += featurization

    argv += ["--message-hidden-dim", str(_pick(fdp, [8, 16, 32]))]
    argv += ["--depth", str(fdp.ConsumeIntInRange(1, 4))]
    argv += ["--dropout", str(_pick(fdp, [0.0, 0.1, 0.5]))]
    argv += ["--activation", _pick(fdp, ACTIVATIONS)]
    argv += ["--aggregation", _pick(fdp, AGGREGATIONS)]
    argv += ["--aggregation-norm", str(_pick(fdp, [1, 50, 100]))]
    n_layers = fdp.ConsumeIntInRange(0, 3)
    argv += ["--ffn-num-layers", str(n_layers), "--ffn-hidden-dim", str(_pick(fdp, [8, 16, 32]))]
    for flag in ("--message-bias", "--undirected", "--atom-messages"):
        if fdp.ConsumeBool():
            argv.append(flag)
    if n_components > 1 and not is_rxn and fdp.ConsumeBool():
        argv.append("--mpn-shared")

    ensemble = fdp.ConsumeIntInRange(1, 2)
    argv += ["--ensemble-size", str(ensemble)]
    for flag in ("--save-smiles-splits", "--show-individual-scores", "--no-cache"):
        if fdp.ConsumeBool():
            argv.append(flag)

    if fdp.ConsumeBool():
        final, init, peak = sorted(_pick(fdp, [1e-5, 1e-4, 1e-3, 1e-2]) for _ in range(3))
        argv += ["--init-lr", str(init), "--max-lr", str(peak), "--final-lr", str(final)]
    if fdp.ConsumeBool():
        argv += ["--grad-clip", str(_pick(fdp, [0.1, 1.0, 10.0]))]
    if fdp.ConsumeBool():
        argv += ["--patience", str(fdp.ConsumeIntInRange(0, 2))]
    if fdp.ConsumeBool():
        argv += [
            "--task-weights",
            *[str(_pick(fdp, [0.5, 1.0, 2.0])) for _ in range(_n_tasks(name))],
        ]
    if split == "RANDOM" and fdp.ConsumeBool():
        argv += ["--num-replicates", "2"]
    if n_components > 1 and fdp.ConsumeBool():
        argv += ["--split-key-molecule", str(fdp.ConsumeIntInRange(0, n_components - 1))]
    if fdp.ConsumeBool():
        argv += ["--save-data-splits"] * HAS_DATA_SPLITS

    return argv, name, task, ensemble, featurization


def build_predict_argv(fdp, name, task, ensemble, featurization, model_dir: Path, out_dir: Path):
    src, input_flags, _, _ = DATASETS[name]
    data = str(DATA_PATHS[name])
    argv = ["predict", "-i", data, "--model-paths", str(model_dir), "-o", str(out_dir / "p.csv")]
    argv += input_flags + featurization

    estimators = [e for e in TASKS[task][2] if e != "ensemble" or ensemble > 1]
    if task == "classification-dirichlet" and SKIP_DIRICHLET_PREDICT:
        estimators.remove("none")
    estimator = _pick(fdp, estimators)
    argv += ["--uncertainty-method", estimator]
    if estimator == "dropout":
        argv += ["--uncertainty-dropout-p", str(_pick(fdp, [0.1, 0.3]))]
        argv += ["--dropout-sampling-size", str(_pick(fdp, [2, 5]))]

    family = task.split("-")[0]
    if estimator == "none" or task not in CALIBRATED_TASKS:
        return argv
    if family == "regression":
        keys = ["regression-conformal"] if task == "regression-quantile" else ["regression"]
    elif estimator == "classification":
        keys = [k for k in CALIBRATION if k.split("-")[0] == family]
        if _n_tasks(name) == 1 and "classification-conformal" in keys:
            keys.remove("classification-conformal")
        if SKIP_MULTICLASS_CONFORMAL and "multiclass-conformal" in keys:
            keys.remove("multiclass-conformal")
    else:
        keys = []
    if not keys or not fdp.ConsumeBool():
        return argv
    calibrators, evaluators = CALIBRATION[_pick(fdp, keys)]
    argv += ["--cal-path", data, "--calibration-method", _pick(fdp, calibrators)]
    if "--descriptors-path" in featurization:
        argv += [
            "--cal-descriptors-path",
            featurization[featurization.index("--descriptors-path") + 1],
        ]
    chosen = _subset(fdp, evaluators)
    if chosen:
        argv += ["--evaluation-methods", *chosen]
    if fdp.ConsumeBool():
        argv += ["--conformal-alpha", str(_pick(fdp, [0.05, 0.1, 0.3]))]
    return argv


def run_cli(argv):
    args = PARSER.parse_args(argv)
    for attr in ("logfile", "v", "q", "mode"):
        pop_attr(args, attr)
    func = pop_attr(args, "func")
    # real files, not StringIO: some code paths call sys.stdout.fileno()
    with tempfile.TemporaryFile("w+") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        func(args)


def check_predictions(path, name, task, predict_argv):
    df = pd.read_csv(path)
    _common.check(
        len(df) == N_DATA_ROWS[name],
        'chemprop predict wrote a different number of rows than the input file has',
        check='prediction rows',
        got=("prediction rows", len(df), predict_argv),
        why='The command finished without an error, so a user would trust this output file.',
    )
    values = df.select_dtypes("number").to_numpy(float)
    _common.check(
        np.isfinite(values).all(),
        'chemprop predict wrote NaN or infinite predictions after a training run that reported no error',
        check='finite predictions',
        got=("non-finite predictions", predict_argv),
        why='The command finished without an error, so a user would trust this output file.',
    )
    for column in df.select_dtypes("object").columns:
        if column.endswith("_prob"):
            _common.check(
                not df[column].str.contains("nan").any(),
                'chemprop predict wrote NaN class probabilities after a training run that reported no error',
                check='probabilities not NaN',
                got=("NaN probabilities", predict_argv),
                why='The command finished without an error, so a user would trust this output file.',
            )


def check_fingerprint(fdp, name, featurization, model_file, run_dir, train_argv):
    _, input_flags, _, _ = DATASETS[name]
    n_layers = int(train_argv[train_argv.index("--ffn-num-layers") + 1])
    out = run_dir / "fp.csv"
    argv = ["fingerprint", "-i", str(DATA_PATHS[name]), "--model-paths", str(model_file)]
    argv += ["-o", str(out), *input_flags, *featurization]
    argv += ["--ffn-block-index", str(fdp.ConsumeIntInRange(0, n_layers))]
    run_cli(argv)
    files = sorted(run_dir.glob("fp*.csv")) + sorted(run_dir.glob("fp*.npz"))
    _common.check(
        files,
        'chemprop fingerprint finished without writing an output file',
        check='fingerprint output exists',
        got=("no fingerprint output", argv),
        why='The command finished without an error, so a user would trust this output file.',
    )
    for f in files:
        values = (
            pd.read_csv(f).select_dtypes("number").to_numpy(float)
            if f.suffix == ".csv"
            else np.load(f)["H"]
        )
        _common.check(
            len(values) == N_DATA_ROWS[name],
            'chemprop fingerprint wrote a different number of rows than the input file has',
            check='fingerprint rows',
            got=("fingerprint rows", len(values), argv),
            why='The command finished without an error, so a user would trust this output file.',
        )
        _common.check(
            np.isfinite(values).all(),
            'chemprop fingerprint wrote NaN or infinite values',
            check='finite fingerprints',
            got=("non-finite fingerprint", argv),
            why='The command finished without an error, so a user would trust this output file.',
        )


def _encoder_state(model_file):
    state = torch.load(model_file, map_location="cpu", weights_only=False)["state_dict"]
    return {k: v for k, v in state.items() if k.startswith("message_passing.")}


def check_fine_tuning(fdp, train_argv, model_file, run_dir):
    argv = list(train_argv)
    argv[argv.index("-o") + 1] = str(run_dir / "tuned")
    argv[argv.index("--epochs") + 1] = "1"
    argv += ["--checkpoint", str(model_file)]
    freeze = fdp.ConsumeBool()
    if freeze:
        argv.append("--freeze-encoder")
        n_layers = int(argv[argv.index("--ffn-num-layers") + 1])
        if n_layers and fdp.ConsumeBool():
            argv += ["--frzn-ffn-layers", str(fdp.ConsumeIntInRange(1, n_layers))]
    try:
        run_cli(argv)
    except InvalidConfigurationError:
        return
    tuned = sorted((run_dir / "tuned").rglob("best.pt"))
    _common.check(
        tuned,
        'chemprop train --checkpoint finished without saving a model',
        check='fine-tuned model exists',
        got=("no fine-tuned model", argv),
        why='The command finished without an error, so a user would trust this output file.',
    )
    if freeze:
        before = _encoder_state(model_file)
        for f in tuned:
            after = _encoder_state(f)
            for k, v in before.items():
                if v.is_floating_point() and "running_" not in k:
                    _common.check(
                        torch.equal(v, after[k]),
                        '--freeze-encoder did not freeze the encoder: its weights changed during fine-tuning',
                        check='frozen encoder unchanged',
                        got=("frozen encoder changed", k, argv),
                        why='A user who freezes a pretrained encoder gets a different encoder than the one they loaded.',
                    )


def _command(argv, run_dir) -> str:
    return " ".join(map(str, argv)).replace(str(run_dir), "$RUN").replace(str(WORK / "data"), "$DATA")


def _reproducer(name, run_dir, *argvs) -> None:
    """A script that rebuilds the small data files this input used and runs the same commands."""
    src = DATASETS[name][0]
    lines = [
        "# Run from the root of a chemprop checkout: the data comes from tests/data.",
        "work = Path(tempfile.mkdtemp())",
        f"df = pd.read_csv('tests/data/{src}')",
    ]
    if name == "multiclass":
        lines += [f"rare = df[df.iloc[:, 1] != 0].head(8)",
                  f"df = pd.concat([df[df.iloc[:, 1] == 0].head({N_ROWS} - len(rare)), rare]).sample(frac=1, random_state=0)"]
    else:
        lines.append(f"df = df.head({N_ROWS})")
    lines += [
        f"df.to_csv(work / '{name}.csv', index=False)",
        "rng = np.random.default_rng(0)",
        f"for k in {DESCRIPTOR_WIDTHS}:",
        f"    np.savez(work / f'{name}_x{{k}}.npz', rng.normal(size=(len(df), k)))",
    ]
    for argv in argvs:
        args = [str(a).replace(str(run_dir), "{work}/run").replace(str(WORK / "data"), "{work}") for a in argv]
        lines.append(f"subprocess.run(['chemprop'] + [a.format(work=work) for a in {args!r}], check=True)")
    lines.append("for f in sorted((work / 'run').glob('p*.csv')): print(f.read_text())")
    _common.code(*lines, imports=["import subprocess", "import tempfile", "from pathlib import Path", "",
                                  "import numpy as np", "import pandas as pd"])


def test_one_input(data: bytes) -> None:
    fdp = atheris.FuzzedDataProvider(data)
    run_dir = Path(tempfile.mkdtemp(dir=WORK))
    try:
        argv, name, task, ensemble, featurization = build_train_argv(fdp, run_dir / "train")
        _common.note("chemprop train", _command(argv, run_dir), limit=4000)
        _reproducer(name, run_dir, argv)
        try:
            run_cli(argv)
        except InvalidConfigurationError:
            return
        predict_argv = build_predict_argv(
            fdp, name, task, ensemble, featurization, run_dir / "train", run_dir
        )
        _common.note("chemprop predict", _command(predict_argv, run_dir), limit=4000)
        _CTX_reset_code()
        _reproducer(name, run_dir, argv, predict_argv)
        run_cli(predict_argv)
        preds = (
            [run_dir / "p.csv"] if (run_dir / "p.csv").exists() else sorted(run_dir.glob("p_*.csv"))
        )
        _common.check(
            preds,
            'chemprop predict finished without writing a predictions file',
            check='prediction file exists',
            got=predict_argv,
            why='The command finished without an error, so a user would trust this output file.',
        )
        for path in preds:
            check_predictions(path, name, task, predict_argv)

        model_files = sorted((run_dir / "train").rglob("best.pt"))
        if fdp.ConsumeBool():
            check_fingerprint(fdp, name, featurization, model_files[0], run_dir, argv)
        if fdp.ConsumeBool():
            check_fine_tuning(fdp, argv, model_files[0], run_dir)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


if __name__ == "__main__":
    _common.run(test_one_input)
