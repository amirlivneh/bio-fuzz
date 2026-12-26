#!/usr/bin/env python3
"""Fuzz chemprop command flows that start from an existing model.

The other command-line targets train a new model and predict with it. This target covers what a
user does next with a model that already exists:

- ``resume``: continue training from a shipped mol-atom-bond model (``--checkpoint``), with a frozen
  encoder, a tracking metric per target kind, splits without a validation or test part, and saved
  parts of the data and feature files (``--save-data-splits``).
- ``components``: train a two-molecule model with one feature file per molecule, or start it from a
  one-molecule model (``--from-foundation``).
- ``calibrate``: predict with calibrated and evaluated uncertainty for a mol-atom-bond model, and
  write the result as CSV and as pickle.
- ``fingerprint``: ``chemprop fingerprint`` for one-molecule and mol-atom-bond models, as CSV and
  as NPZ.
- ``featurizer``: predict with a model that was trained with chemprop v1 atom features, without
  telling chemprop so.
- ``entry``: the ``chemprop`` entry point itself, with its logging flags.
- ``refused``: flag combinations that chemprop documents as invalid.

1. The commands finish without an error for a valid combination of flags.
2. A frozen encoder keeps the weights of the model it came from.
3. The saved parts of the data file and of every feature file hold the rows of their split.
4. The CSV, pickle and NPZ forms of one result hold the same values, one row per input.
5. Predictions are finite and the same call gives the same result.
6. An invalid flag combination is refused with a usage error, not with a crash.
"""

import contextlib
import json
import logging
import os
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
    from rdkit import Chem

    import chemprop
    from chemprop.cli import main as cli_main
    from chemprop.cli.main import construct_parser
    from chemprop.cli.utils import pop_attr

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

TESTS = harness.upstream("tests", "data") or Path(chemprop.__path__[0]).resolve().parent / "tests" / "data"
MAB = TESTS / "mol_atom_bond"
MODELS = MAB / "example_models"
WORK = Path(tempfile.mkdtemp(prefix="fuzz_cli_flows_"))
WHY = "The command finished without an error, so a user would trust this output."
MAB_FLAGS = ["--smiles-columns", "smiles", "--keep-h", "--reorder-atoms", "--num-workers", "0"]
EXTRAS = [("--descriptors-path", "descriptors.npz"), ("--atom-features-path", "atom_features_descriptors.npz"),
          ("--bond-features-path", "bond_features_descriptors.npz"), ("--atom-descriptors-path", "atom_features_descriptors.npz"),
          ("--bond-descriptors-path", "bond_features_descriptors.npz")]
EXTRA_FLAGS = [x for flag, name in EXTRAS for x in (flag, str(MAB / name))]
CONSTRAINTS = ["--constraints-path", str(MAB / "constrained_regression_constraints.csv"), "--constraints-to-targets", "atom_y1", "atom_y2", "bond_y2"]
ALL_TARGETS = ["--mol-target-columns", "mol_y1", "mol_y2", "--atom-target-columns", "atom_y1", "atom_y2", "--bond-target-columns", "bond_y1", "bond_y2"]
# shipped mol-atom-bond model -> (data file, target flags, extra flags, task type)
RESUME = {
    "regression.pt": ("regression.csv", ALL_TARGETS, [], "regression"),
    "regression_no_mol.pt": ("regression.csv", ALL_TARGETS[3:], [], "regression"),
    "regression_only_atom.pt": ("regression.csv", ALL_TARGETS[3:6], [], "regression"),
    "regression_only_bond.pt": ("regression.csv", ALL_TARGETS[6:], [], "regression"),
    "regression_only_mol.pt": ("regression.csv", ALL_TARGETS[:3], [], "regression"),
    "regression_with_extras.pt": ("regression.csv", ALL_TARGETS, EXTRA_FLAGS, "regression"),
    "regression_mve.pt": ("regression.csv", ALL_TARGETS, [], "regression-mve"),
    "classification.pt": ("classification.csv", ALL_TARGETS, [], "classification"),
    "regression_constrained.pt": ("constrained_regression.csv", ["--mol-target-columns", "mol_y", *ALL_TARGETS[3:]], CONSTRAINTS, "regression"),
}
SPLITS = [("0.4", "0.3", "0.3"), ("1", "0", "0"), ("0.6", "0", "0.4"), ("0.6", "0.4", "0")]
# shipped model -> (data, uncertainty method, calibrators, evaluators)
CALIBRATE = {
    "regression_mve.pt": ("regression.csv", "mve", ["zscaling", "zelikman-interval", "mve-weighting", "conformal-regression"],
                          ["nll-regression", "miscalibration_area", "ence", "spearman", "conformal-coverage-regression"]),
    "classification.pt": ("classification.csv", "classification", ["platt", "isotonic", "conformal-multilabel"],
                          ["nll-classification", "conformal-coverage-classification"]),
    "multiclass.pt": ("multiclass.csv", "classification", ["conformal-multiclass", "conformal-adaptive", "isotonic-multiclass"],
                      ["nll-multiclass", "conformal-coverage-multiclass"]),
}
# model for chemprop fingerprint -> (data, flags, is mol-atom-bond)
FINGERPRINT = {
    "example_model_v2_regression_mol.pt": (TESTS / "regression" / "mol" / "mol.csv", ["--smiles-columns", "smiles", "--num-workers", "0"], False),
    "example_model_v2_classification_mol.pt": (TESTS / "classification" / "mol.csv", ["--smiles-columns", "smiles", "--num-workers", "0"], False),
    "regression.pt": (MAB / "regression.csv", MAB_FLAGS, True),
    "regression_no_mol.pt": (MAB / "regression.csv", MAB_FLAGS, True),
    "regression_only_atom.pt": (MAB / "regression.csv", MAB_FLAGS, True),
    "regression_only_bond.pt": (MAB / "regression.csv", MAB_FLAGS, True),
    "classification.pt": (MAB / "classification.csv", MAB_FLAGS, True),
    "regression_with_extras.pt": (MAB / "regression.csv", MAB_FLAGS + EXTRA_FLAGS, True),
}
_cache = {}


def _no_download(*args, **kwargs):
    raise ArgumentError(None, "this fuzz target does not download models")


sys.modules["chemprop.cli.train"].urlretrieve = _no_download


def run_cli(argv):
    args = construct_parser().parse_args(argv)  # a new parser per command, as for a user: train saves its settings through the parser that read them
    for attr in ("logfile", "v", "q", "mode"):
        pop_attr(args, attr)
    func = pop_attr(args, "func")
    # real files, not StringIO: some code paths call sys.stdout.fileno()
    with tempfile.TemporaryFile("w+") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        func(args)


def shown(argv):
    return "chemprop " + " ".join(str(a).replace(str(TESTS), "tests/data").replace(str(WORK), "out") for a in argv)


def command(argv):
    harness.note("command", shown(argv), limit=1500)
    harness.code(f"# {shown(argv)}")
    run_cli(argv)


def small(key, source, rows, npz=()):
    """The first ``rows`` data rows of a chemprop test file, with the same rows of its feature files."""
    if key not in _cache:
        folder = WORK / "data" / key
        folder.mkdir(parents=True, exist_ok=True)
        pd.read_csv(source).head(rows).to_csv(folder / source.name, index=False)
        for path in npz:
            loaded = np.load(path)
            np.savez(folder / path.name, *[loaded[k] for k in loaded.files][:rows] if len(loaded.files) > 1 else [loaded[loaded.files[0]][:rows]])
        _cache[key] = folder
    return _cache[key]


def mol_sizes(smiles, keep_h):
    params = Chem.SmilesParserParams()
    params.removeHs = not keep_h
    mols = [Chem.MolFromSmiles(s, params) for s in smiles]
    return [(m.GetNumAtoms(), m.GetNumBonds()) for m in mols]


def numbers(df):
    return df.select_dtypes("number").to_numpy(float)


def same_frames(a, b):
    return list(a.columns) == list(b.columns) and len(a) == len(b) and a.astype(str).equals(b.astype(str))


TAGS = {"--descriptors-path": "descriptors", "--atom-features-path": "atom_feat_", "--atom-descriptors-path": "atom_desc_", "--bond-features-path": "bond_feat_",
        "--bond-descriptors-path": "bond_desc_"}


def check_splits(out, data, used):
    """``--save-data-splits``: the saved parts of the data file and of every feature file hold the rows that splits.json names."""
    splits = json.loads((out / "splits.json").read_text())[0]
    table = pd.read_csv(data)
    why = "A user trains or predicts again with these files, so every part must hold the rows of its split, in the same order."
    for part in ("train", "val", "test"):
        rows = splits.get(part) or []
        if not rows:
            continue
        saved = out / f"{part}.csv"
        harness.check(saved.exists(), f"chemprop train --save-data-splits wrote no {part}.csv", check="data split exists", expected=saved.name,
                      got=sorted(f.name for f in out.iterdir()), why=why)
        got = pd.read_csv(saved)
        want = table.iloc[rows].reset_index(drop=True)
        harness.check(same_frames(got, want), f"{part}.csv does not hold the rows of the {part} split", check="data split rows", expected=want.head(3).to_string(),
                      got=got.head(3).to_string(), why=why)
        for flag, paths in used.items():
            for index, path in paths.items():
                name = f"{part}_descriptors.npz" if flag == "--descriptors-path" else f"{part}_{TAGS[flag]}{index}.npz"
                harness.check((out / name).exists(), f"chemprop train --save-data-splits wrote no {part} part of the {flag} file", check="feature split exists",
                              expected=name, got=sorted(f.name for f in out.glob("*.npz")), why=why)
                loaded, source = np.load(out / name), np.load(path)
                if flag == "--descriptors-path":
                    same = np.array_equal(loaded["arr_0"], source["arr_0"][rows])
                else:
                    same = len(loaded.files) == len(rows) and all(np.array_equal(loaded[f"arr_{k}"], source[f"arr_{row}"]) for k, row in enumerate(rows))
                harness.check(bool(same), f"{name} does not hold the {flag} entries of the {part} split", check="feature split rows",
                              expected=f"the entries of rows {rows[:8]}", got=f"{len(loaded.files)} arrays", why=why)


def flow_resume(p, out):
    model_name = p.pick(list(RESUME))
    file, targets, extras, task = RESUME[model_name]
    split = p.pick(SPLITS) if p.int(0, 3) == 3 else SPLITS[0]
    argv = ["train", "-i", str(MAB / file), "-o", str(out), *MAB_FLAGS, *targets, *extras, "--task-type", task, "--checkpoint", str(MODELS / model_name),
            "--epochs", "1", "--warmup-epochs", "0", "--split-sizes", *split, "--data-seed", str(p.int(0, 3)), "--batch-size", str(p.pick([4, 64]))]
    frozen = p.bool()
    if frozen:
        argv.append("--freeze-encoder")
        if p.bool():
            argv += ["--frzn-ffn-layers", "1"]
    kinds = [kind for kind in ("mol", "atom", "bond") if f"--{kind}-target-columns" in targets]
    metrics = ["val_loss", "rmse", "mae", "mse", "r2"] if task.startswith("regression") else ["val_loss", "roc", "prc", "accuracy", "f1"]
    if p.bool():
        metric = p.pick(metrics)
        argv += ["--tracking-metric", metric + ("-" + p.pick(kinds) if len(kinds) > 1 or p.bool() else "")]
        if metric != "val_loss":
            argv += ["--metrics", metric]
    saved = p.bool()
    if saved:
        argv += ["--save-data-splits"] + ["--save-smiles-splits"] * p.bool()
    if p.int(0, 3) == 3:
        argv.append("--remove-checkpoints")
    if p.int(0, 3) == 3:
        argv += ["--pytorch-seed", str(p.int(0, 3))]
    for flag in ("--no-atom-feature-scaling", "--no-bond-feature-scaling", "--no-descriptor-scaling", "--no-atom-descriptor-scaling", "--no-bond-descriptor-scaling"):
        if extras is EXTRA_FLAGS and p.int(0, 3) == 3:
            argv.append(flag)
    harness.feature("resume", model_name, split[1] == "0", split[2] == "0")
    command(argv)
    best = sorted(out.rglob("best.pt"))
    harness.check(len(best) == 1, "chemprop train finished without saving the model", check="trained model exists", expected=1, got=[str(b) for b in best], why=WHY)
    if frozen:
        before = torch.load(MODELS / model_name, map_location="cpu", weights_only=False)["state_dict"]
        after = torch.load(best[0], map_location="cpu", weights_only=False)["state_dict"]
        changed = [k for k in before if k.startswith("message_passing.") and k in after and before[k].shape == after[k].shape
                   and before[k].is_floating_point() and not torch.equal(before[k], after[k])]
        harness.check(not changed, "chemprop train --freeze-encoder changes the encoder weights of the checkpoint", check="frozen encoder keeps its weights",
                      expected="every message passing weight unchanged", got=changed[:5], why="A user freezes the encoder to keep a pretrained encoder as it is.")
    if saved:
        check_splits(out, MAB / file, {flag: {0: Path(name)} for flag, name in zip(extras[::2], extras[1::2]) if flag in TAGS})
    predict = ["predict", "-i", str(MAB / file), "--model-paths", str(best[0]), *MAB_FLAGS, *extras, "-o", str(out / "preds.csv")]
    command(predict)
    files = sorted(out.glob("preds*.csv"))
    harness.check(bool(files), "chemprop predict finished without writing a prediction file", check="prediction file exists", got=shown(predict), why=WHY)


def flow_components(p, out):
    source = TESTS / "regression" / "mol+mol"
    names = ["atom_features_0.npz", "atom_features_1.npz", "bond_features_0.npz", "atom_descriptors_1.npz", "descriptors.npz"]
    folder = small("mol+mol", source / "mol+mol.csv", 24, [source / n for n in names])
    split = p.pick(SPLITS)
    argv = ["train", "-i", str(folder / "mol+mol.csv"), "-o", str(out), "--smiles-columns", "smiles", "solvent", "--num-workers", "0", "--epochs", "1",
            "--warmup-epochs", "0", "--split-sizes", *split, "--data-seed", str(p.int(0, 3)), "--message-hidden-dim", "16", "--ffn-hidden-dim", "16"]
    start = p.pick(["none", "foundation", "checkpoint"])
    used = {}
    if start == "foundation":
        argv += ["--from-foundation", str(TESTS / "example_model_v2_regression_mol.pt")]
    elif start == "checkpoint":
        argv += ["--checkpoint", str(TESTS / "example_model_v2_regression_mol+mol.pt")]
        if p.bool():
            argv.append("--freeze-encoder")
    else:
        for flag, options in (("--atom-features-path", {0: "atom_features_0.npz", 1: "atom_features_1.npz"}), ("--bond-features-path", {0: "bond_features_0.npz"}),
                              ("--atom-descriptors-path", {1: "atom_descriptors_1.npz"})):
            chosen = [i for i in options if p.bool()]
            if not chosen:
                continue
            if chosen == [0] and p.bool():
                argv += [flag, str(folder / options[0])]
            else:
                if p.bool():
                    chosen = chosen[::-1]
                argv += [flag, *[x for i in chosen for x in (str(i), str(folder / options[i]))]]
            used[flag] = chosen
        if p.bool():
            argv += ["--descriptors-path", str(folder / "descriptors.npz")]
            used["--descriptors-path"] = [0]
        uneven = {"--atom-features-path", "--bond-features-path", "--atom-descriptors-path"} & set(used)
        if p.bool() and not any(len(used[flag]) == 1 for flag in uneven):
            argv.append("--mpn-shared")  # one shared encoder needs features of the same width for both molecules
    saved = p.bool()
    if saved:
        argv += ["--save-data-splits"] + ["--save-smiles-splits"] * p.bool()
    harness.feature("components", start, sorted(used), split[1] == "0", split[2] == "0")
    command(argv)
    best = sorted(out.rglob("best.pt"))
    harness.check(len(best) == 1, "chemprop train finished without saving the model", check="trained model exists", expected=1, got=[str(b) for b in best], why=WHY)
    if saved:
        names = {"--atom-features-path": "atom_features_{}.npz", "--bond-features-path": "bond_features_{}.npz", "--atom-descriptors-path": "atom_descriptors_{}.npz",
                 "--descriptors-path": "descriptors.npz"}
        check_splits(out, folder / "mol+mol.csv", {flag: {i: folder / names[flag].format(i) for i in chosen} for flag, chosen in used.items()})
    predict = ["predict", "-i", str(folder / "mol+mol.csv"), "--model-paths", str(best[0]), "--smiles-columns", "smiles", "solvent", "--num-workers", "0",
               "-o", str(out / "preds.csv")]
    for flag, chosen in used.items():
        options = {"--atom-features-path": "atom_features_{}.npz", "--bond-features-path": "bond_features_{}.npz", "--atom-descriptors-path": "atom_descriptors_{}.npz"}
        if flag == "--descriptors-path":
            predict += [flag, str(folder / "descriptors.npz")]
        else:
            predict += [flag, *[x for i in sorted(chosen) for x in (str(i), str(folder / options[flag].format(i)))]]
    command(predict)
    preds = pd.read_csv(out / "preds.csv")
    harness.check(len(preds) == 24, f"chemprop predict wrote {len(preds)} rows for 24 input rows", check="prediction rows", expected=24, got=len(preds), why=WHY)
    harness.check(bool(np.isfinite(numbers(preds)).all()), "chemprop predict wrote NaN or infinite predictions", check="finite predictions", got=shown(predict), why=WHY)


def flow_calibrate(p, out):
    model_name = p.pick(list(CALIBRATE))
    file, method, calibrators, evaluators = CALIBRATE[model_name]
    argv = ["predict", "-i", str(MAB / file), "--model-paths", str(MODELS / model_name), *MAB_FLAGS, "--uncertainty-method", method]
    calibrator = p.pick(calibrators + ["none"])
    if calibrator != "none":
        argv += ["--cal-path", str(MAB / file), "--calibration-method", calibrator]
        if p.bool():
            argv += ["--conformal-alpha", str(p.pick([0.05, 0.1, 0.3]))]
        if p.bool():
            argv += ["--calibration-interval-percentile", str(p.pick([50, 90, 95]))]
    chosen = [e for e in evaluators if p.bool()]
    if chosen:
        argv += ["--evaluation-methods", *chosen]
    if p.bool():
        argv.append("--drop-extra-columns")
    harness.feature("calibrate", model_name, calibrator, tuple(chosen))
    command(argv + ["-o", str(out / "a.csv")])
    run_cli(argv + ["-o", str(out / "b.pkl")])
    run_cli(argv + ["-o", str(out / "c.csv")])
    first = sorted(out.glob("a*.csv"))
    harness.check(bool(first), "chemprop predict finished without writing a prediction file", check="prediction file exists", got=shown(argv), why=WHY)
    rows = len(pd.read_csv(MAB / file))
    for path in first:
        a = pd.read_csv(path)
        harness.check(len(a) == rows, f"chemprop predict wrote {len(a)} rows for {rows} input molecules", check="prediction rows", expected=rows, got=len(a), why=WHY)
        again = out / path.name.replace("a", "c", 1)
        harness.check(again.exists() and same_frames(a, pd.read_csv(again)), "chemprop predict gives different files for the same model and input",
                      check="same call, same result", expected=a.head(3).to_string(), got=pd.read_csv(again).head(3).to_string() if again.exists() else None,
                      why="Predictions must be reproducible.")
        pickled = out / path.name.replace("a", "b", 1).replace(".csv", ".pkl")
        harness.check(pickled.exists(), "chemprop predict with a .pkl output writes no pickle file where it writes a CSV file", check="pickle output exists",
                      expected=pickled.name, got=sorted(f.name for f in out.iterdir()), why=WHY)
        b = pd.read_pickle(pickled)
        a = pd.read_csv(path, header=None, skiprows=1)  # by position: a pickle can repeat a column name, a CSV table read back cannot
        names = pd.read_csv(path, header=None, nrows=1).iloc[0].tolist()
        harness.check(names == list(b.columns) and len(a) == len(b), "The pickle output and the CSV output of chemprop predict have different shapes",
                      check="pickle matches CSV", expected=(names, len(a)), got=(list(b.columns), len(b)), why=WHY)
        for k, column in enumerate(names):
            if not pd.api.types.is_numeric_dtype(a[k]):
                continue
            left, right = a[k].to_numpy(float), np.asarray(b.iloc[:, k], float)
            harness.check(bool(np.allclose(left, right, rtol=1e-5, atol=1e-6, equal_nan=True)), f"Column {column} differs between the pickle and the CSV output",
                          check="pickle matches CSV", expected=left[:5].tolist(), got=right[:5].tolist(), why=WHY)


def flow_fingerprint(p, out):
    model_name = p.pick(list(FINGERPRINT))
    data, flags, mab = FINGERPRINT[model_name]
    model = (MODELS if mab else TESTS) / model_name
    argv = ["fingerprint", "-i", str(data), "--model-path", str(model), *flags, "--ffn-block-index", str(p.pick([-1, 0, 1]))]
    harness.feature("fingerprint", model_name)
    command(argv + ["-o", str(out / "fp.csv")])
    run_cli(argv + ["-o", str(out / "fp.npz")])
    tables = sorted(out.glob("fp*.csv"))
    harness.check(bool(tables), "chemprop fingerprint finished without writing a file", check="fingerprint file exists", got=shown(argv), why=WHY)
    smiles = pd.read_csv(data)["smiles"]
    sizes = mol_sizes(smiles, mab)
    want = {"mol": len(smiles), "atom": sum(a for a, _ in sizes), "bond": sum(b for _, b in sizes)}
    for path in tables:
        table = pd.read_csv(path)
        kind = next((k for k in ("atom", "bond") if k in path.stem), "mol")
        # bond encodings before the last layer hold one row per bond direction
        allowed = (want[kind], 2 * want[kind]) if kind == "bond" else (want[kind],)
        harness.check(len(table) in allowed, f"chemprop fingerprint wrote {len(table)} {kind} rows for {want[kind]} {kind}s", check="fingerprint rows",
                      expected=want[kind], got=len(table), why=WHY)
        harness.check(bool(np.isfinite(numbers(table)).all()), "chemprop fingerprint wrote NaN or infinite values", check="finite fingerprints", got=shown(argv), why=WHY)
        packed = out / (path.stem + ".npz")
        harness.check(packed.exists(), "chemprop fingerprint with an .npz output writes no file where it writes a CSV file", check="NPZ output exists",
                      expected=packed.name, got=sorted(f.name for f in out.iterdir()), why=WHY)
        loaded = np.load(packed)
        array = loaded[loaded.files[0]]
        harness.check(array.shape == numbers(table).shape and bool(np.allclose(array, numbers(table), rtol=1e-4, atol=1e-5)),
                      "The NPZ output and the CSV output of chemprop fingerprint differ", check="NPZ matches CSV", expected=numbers(table)[:2].tolist(),
                      got=array[:2].tolist(), why=WHY)


def v1_model():
    """A model trained once with chemprop v1 atom features."""
    if "v1" not in _cache:
        folder = small("mol", TESTS / "regression" / "mol" / "mol.csv", 24)
        out = WORK / "v1_model"
        run_cli(["train", "-i", str(folder / "mol.csv"), "-o", str(out), "--smiles-columns", "smiles", "--target-columns", "lipo", "--num-workers", "0", "--epochs", "1",
                 "--warmup-epochs", "0", "--multi-hot-atom-featurizer-mode", "V1", "--message-hidden-dim", "16", "--ffn-hidden-dim", "16", "--pytorch-seed", "0"])
        _cache["v1"] = (next(out.rglob("best.pt")), folder / "mol.csv")
    return _cache["v1"]


def flow_featurizer(p, out):
    model, data = v1_model()
    argv = ["predict", "-i", str(data), "--model-paths", str(model), "--smiles-columns", "smiles", "--num-workers", "0"]
    told = argv + ["--multi-hot-atom-featurizer-mode", "V1", "-o", str(out / "told.csv")]
    mode = p.pick(["csv", "pkl", "fingerprint"])
    harness.feature("featurizer", mode)
    if mode == "fingerprint":
        command(["fingerprint", "-i", str(data), "--model-path", str(model), "--smiles-columns", "smiles", "--num-workers", "0", "--multi-hot-atom-featurizer-mode", "V1",
                 "--ffn-block-index", "-1", "-o", str(out / "fp.npz")])
        return
    command(argv + ["-o", str(out / f"guessed.{mode}")])
    run_cli(told)
    guessed = pd.read_csv(out / "guessed.csv") if mode == "csv" else pd.read_pickle(out / "guessed.pkl")
    expected = pd.read_csv(out / "told.csv")
    harness.check(len(guessed) == len(expected) and bool(np.allclose(numbers(guessed), numbers(expected), rtol=1e-5, atol=1e-6)),
                  "chemprop predict gives other values when it detects v1 atom features itself", check="detected featurizer matches the named one",
                  expected=expected.head(3).to_string(), got=guessed.head(3).to_string(),
                  why="chemprop says that it falls back to v1 atom features for such a model, so both calls describe the same model.")


def flow_entry(p, out):
    model_name = p.pick(["example_model_v2_regression_mol.pt", "regression.pt"])
    data, flags, mab = FINGERPRINT[model_name]
    front = []
    log = p.pick(["none", "file", "default"])
    if log == "file":
        front += ["--logfile", str(out / "logs" / "run.log")]
    elif log == "default":
        front += ["--logfile"]
    verbose, quiet = p.bool(), p.int(0, 3)
    front += ["-v"] * verbose + ["-q"] * quiet
    if p.bool():
        argv = ["predict", *front, "-i", str(data), "--model-paths", str((MODELS if mab else TESTS) / model_name), *flags, "-o", str(out / "preds.csv")]
    else:
        argv = ["fingerprint", *front, "-i", str(data), "--model-path", str((MODELS if mab else TESTS) / model_name), *flags, "--ffn-block-index", "-1",
                "-o", str(out / "fp.csv")]
    harness.note("command", shown(argv), limit=1500)
    harness.code(f"# {shown(argv)}")
    harness.feature("entry", log, verbose, quiet)
    old_argv, old_dir, root = sys.argv, os.getcwd(), logging.getLogger()
    handlers, level = root.handlers[:], root.level
    stopped = None
    os.chdir(out)
    sys.argv = ["chemprop", *argv]
    try:
        with tempfile.TemporaryFile("w+") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            try:
                cli_main.main()
            except SystemExit as exc:
                stopped = exc.code
    finally:
        sys.argv = old_argv
        os.chdir(old_dir)
        for handler in root.handlers[:]:
            if handler not in handlers:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(level)
    if verbose and quiet:
        harness.check(stopped == 2, "chemprop accepts -v together with -q", check="conflicting flags refused", expected="exit code 2", got=stopped,
                      why="chemprop documents that the two flags cannot be used together.")
        return
    harness.check(stopped in (None, 0), "The chemprop entry point exits with an error for a valid command", check="entry point finishes", expected=0, got=stopped, why=WHY)
    harness.check(bool(sorted(out.glob("preds*.csv")) or sorted(out.glob("fp*.csv"))), "The chemprop entry point finished without writing its output file",
                  check="output file exists", got=sorted(f.name for f in out.iterdir()), why=WHY)
    if log == "file":
        harness.check((out / "logs" / "run.log").exists(), "chemprop --logfile PATH writes no log file", check="log file exists", expected="logs/run.log",
                      got=sorted(str(f.relative_to(out)) for f in out.rglob("*.log")), why="The user asked for a log file at this path.")
    elif log == "default":
        harness.check(bool(list(out.rglob("*.log"))), "chemprop --logfile writes no log file", check="log file exists", expected="chemprop_logs/MODE/TIME.log",
                      got=sorted(str(f.relative_to(out)) for f in out.rglob("*")), why="The user asked for a log file.")


def refused_commands(out):
    base = ["train", "-i", str(MAB / "regression.csv"), "-o", str(out), *MAB_FLAGS, *ALL_TARGETS, "--epochs", "1", "--warmup-epochs", "0"]
    mol = ["train", "-i", str(TESTS / "regression" / "mol" / "mol.csv"), "-o", str(out), "--smiles-columns", "smiles", "--target-columns", "lipo", "--epochs", "1", "--warmup-epochs", "0"]
    two = ["train", "-i", str(TESTS / "regression" / "mol+mol" / "mol+mol.csv"), "-o", str(out), "--smiles-columns", "smiles", "solvent", "--epochs", "1", "--warmup-epochs", "0"]
    features = str(TESTS / "regression" / "mol+mol" / "atom_features_0.npz")
    checkpoint = str(MODELS / "regression.pt")
    return [
        base + ["--freeze-encoder"],
        base + ["--frzn-ffn-layers", "1"],
        base + ["--checkpoint", checkpoint, "--frzn-ffn-layers", "1"],
        base + ["--checkpoint", checkpoint, "--model-frzn", checkpoint],
        base + ["--checkpoint", checkpoint, "--from-foundation", "chemeleon"],
        base + ["--tracking-metric", "no_such_metric"],
        base + ["--tracking-metric", "rmse"],
        mol + ["--from-foundation", "chemeleon", "--multi-hot-atom-featurizer-mode", "V1"],
        mol + ["--from-foundation", "chemeleon", "--atom-features-path", features],
        mol + ["--from-foundation", "chemeleon", "--bond-features-path", features],
        mol + ["--from-foundation", "no_such_model"],
        mol + ["--num-folds", "3"],
        mol + ["--ffn-hidden-dim", "8", "8", "--ffn-num-layers", "3"],
        mol + ["--message-hidden-dim", "8", "16"],
        mol + ["--depth", "2", "3"],
        two + ["--atom-features-path", "0", features, "1"],
        two + ["--atom-features-path", "zero", features, "one", features],
        two + ["--atom-features-path", "0", features, "0", features],
        two + ["--bond-features-path", "0", features, "1"],
        two + ["--atom-descriptors-path", "1", features, "1", features],
        mol + ["--use-cuikmolmaker-featurization", "--keep-h"],
        mol + ["--use-cuikmolmaker-featurization", "--ignore-stereo"],
        mol + ["--use-cuikmolmaker-featurization", "--reorder-atoms"],
        two + ["--use-cuikmolmaker-featurization"],
        ["predict", "-i", str(MAB / "regression.csv"), "--model-paths", checkpoint, *MAB_FLAGS, "-o", str(out / "preds.txt")],
        ["fingerprint", "-i", str(MAB / "regression.csv"), "--model-path", checkpoint, *MAB_FLAGS, "--ffn-block-index", "-1", "-o", str(out / "fp.txt")],
        ["fingerprint", "-i", str(TESTS / "regression" / "mol" / "mol.csv"), "--model-path", str(TESTS / "example_model_v2_regression_mol.pt"), "--smiles-columns", "smiles",
         "--ffn-block-index", "-1", "-o", str(out / "fp.txt")],
    ]


def flow_refused(p, out):
    commands = refused_commands(out)
    argv = commands[p.int(0, len(commands) - 1)]
    harness.note("command", shown(argv), limit=1500)
    harness.code(f"# {shown(argv)}")
    harness.feature("refused", commands.index(argv))
    outcome = "finished without an error"
    try:
        run_cli(argv)
    except (ArgumentError, ValueError) as exc:  # chemprop's own refusals
        outcome = None
        harness.note("refusal", f"{type(exc).__name__}: {exc}", limit=400)
    except SystemExit as exc:
        outcome = None if exc.code == 2 else f"exit code {exc.code}"
    harness.check(outcome is None, "chemprop accepts a flag combination that it documents as invalid", check="invalid flags refused", expected="a usage error",
                  got=f"{shown(argv)}: {outcome}", why="chemprop's own checks name this combination as an error, so the command must not run.", priority=harness.LOW)


FLOWS = [flow_resume, flow_components, flow_calibrate, flow_fingerprint, flow_featurizer, flow_entry, flow_refused]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    out = WORK / "run"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    flow = FLOWS[p.int(0, len(FLOWS) - 1)]
    harness.note("flow", flow.__name__[5:])
    flow(p, out)


def seeds():
    out = []
    for flow in range(len(FLOWS)):
        for k in range(14):
            out.append(bytes([(7 * k + 13 * j + 3 * k * j) % 256 for j in range(40)]) + bytes([flow]))  # Params reads integers from the end
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
