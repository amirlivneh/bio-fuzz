#!/usr/bin/env python3
"""Fuzz the chemprop commands with ``--use-cuikmolmaker-featurization``.

The flag makes chemprop build its graphs in batches with the cuik-molmaker C++ library. chemprop
documents it as a faster way to do the same work, so a command must give the same result with and
without the flag. The ``cuik`` target compares the graphs; this target compares what a user sees.

- ``predict``: a model that chemprop ships (regression, multitask, classification, multiclass,
  MVE, evidential, quantile, Dirichlet, reaction), on a fuzzed part of chemprop's test data, with
  fuzzed batch size, added hydrogens, uncertainty method and output format.
- ``train``: ``chemprop train`` with the flag over atom feature modes, split types, feature and
  descriptor files, molecule featurizers, class balance, task types, molecules and reactions; then
  ``chemprop predict`` and ``chemprop fingerprint`` with the new model.
- ``fingerprint``: ``chemprop fingerprint`` with a shipped model.
- ``refused``: flag combinations that chemprop documents as unsupported with the flag.

1. The commands finish without an error for a valid combination of flags.
2. ``chemprop predict`` writes the same values with and without the flag.
3. ``chemprop fingerprint`` writes the same values with and without the flag.
4. One row per input row, and finite values.
5. An unsupported flag combination is refused with a usage error.
"""

import contextlib
import logging
import shutil
import tempfile
import warnings
from argparse import ArgumentError
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import pandas as pd
    import torch

    import chemprop
    from chemprop.cli.main import construct_parser
    from chemprop.cli.utils import pop_attr

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

TESTS = harness.upstream("tests", "data") or Path(chemprop.__path__[0]).resolve().parent / "tests" / "data"
WORK = Path(tempfile.mkdtemp(prefix="fuzz_cuik_cli_"))
CUIK = "--use-cuikmolmaker-featurization"
WHY = ("chemprop documents the flag as a faster way to build the same graphs, so a user expects the same numbers "
       "with and without it.")
MOL = TESTS / "regression" / "mol"
RXN = TESTS / "regression" / "rxn"
# shipped model -> (data file, input flags, uncertainty methods)
MODELS = {
    "example_model_v2_regression_mol.pt": (MOL / "mol.csv", ["--smiles-columns", "smiles"], ["none", "dropout"]),
    "example_model_v2_regression_mol_multitask.pt": (TESTS / "regression" / "mol_multitask.csv", ["--smiles-columns", "smiles"], ["none"]),
    "example_model_v2_classification_mol.pt": (TESTS / "classification" / "mol.csv", ["--smiles-columns", "smiles"], ["none", "classification"]),
    "example_model_v2_classification_mol_multiclass.pt": (TESTS / "classification" / "mol_multiclass.csv", ["--smiles-columns", "smiles"], ["none", "classification"]),
    "example_model_v2_regression_mve_mol.pt": (MOL / "mol.csv", ["--smiles-columns", "smiles"], ["none", "mve"]),
    "example_model_v2_regression_evidential_mol.pt": (MOL / "mol.csv", ["--smiles-columns", "smiles"],
                                                      ["none", "evidential-total", "evidential-epistemic", "evidential-aleatoric"]),
    "example_model_v2_regression_quantile_mol.pt": (MOL / "mol.csv", ["--smiles-columns", "smiles"], ["none", "quantile-regression"]),
    "example_model_v2_classification_dirichlet_mol.pt": (TESTS / "classification" / "mol.csv", ["--smiles-columns", "smiles"], ["none", "classification-dirichlet"]),
    "example_model_v2_multiclass_dirichlet_mol.pt": (TESTS / "classification" / "mol_multiclass.csv", ["--smiles-columns", "smiles"], ["none", "multiclass-dirichlet"]),
    "example_model_v2_regression_rxn.pt": (RXN / "rxn.csv", ["--reaction-columns", "smiles"], ["none"]),
}
# training data -> (file, input flags, task types, feature files that fit it)
TRAIN = {
    "regression": (MOL / "mol.csv", ["--smiles-columns", "smiles", "--target-columns", "lipo"],
                   ["regression", "regression-mve", "regression-evidential", "regression-quantile"],
                   {"--descriptors-path": "descriptors.npz", "--atom-features-path": "atom_features.npz",
                    "--bond-features-path": "bond_features.npz", "--atom-descriptors-path": "atom_descriptors.npz"}),
    "classification": (TESTS / "classification" / "mol.csv", ["--smiles-columns", "smiles"], ["classification", "classification-dirichlet"], {}),
    "single-task classification": (TESTS / "classification" / "mol.csv", ["--smiles-columns", "smiles", "--target-columns", "NR-AhR"],
                                   ["classification"], {}),
    "multiclass": (TESTS / "classification" / "mol_multiclass.csv", ["--smiles-columns", "smiles"], ["multiclass", "multiclass-dirichlet"], {}),
    "reaction": (RXN / "rxn.csv", ["--reaction-columns", "smiles", "--target-columns", "ea"], ["regression"],
                 {"--descriptors-path": "descriptors.npz"}),
}
SPLITS = ["random", "scaffold_balanced", "kennard_stone", "kmeans", "random_with_repeated_smiles"]
_cache = {}


def run_cli(argv):
    args = construct_parser().parse_args(argv)  # a new parser per command, as for a user
    for attr in ("logfile", "v", "q", "mode"):
        pop_attr(args, attr)
    func = pop_attr(args, "func")
    with tempfile.TemporaryFile("w+") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        func(args)


def shown(argv):
    return "chemprop " + " ".join(str(a).replace(str(TESTS), "tests/data").replace(str(WORK), "out") for a in argv)


def command(argv):
    harness.note("command", shown(argv), limit=1500)
    harness.code(f"# {shown(argv)}")
    run_cli(argv)


def part(source: Path, start: int, rows: int, npz=()):
    """Rows ``start`` to ``start + rows`` of a chemprop test file, with the same rows of its feature files."""
    key = (str(source), start, rows, tuple(str(x) for x in npz))
    if key not in _cache:
        folder = WORK / "data" / f"{source.stem}_{start}_{rows}_{len(_cache)}"
        folder.mkdir(parents=True, exist_ok=True)
        pd.read_csv(source).iloc[start:start + rows].to_csv(folder / source.name, index=False)
        for path in npz:
            loaded = np.load(path)
            if len(loaded.files) > 1:  # one array per molecule
                np.savez(folder / path.name, *[loaded[f"arr_{i}"] for i in range(start, start + rows)])
            else:
                np.savez(folder / path.name, loaded[loaded.files[0]][start:start + rows])
        _cache[key] = folder
    return _cache[key]


def table(path: Path):
    return pd.read_pickle(path) if path.suffix == ".pkl" else pd.read_csv(path)


def numbers(df):
    return df.select_dtypes("number").to_numpy(float)


def compare(kind, with_flag: Path, without: Path, rows: int, argv):
    """The output of one command with and without the cuik-molmaker flag."""
    a, b = table(without), table(with_flag)
    harness.check(len(a) == len(b) == rows, f"chemprop {kind} does not write one row per input row",
                  check=f"cuik {kind} rows", expected=rows, got=(len(a), len(b)), why=WHY)
    harness.check(list(a.columns) == list(b.columns), f"chemprop {kind} writes other columns with {CUIK}",
                  check=f"cuik {kind} columns", expected=list(a.columns), got=list(b.columns), why=WHY)
    x, y = numbers(a), numbers(b)  # the input's own columns are in both files, with their empty cells
    harness.check(x.shape == y.shape and bool((np.isfinite(x) == np.isfinite(y)).all()),
                  f"chemprop {kind} with {CUIK} writes NaN or infinite values where it writes numbers without the flag",
                  check=f"cuik {kind} finite", got=shown(argv), why=WHY)
    close = np.isclose(x, y, rtol=2e-3, atol=2e-4, equal_nan=True)
    if not close.all():
        row = int(np.argwhere(~close)[0][0])
        harness.check(False, f"chemprop {kind} writes other values with {CUIK} than without it",
                      check=f"cuik {kind} same values", expected=a.iloc[row].to_string(), got=b.iloc[row].to_string(), why=WHY)


def both(kind, argv, out: Path, rows: int, suffix=".csv"):
    """Run a predict or fingerprint command without and with the flag, and compare the two files."""
    plain, cuik = out / f"plain{suffix}", out / f"cuik{suffix}"
    try:
        run_cli(argv + ["-o", str(plain)])
    except Exception:  # noqa: BLE001 - a command that fails without the flag is the subject of the other targets
        harness.feature("plain fails", kind)
        return
    command(argv + [CUIK, "-o", str(cuik)])
    found = sorted(out.glob("cuik*" + suffix))
    harness.check(bool(found), f"chemprop {kind} with {CUIK} finished without writing a file", check=f"cuik {kind} file exists",
                  got=shown(argv), why=WHY)
    for path in found:
        compare(kind, path, out / path.name.replace("cuik", "plain", 1), rows, argv)


def flow_predict(p, out):
    name = p.pick(list(MODELS))
    source, cols, methods = MODELS[name]
    rows = p.int(1, 12)
    folder = part(source, p.int(0, 30), rows)
    argv = ["predict", "-i", str(folder / source.name), "--model-paths", str(TESTS / name), *cols, "--num-workers", "0",
            "--batch-size", str(p.pick([64, 1, 2, 5]))]
    reaction = "--reaction-columns" in cols
    if reaction:
        argv.append("--keep-h")  # the shipped reactions map their hydrogens
    if p.bool():
        argv.append("--add-h")
    method = p.pick(methods)
    if method != "none":
        argv += ["--uncertainty-method", method]
        if method == "dropout":
            return  # dropout draws random masks, so two runs differ by design
    if p.int(0, 3) == 3:
        argv.append("--drop-extra-columns")
    harness.feature("predict", name, method, rows == 1)
    both("predict", argv, out, rows, p.pick([".csv", ".csv", ".pkl"]))


def flow_fingerprint(p, out):
    name = p.pick(["example_model_v2_regression_mol.pt", "example_model_v2_classification_mol.pt", "example_model_v2_regression_rxn.pt",
                   "example_model_v2_regression_mol_multitask.pt"])
    source, cols, _ = MODELS[name]
    rows = p.int(1, 12)
    folder = part(source, p.int(0, 30), rows)
    argv = ["fingerprint", "-i", str(folder / source.name), "--model-path", str(TESTS / name), *cols, "--num-workers", "0",
            "--ffn-block-index", str(p.pick([-1, 0, 1]))]
    if "--reaction-columns" in cols:
        argv.append("--keep-h")
    harness.feature("fingerprint", name)
    both("fingerprint", argv, out, rows, ".csv")


def flow_train(p, out):
    kind = p.pick(list(TRAIN))
    source, cols, tasks, files = TRAIN[kind]
    reaction = kind == "reaction"
    rows = p.pick([24, 30, 40]) if kind in ("regression", "reaction") else p.pick([40, 50, 60])
    used = {flag: name for flag, name in files.items() if p.bool()}
    folder = part(source, p.int(0, 10), rows, [source.parent / n for n in used.values()])
    task = p.pick(tasks)
    mode = p.pick(["V2", "V1", "ORGANIC", "RIGR"])
    shape = ["--multi-hot-atom-featurizer-mode", mode] + (["--keep-h"] if reaction else []) + (["--add-h"] if p.int(0, 3) == 3 else [])
    extras = [x for flag, name in used.items() for x in (flag, str(folder / name))]
    featurizers = []
    if not reaction and p.int(0, 2) == 2:
        featurizers = ["--molecule-featurizers", *p.pick([["morgan_binary"], ["morgan_count"], ["rdkit_2d"], ["morgan_binary", "v1_rdkit_2d_normalized"]])]
    if reaction:
        shape += ["--rxn-mode", p.pick(["REAC_DIFF", "REAC_PROD", "PROD_DIFF", "REAC_DIFF_BALANCE", "REAC_PROD_BALANCE", "PROD_DIFF_BALANCE"])]
    argv = ["train", "-i", str(folder / source.name), "-o", str(out / "model"), *cols, *shape, *extras, *featurizers, "--task-type", task,
            "--num-workers", "0", "--epochs", "1", "--warmup-epochs", "0", "--message-hidden-dim", "16", "--ffn-hidden-dim", "16",
            "--batch-size", str(p.pick([8, 64])), "--data-seed", str(p.int(0, 3)), "--pytorch-seed", "0", CUIK]
    split = p.pick(SPLITS)
    if split != "random" and not reaction:  # the structure-based splits need one molecule per row
        argv += ["--split", split]
    if kind == "single-task classification" and p.bool():
        argv.append("--class-balance")
    for flag in ("--no-descriptor-scaling", "--no-atom-feature-scaling", "--no-bond-feature-scaling", "--no-atom-descriptor-scaling"):
        if used and p.int(0, 3) == 3:
            argv.append(flag)
    if p.int(0, 3) == 3:
        argv += ["--ensemble-size", "2"]
    if p.int(0, 3) == 3:
        argv += ["--aggregation", p.pick(["sum", "norm"])]
    if p.int(0, 5) == 5:
        argv.append("--atom-messages")
    if p.int(0, 5) == 5:
        argv += ["--save-smiles-splits"]
    harness.feature("train", kind, task, mode, split, tuple(sorted(used)), bool(featurizers))
    try:
        command(argv)
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, (harness.WrongResult, harness.Hang)):
            raise
        plain = [str(out / "plain_model") if a == str(out / "model") else a for a in argv if a != CUIK]
        try:
            run_cli(plain)
        except Exception:  # noqa: BLE001 - training that fails without the flag too is the subject of the other targets
            harness.feature("plain train fails", type(exc).__name__)
            return
        harness.check(False, f"chemprop train fails with {CUIK} and works without it", check="cuik train works where plain training works",
                      expected="a trained model", got=f"{type(exc).__name__}: {exc}", why=WHY)
    models = sorted((out / "model").rglob("best.pt"))
    harness.check(bool(models), f"chemprop train with {CUIK} finished without saving a model", check="cuik train saves a model",
                  got=shown(argv), why=WHY)
    in_cols = [c for c in cols if c != "--target-columns" and c not in ("lipo", "ea", "NR-AhR")]
    after = ["-i", str(folder / source.name), *in_cols, *shape, *extras, *featurizers, "--num-workers", "0"]
    both("predict", ["predict", *after, "--model-paths", *[str(m) for m in models]], out, rows)
    if p.bool():
        both("fingerprint", ["fingerprint", *after, "--model-path", str(models[0]), "--ffn-block-index", str(p.pick([-1, 0]))], out, rows)


def refused_commands(out):
    mol = ["train", "-i", str(MOL / "mol.csv"), "-o", str(out / "m"), "--smiles-columns", "smiles", "--target-columns", "lipo", "--epochs", "1",
           "--warmup-epochs", "0", "--num-workers", "0", CUIK]
    rxn = ["train", "-i", str(RXN / "rxn.csv"), "-o", str(out / "m"), "--reaction-columns", "smiles", "--target-columns", "ea", "--epochs", "1",
           "--warmup-epochs", "0", "--num-workers", "0", "--keep-h", CUIK]
    predict = ["predict", "-i", str(MOL / "mol.csv"), "--model-paths", str(TESTS / "example_model_v2_regression_mol.pt"), "--smiles-columns", "smiles",
               "--num-workers", "0", "-o", str(out / "p.csv"), CUIK]
    fingerprint = ["fingerprint", "-i", str(MOL / "mol.csv"), "--model-path", str(TESTS / "example_model_v2_regression_mol.pt"), "--smiles-columns",
                   "smiles", "--num-workers", "0", "--ffn-block-index", "-1", "-o", str(out / "f.csv"), CUIK]
    two = ["-i", str(TESTS / "regression" / "mol+mol" / "mol+mol.csv"), "--smiles-columns", "smiles", "solvent", "--num-workers", "0", CUIK]
    return [
        rxn + ["--molecule-featurizers", "morgan_binary"],
        rxn + ["--ignore-stereo"],
        rxn + ["--reorder-atoms"],
        mol + ["--keep-h"],
        predict + ["--keep-h"],
        predict + ["--ignore-stereo"],
        predict + ["--reorder-atoms"],
        fingerprint + ["--keep-h"],
        fingerprint + ["--reorder-atoms"],
        ["predict", *two, "--model-paths", str(TESTS / "example_model_v2_regression_mol+mol.pt"), "-o", str(out / "p.csv")],
        ["fingerprint", *two, "--model-path", str(TESTS / "example_model_v2_regression_mol+mol.pt"), "--ffn-block-index", "-1", "-o", str(out / "f.csv")],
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
    harness.check(outcome is None, f"chemprop accepts a flag combination that it documents as unsupported with {CUIK}",
                  check="cuik unsupported flags refused", expected="a usage error", got=f"{shown(argv)}: {outcome}",
                  why="chemprop's own checks name this combination as an error, so the command must not run.", priority=harness.LOW)


FLOWS = [flow_predict, flow_train, flow_fingerprint, flow_refused]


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
        for k in range(16):
            out.append(bytes([(7 * k + 13 * j + 3 * k * j) % 256 for j in range(40)]) + bytes([flow]))  # Params reads integers from the end
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
