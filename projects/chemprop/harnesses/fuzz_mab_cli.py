#!/usr/bin/env python3
"""Fuzz mol-atom-bond training and prediction through chemprop's command line.

``train_config`` drives ``chemprop train`` and ``chemprop predict`` for molecule-level models.
This target does the same for models that also predict per atom and per bond: it picks a dataset
of chemprop's test data (regression, bounded regression, classification, multiclass, constrained
regression), trains for one epoch with fuzzed flags (which target groups, task type, loss,
network sizes, message passing, extra features and descriptors, constraints, weights, metrics,
ensemble), then predicts with the trained model, with a fuzzed uncertainty method. Half of the
inputs skip training and predict with one of chemprop's shipped example models.

1. The commands finish without an error for a valid combination of flags.
2. The prediction file has one row per input molecule.
3. Every per-atom column holds one value per atom and every per-bond column one value per bond.
4. Predictions are finite numbers.
5. Predicting twice with the same model gives the same file.
"""

import ast
import contextlib
import logging
import os
import shutil
import tempfile
import warnings
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import pandas as pd
    import torch
    from rdkit import Chem

    import chemprop
    from chemprop.cli.main import construct_parser
    from chemprop.cli.utils import pop_attr

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

DATA = harness.upstream("tests", "data", "mol_atom_bond") or Path(chemprop.__path__[0]).resolve().parent / "tests" / "data" / "mol_atom_bond"
WORK = Path(tempfile.mkdtemp(prefix="fuzz_mab_cli_"))
PARSER = construct_parser()
MOL, ATOM, BOND = ["mol_y1", "mol_y2"], ["atom_y1", "atom_y2"], ["bond_y1", "bond_y2"]
EXTRAS = [("--descriptors-path", "descriptors.npz"), ("--atom-features-path", "atom_features_descriptors.npz"),
          ("--bond-features-path", "bond_features_descriptors.npz"), ("--atom-descriptors-path", "atom_features_descriptors.npz"),
          ("--bond-descriptors-path", "bond_features_descriptors.npz")]
# dataset -> (file, task types, losses per task type or None, uncertainty methods)
DATASETS = {
    "regression": ("regression.csv", ["regression", "regression-mve", "regression-evidential", "regression-quantile"]),
    "bounded": ("bounded.csv", ["regression"]),
    "classification": ("classification.csv", ["classification", "classification-dirichlet"]),
    "multiclass": ("multiclass.csv", ["multiclass", "multiclass-dirichlet"]),
    "constrained": ("constrained_regression.csv", ["regression"]),
}
UNCERTAINTY = {
    "regression": ["none", "dropout", "ensemble"], "regression-mve": ["none", "mve"], "regression-quantile": ["none", "quantile-regression"],
    "regression-evidential": ["none", "evidential-total", "evidential-epistemic", "evidential-aleatoric"],
    "classification": ["none", "classification", "dropout"], "classification-dirichlet": ["none", "classification-dirichlet"],
    "multiclass": ["none", "classification"], "multiclass-dirichlet": ["none", "multiclass-dirichlet"],
}
# shipped model -> (dataset, extra predict flags)
SHIPPED = {
    "regression.pt": ("regression", []), "regression_no_mol.pt": ("regression", []), "regression_no_atom.pt": ("regression", []),
    "regression_no_bond.pt": ("regression", []), "regression_only_mol.pt": ("regression", []), "regression_only_atom.pt": ("regression", []),
    "regression_only_bond.pt": ("regression", []), "classification.pt": ("classification", []), "multiclass.pt": ("multiclass", []),
    "regression_mve.pt": ("regression", ["--uncertainty-method", "mve"]),
    "regression_with_extras.pt": ("regression", [x for flag, name in EXTRAS for x in (flag, str(DATA / name))]),
    "regression_constrained.pt": ("constrained", ["--constraints-path", str(DATA / "constrained_regression_constraints.csv"),
                                                   "--constraints-to-targets", "atom_y1", "atom_y2", "bond_y2"]),
}
WHY = "The command finished without an error, so a user would trust this output file."


def run_cli(argv):
    args = PARSER.parse_args(argv)
    for attr in ("logfile", "v", "q", "mode"):
        pop_attr(args, attr)
    func = pop_attr(args, "func")
    # real files, not StringIO: some code paths call sys.stdout.fileno()
    with tempfile.TemporaryFile("w+") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        func(args)


def shown(argv):
    return "chemprop " + " ".join(str(a).replace(str(DATA), "tests/data/mol_atom_bond").replace(str(WORK), "out") for a in argv)


def train_argv(p, out):
    name = p.pick(list(DATASETS))
    file, tasks = DATASETS[name]
    task = p.pick(tasks)
    which = 7 if name == "constrained" else p.pick([7, 1, 2, 4, 3, 5, 6])
    argv = ["train", "-i", str(DATA / file), "-o", str(out), "--smiles-columns", "smiles"]
    if which & 1:
        argv += ["--mol-target-columns", *(["mol_y"] if name == "constrained" else MOL[: p.int(1, 2)])]
    if which & 2:
        argv += ["--atom-target-columns", *(ATOM if name == "constrained" else ATOM[: p.int(1, 2)])]
    if which & 4:
        argv += ["--bond-target-columns", *(BOND if name == "constrained" else BOND[: p.int(1, 2)])]
    argv += ["--task-type", task, "--epochs", "1", "--warmup-epochs", "0", "--num-workers", "0", "--keep-h", "--reorder-atoms",
             "--split-sizes", "0.4", "0.3", "0.3", "--batch-size", str(p.pick([4, 8, 64])),
             "--message-hidden-dim", str(p.pick([8, 16])), "--depth", str(p.int(1, 3)), "--ffn-hidden-dim", str(p.pick([8, 16])),
             "--ffn-num-layers", str(p.int(0, 2)), "--activation", p.pick(["relu", "tanh", "elu", "leakyrelu", "prelu"]),
             "--aggregation", p.pick(["norm", "mean", "sum"]), "--dropout", str(p.pick([0.0, 0.2])),
             "--data-seed", str(p.int(0, 3)), "--pytorch-seed", str(p.int(0, 3))]
    ensemble = p.pick([1, 2])
    argv += ["--ensemble-size", str(ensemble)]
    if name == "multiclass":
        argv += ["--multiclass-num-classes", "3"]
    if name == "bounded":
        argv += ["--loss-function", p.pick(["bounded-mse", "bounded-mae", "bounded-rmse"])]
    elif task == "regression" and p.bool():
        argv += ["--loss-function", p.pick(["mse", "mae", "rmse"])]
    if name == "constrained":
        argv += ["--constraints-path", str(DATA / "constrained_regression_constraints.csv"), "--constraints-to-targets", "atom_y1", "atom_y2", "bond_y2"]
    extras = []
    if name == "regression" and p.bool():
        for flag, file_name in EXTRAS:
            if p.bool():
                extras += [flag, str(DATA / file_name)]
    argv += extras
    if p.int(0, 3) == 3:
        argv.append("--batch-norm")
    for flag in ("--undirected", "--atom-messages", "--show-individual-scores", "--save-smiles-splits", "--no-atom-feature-scaling",
                 "--no-bond-feature-scaling", "--no-descriptor-scaling"):
        if p.bool():
            argv.append(flag)
    if name in ("regression", "classification", "multiclass") and p.bool():
        argv += ["--weight-column", "weight"]
    if task == "regression" and p.bool():
        argv += ["--metrics", *([m for m in ("rmse", "mae", "r2") if p.bool()] or ["mse"])]
    if task == "regression-evidential":
        argv += ["--v-kl", str(p.pick([0.0, 0.2, 1.0]))]
    if task == "regression-quantile":
        argv += ["--alpha", str(p.pick([0.1, 0.05, 0.5]))]
    return argv, name, task, ensemble, extras


def counts(name):
    """Per molecule of the dataset: (atoms, bonds), with hydrogens kept as written."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    out = []
    for smi in pd.read_csv(DATA / DATASETS[name][0])["smiles"]:
        mol = Chem.MolFromSmiles(smi, params)
        out.append((mol.GetNumAtoms(), mol.GetNumBonds()))
    return out


def read_outputs(run_dir, stem):
    return {f.name: pd.read_csv(f) for f in sorted(run_dir.glob(stem + "*.csv"))}


def check_outputs(files, name, argv):
    harness.check(bool(files), "chemprop predict finished without writing a prediction file", check="prediction file exists", got=shown(argv), why=WHY)
    sizes = counts(name)
    given = list(pd.read_csv(DATA / DATASETS[name][0]).columns)
    for file_name, df in files.items():
        harness.check(len(df) == len(sizes), f"chemprop predict wrote {len(df)} rows for {len(sizes)} input molecules", check="prediction rows",
                      expected=len(sizes), got=len(df), why=WHY)
        if list(df.columns[: len(given)]) == given:  # the file repeats the input columns, which have missing values
            df = df.iloc[:, len(given) :]
        values = df.select_dtypes("number").to_numpy(float)
        harness.check(bool(np.isfinite(values).all()), "chemprop predict wrote NaN or infinite predictions", check="finite predictions", got=shown(argv), why=WHY)
        for column in df.select_dtypes(exclude="number").columns:
            if not (column.startswith("atom_") or column.startswith("bond_")):
                continue
            for row, cell in enumerate(df[column].astype(str)):
                try:
                    items = ast.literal_eval(cell)
                except (ValueError, SyntaxError):
                    harness.check("nan" not in str(cell), f"chemprop predict wrote NaN in column {column}", check="finite predictions", got=str(cell)[:200], why=WHY)
                    continue
                want = sizes[row][0 if column.startswith("atom_") else 1]
                harness.check(not isinstance(items, list) or len(items) == want,
                              f"Column {column} holds {len(items) if isinstance(items, list) else 1} values for a molecule with {want} {column[:4]}s",
                              check=f"one value per {column[:4]}", expected=want, got=str(cell)[:200], why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    run_dir = WORK / "run"
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    if p.bool():
        model_name = p.pick(list(SHIPPED))
        name, flags = SHIPPED[model_name]
        models, task, ensemble = [str(DATA / "example_models" / model_name)], None, 1
        harness.feature("shipped", model_name)
    else:
        argv, name, task, ensemble, flags = train_argv(p, run_dir / "model")
        harness.note("train command", shown(argv), limit=1500)
        harness.code(f"# {shown(argv)}")
        run_cli(argv)
        models = sorted(str(f) for f in (run_dir / "model").rglob("best.pt"))
        harness.check(len(models) == ensemble, "chemprop train finished without saving one model per ensemble member", check="trained model exists",
                      expected=ensemble, got=models, why=WHY)
        harness.feature("trained", name, task)
        if name == "constrained":
            flags = ["--constraints-path", str(DATA / "constrained_regression_constraints.csv"), "--constraints-to-targets", "atom_y1", "atom_y2", "bond_y2"]
    predict = ["predict", "-i", str(DATA / DATASETS[name][0]), "--model-paths", *models, "--smiles-columns", "smiles", "--keep-h", "--reorder-atoms",
               "--num-workers", "0", *flags]
    if task is not None:
        method = p.pick([m for m in UNCERTAINTY[task] if m != "ensemble" or ensemble > 1])
        if method != "none":
            predict += ["--uncertainty-method", method]
        if method == "dropout":
            predict += ["--uncertainty-dropout-p", str(p.pick([0.1, 0.3])), "--dropout-sampling-size", str(p.pick([2, 5]))]
    else:
        method = "none"
    if p.bool():
        predict.append("--drop-extra-columns")
    first = predict + ["-o", str(run_dir / "a.csv")]
    harness.note("predict command", shown(first), limit=1500)
    harness.code(f"# {shown(first)}")
    run_cli(first)
    out_a = read_outputs(run_dir, "a")
    check_outputs(out_a, name, first)
    if method == "dropout":
        return
    run_cli(predict + ["-o", str(run_dir / "b.csv")])
    out_b = read_outputs(run_dir, "b")
    for (name_a, a), (name_b, b) in zip(out_a.items(), out_b.items()):
        harness.check(a.astype(str).equals(b.astype(str)), "chemprop predict gives different files for the same model and input", check="same call, same result",
                      expected=a.head(3).to_string(), got=b.head(3).to_string(), why="Predictions must be reproducible.")


def seeds():
    out = [bytes(40)]
    for k in range(60):
        out.append(bytes([(7 * k + 13 * j + 3 * k * j) % 256 for j in range(48)]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
