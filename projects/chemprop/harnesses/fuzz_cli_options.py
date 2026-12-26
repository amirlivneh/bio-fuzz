#!/usr/bin/env python3
"""Fuzz chemprop command options that the other command-line targets do not reach.

- ``qm``: atom and bond properties of quantum chemistry data, where the bond targets are
  atom-by-atom matrices and the atom predictions of a molecule must add up to a given value (its
  charge). Prediction with the model chemprop ships, and training with fuzzed targets, constraints,
  descriptor columns and molecule featurizers.
- ``foundation``: ``chemprop train --from-foundation chemeleon`` with the download replaced by a
  local file, for one molecule and for two molecules per row.
- ``mixed``: a reaction and a molecule per row: saved SMILES of the splits, refused settings.
- ``files``: separate train, validation and test files with replicates, the default output
  folder, ``--checkpoint`` with a folder of models, the deprecated ``--model-frzn``.
- ``ensemble``: prediction with several models: the file of individual predictions, MVE weighting
  calibration, the ensemble method with one model.
- ``refused``: flag combinations that chemprop documents as invalid.

1. The commands finish without an error for a valid combination of flags.
2. One prediction row per input row; one value per atom (with added hydrogens) and per bond.
3. Constrained atom predictions of a molecule add up to its constraint.
4. The foundation model is downloaded once and then reused, and the trained model has its encoder.
5. The saved SMILES of each split hold both inputs of the rows that ``splits.json`` names.
6. The mean of the individual predictions is the prediction of the ensemble.
7. An invalid flag combination is refused with a usage error, not with a crash.
"""

import ast
import contextlib
import enum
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
    from chemprop import nn
    from chemprop.cli.main import construct_parser
    from chemprop.cli.utils import pop_attr
    from chemprop.models import MPNN, MulticomponentMPNN

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

TESTS = harness.upstream("tests", "data") or Path(chemprop.__path__[0]).resolve().parent / "tests" / "data"
MAB = TESTS / "mol_atom_bond"
WORK = Path(tempfile.mkdtemp(prefix="fuzz_cli_options_"))
WHY = "The command finished without an error, so a user would trust this output."
QUICK = ["--num-workers", "0", "--epochs", "1", "--warmup-epochs", "0", "--message-hidden-dim", "16", "--ffn-hidden-dim", "16"]
ATOM_TARGETS = ["hirshfeld_charges", "hirshfeld_charges_plus1", "hirshfeld_charges_minus1", "hirshfeld_spin_density_plus1",
                "hirshfeld_spin_density_minus1", "hirshfeld_charges_fukui_neu", "hirshfeld_charges_fukui_elec", "NMR"]
CONSTRAINED = ATOM_TARGETS[:7]
BOND_TARGETS = ["bond_length_matrix", "bond_index_matrix"]
_cache = {}
_downloads = []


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
    harness.note("command", shown(argv), limit=1800)
    harness.code(f"# {shown(argv)}")
    run_cli(argv)


def refused(argv, errors=(ArgumentError, ValueError)):
    harness.note("command", shown(argv), limit=1800)
    harness.code(f"# {shown(argv)}")
    outcome = "finished without an error"
    try:
        run_cli(argv)
    except errors as exc:  # chemprop's own refusals
        outcome = None
        harness.note("refusal", f"{type(exc).__name__}: {exc}", limit=400)
    except SystemExit as exc:
        outcome = None if exc.code == 2 else f"exit code {exc.code}"
    harness.check(outcome is None, "chemprop accepts a flag combination that it documents as invalid", check="invalid flags refused", expected="a usage error",
                  got=f"{shown(argv)}: {outcome}", why="chemprop's own checks name this combination as an error, so the command must not run.", priority=harness.LOW)


def part(source: Path, start: int, rows: int, name: str | None = None):
    key = (str(source), start, rows)
    if key not in _cache:
        folder = WORK / "data" / f"{source.stem}_{start}_{rows}"
        folder.mkdir(parents=True, exist_ok=True)
        pd.read_csv(source).iloc[start:start + rows].to_csv(folder / source.name, index=False)
        _cache[key] = folder / source.name
    return _cache[key]


def numbers(df):
    return df.select_dtypes("number").to_numpy(float)


# --------------------------------------------------------------------------- qm


def check_qm(preds: Path, data: Path, constraints: Path | None, atom_cols, bond_cols, constrained):
    table, source = pd.read_csv(preds), pd.read_csv(data)
    harness.check(len(table) == len(source), "chemprop predict does not write one row per molecule", check="prediction rows", expected=len(source),
                  got=len(table), why=WHY)
    limits = None if constraints is None else pd.read_csv(constraints)
    for i, smi in enumerate(source["smiles"]):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        for col in atom_cols:
            name = col if col not in source.columns else f"{col}.1"  # pandas renames a prediction column that repeats a target column
            values = np.array(ast.literal_eval(table[name][i]), dtype=float)
            harness.check(values.shape == (mol.GetNumAtoms(),) and bool(np.isfinite(values).all()),
                          f"The {col} prediction does not hold one finite value per atom, hydrogens included", check="one value per atom",
                          expected=mol.GetNumAtoms(), got=values.shape, why=WHY)
            if limits is not None and col in constrained:
                want = float(limits[col][i])
                harness.check(abs(values.sum() - want) < 1e-2, f"The constrained {col} predictions of a molecule do not add up to its constraint",
                              check="constrained predictions add up", expected=want, got=float(values.sum()),
                              why="The constraint is, for example, the charge of the molecule. Atom charges that do not add up to it are not physical, "
                                  "and the user asked for the constraint to hold.")
        for col in bond_cols:
            name = col if col not in source.columns else f"{col}.1"
            values = np.array(ast.literal_eval(table[name][i]), dtype=float)
            harness.check(values.shape == (mol.GetNumBonds(),) and bool(np.isfinite(values).all()),
                          f"The {col} prediction does not hold one finite value per bond", check="one value per bond", expected=mol.GetNumBonds(),
                          got=values.shape, why=WHY)


def flow_qm(p, out):
    start = p.int(0, 60)
    train = p.int(0, 2) == 2
    rows = p.pick([24, 32]) if train else p.int(1, 8)
    data = part(MAB / "atomic_bond_regression.csv", start, rows)
    limits = part(MAB / "atomic_bond_constraints.csv", start, rows)
    base = ["--smiles-columns", "smiles", "--add-h", "--num-workers", "0"]
    if not train:
        argv = ["predict", "-i", str(data), "--model-paths", str(MAB / "example_models" / "QM_descriptors.pt"), *base, "--constraints-path", str(limits),
                "--constraints-to-targets", *CONSTRAINED, "--batch-size", str(p.pick([64, 2])), "-o", str(out / "preds.csv")]
        harness.feature("qm predict", rows)
        command(argv)
        check_qm(out / "preds.csv", data, limits, ATOM_TARGETS, BOND_TARGETS, CONSTRAINED)
        return
    atoms = [c for c in ATOM_TARGETS if p.int(0, 2) == 0] or ATOM_TARGETS[:1]
    bonds = [c for c in BOND_TARGETS if p.bool()]
    case = p.pick(["plain", "constrained", "descriptor column", "featurizer", "tracking metric", "no constraint names", "metric without kind"])
    mol_cols = ["lumo"] if case == "descriptor column" or p.bool() else ["homo", "lumo"]
    argv = ["train", "-i", str(data), "-o", str(out / "model"), *base, *QUICK, "--atom-target-columns", *atoms, "--data-seed", str(p.int(0, 3))]
    extras = []
    constrained = [c for c in atoms if c in CONSTRAINED]
    limit_file = None
    if bonds:
        argv += ["--bond-target-columns", *bonds]
    kinds = 1 + bool(bonds)
    if case != "tracking metric":
        argv += ["--mol-target-columns", *mol_cols]
        kinds += 1
    if case in ("constrained", "no constraint names") and constrained:
        limit_file = out / "constraints.csv"
        pd.read_csv(limits)[constrained].to_csv(limit_file, index=False)
        extras += ["--constraints-path", str(limit_file)]
        if case == "constrained":
            extras += ["--constraints-to-targets", *constrained]
    if case == "descriptor column":
        extras += ["--descriptors-columns", "homo"]
    if case == "featurizer" or (case == "descriptor column" and p.bool()):
        extras += ["--molecule-featurizers", p.pick(["morgan_binary", "morgan_count"])]
    harness.feature("qm train", case, len(atoms), len(bonds))
    if case == "no constraint names" and limit_file is not None:
        refused(argv + extras)
        return
    if case in ("tracking metric", "metric without kind"):
        argv += ["--tracking-metric", "mae", "--metrics", "mae"]
        if kinds > 1:
            refused(argv + extras)
            return
    command(argv + extras)
    best = sorted((out / "model").rglob("best.pt"))
    harness.check(len(best) == 1, "chemprop train finished without saving the model", check="trained model exists", expected=1, got=[str(b) for b in best], why=WHY)
    command(["predict", "-i", str(data), "--model-paths", str(best[0]), *base, *extras, "-o", str(out / "preds.csv")])
    check_qm(out / "preds.csv", data, limit_file if case == "constrained" else None, atoms, bonds, constrained)


# --------------------------------------------------------------------------- foundation


def _foundation_file(path: Path):
    """What the CheMeleon download holds: the settings and weights of one message passing block."""
    torch.manual_seed(0)
    block = nn.BondMessagePassing(d_h=24, depth=2)
    settings = {k: str(v.value) if isinstance(v, enum.Enum) else v for k, v in block.hparams.items()
                if isinstance(v, (int, float, bool, str)) or v is None}
    settings.pop("cls", None)
    torch.save({"hyper_parameters": settings, "state_dict": nn.BondMessagePassing(**settings).state_dict()}, path)


def _download(url, target):
    _downloads.append(str(url))
    _foundation_file(Path(target))


sys.modules["chemprop.cli.train"].urlretrieve = _download


def flow_foundation(p, out):
    home = WORK / "home"
    cached = p.bool()
    if not cached:
        shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True, exist_ok=True)
    had_file = (home / ".chemprop" / "chemeleon_mp.pt").exists()
    two = p.bool()
    if two:
        source = TESTS / "regression" / "mol+mol" / "mol+mol.csv"
        cols = ["--smiles-columns", "smiles", "solvent"] + (["--mpn-shared"] if p.bool() else [])
    else:
        source = TESTS / "regression" / "mol" / "mol.csv"
        cols = ["--smiles-columns", "smiles"]
    data = part(source, p.int(0, 10), 24)
    argv = ["train", "-i", str(data), "-o", str(out / "model"), *cols, "--num-workers", "0", "--epochs", "1", "--warmup-epochs", "0", "--ffn-hidden-dim", "16",
            "--from-foundation", p.pick(["chemeleon", "CHEMELEON", "CheMeleon"]), "--data-seed", str(p.int(0, 3))]
    ignored = p.pick([[], ["--depth", "4"], ["--message-hidden-dim", "8"], ["--aggregation", "sum"], ["--atom-messages"], ["--dropout", "0.1"]])
    argv += ignored
    harness.feature("foundation", two, cached, bool(ignored))
    before, old_home = len(_downloads), os.environ.get("HOME")
    os.environ["HOME"] = str(home)
    try:
        command(argv)
    finally:
        if old_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = old_home
    calls = len(_downloads) - before
    harness.check(calls == (0 if had_file else 1), "chemprop downloads the foundation model again although it is cached, or not at all",
                  check="foundation model downloaded once", expected=0 if had_file else 1, got=calls,
                  why="The file is 35 MB; chemprop documents that it is stored in ~/.chemprop and reused.")
    best = sorted((out / "model").rglob("best.pt"))
    harness.check(len(best) == 1, "chemprop train finished without saving the model", check="trained model exists", expected=1, got=[str(b) for b in best], why=WHY)
    model = (MulticomponentMPNN if two else MPNN).load_from_file(best[0])
    blocks = list(model.message_passing.blocks) if two else [model.message_passing]
    sizes = [(b.W_h.in_features, b.depth) for b in blocks]
    harness.check(all(s == (24, 2) for s in sizes) and type(model.agg).__name__ == "MeanAggregation",
                  "The model trained from the foundation model does not have the foundation model's encoder", check="foundation encoder used",
                  expected=("hidden size 24, depth 2, mean aggregation",), got=(sizes, type(model.agg).__name__),
                  why="--from-foundation promises a model that starts from the pretrained encoder; chemprop says it ignores the other encoder flags.")
    command(["predict", "-i", str(data), "--model-paths", str(best[0]), *[c for c in cols if c != "--mpn-shared"], "--num-workers", "0", "-o", str(out / "preds.csv")])
    preds = pd.read_csv(out / "preds.csv")
    harness.check(len(preds) == 24 and bool(np.isfinite(numbers(preds)).all()), "The model trained from the foundation model does not predict one finite value per row",
                  check="prediction rows", expected=24, got=len(preds), why=WHY)


# --------------------------------------------------------------------------- mixed


def flow_mixed(p, out):
    source = TESTS / "regression" / "rxn+mol" / "rxn+mol.csv"
    data = part(source, p.int(0, 10), 30)
    base = ["train", "-i", str(data), "-o", str(out / "model"), "--reaction-columns", "rxn_smiles", "--smiles-columns", "solvent_smiles", "--keep-h", *QUICK[:6],
            "--ffn-hidden-dim", "16", "--data-seed", str(p.int(0, 3))]
    case = p.pick(["splits", "splits", "shared", "depths", "hidden sizes", "two sizes"])
    harness.feature("mixed", case)
    if case == "shared":
        return refused(base + ["--message-hidden-dim", "16", "--mpn-shared"])
    if case == "depths":
        return refused(base + ["--message-hidden-dim", "16", "--depth", "2", "3", "4"])
    if case == "hidden sizes":
        return refused(base + ["--message-hidden-dim", "8", "16", "24"])
    argv = base + (["--message-hidden-dim", "8", "16", "--depth", "2", "3"] if case == "two sizes" else ["--message-hidden-dim", "16"]) + ["--save-smiles-splits"]
    command(argv)
    best = sorted((out / "model").rglob("best.pt"))
    harness.check(len(best) == 1, "chemprop train finished without saving the model", check="trained model exists", expected=1, got=[str(b) for b in best], why=WHY)
    if case == "two sizes":
        blocks = MulticomponentMPNN.load_from_file(best[0]).message_passing.blocks
        got = sorted((b.W_h.in_features, b.depth) for b in blocks)
        harness.check(got == [(8, 2), (16, 3)], "The encoders of the two inputs do not have the sizes and depths given on the command line",
                      check="encoder size per input", expected=[(8, 2), (16, 3)], got=got, why="A user sets one size and depth per input column.")
    splits = json.loads((out / "model" / "splits.json").read_text())[0]
    table = pd.read_csv(data)
    for name in ("train", "val", "test"):
        saved = out / "model" / f"{name}_smiles.csv"
        if not splits.get(name):
            continue
        harness.check(saved.exists(), f"chemprop train --save-smiles-splits wrote no {name}_smiles.csv", check="smiles split exists", expected=saved.name,
                      got=sorted(f.name for f in (out / "model").iterdir()), why=WHY)
        got = pd.read_csv(saved)
        want = table.iloc[splits[name]]
        same = len(got) == len(want) and set(got.columns) == {"rxn_smiles", "solvent_smiles"} and all(
            sorted(got[c].astype(str)) == sorted(want[c].astype(str)) for c in ("rxn_smiles", "solvent_smiles") if c in got.columns)
        harness.check(bool(same), f"{name}_smiles.csv does not hold the reaction and the molecule of every row of the {name} split, under their column names",
                      check="smiles split rows", expected=want[["rxn_smiles", "solvent_smiles"]].head(2).to_string(), got=got.head(2).to_string(),
                      why="A user reads these files to see which inputs were used for training, validation and testing.")
    command(["predict", "-i", str(data), "--model-paths", str(best[0]), "--reaction-columns", "rxn_smiles", "--smiles-columns", "solvent_smiles", "--keep-h",
             "--num-workers", "0", "-o", str(out / "preds.csv")])
    preds = pd.read_csv(out / "preds.csv")
    harness.check(len(preds) == 30 and bool(np.isfinite(numbers(preds)).all()), "chemprop predict does not write one finite row per input row",
                  check="prediction rows", expected=30, got=len(preds), why=WHY)


# --------------------------------------------------------------------------- files


def flow_files(p, out):
    source = TESTS / "regression" / "mol" / "mol.csv"
    case = p.pick(["three files", "default folder", "checkpoint folder", "model-frzn", "no data"])
    harness.feature("files", case)
    cols = ["--smiles-columns", "smiles", "--target-columns", "lipo"]
    if case == "three files":
        files = [part(source, start, rows) for start, rows in ((0, 20), (20, 8), (30, p.int(4, 9)))]
        replicates = p.int(1, 3)
        argv = ["train", "-i", *[str(f) for f in files], "-o", str(out / "model"), *cols, *QUICK, "--num-replicates", str(replicates)]
        command(argv)
        best = sorted((out / "model").rglob("best.pt"))
        harness.check(len(best) == 1, "chemprop train with separate train, validation and test files does not train exactly one model",
                      check="one model for three files", expected=1, got=[str(b.relative_to(out)) for b in best],
                      why="chemprop documents that the number of replicates is 1 when the three parts come from three files.")
        test = sorted((out / "model").rglob("test_predictions.csv"))
        harness.check(len(test) == 1 and len(pd.read_csv(test[0])) == len(pd.read_csv(files[2])),
                      "The test predictions do not hold one row per row of the test file", check="test predictions rows", expected=len(pd.read_csv(files[2])),
                      got=[len(pd.read_csv(t)) for t in test], why=WHY)
    elif case == "default folder":
        data = part(source, p.int(0, 5), 24)
        cwd = Path.cwd()
        os.chdir(out)
        try:
            command(["train", "-i", str(data), *cols, *QUICK])
        finally:
            os.chdir(cwd)
        found = sorted((out / "chemprop_training" / data.stem).rglob("best.pt"))
        harness.check(len(found) == 1, "chemprop train without --output-dir does not save its model under chemprop_training/<data file name>/<time>",
                      check="default output folder", expected="chemprop_training/mol/<time>/model_0/best.pt",
                      got=sorted(str(f.relative_to(out)) for f in out.rglob("best.pt")), why="The documentation names this folder as the default.")
    elif case == "checkpoint folder":
        folder = out / "start"
        folder.mkdir()
        for k in range(2):
            shutil.copy(TESTS / "example_model_v2_regression_mol.pt", folder / f"m{k}.pt")
        data = part(source, p.int(0, 5), 24)
        argv = ["train", "-i", str(data), "-o", str(out / "model"), *cols, "--num-workers", "0", "--epochs", "1", "--warmup-epochs", "0", "--checkpoint", str(folder),
                "--ensemble-size", "2"] + (["--freeze-encoder"] if (frozen := p.bool()) else [])
        layers = p.int(0, 1) if frozen else 0  # the last of the two layers after the encoder stays trainable
        argv += ["--frzn-ffn-layers", str(layers)] if layers else []
        command(argv)
        best = sorted((out / "model").rglob("best.pt"))
        harness.check(len(best) == 2, "chemprop train --checkpoint with a folder of two models does not continue both", check="one model per checkpoint",
                      expected=2, got=[str(b.relative_to(out)) for b in best], why=WHY)
        if frozen:
            kept = ("message_passing.", "bn.", *(f"predictor.ffn.{k}." for k in range(layers)))
            before = torch.load(TESTS / "example_model_v2_regression_mol.pt", map_location="cpu", weights_only=False)["state_dict"]
            for path in best:
                after = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
                changed = [k for k in before if k.startswith(kept) and not torch.equal(before[k], after[k])]
                harness.check(not changed, "chemprop train --freeze-encoder changes weights that it must keep", check="frozen layers keep their weights",
                              expected="the weights of the checkpoint", got=changed[:5], why="A user freezes the encoder to keep a pretrained encoder as it is.")
    elif case == "model-frzn":
        data = part(source, p.int(0, 5), 24)
        argv = ["train", "-i", str(data), "-o", str(out / "model"), *cols, "--num-workers", "0", "--epochs", "1", "--warmup-epochs", "0", "--model-frzn",
                str(TESTS / "example_model_v2_regression_mol.pt")] + (["--frzn-ffn-layers", "1"] if p.bool() else [])
        old = sys.argv
        sys.argv = ["chemprop", *argv]  # chemprop looks for the deprecated flag in the real command line
        try:
            command(argv)
        finally:
            sys.argv = old
        best = sorted((out / "model").rglob("best.pt"))
        harness.check(len(best) == 1, "chemprop train --model-frzn finished without saving the model", check="trained model exists", expected=1,
                      got=[str(b) for b in best], why=WHY)
        before = torch.load(TESTS / "example_model_v2_regression_mol.pt", map_location="cpu", weights_only=False)["state_dict"]
        after = torch.load(best[0], map_location="cpu", weights_only=False)["state_dict"]
        changed = [k for k in before if k.startswith("message_passing.") and k in after and before[k].is_floating_point() and not torch.equal(before[k], after[k])]
        harness.check(not changed, "chemprop train --model-frzn changes the encoder weights of the given model", check="frozen encoder keeps its weights",
                      expected="every message passing weight unchanged", got=changed[:5], why="The flag exists to train with a frozen, pretrained encoder.")
    else:
        refused(["train", "-o", str(out / "model"), *cols, *QUICK])


# --------------------------------------------------------------------------- ensemble


def _mve_models():
    """Two MVE models trained once on the same data with different seeds."""
    if "mve" not in _cache:
        data = part(TESTS / "regression" / "mol" / "mol.csv", 0, 40)
        folder = WORK / "mve_models"
        run_cli(["train", "-i", str(data), "-o", str(folder), "--smiles-columns", "smiles", "--target-columns", "lipo", *QUICK, "--task-type", "regression-mve",
                 "--ensemble-size", "2", "--pytorch-seed", "0"])
        _cache["mve"] = sorted(folder.rglob("best.pt"))
    return _cache["mve"]


def flow_ensemble(p, out):
    source = TESTS / "regression" / "mol" / "mol.csv"
    rows = p.int(2, 10)
    data = part(source, p.int(40, 60), rows)
    case = p.pick(["individual", "mve weighting", "ensemble of one"])
    harness.feature("ensemble", case)
    base = ["predict", "-i", str(data), "--smiles-columns", "smiles", "--num-workers", "0"]
    if case == "ensemble of one":
        return refused(base + ["--model-paths", str(TESTS / "example_model_v2_regression_mol.pt"), "--uncertainty-method", "ensemble", "-o", str(out / "p.csv")])
    models = [str(m) for m in _mve_models()]
    suffix = p.pick([".csv", ".pkl"])
    argv = base + ["--model-paths", *models, "--uncertainty-method", "mve", "-o", str(out / f"preds{suffix}")]
    if case == "mve weighting":
        argv += ["--calibration-method", "mve-weighting", "--cal-path", str(part(source, 0, 40))]
    command(argv)
    read = pd.read_pickle if suffix == ".pkl" else pd.read_csv
    mean, each = read(out / f"preds{suffix}"), out / f"preds_individual{suffix}"
    harness.check(each.exists(), "chemprop predict with two models writes no file of individual predictions", check="individual predictions file",
                  expected=each.name, got=sorted(f.name for f in out.iterdir()), why="The documentation promises this file when several models predict.")
    each = read(each)
    cols = [c for c in each.columns if c.startswith("lipo") and "_model_" in c and "unc" not in c]
    harness.check(len(mean) == len(each) == rows and len(cols) == 2, "The individual predictions do not hold one column per model and one row per molecule",
                  check="individual predictions shape", expected=(rows, 2), got=(len(each), cols), why=WHY)
    got = np.asarray(mean["lipo"], float)  # the prediction replaces the target column of the input
    want = np.asarray(each[cols], float).mean(axis=1)
    harness.check(bool(np.allclose(got, want, rtol=1e-4, atol=1e-5)), "The ensemble prediction is not the mean of the individual predictions",
                  check="ensemble mean", expected=want[:4].tolist(), got=got[:4].tolist(),
                  why="chemprop documents the prediction of an ensemble as the average of its models.")
    harness.check(bool(np.isfinite(numbers(mean)[:, -1:]).all()), "The uncertainty of the ensemble is not finite", check="finite uncertainty", got=mean.tail(2).to_string(), why=WHY)


# --------------------------------------------------------------------------- refused


def flow_refused(p, out):
    mol = ["train", "-i", str(TESTS / "regression" / "mol" / "mol.csv"), "-o", str(out / "m"), "--smiles-columns", "smiles", "--target-columns", "lipo", "--num-workers", "0"]
    quick = ["--epochs", "1", "--warmup-epochs", "0"]
    commands = [
        mol + quick + ["--class-balance"],
        mol + ["--epochs", "2", "--warmup-epochs", "2"],
        mol + ["--epochs", "1"],
        mol + quick + ["--loss-function", "nlogprob_enrichment"],
        mol + quick + ["--freeze-encoder"],
        mol + quick + ["--frzn-ffn-layers", "1"],
        mol + quick + ["--message-hidden-dim", "8", "16"],
        mol + quick + ["--depth", "2", "3"],
        mol + quick + ["--ffn-hidden-dim", "8", "8", "--ffn-num-layers", "3"],
        ["train", "-i", str(MAB / "regression.csv"), "-o", str(out / "m"), "--smiles-columns", "smiles", "--mol-target-columns", "mol_y1", "--atom-target-columns", "atom_y1",
         "--num-workers", "0", *quick, "--tracking-metric", "mae", "--metrics", "mae"],
        ["predict", "-i", str(MAB / "regression.csv"), "--model-paths", str(MAB / "example_models" / "regression.pt"), "--smiles-columns", "smiles", "--keep-h",
         "--reorder-atoms", "--num-workers", "0", "--callback", "myerson", "-o", str(out / "p.csv")],
    ]
    argv = commands[p.int(0, len(commands) - 1)]
    harness.feature("refused", commands.index(argv))
    refused(argv, errors=(ArgumentError, ValueError, NotImplementedError))


FLOWS = [flow_qm, flow_foundation, flow_mixed, flow_files, flow_ensemble, flow_refused]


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
