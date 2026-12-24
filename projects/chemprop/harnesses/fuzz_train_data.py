#!/usr/bin/env python3
"""Fuzz the ways ``chemprop train`` is told which rows to train, validate and test on.

``train_config`` fuzzes the model and training flags with one data file and a random split. This
target keeps the model tiny and fuzzes the data side instead:

* one, two or three data files (train, validation, test);
* the split given as sizes, as a column of the file (``train`` / ``val`` / ``test``), or as a JSON
  splits file with index lists or range text (``"0-11,14"``), with one or two replicates;
* a weight column, an ignored column, an extra descriptors file;
* ``--save-smiles-splits``, ``--save-data-splits``, ``--remove-checkpoints``;
* a local model file as the foundation model (``--from-foundation``);
* a second run from the ``config.toml`` that the first run saved.

Checks, on a run that finishes without an error:

* ``splits.json`` holds exactly the rows that the column or the splits file names; a random split
  uses every row once;
* the saved split files (SMILES, data rows, descriptor rows) hold exactly the rows of each split;
* the test predictions have one finite row per test molecule, and a model file exists for every
  replicate; ``--remove-checkpoints`` leaves no checkpoint behind;
* a model started from a foundation model has the foundation's message passing size;
* the saved configuration reproduces the same split and the same test predictions.

A few inputs break one documented rule (four data files, a test file together with a test split
size, ``--freeze-encoder`` without a checkpoint, ...). chemprop must refuse them with its
``ArgumentError`` before it trains anything.
"""

import contextlib
import json
import logging
import os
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
    from astartes.utils.exceptions import InvalidConfigurationError

    import chemprop
    from chemprop.cli.main import construct_parser
    from chemprop.cli.utils import pop_attr

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

WHY = ("The split decides which molecules the model learns from and which ones its reported quality is measured on. "
       "A row in the wrong split leaks test data into training or reports quality on the wrong molecules.")
TEST_DATA = harness.upstream("tests", "data") or Path(chemprop.__file__).resolve().parent.parent / "tests" / "data"
WORK = Path(tempfile.mkdtemp(prefix="fuzz_train_data_"))
PARSER = construct_parser()
N_ROWS = 24
BASE = pd.read_csv(TEST_DATA / "regression" / "mol" / "mol.csv").head(N_ROWS + 12).reset_index(drop=True)
FOUNDATION = TEST_DATA / "example_model_v2_regression_mol.pt"
LABELS = {"train": ["train", "Train", "TRAIN"], "val": ["val", "VAL", "Val"], "test": ["test", "Test", "TEST"]}
INVALID = ["four data files", "data file that is not CSV", "test file with a test split size",
           "descriptors with two data files", "epochs not above warmup", "freeze encoder without checkpoint",
           "frozen layers without checkpoint", "class balance for regression", "enrichment loss",
           "unknown tracking metric", "unknown foundation model", "checkpoint with foundation model",
           "number of folds"]


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def run_cli(argv):
    args = PARSER.parse_args([str(a) for a in argv])
    for attr in ("logfile", "v", "q", "mode"):
        pop_attr(args, attr)
    func = pop_attr(args, "func")
    with tempfile.TemporaryFile("w+") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        func(args)


def ranges(p, rows):
    """An index list as the splits file accepts it: a list, or text with ranges."""
    if not rows or not p.bool():
        return list(rows)
    parts, i = [], 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1] == rows[j] + 1:
            j += 1
        parts.append(str(rows[i]) if j == i else f"{rows[i]}-{rows[j]}")
        i = j + 1
    return ",".join(parts)


def assign(p, n, allow_empty):
    """A split name for every row; training always gets at least six rows."""
    names = [p.pick(["train", "train", "train", "val", "test"]) for _ in range(n)]
    for i in range(6):
        names[(i * 5) % n] = "train"
    for kind, row in (("val", 1), ("test", 2)):
        if kind not in names and kind not in allow_empty:
            names[row] = kind
    return names


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    run_dir = Path(tempfile.mkdtemp(dir=WORK))
    try:
        _run(p, run_dir)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def _run(p, run_dir):
    layout = harness.setting("data files", p.pick([1, 1, 1, 2, 3]), 1)
    how = "files" if layout == 3 else harness.setting("split given by", p.pick(["sizes", "column", "file"]), "sizes")
    df = BASE.head(N_ROWS).copy()
    files = {}
    argv = ["train", "-o", run_dir / "out", "--epochs", "1", "--warmup-epochs", "0", "--message-hidden-dim", "8",
            "--ffn-hidden-dim", "8", "--batch-size", "8", "--data-seed", str(p.int(0, 2)), "--pytorch-seed", "0"]
    if harness.setting("weight column", p.bool(), False):
        df["w"] = [p.pick([1.0, 0.5, 2.0]) for _ in range(len(df))]
        argv += ["--weight-column", "w"]
    ignored = harness.setting("ignored column", p.bool(), False)
    if ignored:
        df["note"] = [f"batch {i % 3}" for i in range(len(df))]
        argv += ["--ignore-columns", "note"]

    want_splits = None  # list of {"train": [...], "val": [...], "test": [...]} when the input names the rows
    replicates = 1
    empty = set()
    if p.int(0, 5) == 5:
        empty = {harness.setting("empty split", p.pick(["test", "val"]), None)}
    sizes = None
    if how == "column":
        names = assign(p, len(df), empty)
        df["split"] = [p.pick(LABELS[name]) for name in names]
        argv += ["--splits-column", "split"]
        want_splits = [{k: [i for i, name in enumerate(names) if name == k] for k in ("train", "val", "test")}]
    elif how == "file":
        replicates = harness.setting("replicates", p.pick([1, 1, 2]), 1)
        want_splits, written = [], []
        for _ in range(replicates):
            names = assign(p, len(df), empty)
            rows = {k: [i for i, name in enumerate(names) if name == k] for k in ("train", "val", "test")}
            want_splits.append(rows)
            entry = {"train": ranges(p, rows["train"])}
            for k in ("val", "test"):
                if rows[k] or p.bool():
                    entry[k] = ranges(p, rows[k])
            written.append(entry)
        files["splits.json"] = json.dumps(written)
        argv += ["--splits-file", run_dir / "splits.json"]
    elif how == "sizes":
        sizes = p.pick([(0.6, 0.2, 0.2), (0.8, 0.1, 0.1), (0.5, 0.25, 0.25)]) if layout == 1 else (0.8, 0.2, 0.0)
        if layout == 1 and "test" in empty:
            sizes = (0.8, 0.2, 0.0)
        replicates = harness.setting("replicates", p.pick([1, 1, 2]), 1)
        argv += ["--split", "RANDOM", "--split-sizes", *map(str, sizes)]
        if replicates > 1:
            argv += ["--num-replicates", "2"]

    extra = BASE.iloc[N_ROWS:].copy()
    for column in df.columns:
        if column not in extra.columns:
            extra[column] = df[column].iloc[:len(extra)].to_numpy()
    extra = extra[list(df.columns)]
    data_paths = [run_dir / "data.csv"]
    files["data.csv"] = df.to_csv(index=False)
    if layout == 2:
        files["test.csv"] = extra.head(6).to_csv(index=False)
        data_paths.append(run_dir / "test.csv")
    elif layout == 3:
        files["val.csv"] = extra.head(6).to_csv(index=False)
        files["test.csv"] = extra.tail(6).to_csv(index=False)
        data_paths += [run_dir / "val.csv", run_dir / "test.csv"]
    argv += ["-i", *data_paths]

    descriptors = None
    if layout == 1 and harness.setting("descriptors file", p.bool(), False):
        descriptors = np.arange(len(df) * 2, dtype=float).reshape(len(df), 2) / 10
        np.savez(run_dir / "x.npz", descriptors)
        argv += ["--descriptors-path", run_dir / "x.npz"]
    save_smiles = harness.setting("save smiles splits", p.bool(), False)
    save_data = harness.setting("save data splits", p.bool(), False) and layout < 3
    remove_checkpoints = harness.setting("remove checkpoints", p.bool(), False)
    foundation = harness.setting("foundation model", p.int(0, 3) == 3, False)
    replay = harness.setting("second run from the saved configuration", p.int(0, 3) == 3, False)
    argv += ["--save-smiles-splits"] * save_smiles + ["--save-data-splits"] * save_data
    argv += ["--remove-checkpoints"] * remove_checkpoints
    if foundation:
        argv += ["--from-foundation", FOUNDATION]
    invalid = None
    if p.int(0, 7) == 7:
        invalid = harness.setting("broken rule", p.pick(INVALID), None)
        argv = break_rule(invalid, argv, run_dir, files, layout, how)

    for name, text in files.items():
        (run_dir / name).write_text(text)
    shown = [str(a).replace(str(run_dir), ".").replace(str(TEST_DATA), "tests/data") for a in argv]
    harness.note("command", "chemprop " + " ".join(shown), limit=3000)
    if "splits.json" in files:
        harness.note("splits file", files["splits.json"], limit=2000)
    harness.code(
        "# Run from the root of a chemprop checkout in an empty scratch folder layout: the files are written here.",
        *[f"open({name!r}, 'w').write({text!r})" for name, text in files.items()],
        *(["np.savez('x.npz', np.arange(48, dtype=float).reshape(24, 2) / 10)"] if descriptors is not None else []),
        f"subprocess.run(['chemprop'] + {shown!r}, check=True)",
        "print(open('out/splits.json').read()) if os.path.exists('out/splits.json') else None",
        "for f in sorted(glob.glob('out/**/*.csv', recursive=True)): print(f, len(open(f).readlines()) - 1, 'rows')",
        imports=["import glob", "import os", "import subprocess", "", "import numpy as np"])

    if invalid:
        with harness.rejects(ArgumentError):
            run_cli(argv)
            check(False, f"chemprop train accepts a command that breaks a documented rule: {invalid}",
                  "invalid training command refused", "ArgumentError", "the command ran", priority=harness.MID)
        return
    try:
        run_cli(argv)
    except InvalidConfigurationError:
        return
    out = run_dir / "out"
    check_outputs(out, df, extra, layout, how, want_splits, sizes, replicates, save_smiles, save_data, descriptors,
                  remove_checkpoints, foundation)
    if replay:
        again = ["train", "--config-path", out / "config.toml", "-o", run_dir / "again"]
        harness.note("second command", "chemprop train --config-path out/config.toml -o again")
        run_cli(again)
        check_replay(out, run_dir / "again", layout)


def break_rule(rule, argv, run_dir, files, layout, how):
    argv = list(argv)
    i = argv.index("-i")
    n_paths = layout
    if rule == "four data files":
        files["more.csv"] = files["data.csv"]
        argv[i + 1:i + 1 + n_paths] = [run_dir / "data.csv"] + [run_dir / "more.csv"] * 3
    elif rule == "data file that is not CSV":
        files["data.txt"] = files["data.csv"]
        argv[i + 1] = run_dir / "data.txt"
    elif rule == "test file with a test split size":
        files["more.csv"] = files["data.csv"]
        argv[i + 1:i + 1 + n_paths] = [run_dir / "data.csv", run_dir / "more.csv"]
        for flag, width in (("--splits-column", 1), ("--splits-file", 1), ("--split-sizes", 3)):
            if flag in argv:
                j = argv.index(flag)
                del argv[j:j + 1 + width]
        argv += ["--split-sizes", "0.6", "0.2", "0.2"]
    elif rule == "descriptors with two data files":
        files["more.csv"] = files["data.csv"]
        argv[i + 1:i + 1 + n_paths] = [run_dir / "data.csv", run_dir / "more.csv"]
        if "--descriptors-path" not in argv:
            np.savez(run_dir / "x.npz", np.zeros((N_ROWS, 2)))
            argv += ["--descriptors-path", run_dir / "x.npz"]
    elif rule == "epochs not above warmup":
        argv[argv.index("--warmup-epochs") + 1] = "1"
    elif rule == "freeze encoder without checkpoint":
        argv += ["--freeze-encoder"]
    elif rule == "frozen layers without checkpoint":
        argv += ["--frzn-ffn-layers", "1"]
    elif rule == "class balance for regression":
        argv += ["--class-balance"]
    elif rule == "enrichment loss":
        argv += ["--loss-function", "nlogprob_enrichment"]
    elif rule == "unknown tracking metric":
        argv += ["--tracking-metric", "mae"]
    elif rule == "unknown foundation model":
        argv = [a for a in argv if a not in ("--from-foundation", FOUNDATION)] + ["--from-foundation", "CHEMELEON2"]
    elif rule == "checkpoint with foundation model":
        argv = [a for a in argv if a not in ("--from-foundation", FOUNDATION)]
        argv += ["--from-foundation", FOUNDATION, "--checkpoint", FOUNDATION]
    elif rule == "number of folds":
        argv += ["--num-folds", "3"]
    return argv


def check_outputs(out, df, extra, layout, how, want_splits, sizes, replicates, save_smiles, save_data, descriptors,
                  remove_checkpoints, foundation):
    n = len(df)
    if layout == 3:
        check(not (out / "splits.json").exists(), "chemprop train writes splits.json although the three splits came "
              "from three files", "no splits file for three data files", "no file", "splits.json",
              priority=harness.LOW)
        splits = [{"train": list(range(n)), "val": None, "test": None}]
    else:
        check((out / "splits.json").exists(), "chemprop train finished without writing splits.json",
              "splits file exists", "splits.json", sorted(f.name for f in out.iterdir()))
        splits = json.loads((out / "splits.json").read_text())
        check(len(splits) == replicates, "splits.json does not hold one split per replicate", "one split per replicate",
              replicates, len(splits))
        if want_splits is not None:
            want = [dict(w) for w in want_splits]
            if layout == 2:  # the test rows come from the second file
                pass
            check(splits == want, "chemprop train does not use the rows that the " +
                  ("splits column" if how == "column" else "splits file") + " names for each split",
                  "splits follow the " + ("column" if how == "column" else "file"), want, splits)
        else:
            for s in splits:
                rows = s["train"] + s["val"] + s["test"]
                check(sorted(rows) == list(range(n)), "A random split does not use every row of the data file "
                      "exactly once", "random split is a partition", f"rows 0 to {n - 1}, once each", sorted(rows))
                want_sizes = [round(f * n) for f in sizes]
                got_sizes = [len(s["train"]), len(s["val"]), len(s["test"])]
                check(all(abs(a - b) <= 1 for a, b in zip(want_sizes, got_sizes)), "A random split does not have "
                      "the sizes that --split-sizes asks for", "random split sizes", want_sizes, got_sizes)

    for r in range(len(splits)):
        rep = out / f"replicate_{r}" if len(splits) > 1 else out
        s = splits[r]
        if layout == 1:
            tables = {k: df.iloc[s[k]] for k in ("train", "val", "test")}
        elif layout == 2:
            tables = {"train": df.iloc[s["train"]], "val": df.iloc[s["val"]], "test": extra.head(6)}
        else:
            tables = {"train": df, "val": extra.head(6), "test": extra.tail(6)}
        models = sorted(rep.glob("model_*/best.pt"))
        check(len(models) == 1, "chemprop train finished without saving one model for a replicate",
              "model file per replicate", 1, [str(m.relative_to(out)) for m in models])
        if remove_checkpoints:
            left = sorted(str(f.relative_to(out)) for f in rep.rglob("*.ckpt"))
            check(not left, "--remove-checkpoints leaves checkpoint files behind", "checkpoints removed", [], left,
                  priority=harness.MID)
        if foundation:
            hparams = torch.load(models[0], map_location="cpu", weights_only=False)["hyper_parameters"]
            check(hparams["message_passing"]["d_h"] == 300, "A model started with --from-foundation does not have "
                  "the foundation model's message passing size", "foundation message passing", 300,
                  hparams["message_passing"]["d_h"])
        preds = rep / "model_0" / "test_predictions.csv"
        if len(tables["test"]):
            check(preds.exists(), "chemprop train finished without writing test predictions although the split has "
                  "test rows", "test predictions exist", "test_predictions.csv", sorted(f.name for f in rep.iterdir()))
            table = pd.read_csv(preds)
            check(list(table["smiles"]) == list(tables["test"]["smiles"]), "The test predictions are not for the "
                  "molecules of the test split, in order", "test predictions rows",
                  list(tables["test"]["smiles"]), list(table["smiles"]))
            values = table.select_dtypes("number").to_numpy(float)
            check(np.isfinite(values).all(), "chemprop train wrote NaN or infinite test predictions",
                  "finite test predictions", "finite values", values)
        if save_smiles:
            for k, table in tables.items():
                path = rep / f"{k}_smiles.csv"
                if not len(table):
                    continue
                check(path.exists(), f"--save-smiles-splits does not write {k}_smiles.csv", "smiles split files",
                      path.name, sorted(f.name for f in rep.iterdir()))
                got = list(pd.read_csv(path).iloc[:, 0])
                check(got == list(table["smiles"]), f"--save-smiles-splits writes other molecules than the {k} split "
                      "holds", "smiles split rows", list(table["smiles"]), got)
        if save_data:
            for k in ("train", "val", "test"):
                rows = s[k]
                if not rows:
                    continue
                got = pd.read_csv(rep / f"{k}.csv")
                want = df.iloc[rows].reset_index(drop=True)
                check(list(got.columns) == list(want.columns) and got.astype(str).equals(want.astype(str)),
                      f"--save-data-splits writes other rows than the {k} split holds", "data split rows",
                      want.to_dict("list"), got.to_dict("list"))
                if descriptors is not None:
                    with np.load(rep / f"{k}_descriptors.npz") as archive:
                        got_x = archive["arr_0"]
                    check(np.array_equal(got_x, descriptors[rows]), f"--save-data-splits writes descriptor rows that "
                          f"do not belong to the {k} split", "descriptor split rows", descriptors[rows], got_x)


def check_replay(first, second, layout):
    if layout < 3:
        a, b = json.loads((first / "splits.json").read_text()), json.loads((second / "splits.json").read_text())
        check(a == b, "A second run from the saved config.toml splits the data differently than the first run",
              "saved configuration reproduces the split", a, b)
    for path in sorted(first.rglob("test_predictions.csv")):
        other = second / path.relative_to(first)
        check(other.exists(), "A second run from the saved config.toml does not write the same test prediction files",
              "saved configuration reproduces the outputs", str(path.relative_to(first)), "missing")
        x = pd.read_csv(path).select_dtypes("number").to_numpy(float)
        y = pd.read_csv(other).select_dtypes("number").to_numpy(float)
        check(x.shape == y.shape and np.allclose(x, y, rtol=1e-3, atol=1e-4), "A second run from the saved "
              "config.toml, with the same seeds, gives different test predictions",
              "saved configuration reproduces the predictions", x, y, priority=harness.MID)


def seeds():
    """Inputs with varied bytes, so that the first runs already mix the layouts and options."""
    return [bytes((i * 37 + j * (11 + 2 * i)) % 256 for j in range(64)) for i in range(32)]


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
