#!/usr/bin/env python3
"""Fuzz chemprop's atom-level explanations (``chemprop predict --callback myerson``).

An explanation gives every atom a share of the prediction (a Myerson value), so a chemist can see
which atoms drive it. For a molecule in one piece the shares must add up to the prediction itself.

Each input runs ``chemprop predict`` on one of chemprop's own example models with one to three small
molecules and fuzzed options: one or two models, batch size, the output format (NumPy archive or
JSON) and the atom count above which chemprop samples instead of computing exactly.

Checks:

* one explanation file per model, with one entry per input row and one value per atom (and per task
  for models with several tasks), all finite;
* for molecules in one piece with exact computation, the values of each task add up to the model's
  prediction for that molecule;
* the JSON file holds the same numbers as the archive layout documents (one list per task);
* models chemprop documents as unsupported are refused with ``NotImplementedError``.
"""

import contextlib
import json
import logging
import os
import shutil
import tempfile
import warnings
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import torch

    import chemprop
    from chemprop.cli.main import construct_parser
    from chemprop.cli.utils import pop_attr
    from chemprop.data import BatchMolGraph
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from chemprop.models import MPNN
    from chemprop.utils import make_mol

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

WHY = ("Chemists read these values as each atom's contribution to the prediction. Values that do not add up to the "
       "prediction, or that belong to another molecule, point them at the wrong atoms.")
TEST_DATA = harness.upstream("tests", "data") or Path(chemprop.__file__).resolve().parent.parent / "tests" / "data"
WORK = Path(tempfile.mkdtemp(prefix="fuzz_explain_"))
PARSER = construct_parser()
FEATURIZER = SimpleMoleculeMolGraphFeaturizer()
# family -> model files that can be combined in one run
MODELS = {
    "regression": ["example_model_v2_regression_mol.pt", "example_model_v2_regression_mol.ckpt"],
    "regression, 12 tasks": ["example_model_v2_regression_mol_multitask.pt"],
    "classification, 4 tasks": ["example_model_v2_classification_mol.pt",
                                "example_model_v2_classification_mol_with_metrics.ckpt"],
}
UNSUPPORTED = ["example_model_v2_classification_mol_multiclass.pt", "example_model_v2_regression_mve_mol.pt",
               "example_model_v2_regression_evidential_mol.pt", "example_model_v2_classification_dirichlet_mol.pt"]
# at most 6 heavy atoms: the exact computation visits every subset of the atoms
MOLECULES = ["C", "CC", "CCO", "CC(=O)N", "O=C=O", "C1CC1N", "CC(C)Cl", "C#N", "CS(=O)C", "[NH4+]", "OCC(F)F", "C=CC=O",
             "c1ccoc1", "CC(C)(C)O", "NCC(=O)O", "c1cnccn1", "CSC", "ClC(Cl)Cl", "C[N+](C)(C)C", "O", "N#CC#N", "C1CCC1"]
PIECES = ["CC.O", "[Na+].[Cl-]", "C.C", "CCO.Cl"]
_LOADED = {}


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def model(name):
    if name not in _LOADED:
        path = TEST_DATA / name
        loaded = MPNN.load_from_file(path) if name.endswith(".pt") else MPNN.load_from_checkpoint(path)
        loaded.eval()
        _LOADED[name] = loaded
    return _LOADED[name]


def run_cli(argv):
    args = PARSER.parse_args(argv)
    for attr in ("logfile", "v", "q", "mode"):
        pop_attr(args, attr)
    func = pop_attr(args, "func")
    with tempfile.TemporaryFile("w+") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        func(args)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    family = p.pick(list(MODELS))
    files = [p.pick(MODELS[family]) for _ in range(harness.setting("models", p.pick([1, 1, 1, 2]), 1))]
    smiles = [p.pick(MOLECULES) for _ in range(p.int(1, 3))]
    as_json = harness.setting("save as json", p.bool(), False)
    batch_size = harness.setting("batch size", p.pick([50, 1, 2]), 50)
    params = {}
    if as_json:
        params["save_as_json"] = True
    threshold = 20
    if p.int(0, 7) == 7:  # sampling is slow: only sometimes, and only for the smallest molecules
        threshold = harness.setting("sampling threshold", p.pick([0, 2]), 20)
        params["sampling_threshold"] = threshold
        smiles = [s for s in smiles if make_mol(s, False, False).GetNumAtoms() <= 3] or ["CCO"]
    if p.int(0, 7) == 7:
        smiles[p.int(0, len(smiles) - 1)] = p.pick(PIECES)
    unsupported = p.int(0, 15) == 15
    if unsupported:
        files = [p.pick(UNSUPPORTED)]

    run_dir = Path(tempfile.mkdtemp(dir=WORK))
    try:
        (run_dir / "in.csv").write_text("smiles\n" + "\n".join(smiles) + "\n")
        argv = ["predict", "-i", str(run_dir / "in.csv"), "-o", str(run_dir / "p.csv"), "--batch-size", str(batch_size),
                "--model-paths", *[str(TEST_DATA / f) for f in files], "--callback", "myerson"]
        if params:
            argv += ["--callback-params", json.dumps(params)]
        shown = [a.replace(str(run_dir), ".").replace(str(TEST_DATA), "tests/data") for a in argv]
        harness.note("molecules", smiles)
        harness.note("command", "chemprop " + " ".join(shown), limit=2000)
        ext = "json" if as_json else "npz"
        harness.code(
            "# Run from the root of a chemprop checkout: the models come from tests/data.",
            f"open('in.csv', 'w').write({'smiles' + chr(10) + chr(10).join(smiles) + chr(10)!r})",
            f"subprocess.run(['chemprop'] + {shown!r}, check=True)",
            "print(open('p.csv').read())",
            f"for f in sorted(glob.glob('p_myerson_explanation*.{ext}')):",
            "    print(f, json.load(open(f)))" if as_json else "    print(f, [a.tolist() for a in np.load(f).values()])",
            imports=["import glob", "import json", "import subprocess", "", "import numpy as np"])

        if unsupported:
            with harness.rejects(NotImplementedError):
                run_cli(argv)
                check(False, "chemprop predict --callback myerson accepts a model type its documentation lists as "
                      "unsupported", "unsupported model refused", "NotImplementedError", files[0], priority=harness.MID)
            return
        run_cli(argv)

        suffixes = [""] if len(files) == 1 else [f"_{i}" for i in range(len(files))]
        want_files = sorted(f"p_myerson_explanation{s}.{ext}" for s in suffixes)
        got_files = sorted(f.name for f in run_dir.glob("p_myerson_explanation*"))
        check(got_files == want_files, "chemprop predict --callback myerson does not write one explanation file per "
              "model", "explanation files", want_files, got_files)
        mols = [make_mol(s, False, False) for s in smiles]
        bmg = BatchMolGraph([FEATURIZER(m) for m in mols])
        for name, suffix in zip(files, suffixes):
            path = run_dir / f"p_myerson_explanation{suffix}.{ext}"
            with torch.no_grad():
                preds = model(name)(bmg).numpy().astype(np.float64)
            n_tasks = preds.shape[1]
            if as_json:
                loaded = json.loads(path.read_text())
                # one list per task for models with several tasks, a flat list otherwise
                values = [np.array(v, dtype=float).T if n_tasks > 1 else np.array(v, dtype=float) for v in loaded]
            else:
                with np.load(path) as archive:
                    values = [archive[f"arr_{i}"].astype(float) for i in range(len(archive.files))]
            check(len(values) == len(smiles), "The explanation file does not hold one explanation per input molecule",
                  "one explanation per molecule", len(smiles), len(values))
            for i, (mol, v) in enumerate(zip(mols, values)):
                want_shape = (mol.GetNumAtoms(),) if n_tasks == 1 else (mol.GetNumAtoms(), n_tasks)
                check(v.shape == want_shape, f"The explanation of molecule {i} ({smiles[i]}) does not have one value "
                      "per atom" + (" and task" if n_tasks > 1 else ""), "explanation shape", want_shape, v.shape)
                check(np.isfinite(v).all(), f"The explanation of molecule {i} ({smiles[i]}) holds NaN or infinite "
                      "values", "finite explanation", "finite values", v)
                if "." in smiles[i] or mol.GetNumAtoms() > threshold:
                    continue  # several pieces or sampled values: the sum is not the prediction
                total = v.sum(0).reshape(-1)
                check(np.allclose(total, preds[i], rtol=1e-3, atol=1e-4),
                      f"The atom contributions of molecule {i} ({smiles[i]}) do not add up to the model's prediction "
                      "for that molecule", "contributions add up to the prediction", preds[i], total)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(len(MODELS)))
