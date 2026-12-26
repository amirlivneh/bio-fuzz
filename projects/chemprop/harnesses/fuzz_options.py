#!/usr/bin/env python3
"""Fuzz options of chemprop's Python functions that the other targets leave at their defaults.

Checks:

1. The calibration error and the miscalibration area with a chosen number of bins follow their formulas, with
   missing targets too: a missing target takes no part in the result.
2. A model that scales extra descriptors itself predicts the same as one that gets scaled descriptors, also after
   it was saved and loaded.
3. ``MultiHotAtomFeaturizer.v1`` with another largest atomic number sets the bit of each element.
"""

import tempfile
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import torch
    from rdkit import Chem, RDLogger
    from scipy.special import erfinv

    from chemprop import data as cdata
    from chemprop import models, nn
    from chemprop.featurizers import MultiHotAtomFeaturizer
    from chemprop.uncertainty.evaluator import CalibrationAreaEvaluator, ExpectedNormalizedErrorEvaluator

RDLogger.DisableLog("rdApp.*")
SMILES = ["CCO", "c1ccccc1O", "CC(=O)N", "CCN", "ClCCl", "OCC=C", "CC(C)C", "c1ccncc1", "CS(=O)C", "CBr"]


def regression(p):
    """Predictions, variances and targets of one or more tasks, some targets missing."""
    n, tasks = p.int(40, 80), p.int(1, 3)
    rng = np.random.default_rng(p.int(0, 65535))
    preds, variances = rng.normal(size=(n, tasks)).round(2), rng.uniform(0.1, 2, (n, tasks)).round(3)
    targets = (preds + rng.normal(size=(n, tasks)) * np.sqrt(variances)).round(2)
    mask = rng.random((n, tasks)) >= p.pick([0, 0.05, 0.3, 0.6])
    mask[:12] = True
    lines = [f"preds, variances, targets = (torch.tensor(x) for x in {[preds.tolist(), variances.tolist(), np.where(mask, targets, 0).tolist()]})", f"mask = torch.tensor({mask.tolist()})"]
    harness.feature("missing", not mask.all(), tasks)
    return preds, variances, targets, mask, lines, [torch.from_numpy(x) for x in (preds, variances, np.where(mask, targets, 0), mask)]


def calibration_error(p):
    preds, variances, targets, mask, lines, tensors = regression(p)
    bins = p.pick([5, 10])
    harness.code(*lines, f"found = ExpectedNormalizedErrorEvaluator().evaluate(preds, variances, targets, mask, num_bins={bins}).tolist()", "print(found)", imports=["import torch", "from chemprop.uncertainty.evaluator import ExpectedNormalizedErrorEvaluator"])
    want = []
    for j in range(preds.shape[1]):
        keep = mask[:, j]
        v, e = variances[keep, j], np.abs(preds - targets)[keep, j]
        order = np.argsort(v, kind="stable")
        if len(set(v)) < len(v):  # rows with one variance can stand in either bin
            return
        parts = [x.numpy() for x in torch.chunk(torch.from_numpy(order), bins)]
        spread, error = (np.array([np.sqrt(f[i].mean()) for i in parts]) for f in (v, e**2))
        want.append(float(np.mean(np.abs(spread - error) / spread)))
    found = ExpectedNormalizedErrorEvaluator().evaluate(*tensors, num_bins=bins).tolist()
    name = "complete targets" if mask.all() else "missing targets"
    harness.check(np.allclose(found, want, atol=1e-5), f"The expected normalized calibration error is wrong with {name}", check=f"ence: {name}", expected=want, got=found, why="Data sets with several tasks usually miss targets. The missing ones enter as zeros, so the result is NaN or another number.")


def area(p):
    preds, variances, targets, mask, lines, tensors = regression(p)
    bins = p.pick([10, 25, 100])
    harness.code(*lines, f"found = CalibrationAreaEvaluator().evaluate(preds, variances, targets, mask, num_bins={bins}).tolist()", "print(found)", imports=["import torch", "from chemprop.uncertainty.evaluator import CalibrationAreaEvaluator"])
    levels = np.arange(1, bins) / bins
    z = np.abs(preds - targets) / np.sqrt(variances)
    limit = erfinv(levels) * np.sqrt(2)
    want = []
    for j in range(preds.shape[1]):
        zj = z[mask[:, j], j]
        if (np.abs(zj[:, None] - limit) < 1e-5).any():
            return
        want.append(float(np.abs((zj[:, None] <= limit).mean(0) - levels).sum() / bins))
    found = CalibrationAreaEvaluator().evaluate(*tensors, num_bins=bins).tolist()
    harness.check(np.allclose(found, want, atol=1e-5), "The miscalibration area differs from its formula", check="miscalibration area", expected=want, got=found, why="It decides which uncertainty method a user trusts.")


def descriptors(p):
    rng = np.random.default_rng(p.int(0, 65535))
    n, width, seed = p.int(3, len(SMILES)), p.int(1, 5), p.int(0, 1000)
    values = rng.normal(5, 3, (n, width)).astype(np.float32).round(3)
    harness.note("descriptors", values.tolist())

    def batch(x):
        points = [cdata.MoleculeDatapoint.from_smi(s, np.zeros(1), x_d=row) for s, row in zip(SMILES, x)]
        return next(iter(cdata.build_dataloader(cdata.MoleculeDataset(points), batch_size=n, shuffle=False)))

    points = cdata.MoleculeDataset([cdata.MoleculeDatapoint.from_smi(s, np.zeros(1), x_d=row) for s, row in zip(SMILES, values)])
    transform = nn.ScaleTransform.from_standard_scaler(points.normalize_inputs("X_d"))
    torch.manual_seed(seed)
    model = models.MPNN(nn.BondMessagePassing(d_h=16, depth=2), nn.MeanAggregation(), nn.RegressionFFN(input_dim=16 + width, hidden_dim=8), batch_norm=p.bool(), X_d_transform=transform)
    model.eval()
    plain = batch(values)
    std = values.std(0)
    if (std < 1e-3).any():
        return
    scaled = batch(((values - values.mean(0)) / std).astype(np.float32))
    with torch.no_grad():
        inside = model(plain.bmg, plain.V_d, plain.X_d)
        kept, model.X_d_transform = model.X_d_transform, torch.nn.Identity()
        outside = model(scaled.bmg, scaled.V_d, scaled.X_d)
        model.X_d_transform = kept
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            models.save_model(path, model)
            loaded = models.load_model(path)
        loaded.eval()
        again = loaded(plain.bmg, plain.V_d, plain.X_d)
    why = "A saved model must scale new descriptors like the training did."
    harness.check(torch.allclose(inside, outside, atol=1e-4), "The model scales extra descriptors in another way than the training data", check="descriptor scaling", expected=outside.tolist(), got=inside.tolist(), why=why, priority=harness.HIGH)
    harness.check(torch.allclose(inside, again, atol=1e-6), "A saved model loses the scaling of extra descriptors", check="descriptor scaling: saved", expected=inside.tolist(), got=again.tolist(), why=why, priority=harness.HIGH)


def elements(p):
    largest, number = p.pick([36, 53, 86, 100]), p.pick([1, 3, 6, 8, 9, 14, 17, 20, 29, 35, 47, 53, 78])
    if number > largest:
        return
    symbol = Chem.GetPeriodicTable().GetElementSymbol(number)
    harness.code(f"f = MultiHotAtomFeaturizer.v1({largest})", f"x = f(Chem.MolFromSmiles('[{symbol}]').GetAtomWithIdx(0))", f"found = x[:{largest + 1}].nonzero()[0].tolist()", "print(found)", imports=["from rdkit import Chem", "from chemprop.featurizers import MultiHotAtomFeaturizer"])
    f = MultiHotAtomFeaturizer.v1(largest)
    x = f(Chem.MolFromSmiles(f"[{symbol}]").GetAtomWithIdx(0))
    found = x[: largest + 1].nonzero()[0].tolist()
    harness.check(found == [number - 1], "The atom features name another element", check="v1 atom features: element", expected=[number - 1], got=found, why="The model then sees another element.")
    harness.check(len(x) == len(f), "The atom features have another length than the featurizer says", check="v1 atom features: length", expected=len(f), got=len(x), why="Layers are built with this length.")


MODES = [calibration_error, area, descriptors, elements]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
