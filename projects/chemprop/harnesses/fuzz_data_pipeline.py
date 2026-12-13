#!/usr/bin/env python3
"""Fuzz the data pipeline: datapoints -> MoleculeDataset -> target scaling -> collate -> splitting.

The input is several newline-separated SMILES followed by bytes that FuzzedDataProvider turns into
targets, split sizes and a seed.
"""

from biofuzz import harness as _common
from astartes.utils.exceptions import InvalidConfigurationError
import atheris

with _common.instrumented_imports("chemprop"):
    import numpy as np
    import torch

    from chemprop.data import MoleculeDatapoint, MoleculeDataset, collate_batch, make_split_indices
    from chemprop.nn.transforms import ScaleTransform, UnscaleTransform
    from chemprop.utils import make_mol

_common.quiet_rdkit()

MAX_MOLS = 8


def _check_batch(dataset, batch) -> None:
    bmg = batch.bmg
    mgs = [dataset[i].mg for i in range(len(dataset))]
    assert len(bmg) == len(mgs)
    assert bmg.V.shape[0] == sum(len(mg.V) for mg in mgs)
    assert bmg.E.shape[0] == sum(len(mg.E) for mg in mgs)
    assert bmg.batch.shape[0] == bmg.V.shape[0]
    assert (bmg.batch.diff() >= 0).all()
    if bmg.edge_index.numel():
        assert bmg.edge_index.max() < bmg.V.shape[0]
        # edges never cross molecules after batching
        assert (bmg.batch[bmg.edge_index[0]] == bmg.batch[bmg.edge_index[1]]).all()
        rev = bmg.rev_edge_index
        assert (rev[rev] == torch.arange(len(rev))).all()


def test_one_input(data: bytes) -> None:
    sep = data.find(b"\x00")
    if sep < 0:
        return
    smis = data[:sep].decode("utf-8", errors="ignore").split("\n")[:MAX_MOLS]
    fdp = atheris.FuzzedDataProvider(data[sep + 1 :])

    mols = []
    for smi in smis:
        try:
            mols.append(make_mol(smi))
        except RuntimeError:
            pass
    if not mols:
        return

    t = fdp.ConsumeIntInRange(1, 3)
    Y = np.array(
        [[fdp.ConsumeFloatInRange(-1e4, 1e4) for _ in range(t)] for _ in mols], dtype=float
    )
    if fdp.ConsumeBool():  # sprinkle missing targets
        Y[0, 0] = np.nan
    dps = [MoleculeDatapoint(mol, y) for mol, y in zip(mols, Y)]
    dataset = MoleculeDataset(dps)

    scaler = dataset.normalize_targets()
    Ys = dataset.Y
    assert Ys.shape == Y.shape
    assert (np.isnan(Ys) == np.isnan(Y)).all()

    # inverse-transforming through the model-side UnscaleTransform recovers the raw targets
    unscale = UnscaleTransform.from_standard_scaler(scaler).eval()
    scale = ScaleTransform.from_standard_scaler(scaler).eval()
    finite = ~np.isnan(Y)
    recovered = unscale(torch.from_numpy(Ys).float()).numpy()
    assert np.allclose(recovered[finite], Y[finite], rtol=1e-4, atol=1e-2), (recovered, Y)
    # and ScaleTransform maps raw targets onto the dataset's scaled targets. Compare in raw units,
    # since float32 rounding is amplified by 1/scale when a task has a tiny spread.
    rescaled = scale(torch.from_numpy(Y).float()).numpy()
    err_raw = np.abs(rescaled - Ys)[finite] * np.broadcast_to(scaler.scale_, Y.shape)[finite]
    assert (err_raw <= 1e-2 + 1e-4 * np.abs(Y[finite])).all(), (rescaled, Ys)

    batch = collate_batch([dataset[i] for i in range(len(dataset))])
    _check_batch(dataset, batch)

    a = fdp.ConsumeIntInRange(0, 100)
    b = fdp.ConsumeIntInRange(0, 100 - a)
    sizes = (a / 100, b / 100, (100 - a - b) / 100)
    reps = fdp.ConsumeIntInRange(1, 3)
    seed = fdp.ConsumeIntInRange(0, 2**16)
    try:
        splits = make_split_indices(mols, "random", sizes, seed=seed, num_replicates=reps)
    except (ValueError, InvalidConfigurationError):
        return  # chemprop/astartes reject some size combinations by design
    for rep in zip(*splits):
        flat = [i for part in rep for i in part]
        assert len(flat) == len(set(flat)), rep  # disjoint
        assert set(flat) <= set(range(len(mols))), rep


if __name__ == "__main__":
    _common.run(test_one_input)
