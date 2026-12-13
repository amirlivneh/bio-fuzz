#!/usr/bin/env python3
"""Fuzz the data pipeline: datapoints -> MoleculeDataset -> target scaling -> collate -> splitting.

The input is several newline-separated SMILES followed by bytes that FuzzedDataProvider turns into
targets, split sizes and a seed, and then a sequence of dataset calls.

Checks: scaling and unscaling round trips (targets and their variances), batching never joins
molecules, splits are disjoint, and, after any sequence of ``normalize_inputs`` (extra atom and
bond features, atom descriptors), ``reset()`` and cache on/off, the graph a dataset serves carries
exactly the extra features the dataset reports (``V_fs``, ``E_fs``), so a reset or a cached graph
never feeds the model stale, already scaled features.
"""

from biofuzz import harness as _common
from astartes.utils.exceptions import InvalidConfigurationError
import atheris

with _common.instrumented_imports("chemprop"):
    import numpy as np
    import torch

    from chemprop.data import MoleculeDatapoint, MoleculeDataset, collate_batch, make_split_indices
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from chemprop.nn.transforms import ScaleTransform, UnscaleTransform
    from chemprop.utils import make_mol

_common.quiet_rdkit()
from rdkit import Chem  # noqa: E402

MAX_MOLS = 8


def _check_batch(dataset, batch) -> None:
    bmg = batch.bmg
    mgs = [dataset[i].mg for i in range(len(dataset))]
    _common.check(
        len(bmg) == len(mgs),
        'A batch does not report one graph per molecule',
        check='batch size',
        why='A batch that mixes molecules, or mis-indexes atoms and bonds, makes every prediction in it wrong.',
    )
    _common.check(
        bmg.V.shape[0] == sum(len(mg.V) for mg in mgs),
        "A batch's atom matrix does not hold every molecule's atoms",
        check='batch atom count',
        why='A batch that mixes molecules, or mis-indexes atoms and bonds, makes every prediction in it wrong.',
    )
    _common.check(
        bmg.E.shape[0] == sum(len(mg.E) for mg in mgs),
        "A batch's bond matrix does not hold every molecule's bonds",
        check='batch bond count',
        why='A batch that mixes molecules, or mis-indexes atoms and bonds, makes every prediction in it wrong.',
    )
    _common.check(
        bmg.batch.shape[0] == bmg.V.shape[0],
        'The atom-to-molecule index of a batch does not have one entry per atom',
        check='batch index length',
        why='A batch that mixes molecules, or mis-indexes atoms and bonds, makes every prediction in it wrong.',
    )
    _common.check(
        (bmg.batch.diff() >= 0).all(),
        'The atom-to-molecule index of a batch is not in molecule order',
        check='batch index sorted',
        why='A batch that mixes molecules, or mis-indexes atoms and bonds, makes every prediction in it wrong.',
    )
    if bmg.edge_index.numel():
        _common.check(
            bmg.edge_index.max() < bmg.V.shape[0],
            'A batched edge points at an atom outside the batch',
            check='batch edge_index in range',
            why='A batch that mixes molecules, or mis-indexes atoms and bonds, makes every prediction in it wrong.',
        )
        # edges never cross molecules after batching
        _common.check(
            (bmg.batch[bmg.edge_index[0]] == bmg.batch[bmg.edge_index[1]]).all(),
            'A batched bond joins atoms of two different molecules',
            check='batch edges stay in one molecule',
            why='A batch that mixes molecules, or mis-indexes atoms and bonds, makes every prediction in it wrong.',
        )
        rev = bmg.rev_edge_index
        _common.check(
            (rev[rev] == torch.arange(len(rev))).all(),
            'In a batch, the reverse of a reverse edge is not the edge itself',
            check='batch reverse edges',
            why='A batch that mixes molecules, or mis-indexes atoms and bonds, makes every prediction in it wrong.',
        )


def check_dataset_state(fdp, mols) -> None:
    """Served graphs must reflect the dataset's current extra atom/bond features."""
    rng = np.random.default_rng(fdp.ConsumeIntInRange(0, 2**16))
    dv, de = fdp.ConsumeIntInRange(1, 3), fdp.ConsumeIntInRange(0, 2)
    mols = [m for m in mols if m.GetNumAtoms() > 0]  # an empty molecule has no atoms to carry features
    if not mols:
        return
    dps = [MoleculeDatapoint(m, [0.0], V_f=rng.normal(5, 2, (m.GetNumAtoms(), dv)),
                             E_f=rng.normal(-3, 4, (m.GetNumBonds(), de)) if de else None) for m in mols]
    feat = SimpleMoleculeMolGraphFeaturizer(extra_atom_fdim=dv, extra_bond_fdim=de)
    ds = MoleculeDataset(dps, feat)
    ops = []
    for _ in range(fdp.ConsumeIntInRange(0, 6)):
        op = ["cache on", "cache off", "normalize V_f", "normalize E_f", "reset"][fdp.ConsumeIntInRange(0, 4)]
        if op == "normalize E_f" and not (de and sum(m.GetNumBonds() for m in mols)):
            continue
        ops.append(op)
    if not ops:
        return
    _common.note("dataset calls", " -> ".join(ops))
    lines = []
    for op in ops:
        if op.startswith("cache"):
            ds.cache = op == "cache on"
            lines.append(f"ds.cache = {op == 'cache on'}")
        elif op == "reset":
            ds.reset()
            lines.append("ds.reset()")
        else:
            ds.normalize_inputs(op.split()[1])
            lines.append(f"ds.normalize_inputs({op.split()[1]!r})")
        for i in range(len(ds)):
            mg = ds[i].mg
            got_v, want_v = mg.V[:, -dv:], ds.V_fs[i]
            ok = got_v.shape == want_v.shape and np.allclose(got_v, want_v, atol=1e-5)
            if de and ok and len(mg.E):
                got_e, want_e = mg.E[::2, -de:], ds.E_fs[i]
                ok = got_e.shape == want_e.shape and np.allclose(got_e, want_e, atol=1e-5)
            if not ok:
                _common.code(
                    "import numpy as np",
                    "rng = np.random.default_rng(0)",
                    f"mols = [make_mol(s) for s in {[Chem.MolToSmiles(m) for m in mols]!r}]",
                    f"dps = [MoleculeDatapoint(m, [0.0], V_f=rng.normal(5, 2, (m.GetNumAtoms(), {dv}))) for m in mols]",
                    f"ds = MoleculeDataset(dps, SimpleMoleculeMolGraphFeaturizer(extra_atom_fdim={dv}))",
                    *lines,
                    "print(ds[0].mg.V[:, -%d:], ds.V_fs[0])" % dv,
                    imports=["from chemprop.data import MoleculeDatapoint, MoleculeDataset",
                             "from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer",
                             "from chemprop.utils import make_mol"],
                )
            _common.check(ok, f"After {' -> '.join(lines)}, the dataset serves graphs whose extra atom/bond features "
                              "differ from the dataset's own (V_fs/E_fs)",
                          check="served graph matches dataset features" + (" (after reset)" if "reset" in ops else ""),
                          expected=want_v, got=got_v,
                          why="The model trains on the served graph. After reset() it still sees the scaled "
                              "features, so a model or scaler fitted afterwards uses the wrong inputs, silently.")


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
    _common.check(
        Ys.shape == Y.shape,
        'normalize_targets changed the shape of the targets',
        check='normalize_targets shape',
        why='Targets are scaled before training and unscaled at prediction time; a mismatch shifts every reported prediction.',
    )
    _common.check(
        (np.isnan(Ys) == np.isnan(Y)).all(),
        'normalize_targets moved or lost missing (NaN) targets',
        check='normalize_targets keeps missing targets',
        why='Targets are scaled before training and unscaled at prediction time; a mismatch shifts every reported prediction.',
    )

    # inverse-transforming through the model-side UnscaleTransform recovers the raw targets
    unscale = UnscaleTransform.from_standard_scaler(scaler).eval()
    scale = ScaleTransform.from_standard_scaler(scaler).eval()
    finite = ~np.isnan(Y)
    recovered = unscale(torch.from_numpy(Ys).float()).numpy()
    _common.check(
        np.allclose(recovered[finite], Y[finite], rtol=1e-4, atol=1e-2),
        "UnscaleTransform does not recover the raw targets from the dataset's scaled targets",
        check='unscale recovers targets',
        got=(recovered, Y),
        why='Targets are scaled before training and unscaled at prediction time; a mismatch shifts every reported prediction.',
    )
    # and ScaleTransform maps raw targets onto the dataset's scaled targets. Compare in raw units,
    # since float32 rounding is amplified by 1/scale when a task has a tiny spread.
    rescaled = scale(torch.from_numpy(Y).float()).numpy()
    err_raw = np.abs(rescaled - Ys)[finite] * np.broadcast_to(scaler.scale_, Y.shape)[finite]
    _common.check(
        (err_raw <= 1e-2 + 1e-4 * np.abs(Y[finite])).all(),
        "ScaleTransform does not map raw targets onto the dataset's scaled targets",
        check='scale matches dataset',
        got=(rescaled, Ys),
        why='Targets are scaled before training and unscaled at prediction time; a mismatch shifts every reported prediction.',
    )

    # variances (e.g. MVE or evidential uncertainty) unscale with the square of the scale
    var = np.abs(Ys) + 0.5
    got_var = unscale.transform_variance(torch.from_numpy(var).float()).numpy()
    want_var = var * np.broadcast_to(scaler.scale_, Y.shape) ** 2
    _common.check(np.allclose(got_var[finite], want_var[finite], rtol=1e-4), "UnscaleTransform.transform_variance does "
                  "not scale variances by the square of the target scale", check="transform_variance",
                  expected=want_var, got=got_var,
                  why="Predicted uncertainties are reported in the wrong units.")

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
        check_dataset_state(fdp, mols)  # chemprop/astartes reject some size combinations by design
        return
    for rep in zip(*splits):
        flat = [i for part in rep for i in part]
        _common.check(
            len(flat) == len(set(flat)),
            'make_split_indices put one molecule in two of train, validation and test',
            check='split disjoint',
            got=rep,
            why='A molecule in both train and test leaks the answer and inflates the reported test score.',
        )
        _common.check(
            set(flat) <= set(range(len(mols))),
            'make_split_indices returned an index that is not in the dataset',
            check='split in range',
            got=rep,
            why='Training would crash or silently read another molecule.',
        )
    # Drawn after everything above, so inputs saved before decode to the same values.
    check_dataset_state(fdp, mols)


if __name__ == "__main__":
    _common.run(test_one_input)
