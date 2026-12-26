#!/usr/bin/env python3
"""Fuzz chemprop's cuik-molmaker featurization against its own Python featurization.

``--use-cuikmolmaker-featurization`` builds the graphs of a whole batch in C++ instead of one
molecule at a time in Python. chemprop presents it as a faster way to get the same graphs, and its
tests compare the two on a few molecules. This target compares them on every molecule and reaction
RDKit accepts.

Input: one byte of flags, one byte that picks the atom feature mode (V1, V2, ORGANIC, RIGR) and the
reaction mode, then up to six lines of text. Lines with two ``>`` are reactions, the others are
molecules.

1. Molecules: ``CuikmolmakerMolGraphFeaturizer`` gives the atom features, bond features, edges,
   reverse edges and molecule index of ``SimpleMoleculeMolGraphFeaturizer`` on ``make_mol``, with
   and without added hydrogens and extra atom and bond features.
2. Reactions: ``CuikmolmakerCGRFeaturizer`` gives the condensed graph of reaction of
   ``CondensedGraphOfReactionFeaturizer`` in all six reaction modes.
3. A batch is its molecules one after the other: featurizing one molecule alone gives its part of
   the batch.
4. ``CuikmolmakerDataset`` and ``CuikmolmakerReactionDataset`` serve the batches that
   ``MoleculeDataset`` and ``ReactionDataset`` serve for the same datapoints, in any order of rows:
   graphs, descriptors, targets, weights and bound masks; and their scalers match.
5. A SMILES that ``make_mol`` refuses is not turned into a graph without an error.
"""

import re
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import torch

    from chemprop.data import (
        LazyMoleculeDatapoint,
        MoleculeDatapoint,
        MoleculeDataset,
        ReactionDatapoint,
        ReactionDataset,
    )
    from chemprop.data.collate import BatchMolGraph, collate_batch, collate_cuik_batch
    from chemprop.data.datapoints import LazyReactionDatapoint
    from chemprop.data.datasets import CuikmolmakerDataset, CuikmolmakerReactionDataset
    from chemprop.featurizers.atom import get_multi_hot_atom_featurizer
    from chemprop.featurizers.bond import MultiHotBondFeaturizer, RIGRBondFeaturizer
    from chemprop.featurizers.molgraph import (
        CondensedGraphOfReactionFeaturizer,
        CuikmolmakerCGRFeaturizer,
        CuikmolmakerMolGraphFeaturizer,
        RxnMode,
        SimpleMoleculeMolGraphFeaturizer,
    )
    from chemprop.utils import make_mol

harness.quiet_rdkit()

MODES = ["V2", "V1", "ORGANIC", "RIGR"]
RXN_MODES = list(RxnMode.keys())
MAX_ATOMS = 80
MAX_LINES = 6
WHY = ("chemprop offers cuik-molmaker as a faster way to build the same graphs. A model trained or used with "
       "--use-cuikmolmaker-featurization sees different inputs than the same model without the flag, so its "
       "predictions change with no error.")
IMPORTS = ["import numpy as np", "from chemprop.data.collate import BatchMolGraph",
           "from chemprop.featurizers.atom import get_multi_hot_atom_featurizer",
           "from chemprop.featurizers.bond import MultiHotBondFeaturizer, RIGRBondFeaturizer",
           "from chemprop.featurizers.molgraph import (CondensedGraphOfReactionFeaturizer, CuikmolmakerCGRFeaturizer,",
           "    CuikmolmakerMolGraphFeaturizer, SimpleMoleculeMolGraphFeaturizer)",
           "from chemprop.utils import make_mol"]


def _bond_featurizer(mode):
    return RIGRBondFeaturizer() if mode == "RIGR" else MultiHotBondFeaturizer()


def _atom_blocks(mode, n_extra=0):
    """(name, first column, end column) of every part of an atom feature row."""
    f = get_multi_hot_atom_featurizer(mode)
    if mode == "RIGR":
        sizes = [("atomic number", 1 + len(f.atomic_nums)), ("degree", 1 + len(f.degrees)),
                 ("hydrogen count", 1 + len(f.num_Hs)), ("mass", 1)]
    else:
        sizes = [("atomic number", 1 + len(f.atomic_nums)), ("degree", 1 + len(f.degrees)),
                 ("formal charge", 1 + len(f.formal_charges)), ("chirality", 1 + len(f.chiral_tags)),
                 ("hydrogen count", 1 + len(f.num_Hs)), ("hybridization", 1 + len(f.hybridizations)),
                 ("aromaticity", 1), ("mass", 1)]
    if n_extra:
        sizes.append(("extra features", n_extra))
    out, i = [], 0
    for name, n in sizes:
        out.append((name, i, i + n))
        i += n
    return out


def _bond_blocks(mode, n_extra=0):
    sizes = [("null bond", 1), ("in ring", 1)] if mode == "RIGR" else \
        [("null bond", 1), ("bond type", 4), ("conjugation", 1), ("in ring", 1), ("stereo", 7)]
    if n_extra:
        sizes.append(("extra features", n_extra))
    out, i = [], 0
    for name, n in sizes:
        out.append((name, i, i + n))
        i += n
    return out


def _cgr_blocks(blocks, skip_first_in_second: bool):
    """Blocks of a condensed-graph row: the first half, then the second half (without the atomic number for atoms)."""
    width = blocks[-1][2]
    out = [(f"{name}, first half", a, b) for name, a, b in blocks]
    start = blocks[0][2] if skip_first_in_second else 0
    for name, a, b in blocks:
        if a >= start:
            out.append((f"{name}, second half", width + a - start, width + b - start))
    return out


def _compare_rows(kind, what, want, got, blocks, labels):
    """Compare two feature matrices part by part, so each wrong part of a row is its own finding."""
    want, got = np.asarray(want, dtype=float), np.asarray(got, dtype=float)
    harness.check(want.shape == got.shape, f"cuik-molmaker gives a {what} feature matrix of another shape than the "
                  "Python featurizer", check=f"cuik {kind} {what} feature shape", expected=want.shape, got=got.shape, why=WHY)
    bad = ~np.isclose(want, got, rtol=1e-5, atol=1e-6)
    if not bad.any():
        return
    row, col = (int(x) for x in np.argwhere(bad)[0])
    name, a, b = next(((n, a, b) for n, a, b in blocks if a <= col < b), ("features", 0, want.shape[1]))
    harness.check(False, f"cuik-molmaker and the Python featurizer disagree on the {name} of {labels(row)}",
                  # one finding for all parts of a reaction's bond row, and for every way to pass the reaction: they are wrong together
                  check="cuik reaction dataset bond features: bond type" if what == "bond" and "reaction" in kind else f"cuik {kind} {what} features: {name.split(',')[0]}", expected=want[row, a:b], got=got[row, a:b],
                  why=WHY)


def _compare_graph(kind, want, got, atom_blocks, bond_blocks, n_items):
    """``want`` is the BatchMolGraph of the Python featurizers, ``got`` the BatchCuikMolGraph."""
    wv, gv = want.V.numpy(), got.V.numpy()
    we, ge = want.E.numpy(), got.E.numpy()
    harness.check(len(wv) == len(gv), f"cuik-molmaker gives {len(gv)} atoms, the Python featurizer {len(wv)}",
                  check=f"cuik {kind} atom count", expected=len(wv), got=len(gv), why=WHY)
    harness.check(len(we) == len(ge), f"cuik-molmaker gives {len(ge)} directed bonds, the Python featurizer {len(we)}",
                  check=f"cuik {kind} bond count", expected=len(we), got=len(ge), why=WHY)
    harness.check(np.array_equal(want.batch.numpy(), got.batch.numpy()),
                  "cuik-molmaker assigns atoms to other molecules of the batch than the Python featurizer",
                  check=f"cuik {kind} molecule index", expected=want.batch.numpy(), got=got.batch.numpy(), why=WHY)
    harness.check(len(got) == n_items, f"The cuik-molmaker batch says it holds {len(got)} graphs for {n_items} inputs",
                  check=f"cuik {kind} batch size", expected=n_items, got=len(got), why=WHY)
    _compare_rows(kind, "atom", wv, gv, atom_blocks, lambda r: f"atom {r} of the batch")
    wi, gi = want.edge_index.numpy(), got.edge_index.numpy()
    harness.check(np.array_equal(wi, gi), "cuik-molmaker lists the bonds between other atoms, or in another order, than "
                  "the Python featurizer", check=f"cuik {kind} edge index", expected=wi, got=gi, why=WHY)
    _compare_rows(kind, "bond", we, ge, bond_blocks,
                  lambda r: f"the bond between atoms {int(wi[0, r])} and {int(wi[1, r])} of the batch")
    harness.check(np.array_equal(want.rev_edge_index.numpy(), got.rev_edge_index.numpy()),
                  "cuik-molmaker pairs bond directions differently than the Python featurizer",
                  check=f"cuik {kind} reverse edges", expected=want.rev_edge_index.numpy(), got=got.rev_edge_index.numpy(),
                  why="Message passing subtracts the reverse message of every bond; a wrong pairing subtracts another bond's.")


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and bool(torch.isclose(a.float(), b.float(), rtol=1e-5, atol=1e-6, equal_nan=True).all())


def _compare_batches(kind, want, got, order):
    """Compare the TrainingBatch of the plain dataset with the one of the cuik dataset."""
    for name in ("V_d", "X_d", "Y", "w", "lt_mask", "gt_mask"):
        a, b = getattr(want, name), getattr(got, name)
        harness.check(_same(a, b), f"The cuik-molmaker dataset serves another `{name}` than the plain dataset for the "
                      f"same rows", check=f"cuik {kind} dataset batch {name}", expected=a, got=b,
                      why="The two datasets hold the same datapoints, so a model must get the same descriptors, targets, "
                          "weights and masks from both. " + WHY)
    harness.note("rows served", order)


def _order(flags: int, mode_byte: int, n: int) -> list[int]:
    """A fuzzed order of rows, possibly with a repeated row."""
    idx = list(range(n))
    step = 1 + (mode_byte >> 5) % max(n, 1)
    idx = [(i * step + (flags >> 6)) % n for i in idx] if n > 1 and np.gcd(step, n) == 1 else idx[::-1]
    return idx + idx[:1] if flags >> 5 & 1 else idx


def _extras(n: int, width: int, salt: int):
    """Deterministic extra features with a NaN, which chemprop documents as replaced by zero."""
    if width == 0:
        return None
    x = ((np.arange(n * width, dtype=np.float64).reshape(n, width) * 0.37 + salt) % 3.0) - 1.0
    if n and salt % 3 == 0:
        x[0, 0] = np.nan
    return x


# --------------------------------------------------------------------------- molecules


def fuzz_molecules(flags: int, mode_byte: int, smis: list[str]) -> None:
    mode = MODES[mode_byte % 4]
    add_h = bool(flags & 1)
    d_vf = 2 if flags >> 1 & 1 else 0
    d_ef = 3 if flags >> 2 & 1 else 0
    d_vd = 2 if flags >> 3 & 1 else 0
    d_xd = 2 if flags >> 4 & 1 else 0
    mols, refused = [], []
    for smi in smis:
        try:
            mols.append(make_mol(smi, keep_h=False, add_h=add_h))
        except RuntimeError:
            refused.append(smi)
    harness.note("SMILES", smis)
    harness.note("atom feature mode", mode)
    harness.note("add_h", add_h)
    cuik = CuikmolmakerMolGraphFeaturizer(mode, extra_atom_fdim=d_vf, extra_bond_fdim=d_ef, add_h=add_h)
    if refused and len(smis) > 1:
        # One known finding must not hide the other checks: go on with the molecules that chemprop accepts.
        smis = [smi for smi in smis if smi not in refused]
        refused = []
        harness.note("SMILES", smis)
    if refused:
        # chemprop's own SMILES reader refuses this text. The C++ reader must not turn it into a graph silently.
        harness.code(f"smis = {smis!r}",
                     f"bmg = CuikmolmakerMolGraphFeaturizer({mode!r}, add_h={add_h})(smis)",
                     "print(len(bmg), bmg.V.shape, bmg.batch)  # make_mol(smi) raises RuntimeError for the invalid SMILES",
                     imports=IMPORTS)
        with harness.rejects():
            bmg = CuikmolmakerMolGraphFeaturizer(mode, add_h=add_h)(smis)
            harness.check(False, "cuik-molmaker featurizes a batch that holds a SMILES which make_mol refuses, with no error",
                          check="cuik refuses an invalid SMILES", priority=harness.MID,
                          expected=f"an error for {refused[0]!r}", got=f"a batch of {len(bmg)} graphs with {len(bmg.V)} atoms",
                          why="With --use-cuikmolmaker-featurization a typo in a SMILES column gives a prediction for an "
                              "empty or different molecule instead of the error that chemprop gives without the flag.")
        return
    if not mols or sum(m.GetNumAtoms() for m in mols) > MAX_ATOMS or any(m.GetNumAtoms() == 0 for m in mols):
        return
    n_atoms = [m.GetNumAtoms() for m in mols]
    n_bonds = [m.GetNumBonds() for m in mols]
    V_fs = [_extras(n, d_vf, 1 + i) for i, n in enumerate(n_atoms)]
    E_fs = [_extras(n, d_ef, 2 + i) for i, n in enumerate(n_bonds)]
    V_ds = [_extras(n, d_vd, 3 + i) for i, n in enumerate(n_atoms)]
    x_ds = [None if d_xd == 0 else _extras(1, d_xd, 4 + i)[0] for i in range(len(mols))]
    ys = [np.array([0.5 * i - 1.0, float("nan") if i % 2 else 2.0 * i]) for i in range(len(mols))]
    weights = [1.0 + 0.5 * i for i in range(len(mols))]
    lt = [np.array([i % 2 == 0, False]) for i in range(len(mols))] if flags >> 7 & 1 else [None] * len(mols)
    gt = [np.array([False, i % 3 == 0]) for i in range(len(mols))] if flags >> 7 & 1 else [None] * len(mols)

    def clean(x):
        return None if x is None else np.nan_to_num(x, nan=0.0)

    plain = SimpleMoleculeMolGraphFeaturizer(get_multi_hot_atom_featurizer(mode), _bond_featurizer(mode), d_vf, d_ef)
    harness.code(
        f"smis, mode, add_h = {smis!r}, {mode!r}, {add_h}",
        "bond_featurizer = RIGRBondFeaturizer() if mode == 'RIGR' else MultiHotBondFeaturizer()",
        "plain = SimpleMoleculeMolGraphFeaturizer(get_multi_hot_atom_featurizer(mode), bond_featurizer)",
        "want = BatchMolGraph([plain(make_mol(smi, keep_h=False, add_h=add_h)) for smi in smis])",
        "got = CuikmolmakerMolGraphFeaturizer(mode, add_h=add_h)(smis)",
        "for name in ('V', 'E', 'edge_index', 'rev_edge_index', 'batch'):",
        "    a, b = getattr(want, name).numpy(), getattr(got, name).numpy()",
        "    print(name, 'same' if a.shape == b.shape and np.allclose(a, b) else f'DIFFERENT\\n{a}\\n{b}')",
        imports=IMPORTS)
    harness.check(cuik.atom_fdim == plain.atom_fdim and cuik.bond_fdim == plain.bond_fdim,
                  "The cuik-molmaker featurizer reports other feature sizes than the Python featurizer",
                  check="cuik molecule feature sizes", expected=(plain.atom_fdim, plain.bond_fdim),
                  got=(cuik.atom_fdim, cuik.bond_fdim), why="A model is built from these sizes.")
    want = BatchMolGraph([plain(m, clean(vf), clean(ef)) for m, vf, ef in zip(mols, V_fs, E_fs)])
    got = cuik(smis, None if d_vf == 0 else clean(np.concatenate(V_fs)), None if d_ef == 0 else clean(np.concatenate(E_fs)))
    atom_blocks, bond_blocks = _atom_blocks(mode, d_vf), _bond_blocks(mode, d_ef)
    _compare_graph("molecule", want, got, atom_blocks, bond_blocks, len(smis))
    moved = got.to("cpu")
    harness.check(moved is None or moved is got, "BatchCuikMolGraph.to() returns something else than BatchMolGraph.to()",
                  check="cuik batch to()", got=type(moved).__name__, priority=harness.LOW)

    # one molecule alone is its part of the batch
    k = (mode_byte >> 2) % len(smis)
    alone = cuik([smis[k]], clean(V_fs[k]), clean(E_fs[k]))
    part = BatchMolGraph([plain(mols[k], clean(V_fs[k]), clean(E_fs[k]))])
    _compare_graph("molecule alone", part, alone, atom_blocks, bond_blocks, 1)

    # the datasets
    def points(cls, **first):
        out = []
        for i, smi in enumerate(smis):
            kw = dict(y=ys[i].copy(), weight=weights[i], lt_mask=lt[i], gt_mask=gt[i],
                      x_d=None if x_ds[i] is None else x_ds[i].copy(),
                      V_f=None if V_fs[i] is None else V_fs[i].copy(), E_f=None if E_fs[i] is None else E_fs[i].copy(),
                      V_d=None if V_ds[i] is None else V_ds[i].copy())
            out.append(cls(first["of"](i), **kw, **first["kw"]))
        return out

    lazy = points(LazyMoleculeDatapoint, of=lambda i: smis[i], kw=dict(_add_h=add_h))
    eager = points(MoleculeDatapoint, of=lambda i: mols[i], kw={})
    cuik_ds = CuikmolmakerDataset(lazy, cuik)
    plain_ds = MoleculeDataset(eager, plain)
    harness.check(cuik_ds.smiles == smis and len(cuik_ds) == len(smis), "CuikmolmakerDataset.smiles is not the SMILES it was given",
                  check="cuik dataset smiles", expected=smis, got=cuik_ds.smiles, priority=harness.LOW)
    if flags >> 6 & 1:  # scale targets and descriptors the same way in both
        for ds in (cuik_ds, plain_ds):
            ds.normalize_targets()
            if d_xd:
                ds.normalize_inputs("X_d")
            if d_vd:
                ds.normalize_inputs("V_d")
            if d_vf:
                ds.normalize_inputs("V_f")
            if d_ef and sum(n_bonds) > 1:
                ds.normalize_inputs("E_f")
    order = _order(flags, mode_byte, len(smis))
    want_batch = collate_batch([plain_ds[i] for i in order])
    got_batch = collate_cuik_batch(cuik_ds.__getitems__(order))
    _compare_graph("dataset", want_batch.bmg, got_batch.bmg, atom_blocks, bond_blocks, len(order))
    _compare_batches("molecule", want_batch, got_batch, order)
    one = cuik_ds[order[0]]
    ref = plain_ds[order[0]]
    harness.check(np.allclose(one.mg.V, ref.mg.V, atol=1e-6) and np.allclose(one.mg.E, ref.mg.E, atol=1e-6)
                  and np.array_equal(one.mg.edge_index, ref.mg.edge_index),
                  "CuikmolmakerDataset[i] holds another graph than MoleculeDataset[i]", check="cuik dataset single item",
                  expected=(ref.mg.V.shape, ref.mg.E.shape), got=(one.mg.V.shape, one.mg.E.shape), why=WHY)
    with harness.rejects(NotImplementedError):
        cuik_ds.cache = True
        harness.check(False, "CuikmolmakerDataset accepts cache=True although it is documented to work without a cache",
                      check="cuik dataset refuses a cache", priority=harness.LOW)


# --------------------------------------------------------------------------- reactions


def fuzz_reactions(flags: int, mode_byte: int, rxns: list[str]) -> None:
    mode = MODES[mode_byte % 4]
    rxn_mode = RXN_MODES[(mode_byte >> 2) % len(RXN_MODES)]
    keep_h, add_h = bool(flags & 1), bool(flags >> 1 & 1)
    d_xd = 2 if flags >> 4 & 1 else 0
    pairs, mols = [], []
    for rxn in rxns:
        rct, agent, pdt = rxn.split(">")
        rct = f"{rct}.{agent}" if agent else rct
        pairs.append((rct, pdt))
        try:
            mols.append((make_mol(rct, keep_h=keep_h, add_h=add_h), make_mol(pdt, keep_h=keep_h, add_h=add_h)))
        except RuntimeError:
            return
    if sum(r.GetNumAtoms() + p.GetNumAtoms() for r, p in mols) > MAX_ATOMS:
        return
    if any(r.GetNumAtoms() == 0 or p.GetNumAtoms() == 0 or _repeated_map(r) or _repeated_map(p) for r, p in mols):
        return  # an empty side is the `reaction` target's subject; a map number used twice on a side has no meaning
    harness.note("reactions (reactants, products)", pairs)
    harness.note("atom feature mode", mode)
    harness.note("reaction mode", rxn_mode)
    harness.note("make_mol flags", dict(keep_h=keep_h, add_h=add_h))
    harness.code(
        f"pairs, mode, rxn_mode, keep_h, add_h = {pairs!r}, {mode!r}, {rxn_mode!r}, {keep_h}, {add_h}",
        "bond_featurizer = RIGRBondFeaturizer() if mode == 'RIGR' else MultiHotBondFeaturizer()",
        "plain = CondensedGraphOfReactionFeaturizer(atom_featurizer=get_multi_hot_atom_featurizer(mode),",
        "                                           bond_featurizer=bond_featurizer, mode_=rxn_mode)",
        "want = BatchMolGraph([plain((make_mol(r, keep_h, add_h), make_mol(p, keep_h, add_h))) for r, p in pairs])",
        "got = CuikmolmakerCGRFeaturizer(mode, rxn_mode, keep_h=keep_h, add_h=add_h)([r for r, _ in pairs], [p for _, p in pairs])",
        "for name in ('V', 'E', 'edge_index', 'rev_edge_index', 'batch'):",
        "    a, b = getattr(want, name).numpy(), getattr(got, name).numpy()",
        "    print(name, 'same' if a.shape == b.shape and np.allclose(a, b) else f'DIFFERENT\\n{a}\\n{b}')",
        imports=IMPORTS)
    plain = CondensedGraphOfReactionFeaturizer(atom_featurizer=get_multi_hot_atom_featurizer(mode),
                                               bond_featurizer=_bond_featurizer(mode), mode_=rxn_mode)
    cuik = CuikmolmakerCGRFeaturizer(mode, rxn_mode, keep_h=keep_h, add_h=add_h)
    harness.check(cuik.atom_fdim == plain.atom_fdim and cuik.bond_fdim == plain.bond_fdim,
                  "The cuik-molmaker reaction featurizer reports other feature sizes than the Python featurizer",
                  check="cuik reaction feature sizes", expected=(plain.atom_fdim, plain.bond_fdim),
                  got=(cuik.atom_fdim, cuik.bond_fdim), why="A model is built from these sizes.")
    want = BatchMolGraph([plain(m) for m in mols])
    got = cuik([r for r, _ in pairs], [p for _, p in pairs])
    atom_blocks = _cgr_blocks(_atom_blocks(mode), True)
    bond_blocks = _cgr_blocks(_bond_blocks(mode), False)
    _compare_graph("reaction", want, got, atom_blocks, bond_blocks, len(pairs))

    k = (mode_byte >> 5) % len(pairs)
    alone = cuik([pairs[k][0]], [pairs[k][1]])
    _compare_graph("reaction alone", BatchMolGraph([plain(mols[k])]), alone, atom_blocks, bond_blocks, 1)

    ys = [np.array([1.5 * i - 2.0]) for i in range(len(pairs))]
    x_ds = [None if d_xd == 0 else _extras(1, d_xd, 5 + i)[0] for i in range(len(pairs))]
    lazy = [LazyReactionDatapoint(r, p, _keep_h=keep_h, _add_h=add_h, y=ys[i].copy(), weight=1.0 + i,
                                  x_d=None if x_ds[i] is None else x_ds[i].copy()) for i, (r, p) in enumerate(pairs)]
    eager = [ReactionDatapoint(r, p, y=ys[i].copy(), weight=1.0 + i, x_d=None if x_ds[i] is None else x_ds[i].copy())
             for i, (r, p) in enumerate(mols)]
    cuik_ds = CuikmolmakerReactionDataset(lazy, cuik)
    plain_ds = ReactionDataset(eager, plain)
    harness.check(cuik_ds.smiles == pairs, "CuikmolmakerReactionDataset.smiles is not the reactions it was given",
                  check="cuik reaction dataset smiles", expected=pairs, got=cuik_ds.smiles, priority=harness.LOW)
    if flags >> 6 & 1:
        for ds in (cuik_ds, plain_ds):
            ds.normalize_targets()
            if d_xd:
                ds.normalize_inputs("X_d")
    order = _order(flags, mode_byte, len(pairs))
    want_batch = collate_batch([plain_ds[i] for i in order])
    got_batch = collate_cuik_batch(cuik_ds.__getitems__(order))
    _compare_graph("reaction dataset", want_batch.bmg, got_batch.bmg, atom_blocks, bond_blocks, len(order))
    _compare_batches("reaction", want_batch, got_batch, order)
    harness.code("lazy = [LazyReactionDatapoint(r, p, _keep_h=keep_h, _add_h=add_h, y=np.array([0.0])) for r, p in pairs]",
                 "dataset = CuikmolmakerReactionDataset(lazy, CuikmolmakerCGRFeaturizer(mode, rxn_mode, keep_h=keep_h, add_h=add_h))",
                 f"one = dataset[{order[0]}].mg",
                 f"ref = plain(tuple(make_mol(s, keep_h, add_h) for s in pairs[{order[0]}]))",
                 imports=["from chemprop.data.datapoints import LazyReactionDatapoint", "from chemprop.data.datasets import CuikmolmakerReactionDataset"])
    one, ref = cuik_ds[order[0]], plain_ds[order[0]]
    # The wrong bond values change from call to call, so the checks above can pass by chance. They are the same bug here.
    if one.mg.E.shape == ref.mg.E.shape and np.array_equal(one.mg.edge_index, ref.mg.edge_index):
        _compare_rows("reaction dataset item", "bond", ref.mg.E, one.mg.E, bond_blocks, lambda r: f"directed bond {r} of the reaction")
    harness.check(np.allclose(one.mg.V, ref.mg.V, atol=1e-6) and np.allclose(one.mg.E, ref.mg.E, atol=1e-6)
                  and np.array_equal(one.mg.edge_index, ref.mg.edge_index),
                  "CuikmolmakerReactionDataset[i] holds another graph than ReactionDataset[i]",
                  check="cuik reaction dataset single item", expected=(ref.mg.V.shape, ref.mg.E.shape),
                  got=(one.mg.V.shape, one.mg.E.shape), why=WHY)
    with harness.rejects(NotImplementedError):
        cuik_ds.cache = True
        harness.check(False, "CuikmolmakerReactionDataset accepts cache=True although it is documented to work without a cache",
                      check="cuik reaction dataset refuses a cache", priority=harness.LOW)


def _repeated_map(mol) -> bool:
    maps = [a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetAtomMapNum() > 0]
    return len(maps) != len(set(maps))


def test_one_input(data: bytes) -> None:
    if len(data) < 3:
        return
    flags, mode_byte = data[0], data[1]
    text = data[2:].decode("utf-8", errors="ignore")
    if not text.isascii() or any(ord(c) < 32 and c != "\n" for c in text):
        return
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln and " " not in ln and "\t" not in ln][:MAX_LINES]
    # RDKit versions differ on the bonds "$" and "~", and on whether ":0]" is an atom map. Neither says anything about chemprop.
    lines = [re.sub(r"(:0+)+\]", "]", ln) for ln in lines if not set(ln) & set("$~")]
    if not lines:
        return
    rxns = [ln for ln in lines if ln.count(">") == 2]
    if rxns:
        fuzz_reactions(flags, mode_byte, rxns)
    else:
        fuzz_molecules(flags, mode_byte, [ln for ln in lines if ">" not in ln] or lines[:1])


def seeds() -> list[bytes]:
    """The committed molecule and reaction seeds (same layout), plus batches made from them."""
    root = Path(__file__).resolve().parent.parent / "seeds"
    out, texts = [], {"molgraph": [], "reaction": []}
    for kind in texts:
        for f in sorted((root / kind).glob("*")):
            blob = f.read_bytes()
            if len(blob) > 2 and b"\n" not in blob:
                out.append(blob)
                texts[kind].append(blob[2:])
    for kind, items in texts.items():
        for i in range(0, len(items) - 3, 3):
            out.append(bytes([(i * 37) % 256, (i * 11) % 256]) + b"\n".join(items[i:i + 3]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
