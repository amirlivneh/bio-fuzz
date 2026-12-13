#!/usr/bin/env python3
"""Fuzz SMILES parsing (make_mol) and SimpleMoleculeMolGraphFeaturizer.

Checks structural invariants of the produced MolGraph for every SMILES RDKit accepts, and
compares the V1-mode atom and bond features against chemprop v1's own featurizer (vendored from
chemprop 1.6.1 in reference/), which they are meant to reproduce.
"""

import importlib.util
import os


from biofuzz import harness as _common

with _common.instrumented_imports("chemprop"):
    import numpy as np

    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from chemprop.featurizers.atom import AtomFeatureMode, get_multi_hot_atom_featurizer
    from chemprop.utils import make_mol

_common.quiet_rdkit()

_spec = importlib.util.spec_from_file_location(
    "chemprop_v1_featurization",
    os.path.join(os.path.dirname(__file__), "reference", "chemprop_v1_featurization.py"),
)
V1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V1)

FEATURIZERS = [
    SimpleMoleculeMolGraphFeaturizer(atom_featurizer=get_multi_hot_atom_featurizer(mode))
    for mode in AtomFeatureMode
]
MODES = list(AtomFeatureMode)


def test_one_input(data: bytes) -> None:
    if len(data) < 2:
        return
    flags, mode_idx = data[0], data[1]
    smi = data[2:].decode("utf-8", errors="ignore")
    if not smi or "\x00" in smi:
        return
    keep_h, add_h, ignore_stereo, reorder = (bool(flags >> i & 1) for i in range(4))
    try:
        mol = make_mol(
            smi, keep_h=keep_h, add_h=add_h, ignore_stereo=ignore_stereo, reorder_atoms=reorder
        )
    except RuntimeError:
        return  # invalid SMILES is reported as RuntimeError by design

    featurizer = FEATURIZERS[mode_idx % len(FEATURIZERS)]
    mode = MODES[mode_idx % len(FEATURIZERS)]
    _common.note("SMILES", smi)
    _common.note("make_mol flags", dict(keep_h=keep_h, add_h=add_h, ignore_stereo=ignore_stereo, reorder_atoms=reorder))
    _common.note("atom feature mode", mode.name)
    _common.code(
        f"mol = make_mol({smi!r}, keep_h={keep_h}, add_h={add_h}, ignore_stereo={ignore_stereo}, reorder_atoms={reorder})",
        f"featurizer = SimpleMoleculeMolGraphFeaturizer(atom_featurizer=get_multi_hot_atom_featurizer(AtomFeatureMode.{mode.name}))",
        "mg = featurizer(mol)",
        "print(mg.V.shape, mg.E.shape, mg.edge_index, mg.rev_edge_index)",
        imports=["from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer",
                 "from chemprop.featurizers.atom import AtomFeatureMode, get_multi_hot_atom_featurizer",
                 "from chemprop.utils import make_mol"],
    )
    n_atoms, n_bonds = mol.GetNumAtoms(), mol.GetNumBonds()
    mg = featurizer(mol)

    _common.check(
        mg.V.shape == (max(n_atoms, 1), featurizer.atom_fdim),
        'The atom feature matrix does not have one row per atom and atom_fdim columns',
        check='atom feature matrix shape',
        got=(mg.V.shape, n_atoms),
        why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
    )
    _common.check(
        mg.E.shape == (2 * n_bonds, featurizer.bond_fdim),
        'The bond feature matrix does not have two rows per bond and bond_fdim columns',
        check='bond feature matrix shape',
        got=(mg.E.shape, n_bonds),
        why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
    )
    _common.check(
        mg.edge_index.shape == (2, 2 * n_bonds),
        'edge_index does not hold two directed edges per bond',
        check='edge_index shape',
        why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
    )
    _common.check(
        mg.rev_edge_index.shape == (2 * n_bonds,),
        'rev_edge_index does not hold one entry per directed edge',
        check='rev_edge_index shape',
        why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
    )
    _common.check(
        np.isfinite(mg.V).all() and np.isfinite(mg.E).all(),
        'Atom or bond features contain NaN or infinity',
        check='finite features',
        why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
    )
    if n_bonds:
        _common.check(
            mg.edge_index.min() >= 0 and mg.edge_index.max() < n_atoms,
            'edge_index points at an atom that does not exist',
            check='edge_index in range',
            why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
        )
        # the reverse of every edge is its partner, and reversing twice is the identity
        rev = mg.rev_edge_index
        _common.check(
            (rev[rev] == np.arange(2 * n_bonds)).all(),
            'The reverse of a reverse edge is not the edge itself',
            check='reverse edge is an involution',
            why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
        )
        _common.check(
            (mg.edge_index[0, rev] == mg.edge_index[1]).all(),
            'A reverse edge does not start where its edge ends',
            check='reverse edge swaps source',
            why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
        )
        _common.check(
            (mg.edge_index[1, rev] == mg.edge_index[0]).all(),
            'A reverse edge does not end where its edge starts',
            check='reverse edge swaps destination',
            why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
        )
        _common.check(
            (mg.E[rev] == mg.E).all(),
            'The two directions of a bond carry different bond features',
            check='reverse edge features',
            why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
        )

    # differential check against chemprop v1 (V1 mode only)
    if featurizer is FEATURIZERS[MODES.index(AtomFeatureMode.V1)]:
        for i, atom in enumerate(mol.GetAtoms()):
            want = np.asarray(V1.atom_features(atom), dtype=mg.V.dtype)
            _common.check((mg.V[i] == want).all(), f"V1-mode atom features of atom {i} differ from chemprop v1's featurizer",
                          check="V1 atom features match chemprop v1", expected=want, got=mg.V[i],
                          why="Mode V1 exists so v1-trained models and results can be reproduced; different features "
                              "mean a v1 model ported to v2 sees different inputs and predicts differently.")
        for j, bond in enumerate(mol.GetBonds()):
            want = np.asarray(V1.bond_features(bond), dtype=mg.E.dtype)
            got = featurizer.bond_featurizer(bond)
            _common.check((got == want).all(), f"V1-mode bond features of bond {j} differ from chemprop v1's featurizer",
                          check="V1 bond features match chemprop v1", expected=want, got=got,
                          why="Mode V1 exists so v1-trained models and results can be reproduced.")


if __name__ == "__main__":
    _common.run(test_one_input)
