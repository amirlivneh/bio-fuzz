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

    assert mg.V.shape == (max(n_atoms, 1), featurizer.atom_fdim), (mg.V.shape, n_atoms)
    assert mg.E.shape == (2 * n_bonds, featurizer.bond_fdim), (mg.E.shape, n_bonds)
    assert mg.edge_index.shape == (2, 2 * n_bonds)
    assert mg.rev_edge_index.shape == (2 * n_bonds,)
    assert np.isfinite(mg.V).all() and np.isfinite(mg.E).all()
    if n_bonds:
        assert mg.edge_index.min() >= 0 and mg.edge_index.max() < n_atoms
        # the reverse of every edge is its partner, and reversing twice is the identity
        rev = mg.rev_edge_index
        assert (rev[rev] == np.arange(2 * n_bonds)).all()
        assert (mg.edge_index[0, rev] == mg.edge_index[1]).all()
        assert (mg.edge_index[1, rev] == mg.edge_index[0]).all()
        assert (mg.E[rev] == mg.E).all()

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
