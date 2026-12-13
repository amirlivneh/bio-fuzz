#!/usr/bin/env python3
"""Fuzz reaction SMILES parsing and the condensed-graph-of-reaction featurizer in every RxnMode."""

from biofuzz import harness as _common

with _common.instrumented_imports("chemprop"):
    import numpy as np

    from chemprop.featurizers import CondensedGraphOfReactionFeaturizer, RxnMode
    from chemprop.utils import make_mol

_common.quiet_rdkit()

FEATURIZERS = [CondensedGraphOfReactionFeaturizer(mode_=m) for m in RxnMode]
MAX_ATOMS = 60  # the CGR featurizer is O(n^2) in atoms; keep iterations fast


def test_one_input(data: bytes) -> None:
    if len(data) < 2:
        return
    flags, mode_idx = data[0], data[1]
    text = data[2:].decode("utf-8", errors="ignore")
    if "\x00" in text or text.count(">") != 2:
        return
    rct_smi, _agt, pdt_smi = text.split(">")
    keep_h, add_h, ignore_stereo = (bool(flags >> i & 1) for i in range(3))
    try:
        rct = make_mol(rct_smi, keep_h, add_h, ignore_stereo)
        pdt = make_mol(pdt_smi, keep_h, add_h, ignore_stereo)
    except RuntimeError:
        return
    if rct.GetNumAtoms() + pdt.GetNumAtoms() > MAX_ATOMS:
        return

    featurizer = FEATURIZERS[mode_idx % len(FEATURIZERS)]
    mode = list(RxnMode)[mode_idx % len(FEATURIZERS)]
    _common.note("reaction SMILES", text)
    _common.note("make_mol flags", dict(keep_h=keep_h, add_h=add_h, ignore_stereo=ignore_stereo))
    _common.note("reaction mode", mode.name)
    _common.code(
        f"rct = make_mol({rct_smi!r}, {keep_h}, {add_h}, {ignore_stereo})",
        f"pdt = make_mol({pdt_smi!r}, {keep_h}, {add_h}, {ignore_stereo})",
        f"mg = CondensedGraphOfReactionFeaturizer(mode_=RxnMode.{mode.name})((rct, pdt))",
        "print(mg.V.shape, mg.E.shape, mg.edge_index, mg.rev_edge_index)",
        imports=["from chemprop.featurizers import CondensedGraphOfReactionFeaturizer, RxnMode",
                 "from chemprop.utils import make_mol"],
    )
    mg = featurizer((rct, pdt))

    n_v = len(mg.V)
    n_e = len(mg.E)
    assert mg.V.ndim == 2 and mg.V.shape[1] == featurizer.atom_fdim, mg.V.shape
    assert n_e % 2 == 0
    if n_e:
        assert mg.E.shape[1] == featurizer.bond_fdim, mg.E.shape
    assert mg.edge_index.shape == (2, n_e)
    assert np.isfinite(mg.V).all() and np.isfinite(mg.E).all()
    if n_e:
        assert mg.edge_index.min() >= 0 and mg.edge_index.max() < n_v
        rev = mg.rev_edge_index
        assert (rev[rev] == np.arange(n_e)).all()
        assert (mg.edge_index[0, rev] == mg.edge_index[1]).all()


if __name__ == "__main__":
    _common.run(test_one_input)
