#!/usr/bin/env python3
"""Fuzz the molecule-level vector featurizers (Morgan binary/count, charge)."""

from biofuzz import harness as _common

with _common.instrumented_imports("chemprop"):
    import numpy as np

    from chemprop.featurizers import MorganBinaryFeaturizer, MorganCountFeaturizer
    from chemprop.featurizers.molecule import ChargeFeaturizer
    from chemprop.utils import make_mol

_common.quiet_rdkit()


def test_one_input(data: bytes) -> None:
    if len(data) < 3:
        return
    radius = data[0] % 5
    length = 1 + (data[1] % 64) * 32
    chirality = bool(data[2] & 1)
    smi = data[3:].decode("utf-8", errors="ignore")
    if not smi or "\x00" in smi:
        return
    try:
        mol = make_mol(smi)
    except RuntimeError:
        return

    _common.note("SMILES", smi)
    _common.note("fingerprint settings", dict(radius=radius, length=length, include_chirality=chirality))
    binary = MorganBinaryFeaturizer(radius=radius, length=length, include_chirality=chirality)
    count = MorganCountFeaturizer(radius=radius, length=length, include_chirality=chirality)
    xb, xc = binary(mol), count(mol)

    assert len(binary) == length and xb.shape == (length,), (xb.shape, length)
    assert xc.shape == (length,)
    assert set(np.unique(xb)) <= {0, 1}
    assert (xc >= 0).all()
    # a bit is set exactly where the count is positive
    assert ((xc > 0) == (xb == 1)).all()

    charge = ChargeFeaturizer()(mol)
    expected = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    assert charge.shape == (1,) and charge[0] == expected, (charge, expected)


if __name__ == "__main__":
    _common.run(test_one_input)
