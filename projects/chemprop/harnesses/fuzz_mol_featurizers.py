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

    _common.check(
        len(binary) == length and xb.shape == (length,),
        "MorganBinaryFeaturizer's output length differs from the requested length",
        check='morgan binary length',
        got=(xb.shape, length),
        why='These fingerprints are fed to the model as extra features; a wrong bit or count changes its predictions.',
    )
    _common.check(
        xc.shape == (length,),
        "MorganCountFeaturizer's output length differs from the requested length",
        check='morgan count length',
        why='These fingerprints are fed to the model as extra features; a wrong bit or count changes its predictions.',
    )
    _common.check(
        set(np.unique(xb)) <= {0, 1},
        'MorganBinaryFeaturizer returned a value other than 0 or 1',
        check='morgan binary is 0/1',
        why='These fingerprints are fed to the model as extra features; a wrong bit or count changes its predictions.',
    )
    _common.check(
        (xc >= 0).all(),
        'MorganCountFeaturizer returned a negative count',
        check='morgan count non-negative',
        why='These fingerprints are fed to the model as extra features; a wrong bit or count changes its predictions.',
    )
    # a bit is set exactly where the count is positive
    _common.check(
        ((xc > 0) == (xb == 1)).all(),
        'Morgan binary and count fingerprints disagree on which bits are set',
        check='morgan binary vs count',
        why='These fingerprints are fed to the model as extra features; a wrong bit or count changes its predictions.',
    )

    charge = ChargeFeaturizer()(mol)
    expected = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    _common.check(
        charge.shape == (1,) and charge[0] == expected,
        "ChargeFeaturizer does not return the sum of the atoms' formal charges",
        check='charge featurizer',
        got=(charge, expected),
        why='These fingerprints are fed to the model as extra features; a wrong bit or count changes its predictions.',
    )


if __name__ == "__main__":
    _common.run(test_one_input)
