"""Molecules for the DeepChem harnesses: a varied pool plus fuzzed combinations and random SMILES."""

POOL = [
    "C", "CC", "O", "N", "CCO", "CC(=O)O", "c1ccccc1", "c1ccncc1", "C1CCCCC1", "C1CC1", "OC1CCCC1",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "F/C=C/F", "F/C=C\\F", "c1ccc2ccccc2c1", "c1ccc2[nH]ccc2c1",
    "O=C(O)c1ccccc1O", "CCN(CC)CC", "C#N", "[Na+].[Cl-]", "[NH4+]", "CC(C)(C)OC(=O)N", "S=C=S",
    "c1csc(c1)C(=O)O", "OCC(O)CO", "C1=CC=CN=C1C2=CC=CC=N2", "CCCCCCCCCCCCCCCC(=O)O", "Clc1ccc(Cl)cc1",
    "O=C1CCCN1", "C1CCC2(CC1)CCCC2", "C12C3C4C1C5C2C3C45", "[2H]C([2H])([2H])O", "B(O)(O)c1ccccc1",
    "CC1=C(C(=O)C=C1)C", "N[C@@H](Cc1ccc(O)cc1)C(=O)O", "C1CN2CCN1CC2", "O=[N+]([O-])c1ccccc1",
]


def smiles(p, max_frags: int = 2) -> str:
    frags = [p.pick(POOL) for _ in range(p.int(1, max_frags))]
    return ".".join(frags)


def random_smiles(p, mol):
    """Another valid SMILES for the same molecule (random atom order)."""
    from rdkit import Chem
    from rdkit.Chem import rdmolops

    order = list(range(mol.GetNumAtoms()))
    keys = p.floats(len(order), 0, 1)
    order.sort(key=lambda i: (keys[i], i))
    shuffled = rdmolops.RenumberAtoms(mol, order)
    return Chem.MolToSmiles(shuffled, canonical=False), shuffled, order
