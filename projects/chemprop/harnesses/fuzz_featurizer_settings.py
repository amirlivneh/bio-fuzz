#!/usr/bin/env python3
"""Fuzz the *settings* of chemprop's atom and bond featurizers, not only the molecules.

The preset featurizers (V1, V2, ORGANIC, RIGR) happen to list every choice as 0, 1, 2, ..., so a
bug that confuses a choice's value with its position in the list never shows with them. Here each
input builds featurizers with custom choice lists, as a user can: MultiHotAtomFeaturizer and
RIGRAtomFeaturizer with random subsets of atomic numbers, degrees, formal charges, chiral tags,
hydrogen counts and hybridizations, in random order, and MultiHotBondFeaturizer with custom bond
types and stereo choices. Checks, for every atom and bond of the molecule:

1. The feature vector equals an independent one-hot encoding built from RDKit's atom and bond
   properties: in each group, the bit at the position of the value in the user's list, or the
   group's "other" bit when the value is not in the list; then aromaticity and mass / 100.
2. ``num_only`` sets exactly the atomic-number bit.
3. SimpleMoleculeMolGraphFeaturizer with these featurizers stores the same vectors in the graph.
"""

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    from rdkit.Chem.rdchem import BondType, HybridizationType

    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from chemprop.featurizers.atom import MultiHotAtomFeaturizer, RIGRAtomFeaturizer
    from chemprop.featurizers.bond import MultiHotBondFeaturizer
    from chemprop.utils import make_mol

harness.quiet_rdkit()

SMILES = [
    "CCO", "c1ccccc1O", "C[C@H](N)C(=O)O", "F/C=C/F", "C#N", "[NH4+]", "[O-]C(=O)CC[N+](C)(C)C", "OB(O)c1ccccc1",
    "C1CC2CCC1C2", "[2H]C([2H])([2H])Cl", "ClC(Br)(I)F", "S(=O)(=O)(O)O", "[Se]", "P(Cl)(Cl)(Cl)(Cl)Cl", "C=C=C",
    "[Fe+2]", "c1ccncc1", "C[S@@](=O)c1ccccc1", "CC(C)(C)[Si](C)(C)O", "N#[N+][O-]", "[CH2]", "O=[Xe](=O)(=O)=O",
]
HYBRIDS = [HybridizationType.UNSPECIFIED, HybridizationType.S, HybridizationType.SP, HybridizationType.SP2,
           HybridizationType.SP2D, HybridizationType.SP3, HybridizationType.SP3D, HybridizationType.SP3D2,
           HybridizationType.OTHER]
BOND_TYPES = [BondType.SINGLE, BondType.DOUBLE, BondType.TRIPLE, BondType.AROMATIC, BondType.DATIVE]


def _choices(p, universe, keep_empty=False):
    """A random subset of ``universe`` in random order (no repeats)."""
    pool = list(universe)
    out = []
    for _ in range(p.int(0 if keep_empty else 1, len(pool))):
        out.append(pool.pop(p.int(0, len(pool) - 1)))
    return out


def _one_hot(value, choices, other_bit=True):
    v = np.zeros(len(choices) + (1 if other_bit else 0))
    if value in choices:
        v[choices.index(value)] = 1
    elif other_bit:
        v[-1] = 1
    return v


def ref_atom(kind, s, a):
    groups = [_one_hot(a.GetAtomicNum(), s["atomic_nums"]), _one_hot(a.GetTotalDegree(), s["degrees"])]
    if kind == "MultiHotAtomFeaturizer":
        groups += [_one_hot(a.GetFormalCharge(), s["formal_charges"]), _one_hot(int(a.GetChiralTag()), s["chiral_tags"])]
    groups.append(_one_hot(int(a.GetTotalNumHs()), s["num_Hs"]))
    if kind == "MultiHotAtomFeaturizer":
        groups += [_one_hot(a.GetHybridization(), s["hybridizations"]), [int(a.GetIsAromatic())]]
    groups.append([0.01 * a.GetMass()])
    return np.concatenate(groups)


def ref_bond(s, b):
    return np.concatenate([[0], _one_hot(b.GetBondType(), s["bond_types"], other_bit=False),
                           [int(b.GetIsConjugated()), int(b.IsInRing())], _one_hot(int(b.GetStereo()), s["stereos"])])


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    smi = p.pick(SMILES) if p.bool() else p.text(60)
    keep_h, add_h = p.bool(), p.bool()
    kind = p.pick(["MultiHotAtomFeaturizer", "RIGRAtomFeaturizer"])
    s = {"atomic_nums": _choices(p, list(range(1, 55))), "degrees": _choices(p, range(7)),
         "num_Hs": _choices(p, range(6))}
    if kind == "MultiHotAtomFeaturizer":
        s.update(formal_charges=_choices(p, range(-3, 4)), chiral_tags=_choices(p, range(4)),
                 hybridizations=_choices(p, HYBRIDS))
    bond = {"bond_types": _choices(p, BOND_TYPES), "stereos": _choices(p, range(6))}
    if not smi or "\x00" in smi:
        return
    try:
        mol = make_mol(smi, keep_h=keep_h, add_h=add_h)
    except RuntimeError:
        return

    def show(v):
        return [f"HybridizationType.{h.name}" if isinstance(h, HybridizationType) else
                f"BondType.{h.name}" if isinstance(h, BondType) else h for h in v]

    atom_call = f"{kind}(" + ", ".join(f"{k}={show(v)}".replace("'", "") for k, v in s.items()) + ")"
    bond_call = "MultiHotBondFeaturizer(" + ", ".join(f"{k}={show(v)}".replace("'", "") for k, v in bond.items()) + ")"
    harness.note("SMILES", smi)
    harness.note("make_mol flags", dict(keep_h=keep_h, add_h=add_h))
    harness.note("atom featurizer", atom_call)
    harness.note("bond featurizer", bond_call)
    harness.code(
        f"mol = make_mol({smi!r}, keep_h={keep_h}, add_h={add_h})",
        f"af = {atom_call}",
        f"bf = {bond_call}",
        "for atom in mol.GetAtoms():",
        "    print(atom.GetSymbol(), atom.GetTotalDegree(), atom.GetTotalNumHs(), af(atom))",
        "for bond in mol.GetBonds():",
        "    print(bond.GetBondType(), bond.GetStereo(), bf(bond))",
        imports=["from rdkit.Chem.rdchem import BondType, HybridizationType",
                 f"from chemprop.featurizers.atom import {kind}",
                 "from chemprop.featurizers.bond import MultiHotBondFeaturizer", "from chemprop.utils import make_mol"],
    )
    af = (MultiHotAtomFeaturizer if kind == "MultiHotAtomFeaturizer" else RIGRAtomFeaturizer)(**s)
    bf = MultiHotBondFeaturizer(**bond)

    for atom in mol.GetAtoms():
        want, got = ref_atom(kind, s, atom), af(atom)
        harness.check(got.shape == want.shape and np.allclose(got, want),
                      f"{kind} with custom choices sets the wrong bits for atom {atom.GetIdx()} ({atom.GetSymbol()}, "
                      f"degree {atom.GetTotalDegree()}, {atom.GetTotalNumHs()} H)",
                      check=f"{kind} custom choices", expected=want, got=got,
                      why="With custom choice lists the model receives a feature at the wrong position (or two atoms "
                          "that differ get the same features), and nothing fails. The presets hide this because "
                          "their lists are 0, 1, 2, ...")
        n = np.zeros(len(want))
        n[s["atomic_nums"].index(atom.GetAtomicNum()) if atom.GetAtomicNum() in s["atomic_nums"]
          else len(s["atomic_nums"])] = 1
        harness.check(np.array_equal(af.num_only(atom), n), f"{kind}.num_only sets other bits than the atomic number",
                      check=f"{kind} num_only", expected=n, got=af.num_only(atom))
    for b in mol.GetBonds():
        want, got = ref_bond(bond, b), bf(b)
        harness.check(got.shape == want.shape and np.array_equal(got, want),
                      f"MultiHotBondFeaturizer with custom choices sets the wrong bits for bond {b.GetIdx()} "
                      f"({b.GetBondType().name}, {b.GetStereo().name})",
                      check="MultiHotBondFeaturizer custom choices", expected=want, got=got,
                      why="With custom bond choices the model receives bond features at the wrong position.")

    mg = SimpleMoleculeMolGraphFeaturizer(atom_featurizer=af, bond_featurizer=bf)(mol)
    for atom in mol.GetAtoms():
        harness.check(np.allclose(mg.V[atom.GetIdx()], af(atom)), "The molecular graph stores different atom features "
                      "than its atom featurizer returns", check="graph atom features", expected=af(atom),
                      got=mg.V[atom.GetIdx()])
    for k, b in enumerate(mol.GetBonds()):
        harness.check(np.array_equal(mg.E[2 * k], bf(b)) and np.array_equal(mg.E[2 * k + 1], bf(b)),
                      "The molecular graph stores different bond features than its bond featurizer returns",
                      check="graph bond features", expected=bf(b), got=mg.E[2 * k])


if __name__ == "__main__":
    harness.run(test_one_input)
