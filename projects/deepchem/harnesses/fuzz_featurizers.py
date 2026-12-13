#!/usr/bin/env python3
"""Fuzz DeepChem's molecule featurizers with equivalent molecules and fuzzed featurizer settings.

The same molecule can be written as many different SMILES strings (atoms in any order), and a
featurizer must give the same features for all of them. Each input picks one or two molecules (salts,
stereo, isotopes, charges, rings, cages), writes them as the canonical SMILES and as a random-order
SMILES (and as RDKit Mol objects), picks a featurizer and its settings (fingerprint radius, size,
chirality, bond types, pharmacophoric features, counts; graph edges, chirality, partial charges;
descriptor lists, in any order, and normalization), and checks:

1. Features are identical for the canonical and the random-order SMILES and for a Mol object (for
   graphs: the same graph up to atom order).
2. ``CircularFingerprint`` equals RDKit's Morgan fingerprint computed with the same settings.
3. ``MolGraphConvFeaturizer`` has one node per atom and two directed edges per bond.
4. Fingerprint and graph features are finite.
5. ``RDKitDescriptors`` returns RDKit's value for each requested descriptor, in the order requested.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("deepchem"):
    import deepchem as dc

from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, rdMolDescriptors  # noqa: E402

from _mols import random_smiles, smiles  # noqa: E402

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

DESCRIPTORS = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "RingCount", "NumRotatableBonds",
               "FractionCSP3", "HeavyAtomCount", "BertzCT", "Chi0v", "Kappa2", "LabuteASA", "qed",
               "MaxPartialCharge", "BCUT2D_MWHI", "Ipc", "fr_benzene", "NumAromaticRings"]


def featurize(feat, x):
    out = feat.featurize([x])
    return out[0] if len(out) else None


def same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return a.shape == b.shape and np.allclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True)
    if hasattr(a, "node_features"):
        return graph_key(a) == graph_key(b)
    return a == b


def graph_key(g):
    """The graph up to atom order: multisets of node feature rows and of (source, target, edge) rows."""
    nodes = [tuple(np.round(r, 5)) for r in np.asarray(g.node_features, dtype=float)]
    edges = []
    for k, (i, j) in enumerate(np.asarray(g.edge_index).T):
        e = () if g.edge_features is None else tuple(np.round(np.asarray(g.edge_features[k], dtype=float), 5))
        edges.append((nodes[i], nodes[j], e))
    return sorted(nodes), sorted(edges)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    smi = smiles(p)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return
    canon = Chem.MolToSmiles(mol)
    rand, shuffled, _ = random_smiles(p, mol)
    kind = p.pick(["circular", "circular", "maccs", "descriptors", "graph", "graph"])
    if kind == "circular":
        kw = dict(radius=p.pick([0, 1, 2, 3]), size=p.pick([2048, 1024, 64, p.int(1, 4096)]), chiral=p.bool(),
                  bonds=p.bool(), features=p.bool(), is_counts_based=p.bool())
        feat = dc.feat.CircularFingerprint(**kw)
        ctor = f"dc.feat.CircularFingerprint(**{kw!r})"
    elif kind == "maccs":
        feat, ctor = dc.feat.MACCSKeysFingerprint(), "dc.feat.MACCSKeysFingerprint()"
    elif kind == "descriptors":
        # The list is passed in the order drawn (not sorted), so the order of a user's list is fuzzed too.
        names = list(dict.fromkeys(p.pick(DESCRIPTORS) for _ in range(p.int(1, 5))))
        kw = dict(descriptors=names, is_normalized=p.bool(), use_bcut2d=p.bool())
        feat = dc.feat.RDKitDescriptors(**kw)
        ctor = f"dc.feat.RDKitDescriptors(**{kw!r})"
    else:
        kw = dict(use_edges=p.bool(), use_chirality=p.bool(), use_partial_charge=p.bool())
        feat = dc.feat.MolGraphConvFeaturizer(**kw)
        ctor = f"dc.feat.MolGraphConvFeaturizer(**{kw!r})"
    harness.note("molecule", f"canonical {canon!r}, same molecule with atoms reordered {rand!r}")
    harness.note("featurizer", ctor)
    harness.code(f"feat = {ctor}",
                 f"a = feat.featurize([{canon!r}])[0]",
                 f"b = feat.featurize([{rand!r}])[0]",
                 "print(a, b, sep='\\n')",
                 imports=["import deepchem as dc"])

    a = featurize(feat, canon)
    b = featurize(feat, rand)
    c = featurize(feat, shuffled)
    if a is None or (isinstance(a, np.ndarray) and a.size == 0):
        return
    harness.check(
        same(a, b),
        f"{type(feat).__name__} gives different features for two SMILES of the same molecule",
        check="same molecule, same features", expected=a, got=b,
        why="A model then predicts different properties for the same compound depending only on how its SMILES "
            "was written, and the same molecule in train and test looks like two different molecules.")
    harness.check(same(a, c), f"{type(feat).__name__} gives different features for a SMILES and the equivalent "
                              "RDKit Mol object", check="SMILES vs Mol input", expected=a, got=c, priority=harness.MID)
    if isinstance(a, np.ndarray) and kind != "descriptors":  # RDKit itself returns NaN for some descriptors
        harness.check(np.all(np.isfinite(a.astype(float))), f"{type(feat).__name__} returns NaN or infinite features",
                      check="finite features", got=a, priority=harness.MID)

    if kind == "circular":
        m = Chem.MolFromSmiles(canon)
        if kw["is_counts_based"]:
            fp = rdMolDescriptors.GetHashedMorganFingerprint(m, kw["radius"], nBits=kw["size"],
                                                             useChirality=kw["chiral"], useBondTypes=kw["bonds"],
                                                             useFeatures=kw["features"])
            want = np.zeros(kw["size"])
            for k, v in fp.GetNonzeroElements().items():
                want[k] = v
        else:
            fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(m, kw["radius"], nBits=kw["size"],
                                                                useChirality=kw["chiral"], useBondTypes=kw["bonds"],
                                                                useFeatures=kw["features"])
            want = np.zeros(kw["size"])
            DataStructs.ConvertToNumpyArray(fp, want)
        harness.check(same(a, want), "CircularFingerprint differs from RDKit's Morgan fingerprint with the same settings",
                      check="matches RDKit Morgan", expected=want, got=a, priority=harness.MID)
    if kind == "descriptors" and not kw["is_normalized"]:
        m = Chem.MolFromSmiles(canon)
        funcs = dict(Descriptors.descList)
        requested = [n for n in names if n in funcs]  # use_bcut2d only filters the default (empty) list
        # Ipc is computed with avg=True (RDKitDescriptors' documented ipc_avg=True default)
        want = np.array([funcs[n](m, avg=True) if n == "Ipc" else funcs[n](m) for n in requested], dtype=float)
        got = np.asarray(a, dtype=float).reshape(-1)
        harness.check(got.shape == want.shape and (np.allclose(got, want, rtol=1e-6, equal_nan=True)
                                                   or np.allclose(np.sort(got), np.sort(want), rtol=1e-6, equal_nan=True)),
                      "RDKitDescriptors returns values that differ from RDKit's descriptors", check="descriptor values",
                      expected=dict(zip(requested, want.tolist())), got=got, priority=harness.MID)
        if len(set(requested)) > 1 and requested != sorted(requested):
            harness.check(np.allclose(got, want, rtol=1e-6, equal_nan=True),
                          f"RDKitDescriptors(descriptors={names!r}) returns the descriptors in a different order than "
                          "requested", check="descriptor order", expected=dict(zip(requested, want.tolist())), got=got,
                          priority=harness.LOW,
                          why="A user who labels the columns with the list they passed puts every value under the "
                              "wrong name (e.g. a model input called TPSA is really MolWt). The docstring does not "
                              "say the columns are reordered.")
    if kind == "graph":
        m = Chem.MolFromSmiles(canon)
        harness.check(a.num_nodes == m.GetNumAtoms() and a.num_edges == 2 * m.GetNumBonds(),
                      "MolGraphConvFeaturizer graph does not have one node per atom and two edges per bond",
                      check="graph size", expected=(m.GetNumAtoms(), 2 * m.GetNumBonds()),
                      got=(a.num_nodes, a.num_edges))


if __name__ == "__main__":
    harness.run(test_one_input)
