"""How the scripts in chemprop's issues assert the correct result, see biofuzz.asserts.load."""

import re
from textwrap import indent


def atom_features(f):
    return "features", f"af(mol.GetAtomWithIdx({re.search(r'for atom (\d+) ', f['message']).group(1)}))"


COMPARED = """    a, b = getattr(want, name), getattr(got, name)
    assert a.shape == b.shape and np.allclose(a, b, atol=1e-6), f"{name}: expected\\n{a}\\ngot\\n{b}"
"""
REPEATED = "# cuik-molmaker can give another result for the same reactions, so repeat the call. A run can still pass by chance.\nfor _ in range(100):\n"


def molecule_graph(f):
    """The script compares every part of the graph in a loop: assert there."""
    before, _, _ = f["reproducer"].partition("for name in ('V', ")
    return {"script": before + "for name in ('V', 'E', 'edge_index', 'rev_edge_index', 'batch'):\n" + COMPARED, "then": ""}


def reaction_graph(f):
    before, _, _ = f["reproducer"].partition("got = CuikmolmakerCGRFeaturizer(")
    return {"script": before + "featurizer = CuikmolmakerCGRFeaturizer(mode, rxn_mode, keep_h=keep_h, add_h=add_h)\n" + REPEATED
            + "    got = featurizer([r for r, _ in pairs], [p for _, p in pairs])\n"
            + "    for name in ('V', 'E', 'edge_index', 'rev_edge_index', 'batch'):\n" + indent(COMPARED, "    "), "then": "", "tries": 5}


def single_reaction(f):
    before, _, after = f["reproducer"].partition("got = CuikmolmakerCGRFeaturizer(")
    i = re.search(r"^one = dataset\[(\d+)\]", after, re.MULTILINE).group(1)
    dataset = "".join(line + "\n" for line in after.splitlines() if line.startswith(("lazy = ", "dataset = ")))
    return {"script": before + dataset + f"want = plain(tuple(make_mol(s, keep_h, add_h) for s in pairs[{i}]))\n" + REPEATED + f"    got = dataset[{i}].mg\n"
            + "    for name in ('V', 'E', 'edge_index'):\n" + indent(COMPARED, "    "), "then": "", "tries": 5}


def predictions(condition, expected):
    """The script prints the files with the predictions: read them instead."""
    def proof(f):
        before, _, _ = f["reproducer"].rpartition("for f in sorted(")
        return {"script": before, "then": f"""
for file in sorted((work / "run").glob("p*.csv")):
    table = pd.read_csv(file)
    assert {condition}, f"expected {expected} in {{file.name}}, got\\n{{table}}"
"""}
    return proof


PROOFS = {
    "mixed batch: constraints": "\nassert (got - expected).abs().max() < 1e-3, f\"expected {expected.flatten().tolist()}, got {got.flatten().tolist()}\"",
    "mixed batch: bounds": "\nassert got is None or got == bound, f\"expected {bound}, got {got}\"",
    "public names": lambda f: None,  # the import fails by itself
    # loaders
    "loader: balance with missing labels": "\nassert len(positive) == possible and 2 * sum(positive) == possible, f\"expected {possible // 2} of {possible}, got {sum(positive)} of {len(positive)}\"",
    "loader: class balance": "\nassert len(rows) in allowed, f\"expected {allowed} molecules, got {len(rows)}\"",
    "loader: all molecules": "\nassert len(rows) in allowed, f\"expected {allowed} molecules, got {len(rows)}\"",
    # calibrators, uncertainty
    "platt leaves targets unchanged": ("after", "targets.tolist()"),
    "multilabel conformal thresholds with missing targets": ("thresholds", "(float(cal.tin), float(cal.tout))"),
    "regression conformal threshold rank": ("threshold", "cal.qhats.numpy()"),
    # featurizers
    "MultiHotAtomFeaturizer custom choices": atom_features,
    "RIGRAtomFeaturizer custom choices": atom_features,
    "cuik reaction dataset single item": single_reaction,
    **{f"cuik {kind}{part}": proof for kind, proof in (("molecule", molecule_graph), ("reaction", reaction_graph), ("reaction dataset", reaction_graph))
       for part in (" * features: *", " * feature shape", " atom count", " bond count", " molecule index", " edge index", " reverse edges")},
    # train_config
    "finite predictions": predictions('np.isfinite(table.select_dtypes("number")).all(axis=None)', "finite predictions"),
    "probabilities not NaN": predictions('not table.astype(str).apply(lambda column: column.str.contains("nan")).any(axis=None)', "no NaN"),
}
