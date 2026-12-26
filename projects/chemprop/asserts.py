"""How the scripts in chemprop's issues assert the correct result, see biofuzz.asserts.load."""

import re


def atom_features(f):
    return "features", f"af(mol.GetAtomWithIdx({re.search(r'for atom (\d+) ', f['message']).group(1)}))"


def reaction_features(f):
    """The script compares every part of the graph in a loop: assert there."""
    before, _, _ = f["reproducer"].rpartition("    print(name, 'same' if ")
    return {"script": before + '''    assert a.shape == b.shape and np.allclose(a, b), f"{name}: expected\\n{a}\\ngot\\n{b}"\n''', "then": ""}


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
    # calibrators, uncertainty
    "platt leaves targets unchanged": ("after", "targets.tolist()"),
    "multilabel conformal thresholds with missing targets": ("thresholds", "(float(cal.tin), float(cal.tout))"),
    "regression conformal threshold rank": ("threshold", "cal.qhats.numpy()"),
    # featurizers
    "MultiHotAtomFeaturizer custom choices": atom_features,
    "RIGRAtomFeaturizer custom choices": atom_features,
    "cuik reaction* features: *": reaction_features,
    # train_config
    "finite predictions": predictions('np.isfinite(table.select_dtypes("number")).all(axis=None)', "finite predictions"),
    "probabilities not NaN": predictions('not table.astype(str).apply(lambda column: column.str.contains("nan")).any(axis=None)', "no NaN"),
}
