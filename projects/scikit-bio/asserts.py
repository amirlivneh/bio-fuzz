"""How the scripts in scikit-bio's issues assert the correct result, see biofuzz.asserts.load."""

import re


def path_count(f):
    most = re.search(r"max_paths=(\d+)\)", f["reproducer"]).group(1)
    return f"""
assert len(result.paths) <= {most}, f"expected at most {most} paths, got {{len(result.paths)}}"
"""


def blast_column(name):
    """The column of the table as text, or the error of the reader"""
    return lambda f: {"fails": "ValueError|.*BLAST7FormatError"} if "Error: " in str(f["got"]) else ("column", f"[str(x) for x in table[{name!r}]]")


PROOFS = {
    "array libraries: dask": {"fails": "AttributeError"},
    "array libraries: pcoa by share of variance": {"fails": "TypeError"},
    "array libraries: *": "\nassert np.allclose(found, expected, rtol=0.03, atol=0.03, equal_nan=True), \"the result differs from the result with NumPy\"\n",
    "deep sample: *": "\nassert same, (expected, got)\n",
    "*: biplot scores": '\nassert np.allclose(found, expected, atol=1e-3), f"expected {expected}, got {found}"\n',
    "vegan results: *": '\nassert np.allclose(found, expected, rtol=1e-3, atol=1e-6), f"expected {expected}, got {found}"\n',
    "gff layouts: *": lambda f: None if "Error" in str(f["got"]) else f"\nexpected = {f['expected']!r}\nassert features == expected, f\"expected {{expected}}, got {{features}}\"\n",
    "sample order: *": '\nassert np.allclose(found, expected, rtol=1e-3, atol=1e-4, equal_nan=True), f"expected {expected}, got {found}"\n',
    "copies: pickle, after a write": {"fails": "AttributeError"},
    "copies: pickle, with features": {"fails": "TypeError"},
    "input: sparse AnnData": {"fails": "TypeError"},
    "table_output: pcoa_biplot": {"fails": "AttributeError"},
    "table_output: permdisp": {"fails": "AttributeError"},
    "blast columns: BTOP": blast_column("btop"),
    "blast columns: title": blast_column("stitle"),
    "lladser_pe: seed": """
assert first == second, f"expected the same estimate twice, got {first} and {second}"
""",
    "pair_align: max_paths": path_count,
    # Bounds and their "fuzzy" flags of each feature, in the order that the check uses.
    "reverse complement: intervals": ("features", """sorted(
    [f.metadata["gene"], sorted([a, b, bool(x), bool(y)] for (a, b), (x, y) in zip(f.bounds, f.fuzzy))]
    for f in back.interval_metadata.query()
)"""),
    # measures
    "matrix equality: diagonal": '\nassert not found, "expected unequal matrices, because their diagonals differ"\n',
}
