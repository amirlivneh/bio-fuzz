"""How the scripts in scikit-bio's issues assert the correct result, see biofuzz.asserts.load."""

import re


def path_count(f):
    most = re.search(r"max_paths=(\d+)\)", f["reproducer"]).group(1)
    return f"""
assert len(result.paths) <= {most}, f"expected at most {most} paths, got {{len(result.paths)}}"
"""


PROOFS = {
    "lladser_pe: seed": """
assert first == second, f"expected the same estimate twice, got {first} and {second}"
""",
    "pair_align: max_paths": path_count,
    # Bounds and their "fuzzy" flags of each feature, in the order that the check uses.
    "reverse complement: intervals": ("features", """sorted(
    [f.metadata["gene"], sorted([a, b, bool(x), bool(y)] for (a, b), (x, y) in zip(f.bounds, f.fuzzy))]
    for f in back.interval_metadata.query()
)"""),
}
