"""How the scripts in PyMedPhys's issues assert the correct result, see biofuzz.asserts.load."""

from biofuzz.asserts import printed

PROOFS = {
    # The joined outlines are rounded to 0.1 mm, so the script allows half of the area that the holes add.
    "merge_contours: area": lambda f: f"""
area = {printed(f)[0]}
expected = {float(f['expected']):.2f}  # mm2 within the given outlines
assert abs(area - expected) < {abs(float(f['got']) - float(f['expected'])) / 2:.2f}, f"expected {{expected}} mm2, got {{area}}"
""",
    # The search is a numerical one, so the script allows the 3% that the check allows.
    "parameterise_insert: width": lambda f: f"""
width = electronfactors.parameterise_insert(x, y)[0]
expected = {float(f['expected']):.4f}  # twice the radius of the largest circle within the insert
assert abs(width - expected) <= 0.03 * expected, f"expected {{expected}}, got {{width}}"
""",
}
