"""How the scripts in Biotite's issues assert the correct result, see biofuzz.asserts.load."""

import ast
import re

from biofuzz.asserts import KEEP, shown


def star_at_a_gap(f):
    columns = ast.literal_eval(re.search(r"\[.*\]", shown(f, "expected")).group(0))
    return f"""
texts = [text.get_text() for text in ax.texts]  # two symbols for each column
symbols = [tuple(texts[2 * column : 2 * column + 2]) for column in {columns}]
assert all("*" not in pair for pair in symbols), f"expected no star at a gap in columns {columns}, got {{symbols}}"
"""


def dendrogram_limits(f):
    side = re.search(r"orientation='(\w+)'", f["reproducer"]).group(1)
    return "limits", f"tuple(float(x) for x in ax.get_{'x' if side in ('left', 'right') else 'y'}lim())"


def grouping(f):
    script = "\n".join(line for line in f["reproducer"].splitlines() if not line.startswith("uniprot.search("))
    return {"script": script, "then": """
assert "(" in str(query), f"expected the parentheses of the query in its text, got {str(query)!r}"
"""}


PROOFS = {
    # interfaces: the checks need PyMOL's scene
    "pymol: where": ("out", "out"),
    "pymol: *": KEEP,
    # plots
    "alignment: star at a gap": star_at_a_gap,
    "dendrogram: limits": dendrogram_limits,
    # seq
    "printed start codons": ("marked", 'sorted(re.findall(r"([ACGT]{3}) \\S i", str(table)))', "import re"),
    "start codons": ("starts", "sorted(table.start_codons())"),
    "annotation: repr": """
try:
    rebuilt = eval(repr(a), vars(seq))
except (NameError, SyntaxError) as error:
    rebuilt = error
assert rebuilt == a, f"expected code that builds the same annotation, got {a!r} ({rebuilt!r})"
""",
    # pdbx
    "round trip: residue number -1": """
back = pdbx.get_structure(pdbx.CIFFile.read("out.cif"), model=1)
assert back.res_id.tolist() == atoms.res_id.tolist(), f"expected residue numbers {atoms.res_id.tolist()}, got {back.res_id.tolist()}"
""",
    # applications and databases: most need a program or a server
    "version: *": KEEP,
    "uniprot query: grouping lost": grouping,
}
