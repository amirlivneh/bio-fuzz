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


def written_and_read(read, value):
    """The content of a file after it is written and read again."""
    return f"""
import io

buffer = io.StringIO()
file.write(buffer)
again = {read.format("io.StringIO(buffer.getvalue())")}
expected, got = {value.format("file")}, {value.format("again")}
assert got == expected, f"expected {{expected}}, got {{got}}"
"""


def genbank_delete(f):
    i = re.search(r"^del file\[(\d+)\]", f["reproducer"], re.MULTILINE).group(1)
    return f"""
expected = fields[:{i}] + fields[{i} + 1 :]
left = [file[i] for i in range(len(file))]
assert left == expected, f"expected {{expected}}, got {{left}}"
"""


def gff_record(condition, expected):
    """The script puts record number i in its own place."""
    def proof(f):
        i = re.search(r"^file\[(\d+)\] = record", f["reproducer"], re.MULTILINE).group(1)
        return f"""
try:
    again = file[{i}]
except Exception as error:
    again = error
assert {condition}, f"expected {expected}, got {{again!r}}"
"""
    return proof


def accepted_model(f):
    return f"""
try:
    pdbx.get_structure(file, model={f["got"]})
except ValueError:
    pass
else:
    assert False, "expected a ValueError for model {f["got"]}, got a structure"
"""


FASTQ = "[(name, sequence, scores.tolist()) for name, (sequence, scores) in {}.items()]"
GFF_FIELDS = ["seqid", "source", "type", "start", "end", "strand", "phase", "attributes"]

PROOFS = {
    "alignment: array colors": "\nassert np.allclose(got, expected, atol=1e-3), f\"expected {expected}, got {got}\"\n",
    "mmseqs program: *": lambda f: None if "Error" in str(f["got"]) else "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "dcd boxes: *": "\nassert np.allclose(found, expected, atol=0.11), f\"expected {expected}, got {found}\"\n",
    "gff layouts: *": lambda f: None if "Error" in str(f["got"]) else f"\nexpected = {f['expected']!r}\nassert features == expected, f\"expected {{expected}}, got {{features}}\"\n",
    "large structures: *": '\nassert np.allclose(result, expected, rtol=3e-3), f"expected {expected}, got {result}"\n',
    # large_files
    "large file: pdb bond numbers": "\nassert not unknown, f\"bonds of atoms that are not in the file: {unknown[:5]}\"",
    # seq_files
    "FASTA records round trip": written_and_read("fasta.FastaFile.read({})", "list({}.items())"),
    "FASTQ records round trip": written_and_read("fastq.FastqFile.read({}, offset=33)", FASTQ),
    "GenBank fields round trip": written_and_read("gb.GenBankFile.read({})", "[{0}[i] for i in range(len({0}))]"),
    "GFF3 records round trip": written_and_read("gff.GFFFile.read({})", "list({})"),
    "ClustalW alignments round trip": ("rows", "again.get_gapped_sequences()", """import io
buffer = io.StringIO()
new.write(buffer)
again = clustal.get_alignment(clustal.ClustalFile.read(io.StringIO(buffer.getvalue())))"""),
    "FASTA delete": ("records", "[list(record) for record in file.items()]"),
    "GenBank delete": genbank_delete,
    "GFF3 record can be read again": gff_record("not isinstance(again, Exception)", "{record}"),
    "GFF3 record replaced by itself": gff_record(
        f"all(str(getattr(again, k)).strip() == str(getattr(record, k)).strip() for k in {GFF_FIELDS})", "{record}"),
    # struct_extras
    "cif fields: model accepted": accepted_model,
    "stacks: repeat type": """
try:
    struc.repeat(stack.coord, stack.coord[None])  # an array of coordinates is no structure
except TypeError:
    pass
""",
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
