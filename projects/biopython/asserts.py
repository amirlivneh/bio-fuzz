"""How the scripts in Biopython's issues assert the correct result, see biofuzz.asserts.load."""

import ast
import re

from biofuzz.asserts import KEEP, printed


def last_call(name):
    """The value of the last printed call."""
    return lambda f: (name, printed(f)[0])


def cuts(f):
    return "cuts", f"sorted(set({printed(f)[0]}))"


def counted_write(f):
    """Align.write returns the number of alignments: keep its result."""
    script = f["reproducer"]
    start = script.index("Align.write(")
    end = script.index("\n", start)
    return {"script": script[:start] + "count = " + script[start:end] + "\n", "then": ("count", "count")}


def ring(f):
    enzyme = re.search(r"print\((Restriction\.\w+)\.search", f["reproducer"]).group(1)
    return f"""
fragments = [str(f) for f in {enzyme}.catalyse(seq, linear=False)]
ring = "".join(fragments)
assert len(ring) == len(seq) and ring in str(seq + seq), f"expected fragments that join to the {{len(seq)}} letters of the ring, got {{fragments}}"
"""


def drawn(f):
    return f"""
drawn = e.elucidate()
start = drawn.replace("^", "").replace("_", "").index(e.site)
cuts = (drawn.replace("_", "").index("^") - start, drawn.replace("^", "").index("_") - start)
assert cuts == {f["expected"]}, f"expected cuts {f["expected"]} letters after the start of the site, got {{cuts}} from {{drawn}}"
"""


def alignment_found(f):
    return f"""
alignments = {printed(f)[0]}
assert alignments, "expected an alignment, got an empty list"
"""


def six_frames(f):
    text = re.findall(r"six_frame_translations\((.+?)\)\)", f["reproducer"])[-1]
    return "counts", f"six_frame_translations({text}).splitlines()[0]"


def fogsaa(f):
    args = re.search(r"aligner\.align\((.*)\)", f["reproducer"]).group(1)
    return "score", f"aligner.score({args})", "aligner.mode = 'fogsaa'"


def swapped(f):
    call = re.search(r"new = calculate_dn_ds\(alignment(.*)\)", f["reproducer"]).group(1)
    return f"""
swapped = calculate_dn_ds(Alignment([Seq(b), Seq(a)], alignment.coordinates){call})
assert np.allclose(swapped, new, rtol=0, atol=1e-6), f"expected the same dN and dS for (b, a) as for (a, b), {{new}}, got {{swapped}}"
"""


def anisotropic(f):
    return f"""
found = {{}}
for atom in structure.get_atoms():
    factors = atom.get_anisou()
    found[int(atom.serial_number)] = None if factors is None else [round(float(x), 4) for x in factors]
expected = {f["expected"]}
assert found == expected, f"expected {{expected}}, got {{found}}"
"""


def bcif(f):
    return """
import numpy as np
for want, atom in zip(structure.get_atoms(), back.get_atoms()):
    assert np.allclose(atom.coord, want.coord, rtol=0, atol=0.002), f"expected {want.coord}, got {atom.coord}"
"""



def cdao(f):
    want = sorted([list(names), length] for names, length in ast.literal_eval(f["expected"]))
    if any(len(names) != 1 or length is None for names, length in want):
        return None
    return f"""
lengths = {{tip.name: tip.branch_length for tip in back.get_terminals()}}
assert lengths == { {names[0]: length for names, length in want} }, f"expected {[length for _, length in want]}, got {{lengths}}"
"""


def with_site_size(f):
    from Bio import Restriction

    names = list(ast.literal_eval(f["expected"]))  # the site size is the one of the enzymes that are expected
    if not names:
        return None
    return "found", f"{{str(e): cuts for e, cuts in analysis.with_site_size({getattr(Restriction, names[0]).size}).items()}}"


def report_names(f):
    style = re.search(r"analysis\.print_as\((.*)\)", f["reproducer"]).group(1)
    if "print_that(None" not in f["reproducer"]:
        return None
    script = f["reproducer"][:f["reproducer"].index("analysis.print_as(")]
    return {"script": script, "then": f"""
import contextlib
import io
analysis.print_as({style})
report = io.StringIO()
with contextlib.redirect_stdout(report):
    analysis.print_that()
assert {f["expected"]} in report.getvalue(), f"expected the enzyme {f["expected"].strip(chr(39))} in the report, got {{report.getvalue()}}"
"""}


def printed_words(f):
    line, row = (0, 0) if "first line" in f["summary"] else (2, 1)
    return f"""
words = [word for word in str(alignments[0]).splitlines()[{line}].split() if set(word) != {{"-"}}]
end = alignments[0].coordinates[{row}][-1]
aligned = list(alignments[0].sequences[{row}][end - len(words):end])
assert words == aligned, f"expected the words {{aligned}}, which end the aligned part, got {{words}}"
"""


def predicted_noe(f):
    line = printed(f)[0]
    fields, shift = ast.literal_eval(f["expected"])
    return f"""
fields = {line}.split()
shift = float(fields.pop(peaks.datalabels.split().index("15N2.P") + 1))
assert fields == {fields} and abs(shift - {shift}) < 1e-6, f"expected {fields} and a mean shift of {shift}, got {{fields}} and {{shift}}"
"""


def phyloxml_names(f):
    want = ast.literal_eval(f["expected"])
    return {"script": f"""from Bio.Phylo import PhyloXML
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

record = SeqRecord(Seq("ACGT"), id={want[0]!r}, name={want[1]!r})
back = PhyloXML.Sequence.from_seqrecord(record).to_seqrecord()
""", "then": ("names", "[back.id, back.name]")}


PROOFS = {
    "parsimony: changed arguments": "\nassert got == expected, got\n",
    "duplex strands: *": '\nassert abs(found - expected) < 0.3, f"expected {expected}, got {found}"\n',
    "tree methods: consensus": '\nassert found == expected, f"expected {expected}, got {found}"\n',
    "tree methods: upgma": '\nassert np.allclose(found, expected, atol=1e-3), f"expected {expected}, got {found}"\n',
    "dn ds fit: ML": '\nratios = [expected[0] / expected[1], found[0] / found[1]]\nassert np.allclose(found, expected, rtol=0.15) and np.isclose(*ratios[::-1], rtol=0.15), f"expected {expected}, got {found}"\n',
    "paml models: *": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "hhsuite profiles: *": lambda f: None if "Error" in str(f["got"]) else "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "search outputs: *": lambda f: None if "Error" in str(f["got"]) else "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "insdc headers: *": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "chain names: *": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "uniprot pairs: *": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "chain files: *": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "archive files: *": lambda f: None if "Error" in str(f["got"]) else "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "blast tables: *": lambda f: None if "Error" in str(f["got"]) or "Exception" in str(f["got"]) else "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "tool layouts: *": lambda f: None if "Error" in str(f["got"]) else f"\nexpected = {f['expected']!r}\nassert rows == expected, f\"expected {{expected}}, got {{rows}}\"\n",
    "tree names: taxon labels": "\nquotes = line.count(chr(39))\nassert quotes >= 2, f\"expected quotes around the names, got {line}\"",
    "tree names: nexus with spaces": "\nexpected = sorted(tip.name for tip in tree.get_terminals())\nassert names == expected, f\"expected {expected}, got {names}\"",
    "copies: pickle of structure with internal coordinates": {"fails": "AttributeError"},
    "copies: deepcopy of structure with internal coordinates": {"fails": "KeyError"},
    # alignment_ops
    **{name: lambda f: f"\nassert part == {f['expected']}, f\"expected {f['expected']}, got {{part!r}}\"\n" for name in ("lists: *", "reverse strand: *")},
    "words: printed words": printed_words,
    "nmr: predictNOE": predicted_noe,
    "coding: gap columns": last_call("columns"),
    "text: search": lambda f: ("found", f"[list(hit) for hit in {printed(f)[0]}]"),
    "column slice equals row slices": ("rows", "[str(part[i]) for i in range(len(part))]"),
    "no ids kept after reading Mauve": lambda f: ("ids", printed(f)[0], f"back = {printed(f, -2)[0]}"),  # this read leaves the ids
    "overhang length from the cuts": ("length", "e.ovhg"),
    "phyloxml: seqrecord names": phyloxml_names,
    **{f"symmetry copy: {name} moves the atoms back": '\nassert distance <= allowed, f"expected atoms that land on the chain, got a distance of {distance:.2f} Angstrom at a reported RMSD of {sup.get_rms():.3f}"\n'
       for name in ("QCPSuperimposer", "SVDSuperimposer")},
    "snapgene: letters of a feature *": lambda f: f'\nassert letters == {f["expected"]}, f"expected {{{f["expected"]}!r}}, got {{letters!r}}"\n',
    "twobit: part*": lambda f: f'\nassert part == {f["expected"]}, f"expected {{{f["expected"]}!r}}, got {{part!r}}"\n',
    "csv: sample of each plate": """
expected = [line.split(",")[1] for line in text.splitlines() if line.startswith("Strain Name")]
assert samples == expected, f"expected the strains {expected}, got {samples}"
""",
    "csv: lost fields": '\nassert not missing, f"expected all fields of the file, got a plate without {missing}"\n',
    "kcluster error is set": '\nassert error < 1e300, f"expected the sum of the distances to the centers, got {error}"\n',
    "cut positions valid": lambda f: f"""
cuts = {printed(f, 0)[0]}
assert all(0 < cut <= len(seq) for cut in cuts), f"expected positions from 1 to {{len(seq)}}, got {{cuts}}"
""",
    "midpoint root": ("distance", "max(tree.distance(tip) for tip in tree.get_terminals())", "tree = trees[0]\ntree.root_at_midpoint()"),
    "flexibility window count": ("windows", "len(x.flexibility())"),
    "six frames letter counts": six_frames,
    "charge at pI is zero": """
charge = x.charge_at_pH(x.isoelectric_point())
assert abs(charge) < 0.05, f"expected 0, got {charge}"
""",
    "elucidate draws the cuts": drawn,
    "cuts from the site on both strands (*)": cuts,
    "compatible_end uses the batch": """
ends = e.compatible_end(batch)
assert set(ends) <= set(batch), f"expected only enzymes of {batch}, got {ends}"
""",
    "circular fragments rebuild the ring": ring,
    "global* finds an alignment": alignment_found,
    "local* finds an alignment": alignment_found,
    "pairwise: no alignment": alignment_found,
    "score: fogsaa equals global": fogsaa,
    "coordinates inside the sequences": """
for row, sequence in zip(alignments[0].coordinates, alignments[0].sequences):
    assert max(row) <= len(sequence), f"expected positions up to {len(sequence)}, got {row.tolist()}"
""",
    "*: write returns the count": counted_write,
    "strand: columns": ("rows", "[str(columns[0]), str(columns[1])]"),
    "matrix: column range": lambda f: f"""
columns = m[:, slice({printed(f)[-1].rpartition("slice(")[2]}
assert isinstance(columns, type(m)) and columns.length == {f["expected"]}, f"expected a matrix with {f["expected"]} columns, got {{columns!r}}"
""",
    "inherit letter_annotations": ("kept", "dict(out.letter_annotations)"),
    "words: printed with a matrix": """
text = alignments[0].format("", scoring=aligner)
assert text, "expected the printed alignment"
""",
    "dnds: symmetric (*)": swapped,
    "dnds: sign (*)": """
assert min(new) >= 0, f"expected dN and dS of 0 or more, got {new}"
""",
    "igraph: partial edge property": ("marks", "[list(x) for x in zip(graph.es['tag'], graph.es['mark'])]"),
    "networkx: weights": ("weights", "sorted(d['weight'] for _, _, d in graph.edges(data=True))"),
    "reroot: total length kept": ("length", "tree.total_branch_length()"),
    "cdao: tree kept": cdao,
    "mmcif: anisotropic records": anisotropic,
    "mmcif: serial numbers": """
numbers = [atom.serial_number for atom in structure.get_atoms()]
assert all(isinstance(n, int) for n in numbers), f"expected whole numbers, got {numbers}"
""",
    "bcif: coordinates": bcif,
    "annot: organism": ("found", "[annotations['organism'], annotations['taxonomy']]", "annotations = SeqIO.read(io.StringIO(text), 'genbank').annotations"),
    "qual: convert line width": lambda f: ("text", "open('out.txt').read()", printed(f, 0)[0]),
    "ace: WA tags": ("programs", "[tag.program for tag in record.wa]"),
    "digest: with_site_size": with_site_size,
    "digest: report names": report_names,
    "nmr: replace_entry": lambda f: ("fields", f"{printed(f)[0]}.split()"),
    "goa: records by protein": ("groups", "[[group[0]['DB_Object_ID'], len(group)] for group in GOA.gafbyproteiniterator(open('fuzz.gaf'))]"),
    "other ids after *": lambda f: f"\nassert found is {f['expected']}, f\"expected {f['expected']}, got {{found}}\"\n",
    "vectors: m2rotaxis of a half turn": """
assert np.allclose(m, again, atol=1e-4), f"expected the rotation {m.round(3).tolist()}, got {again.round(3).tolist()}"
""",
    "vectors: rotmat is a rotation (opposite vectors)": """
assert abs(size - 1) < 1e-6, f"expected a determinant of 1, got {size}"
""",
    "mapall: *": lambda f: {"fails": "ValueError"} if "ValueError" in f["got"] else ("found", "found"),
    "strictly_equals: other *": lambda f: "\nassert not found, f'expected False, got {found}'\n",
    # options
    "nexus tree: comments written": "\nassert '[&c=1]' in written, f'expected the comments of the nodes, got {written}'\n",
    "score distribution of a motif": {"fails": "AttributeError"},
    # These need a database or a program that the harness stands in for.
    "jaspar: *": KEEP,
    "scop database: *": KEEP,
    "paml run: *": KEEP,
    # The answers come from the harness's stand-in for a server.
    "uniprot: *": KEEP,
    "pdb: *": KEEP,
    "entrez: *": KEEP,
    "blast: polling ends": KEEP,
    # settings
    "motif search: short piece": {"fails": "ValueError"},
}
