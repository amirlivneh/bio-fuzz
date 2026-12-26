#!/usr/bin/env python3
"""Fuzz that Biopython objects survive ``pickle`` and ``copy``.

Every parallel run sends its objects through ``pickle``. Each input builds a sequence record, an alignment, an
aligner, a tree, a motif, a substitution matrix or a peptide structure (also after its internal coordinates were
computed), copies it, and compares what both hold.
"""

import copy
import io
import pickle
import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Phylo, motifs
    from Bio.Align import PairwiseAligner, substitution_matrices
    from Bio.PDB import PDBIO
    from Bio.PDB.Structure import Structure
    from Bio.PDB.StructureBuilder import StructureBuilder
    from Bio.Seq import MutableSeq, Seq
    from Bio.SeqFeature import CompoundLocation, SeqFeature, SimpleLocation
    from Bio.SeqRecord import SeqRecord

warnings.filterwarnings("ignore")
WHY = "A parallel run pickles its arguments and results. It stops here, or works with other data."
WAYS = {"pickle": lambda x: pickle.loads(pickle.dumps(x)), "copy": copy.copy, "deepcopy": copy.deepcopy}  # noqa: S301 -- made one step earlier
SOURCE = {"pickle": "pickle.loads(pickle.dumps(item))", "copy": "copy.copy(item)", "deepcopy": "copy.deepcopy(item)"}


def record(p, gen):
    letters = "".join(gen.choice(list("ACGT"), p.int(10, 40)))
    n = len(letters)
    cut = p.int(3, n - 4)
    item = SeqRecord(p.pick([Seq, MutableSeq])(letters), id="r1", name="n1", description="d 1", annotations={"molecule_type": "DNA", "refs": [1, 2]}, letter_annotations={"phred_quality": gen.integers(0, 40, n).tolist()})
    item.features = [SeqFeature(CompoundLocation([SimpleLocation(0, cut - 1, 1), SimpleLocation(cut + 1, n, 1)]), type="CDS", qualifiers={"gene": ["g"]})]
    return item, lambda x: [str(x.seq), x.id, x.name, x.description, x.annotations, dict(x.letter_annotations), [(str(f.location), f.type, dict(f.qualifiers)) for f in x.features], str(x.features[0].extract(x.seq))]


def alignment(p, gen):
    a, b = ("".join(gen.choice(list("ACGT"), p.int(8, 20))) for _ in range(2))
    aligner = PairwiseAligner(open_gap_score=-2, extend_gap_score=-0.5, mismatch_score=-1)
    return aligner.align(a, b)[0], lambda x: [np.asarray(x.coordinates).tolist(), str(x.target), str(x.query), x.score, str(x)]


def aligner(p, gen):
    item = PairwiseAligner(mode=p.pick(["global", "local"]), open_gap_score=-float(p.int(1, 9)), extend_gap_score=-0.5)
    if p.bool():
        item.substitution_matrix = substitution_matrices.load(p.pick(["BLOSUM62", "PAM250"]))
    else:
        item.match_score, item.mismatch_score = 2.0, -float(p.int(1, 4))
    a, b = ("".join(gen.choice(list("ACDEFGHIKL"), 15)) for _ in range(2))
    return item, lambda x: [x.mode, x.open_gap_score, x.score(a, b), str(x.align(a, b)[0])]


def tree(p, gen):
    text = "a"
    for i in range(p.int(2, 6)):
        text = f"({text}:{p.int(1, 9)},t{i}:{p.int(1, 9)})n{i}"
    return Phylo.read(io.StringIO(text + ";"), "newick"), lambda x: [x.format("newick"), x.total_branch_length(), [str(c) for c in x.find_clades()]]


def motif(p, gen):
    item = motifs.create([Seq("".join(gen.choice(list("ACGT"), 6))) for _ in range(p.int(3, 8))])
    item.pseudocounts = 0.5
    return item, lambda x: [str(x.consensus), {k: list(v) for k, v in x.counts.items()}, {k: list(v) for k, v in x.pssm.items()}, x.format("jaspar")]


def matrix(p, gen):
    item = substitution_matrices.load(p.pick(["BLOSUM62", "PAM250", "NUC.4.4"]))
    return item, lambda x: [x.alphabet, np.asarray(x).tolist(), float(x["A", "A"])]


def peptide(p, gen):
    """A chain of alanines with ideal geometry, and its atoms."""
    builder = StructureBuilder()
    builder.init_structure("s")
    builder.init_model(0)
    builder.init_chain("A")
    builder.init_seg("")
    place = np.zeros(3)
    for i in range(1, p.int(3, 5) + 1):
        builder.init_residue("ALA", " ", i, " ")
        for name, step in (("N", (1.33, 0.2, 0.0)), ("CA", (1.0, 1.05, 0.2)), ("C", (1.2, -0.9, 0.3)), ("O", (0.3, -1.2, 0.2)), ("CB", (-1.2, 1.5, 1.0))):
            spot = place + np.array(step) + gen.normal(size=3) * 0.02
            builder.init_atom(name, spot.astype("f"), 10.0, 1.0, " ", f" {name:<3}", serial_number=None, element=name[0])
            if name in ("N", "CA", "C"):
                place = spot
    item = builder.get_structure()
    if p.bool():
        item.atom_to_internal_coordinates()
        harness.feature("structure", "internal coordinates")
        harness.note("before the copy", "structure.atom_to_internal_coordinates()")
    return item, lambda x: [[(a.get_full_id(), np.round(a.coord, 3).tolist(), a.element) for a in x.get_atoms()], len(list(x.get_residues()))]


KINDS = [record, alignment, aligner, tree, motif, matrix, peptide, peptide]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    build = p.pick(KINDS)
    way = p.pick(list(WAYS))
    item, content = build(p, np.random.default_rng(p.int(0, 65535)))
    harness.feature("copy", build.__name__, way)
    inside = isinstance(item, Structure) and item[0]["A"].internal_coord is not None
    if inside and p.bool():
        item, content = list(item.get_residues())[1], lambda x: [(a.name, np.round(a.coord, 3).tolist()) for a in x.get_atoms()]
        harness.feature("copy", "residue", way)
    if inside:
        harness.code(f"text = \"\"\"\\\n{pdb(item)}\"\"\"  # a short peptide", "structure = PDBParser(QUIET=True).get_structure('s', io.StringIO(text))", "structure.atom_to_internal_coordinates()",
                     "item = structure" if isinstance(item, Structure) else "item = list(structure.get_residues())[1]", f"other = {SOURCE[way]}", imports=["import copy", "import io", "import pickle", "from Bio.PDB import PDBParser"])
    else:
        harness.note("object", content(item))
        harness.note("copy", SOURCE[way])
    want = content(item)
    name = "structure with internal coordinates" if inside else build.__name__
    try:
        found = content(WAYS[way](item))
    except (AttributeError, KeyError, TypeError, IndexError, RecursionError) as e:
        found = f"{type(e).__name__}: {str(e)[:80]}" if not isinstance(e, KeyError) else "KeyError"
    harness.check(want == found, f"{way} fails or changes the object ({name})", check=f"copies: {way} of {name}", expected=want, got=found, why=WHY, priority=harness.MID)


def pdb(item) -> str:
    """The whole structure as the text of a PDB file."""
    while item.get_parent() is not None:
        item = item.get_parent()
    writer, out = PDBIO(), io.StringIO()
    writer.set_structure(item)
    writer.save(out)
    return out.getvalue()


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(KINDS), per=15))
