#!/usr/bin/env python3
"""Fuzz settings of Biopython functions that no other target changes.

1. ``motif``: a motif search in pieces of any size finds the same sites as a plain scan, also in a sequence
   as long as the motif.
2. ``rates``: with any codon table, synonymous changes give dN = 0 and the other changes give dS = 0 (NG86).
3. ``codons``: ``CodonSeq.translate`` with another codon table and reading positions gives the protein of these codons.
4. ``sets``: the sets block of a Nexus file names the same columns after columns were left out.
5. ``frame``: ``coord_space`` moves three points into the frame that its documentation describes, and back.
6. ``trees``: ``Phylo.convert`` with arguments for the parser keeps the support values in comments.
7. ``tables``: ``SearchIO.convert`` between tables with chosen columns keeps the values.
8. ``suppliers``: a restriction batch of a supplier holds exactly the enzymes that the supplier sells.
"""

import io
import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Align, Phylo, SearchIO, motifs
    from Bio.Align.analysis import calculate_dn_ds
    from Bio.codonalign.codonseq import CodonSeq
    from Bio.Data import CodonTable
    from Bio.Nexus import Nexus
    from Bio.PDB.vectors import coord_space
    from Bio.Restriction import AllEnzymes, RestrictionBatch
    from Bio.Seq import Seq

warnings.filterwarnings("ignore")
WHY = "The caller chose this setting, so the result must follow it."
TABLES = [1, 2, 3, 5, 11]


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def dna(gen, n) -> str:
    return "".join(gen.choice(list("ACGT"), n))


def mode_motif(p, gen):
    width = p.int(4, 10)
    core = dna(gen, width)
    sites = ["".join(c if gen.random() < 0.8 else dna(gen, 1) for c in core) for _ in range(p.int(3, 8))]
    text = core if p.int(0, 5) == 0 else dna(gen, p.int(width, 80)) + core + dna(gen, p.int(0, 30))
    chunk, limit = p.pick([10**6, 10**6, p.int(width, 60)]), p.pick([0.0, 1.0, 3.0])
    harness.code(f"motif = motifs.create([Seq(s) for s in {sites!r}])", "scores = motif.counts.normalize(0.5).log_odds()", f"found = [int(place) for place, _ in scores.search({text!r}, threshold={limit}, both=False, chunksize={chunk})]", "print(found)", imports=["from Bio import motifs", "from Bio.Seq import Seq"])
    scores = motifs.create([Seq(s) for s in sites]).counts.normalize(0.5).log_odds()
    plain = [sum(float(scores[c][i]) for i, c in enumerate(text[k:k + width])) for k in range(len(text) - width + 1)]
    if any(abs(s - limit) < 1e-4 for s in plain):  # rounding decides
        return
    want = [k for k, s in enumerate(plain) if s >= limit]
    try:
        found = [int(place) for place, _ in scores.search(text, threshold=limit, both=False, chunksize=chunk)]
    except ValueError as error:  # one bug with two messages: the last piece is as short as the motif, or shorter
        harness.check(False, "A motif search fails when the last piece of the sequence is no longer than the motif", check="motif search: short piece", expected=want, got=repr(error), why="Scoring one site that is as long as the motif is a common use, and it fails with the default settings.")
    harness.check(found == want, "A motif search finds other sites than a plain scan", check="motif search: pieces", expected=want, got=found, why=WHY, priority=harness.HIGH)


def mode_rates(p, gen):
    number, same = p.pick(TABLES), p.bool()
    table = CodonTable.unambiguous_dna_by_id[number].forward_table
    codons = sorted(table)
    first = [codons[int(i)] for i in gen.integers(0, len(codons), p.int(30, 80))]
    second = list(first)
    for i in gen.choice(len(first), p.int(2, 6), replace=False):
        options = [c for c in codons if sum(a != b for a, b in zip(c, first[i])) == 1 and (table[c] == table[first[i]]) == same]
        if options:
            second[i] = options[int(gen.integers(len(options)))]
    if first == second:
        return
    a, b = "".join(first), "".join(second)
    harness.code(f"alignment = Align.Alignment([Seq({a!r}), Seq({b!r})], np.array([[0, {len(a)}], [0, {len(a)}]]))", f"dn, ds = calculate_dn_ds(alignment, method='NG86', codon_table=CodonTable.unambiguous_dna_by_id[{number}])", f"found = float({'dn' if same else 'ds'})", "print(found)", imports=["import numpy as np", "from Bio import Align", "from Bio.Align.analysis import calculate_dn_ds", "from Bio.Data import CodonTable", "from Bio.Seq import Seq"])
    dn, ds = calculate_dn_ds(Align.Alignment([Seq(a), Seq(b)], np.array([[0, len(a)], [0, len(a)]])), method="NG86", codon_table=CodonTable.unambiguous_dna_by_id[number])
    found = float(dn if same else ds)
    harness.check(abs(found) < 1e-9 and (ds if same else dn) > 0, f"{'Synonymous' if same else 'Nonsynonymous'} changes count as the other kind with codon table {number}", check="dn ds: codon table", expected=0.0, got=found, why=WHY)


def mode_codons(p, gen):
    number = p.pick(TABLES)
    table = CodonTable.unambiguous_dna_by_id[number]
    text = dna(gen, 3 * p.int(3, 15))
    places = sorted({3 * int(i) for i in gen.integers(0, len(text) // 3, p.int(2, 12))}) if p.bool() else list(range(0, len(text), 3))
    harness.code(f"found = CodonSeq({text!r}).translate(codon_table=CodonTable.unambiguous_dna_by_id[{number}], rf_table={places})", "print(found)", imports=["from Bio.codonalign.codonseq import CodonSeq", "from Bio.Data import CodonTable"])
    want = "".join("*" if text[i:i + 3] in table.stop_codons else table.forward_table[text[i:i + 3]] for i in places)
    found = CodonSeq(text).translate(codon_table=table, rf_table=places)
    harness.check(str(found) == want, "CodonSeq.translate gives another protein than the codon table", check="codonseq: codon table", expected=want, got=str(found), why=WHY)


def columns(text: str) -> list[int]:
    out = []
    for part in text.split():
        span, _, step = part.partition("\\")
        a, _, b = span.partition("-")
        out += range(int(a), int(b or a) + 1, int(step or 1))
    return out


def mode_sets(p, gen):
    width = 3 * p.int(4, 10)
    a, b = sorted(int(x) for x in gen.choice(np.arange(1, width + 1), 2, replace=False))
    step = p.pick([1, 2, 3])
    rows = "\n".join(f"{name} {dna(gen, width)}" for name in ("one", "two", "three"))
    text = f"#NEXUS\nbegin data; dimensions ntax=3 nchar={width}; format datatype=dna gap=-; matrix\n{rows}\n;end;\nbegin sets; charset part = {a}-{b}" + (f"\\{step}" if step > 1 else "") + "; end;\n"
    skip = sorted({int(x) for x in gen.integers(0, width, p.int(0, 5))})
    harness.code(f"nexus = Nexus.Nexus({text!r})", f"found = nexus.append_sets(exclude={skip})", "print(found)", imports=["from Bio.Nexus import Nexus"])
    block = Nexus.Nexus(text).append_sets(exclude=skip)
    kept = [c for c in range(width) if c not in skip]
    want = [kept.index(c - 1) + 1 for c in range(a, b + 1, step) if c - 1 in kept]
    line = next((x for x in block.split(";\n") if x.startswith("charset part = ")), "charset part = ")
    found = columns(line.split("= ")[1])
    harness.check(sorted(found) == want, "The sets of a Nexus file name other columns after columns were left out", check="nexus sets: excluded columns", expected=want, got=sorted(found), why=WHY)


def mode_frame(p, gen):
    points = np.round(gen.normal(size=(3, 3)) * p.pick([1, 10]), 2)
    a, b, c = points
    if np.linalg.norm(np.cross(a - b, c - b)) < 0.1:
        return
    full = np.hstack([points, np.ones((3, 1))])
    forward, back = coord_space(*(np.array(x) for x in full), rev=True)
    harness.note("points", points.tolist())
    moved = (forward @ full.T).T[:, :3]
    # the second point is the origin, the third lies on the z axis, the first in the xz plane
    fine = np.allclose(moved[1], 0, atol=1e-6) and np.allclose(moved[2][:2], 0, atol=1e-6) and moved[2][2] > 0 and abs(moved[0][1]) < 1e-6
    harness.check(fine and np.allclose((back @ forward @ full.T).T, full, atol=1e-6), "coord_space does not move the points into the documented frame and back", check="coord_space", expected=full.tolist(), got=moved.tolist(), why=WHY)


def mode_trees(p, gen):
    support = [int(x) for x in gen.integers(1, 100, 2)]
    text = f"((a:1.0,b:2.0):1.5[{support[0]}],(c:1.0,d:0.5):2.5[{support[1]}],e:3.0);"
    harness.code("out = io.StringIO()", f"Phylo.convert(io.StringIO({text!r}), 'newick', out, 'newick', parse_args={{'comments_are_confidence': True}})", "tree = Phylo.read(io.StringIO(out.getvalue()), 'newick')", "found = [clade.confidence for clade in tree.get_nonterminals()[1:]]", "print(found)", imports=["import io", "from Bio import Phylo"])
    out = io.StringIO()
    Phylo.convert(io.StringIO(text), "newick", out, "newick", parse_args={"comments_are_confidence": True})
    found = [clade.confidence for clade in Phylo.read(io.StringIO(out.getvalue()), "newick").get_nonterminals()[1:]]
    harness.check(found == support, "Phylo.convert loses the support values that the parser reads from comments", check="phylo convert: parse_args", expected=support, got=found, why=WHY)


FIELDS = ["qseqid", "sseqid", "pident", "length", "qstart", "qend", "sstart", "send", "evalue", "bitscore"]


def mode_tables(p, gen):
    first, second = ([FIELDS[int(i)] for i in gen.permutation(len(FIELDS))] for _ in range(2))
    rows = []
    for i in range(p.int(1, 5)):
        a, b = int(gen.integers(1, 50)), int(gen.integers(1, 50))
        n = int(gen.integers(10, 60))
        rows.append(dict(qseqid="query", sseqid=f"hit{i}", pident=f"{gen.integers(3000, 9999) / 100:.2f}", length=str(n), qstart=str(a), qend=str(a + n - 1), sstart=str(b), send=str(b + n - 1), evalue="1e-05", bitscore=f"{gen.integers(200, 900) / 10:.1f}"))
    text = "".join("\t".join(r[f] for f in first) + "\n" for r in rows)
    harness.code("with open('in.tab', 'w') as f:", f"    f.write({text!r})", f"SearchIO.convert('in.tab', 'blast-tab', 'out.tab', 'blast-tab', in_kwargs={{'fields': {first!r}}}, out_kwargs={{'fields': {second!r}}})", "found = [line.split() for line in open('out.tab')]", "print(found)", imports=["from Bio import SearchIO"])
    out = io.StringIO()
    SearchIO.convert(io.StringIO(text), "blast-tab", out, "blast-tab", in_kwargs={"fields": first}, out_kwargs={"fields": second})
    found = [line.split("\t") for line in out.getvalue().splitlines()]
    numbers = lambda r: [r[second.index(f)] if f.endswith("seqid") else float(r[second.index(f)]) for f in FIELDS]  # noqa: E731
    want = [[r[f] if f.endswith("seqid") else float(r[f]) for f in FIELDS] for r in rows]
    harness.check([numbers(r) for r in found] == want, "A BLAST table with other columns changes its values", check="searchio convert: columns", expected=want, got=[numbers(r) for r in found], why=WHY)


def mode_suppliers(p, gen):
    letters = sorted({s for e in AllEnzymes for s in e.suppl})
    chosen = sorted({p.pick(letters) for _ in range(p.int(1, 3))})
    harness.code(f"found = sorted(str(e) for e in RestrictionBatch(suppliers={chosen!r}))", "print(len(found), found)", imports=["from Bio.Restriction import RestrictionBatch"])
    found = sorted(str(e) for e in RestrictionBatch(suppliers=chosen))
    want = sorted(str(e) for e in AllEnzymes if set(e.suppl) & set(chosen))
    harness.check(found == want, "A batch of a supplier holds other enzymes than the supplier sells", check="restriction: suppliers", expected=want, got=found, why=WHY)


MODES = ["motif", "motif", "rates", "codons", "sets", "frame", "trees", "tables", "suppliers"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
