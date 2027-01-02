#!/usr/bin/env python3
"""Fuzz the alignment file writers of ``Bio.Align``: what is written must be what is read back.

``align_files`` feeds file bytes to the readers. This target starts from alignments that it
builds itself, so it knows what every file must contain, and it reaches the writers: BED, bigBed,
PSL, bigPsl, SAM, chain, Exonerate (vulgar and cigar), MAF, bigMaf, Mauve, NEXUS, A2M, Stockholm,
Clustal, PHYLIP and FASTA. The three "big" formats are binary files with an index (a B+ tree of
chromosomes and an R-tree of regions), written and read by Biopython's own code.

Checks:

1. Pairwise alignments written as PSL, bigPsl, SAM, chain, Exonerate or MAF come back with the
   same coordinates, strand and sequence names, in the order the format defines.
2. BED and bigBed keep only the target side: the region, and with 12 columns the blocks.
3. The PSL columns ``matches``, ``misMatches``, ``repMatches`` and ``nCount`` equal a direct count
   over the aligned letters, with and without masking.
4. The SAM ``MD`` tag, which lists the target letters that differ, is read back to the target
   letters under the alignment.
5. ``search(chromosome, start, end)`` on a bigBed, bigPsl or bigMaf file returns exactly the
   alignments that overlap the region, over small index block sizes.
6. Multiple alignments written as MAF, bigMaf, Mauve, NEXUS, A2M, Stockholm, Clustal, PHYLIP or
   FASTA come back with the same rows, and Stockholm keeps its annotations.
7. One of Biopython's own test files (Exonerate, SAM, MAF, PSL, BED, chain, Stockholm, A2M, Mauve,
   NEXUS, Clustal, PHYLIP) is read, written in the same format and read again: the same alignments.
8. The best alignment of two related sequences, formatted as SAM, chain or PSL text, reads back
   with the same aligned blocks, names, query letters and base qualities.
9. A protein aligned to DNA, written as an Exonerate line, reads back with the same coordinates.
10. An alignment from ``PairwiseAligner`` or from a file, written in another multiple alignment
    format, reads back with the same rows and names (the usual format conversion).
11. SAM tags, mate positions and the details of the reference sequences are read back as they were given.
12. A bigBed file keeps the score, the thick region, the color and any further declared columns.
13. Quality, status and empty lines of a MAF block survive writing as MAF and as bigMaf.
"""

import io
import os
import tempfile
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio import Align
    from Bio.Align import Alignment, Alignments, bigbed
    from Bio.Nexus.Nexus import NexusError
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord

PAIRWISE = ["psl", "bigpsl", "sam", "chain", "exonerate", "maf", "bed", "bigbed"]
MULTIPLE = ["maf", "bigmaf", "mauve", "nexus", "a2m", "stockholm", "clustal", "phylip", "fasta"]
MODES = [("pairwise", f) for f in PAIRWISE] + [("multiple", f) for f in MULTIPLE]
BINARY = {"bigbed", "bigpsl", "bigmaf"}
WHY = ("Alignment files carry results from one program to the next. Coordinates or letters that change when a file is written "
       "and read back move every variant, exon or conserved site that the next program reports.")
IMPORTS = ["import io", "import tempfile", "import numpy as np", "from Bio import Align", "from Bio.Align import Alignment, Alignments",
           "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord"]


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


def dna(p, n, case=False):
    letters = "ACGT" + ("acgtN" if case else "")
    return "".join(p.pick(letters) for _ in range(n))


def revcomp(s):
    return s[::-1].translate(str.maketrans("ACGTacgtN", "TGCAtgcaN"))


# --------------------------------------------------------------------------- pairwise


def pairwise(p, case):
    """Random chromosomes and alignments of queries to them, sorted as the indexed formats need."""
    chroms = [dna(p, p.int(12, 48), case) for _ in range(p.int(1, 3))]
    made = []
    for k in range(p.int(1, 5)):
        ci = p.int(0, len(chroms) - 1)
        chrom = chroms[ci]
        t = p.int(0, len(chrom) - 2)
        steps, tpos, qpos, query = [], t, 0, []
        last = None
        for _ in range(p.int(1, 5)):
            # A gap is followed by aligned letters: the files cannot say which of two adjacent gaps comes first.
            kind = p.pick(["target gap", "query gap"]) if last == "match" else "match"
            n = p.int(1, 6)
            if kind == "match":
                n = min(n, len(chrom) - tpos)
                if n <= 0:
                    break
                piece = [c if p.int(0, 4) else p.pick("ACGT") for c in chrom[tpos:tpos + n]]
                query += piece
                tpos, qpos = tpos + n, qpos + n
            elif kind == "query gap":  # letters of the target that the query lacks
                n = min(n, len(chrom) - tpos - 1)
                if n <= 0:
                    break
                tpos += n
            else:  # letters of the query that the target lacks
                query += dna(p, n, case)
                qpos += n
            steps.append((tpos, qpos))
            last = kind
        if last != "match":  # an alignment ends on aligned letters
            steps.pop()
        tpos, qpos = steps[-1]
        left, right = p.int(0, 3), p.int(0, 3)  # query letters outside the alignment
        qseq = dna(p, left, case) + "".join(query[:qpos]) + dna(p, right, case)
        tc = [t] + [s[0] for s in steps]
        qc = [left] + [left + s[1] for s in steps]
        reverse = p.bool()
        if reverse:
            qseq = revcomp(qseq)
            qc = [len(qseq) - x for x in qc]
        made.append({"chrom": ci, "query": qseq, "name": f"q{k + 1}", "coords": [tc, qc], "reverse": reverse,
                     "score": float(p.int(0, 500))})
    made.sort(key=lambda a: (a["chrom"], a["coords"][0][0]))
    return chroms, made


def build(chroms, made, plain):
    targets = [SeqRecord(Seq(c), id=f"chr{i + 1}") for i, c in enumerate(chroms)]
    alns = []
    for a in made:
        query = SeqRecord(Seq(a["query"]), id=a["name"])
        aln = Alignment([targets[a["chrom"]], query], np.array(a["coords"]))
        aln.score = a["score"]
        if not plain:
            aln.annotations = {}
            query.annotations["molecule_type"] = "DNA"
        alns.append(aln)
    return targets, alns


def code_pairwise(chroms, made, plain, container, fmt, kwargs, tail):
    lines = [f"targets = [{', '.join(f'SeqRecord(Seq({c!r}), id={f'chr{i + 1}'!r})' for i, c in enumerate(chroms))}]", "alignments = []"]
    for a in made:
        lines.append(f"alignment = Alignment([targets[{a['chrom']}], SeqRecord(Seq({a['query']!r}), id={a['name']!r})], np.array({a['coords']!r}))")
        lines.append(f"alignment.score = {a['score']!r}")
        if not plain:
            lines += ["alignment.annotations = {}", "alignment.query.annotations['molecule_type'] = 'DNA'"]
        lines.append("alignments.append(alignment)")
    if container == "Alignments":
        lines += ["alignments = Alignments(alignments)", "alignments.targets = targets"]
    stream = "tempfile.TemporaryFile()" if fmt in BINARY else "io.StringIO()"
    args = "".join(f", {v!r}" if k == "fmt" else f", {k}={v!r}" for k, v in kwargs.items())
    lines += [f"stream = {stream}", f"Align.write(alignments, stream, {fmt!r}{args})", "stream.seek(0)",
              f"back = Align.parse(stream, {fmt!r})", *tail]
    harness.code(*lines, imports=IMPORTS)


def psl_counts(aln, mask, wildcard):
    """(matches, misMatches, repMatches, nCount) of an alignment, counted letter by letter."""
    target, query = str(aln.target.seq), str(aln.query.seq)
    c = aln.coordinates
    if c[1][0] > c[1][-1]:
        query = revcomp(query)
        qc = [len(query) - x for x in c[1]]
    else:
        qc = list(c[1])
    tc = list(c[0])
    matches = mismatches = rep = ncount = 0
    for i in range(len(tc) - 1):
        if tc[i + 1] - tc[i] != qc[i + 1] - qc[i] or tc[i + 1] == tc[i]:
            continue
        for u, v in zip(target[tc[i]:tc[i + 1]], query[qc[i]:qc[i + 1]]):
            if wildcard and (u.upper() == wildcard or v.upper() == wildcard):
                ncount += 1
            elif u.upper() == v.upper():
                if (mask == "lower" and u.islower()) or (mask == "upper" and u.isupper()):
                    rep += 1
                else:
                    matches += 1
            else:
                mismatches += 1
    return matches, mismatches, rep, ncount


def dedup(row):
    return [x for i, x in enumerate(row) if i == 0 or x != row[i - 1]]


def test_pairwise(p, fmt):
    case = fmt in ("psl", "bigpsl") and p.bool()
    chroms, made = pairwise(p, case)
    plain = harness.setting("alignments as built", p.bool(), False)
    container = harness.setting("container", p.pick(["Alignments", "Alignments", "list"]), "Alignments")
    kwargs = {}
    if fmt in ("psl", "bigpsl"):
        kwargs["mask"] = harness.setting("mask", p.pick([None, None, "lower", "upper"]), None)
        kwargs["wildcard"] = harness.setting("wildcard", p.pick(["N", "N", None]), "N")
        if fmt == "psl":
            kwargs["header"] = harness.setting("header", p.pick([True, True, False]), True)
        else:
            kwargs["fa"] = harness.setting("fa", p.bool(), False)
            kwargs["cds"] = harness.setting("cds", p.bool(), False)
    if fmt == "sam":
        kwargs["md"] = harness.setting("md", p.bool(), False)
    if fmt == "exonerate":
        kwargs["fmt"] = harness.setting("fmt", p.pick(["vulgar", "cigar"]), "vulgar")
    if fmt in ("bed", "bigbed"):
        columns = p.pick([12, 12, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        # The block columns 10 to 12 belong together. A file with 11 of them already shows how the reader fails.
        kwargs["bedN"] = harness.setting("bedN", 12 if fmt == "bed" and columns == 10 else columns, 12)
    if fmt in ("bigbed", "bigpsl"):
        kwargs["compress"] = harness.setting("compress", p.pick([True, True, False]), True)
    if fmt == "bigbed":
        kwargs["itemsPerSlot"] = harness.setting("itemsPerSlot", p.pick([512, 1, 2, 3]), 512)
        # Not 1: with blockSize=1 and itemsPerSlot=1 the writer builds index levels until memory runs out.
        kwargs["blockSize"] = harness.setting("blockSize", p.pick([256, 2, 3, 4]), 256)
    region = None
    if fmt in BINARY:
        ci = p.int(0, len(chroms) - 1)
        start = p.int(0, len(chroms[ci]))
        region = (f"chr{ci + 1}", start, p.int(start, len(chroms[ci])))
    targets, alns = build(chroms, made, plain)
    harness.note("format", fmt)
    harness.note("chromosomes", chroms)
    harness.note("alignments", [(a["name"], f"chr{a['chrom'] + 1}", a["coords"]) for a in made])
    tail = ["for alignment in back:", "    print(alignment.target.id, alignment.query.id if len(alignment) > 1 else '', alignment.coordinates.tolist())"]
    if region:
        tail += [f"print('search', [a.coordinates[0].tolist() for a in back.search{region!r}])"]
    code_pairwise(chroms, made, plain, container, fmt, kwargs, tail)
    data = Alignments(alns) if container == "Alignments" else list(alns)
    if container == "Alignments":
        data.targets = targets
    if container == "list" and fmt in BINARY:
        kwargs = dict(kwargs, targets=targets)
    stream = tempfile.TemporaryFile() if fmt in BINARY else io.StringIO()  # the indexed formats want a real file
    positional = [kwargs.pop("fmt")] if "fmt" in kwargs else []  # Align.write has an argument of that name itself
    with harness.rejects(strict=True) as r:
        count = Align.write(data, stream, fmt, *positional, **kwargs)
    if not r.ok:
        return
    written = stream.getvalue() if fmt not in BINARY else b""
    stream.seek(0)
    with harness.rejects(strict=True) as r:
        reader = Align.parse(stream, fmt)
        back = list(reader)
    if not r.ok:
        return
    check(len(back) == len(alns), f"A {fmt} file written by Biopython holds another number of alignments when read back",
          f"{fmt}: number of alignments", len(alns), len(back))
    if len(back) != len(alns):
        return
    order = list(range(len(alns)))
    for i, b in zip(order, back):
        a, want = alns[i], np.array(made[i]["coords"])
        check(b.target.id == a.target.id, f"The target name changes when an alignment is written as {fmt} and read back", f"{fmt}: target name",
              a.target.id, b.target.id)
        if fmt in ("bed", "bigbed"):
            n = kwargs["bedN"]
            row = dedup(list(want[0])) if n == 12 else [int(want[0][0]), int(want[0][-1])]
            check(list(b.coordinates[0]) == row, f"The target region changes when an alignment is written as {fmt} with {n} columns and read back",
                  f"{fmt}: target coordinates", row, b.coordinates[0].tolist())
            if n >= 4:
                check(b.query.id == a.query.id, f"The name changes when an alignment is written as {fmt} and read back", f"{fmt}: name", a.query.id, b.query.id)
            if n >= 6:
                check((b.coordinates[1][0] > b.coordinates[1][-1]) == made[i]["reverse"], f"The strand changes when an alignment is written as {fmt} and read back",
                      f"{fmt}: strand", "-" if made[i]["reverse"] else "+", b.coordinates[1].tolist())
            continue
        check(b.query.id == a.query.id, f"The query name changes when an alignment is written as {fmt} and read back", f"{fmt}: query name",
              a.query.id, b.query.id)
        check(np.array_equal(b.coordinates, want), f"The coordinates of an alignment change when it is written as {fmt} and read back",
              f"{fmt}: coordinates", want.tolist(), b.coordinates.tolist())
        if fmt in ("exonerate", "chain"):
            check(b.score == a.score, f"The score of an alignment changes when it is written as {fmt} and read back", f"{fmt}: score", a.score, b.score)
        if fmt == "maf" and np.array_equal(b.coordinates, want):
            check(str(b[0]) == str(a[0]) and str(b[1]) == str(a[1]), "The aligned letters change when an alignment is written as maf and read back",
                  "maf: rows", [a[0], a[1]], [b[0], b[1]])
        if fmt == "sam" and kwargs["md"] and np.array_equal(b.coordinates, want):
            with harness.rejects() as r:
                letters = str(b[0]).replace("-", "")
            if r.ok:
                expected = str(a[0]).replace("-", "")
                check(letters.upper() == expected.upper(), "The target letters rebuilt from the SAM MD tag differ from the target under the alignment",
                      "sam: MD tag gives the target letters", expected, letters)
    if fmt == "psl" and isinstance(written, str):
        rows = [ln.split("\t") for ln in written.splitlines() if ln[:1].isdigit()]
        if len(rows) == len(alns) and all(len(x) == 21 for x in rows):
            for a, row in zip(alns, rows):
                want = psl_counts(a, kwargs["mask"], kwargs["wildcard"])
                got = tuple(int(x) for x in row[:4])
                check(got == want, "The match counts in a PSL line differ from a direct count over the aligned letters",
                      "psl: matches, misMatches, repMatches, nCount", want, got)
    if region:
        name, start, end = region
        with harness.rejects(strict=True) as r:
            found = sorted((f.coordinates[0][0], f.coordinates[0][-1], getattr(f.query, "id", "") if len(f.sequences) > 1 else "")
                           for f in reader.search(name, start, end))
        if r.ok:
            def overlaps(a):
                s, e = a.coordinates[0][0], a.coordinates[0][-1]
                return a.target.id == name and s < end and e > start
            keep_name = fmt != "bigbed" or kwargs["bedN"] >= 4
            want = sorted((int(a.coordinates[0][0]), int(a.coordinates[0][-1]), a.query.id if keep_name else "") for a in alns if overlaps(a))
            found = [(int(s), int(e), q if keep_name else "") for s, e, q in found]
            check(found == want, f"search() on a {fmt} file does not return the alignments that overlap the region", f"{fmt}: search",
                  want, found)
    check(count == len(alns), f"Align.write does not return the number of alignments it wrote ({fmt})", f"{fmt}: write returns the count", len(alns), count)


# --------------------------------------------------------------------------- multiple


def test_multiple(p, fmt):
    protein = fmt not in ("maf", "bigmaf", "mauve") and p.bool()
    letters = "ACDEFGHIKLMNPQRSTVWY" if protein else "ACGT"
    n, width = p.int(2, 5), p.int(1, 14)
    base = [p.pick(letters) for _ in range(width)]
    rows = []
    for _ in range(n):
        row = [c if p.int(0, 3) else p.pick(letters + "-") for c in base]
        if all(c == "-" for c in row):
            row[0] = base[0]
        rows.append("".join(row))
    for j in range(width):  # an alignment has no column of gaps only
        if all(r[j] == "-" for r in rows):
            rows[0] = rows[0][:j] + base[j] + rows[0][j + 1:]
    names = [f"{'ref' if fmt in ('maf', 'bigmaf') else 's'}.chr{i + 1}" if fmt in ("maf", "bigmaf") else f"seq{i + 1}" for i in range(n)]
    annotated = harness.setting("annotations", p.bool(), False)
    harness.note("format", fmt)
    harness.note("rows", dict(zip(names, rows)))
    kwargs = {}
    if fmt == "nexus":
        kwargs["interleave"] = harness.setting("interleave", p.pick([None, None, True, False]), None)
    if fmt == "bigmaf":
        kwargs["compress"] = harness.setting("compress", p.pick([True, True, False]), True)
    lines = [f"rows = {rows!r}", f"names = {names!r}",
             "sequences = [SeqRecord(Seq(row.replace('-', '')), id=name) for row, name in zip(rows, names)]",
             "alignment = Alignment(sequences, Alignment.parse_printed_alignment([row.encode() for row in rows])[1])"]
    records = [SeqRecord(Seq(r.replace("-", "")), id=nm) for r, nm in zip(rows, names)]
    aln = Alignment(records, Alignment.parse_printed_alignment([row.encode() for row in rows])[1])
    data = aln
    if fmt in ("nexus",) or annotated:
        for rec in records:
            rec.annotations["molecule_type"] = "protein" if protein else "DNA"
        lines.append(f"for record in sequences: record.annotations['molecule_type'] = {'protein' if protein else 'DNA'!r}")
    if fmt == "a2m":
        state = "".join("D" if p.int(0, 5) else "I" for _ in range(width))
        if all(s == "I" for s in state):
            state = "D" + state[1:]
        aln.column_annotations = {"state": state}
        lines.append(f"alignment.column_annotations = {{'state': {state!r}}}")
        harness.note("state", state)
    if fmt == "stockholm":
        aln.annotations, aln.column_annotations = {}, {}
        lines.append("alignment.annotations, alignment.column_annotations = {}, {}")
        if annotated:
            aln.annotations = {"identifier": "Fam1", "accession": "PF00001.1", "definition": "A family", "author": ["A B", "C D"]}
            aln.column_annotations = {"consensus secondary structure": "".join(p.pick("HE.") for _ in range(width))}
            if harness.setting("letter annotation", p.bool(), False):
                records[0].letter_annotations["secondary structure"] = "".join(p.pick("HE.") for _ in range(len(records[0])))
            lines.append(f"alignment.annotations = {aln.annotations!r}")
            lines.append(f"alignment.column_annotations = {aln.column_annotations!r}")
            if records[0].letter_annotations:
                lines.append(f"sequences[0].letter_annotations['secondary structure'] = {records[0].letter_annotations['secondary structure']!r}")
    if fmt == "mauve":
        kwargs["metadata"] = {"FormatVersion": "Mauve1", "Sequence1File": "combined.fa", "Sequence1Format": "FastA"} if p.bool() else \
            {"FormatVersion": "Mauve1", **{f"Sequence{i + 1}File": f"{nm}.fa" for i, nm in enumerate(names)}}
        kwargs["identifiers"] = list(names)
    if fmt == "bigmaf":
        aln.annotations = {}
        targets = [SeqRecord(Seq(None, length=len(records[0]) + 5), id=names[0])]
        data = Alignments([aln])
        data.targets = targets
        lines += ["alignment.annotations = {}", "alignment = Alignments([alignment])",
                  f"alignment.targets = [SeqRecord(Seq(None, length={len(records[0]) + 5}), id={names[0]!r})]"]
    stream_code = "tempfile.TemporaryFile()" if fmt in BINARY else "io.StringIO()"
    args = "".join(f", {k}={v!r}" for k, v in kwargs.items())
    lines += [f"stream = {stream_code}", f"Align.write(alignment, stream, {fmt!r}{args})", "stream.seek(0)",
              f"back = next(Align.parse(stream, {fmt!r}))", "print([str(back[i]) for i in range(len(back))])"]
    harness.code(*lines, imports=IMPORTS)
    stream = tempfile.TemporaryFile() if fmt in BINARY else io.StringIO()
    with harness.rejects(strict=True) as r:
        Align.write(data, stream, fmt, **kwargs)
    if not r.ok:
        return
    stream.seek(0)
    with harness.rejects(strict=True) as r:
        back = list(Align.parse(stream, fmt))
    if not r.ok:
        return
    check(len(back) == 1, f"One alignment written as {fmt} is read back as another number of alignments", f"{fmt}: one alignment", 1, len(back))
    if len(back) != 1:
        return
    b = back[0]
    with harness.rejects(strict=True) as r:
        have = [str(b[i]) for i in range(len(b))]
    if not r.ok:
        return
    want = rows
    if fmt == "a2m":
        want, have = [w.upper() for w in rows], [h.replace(".", "-").upper() for h in have]
    check(have == want, f"The rows of an alignment change when it is written as {fmt} and read back", f"{fmt}: rows", want, have)
    ids = [s.id for s in b.sequences]
    limit = 10 if fmt == "phylip" else 99
    if fmt == "bigmaf":
        ids = [ids[0] if ids[0].startswith("ref.") else "ref." + ids[0], *ids[1:]]
    check(ids == [nm[:limit] for nm in names], f"The sequence names change when an alignment is written as {fmt} and read back", f"{fmt}: names",
          names, ids)
    if fmt == "a2m":
        check(b.column_annotations.get("state") == aln.column_annotations["state"], "The match and insert states of an A2M alignment change when it is written and read back",
              "a2m: state", aln.column_annotations["state"], b.column_annotations.get("state"))
    if fmt == "stockholm" and annotated:
        check(b.annotations == aln.annotations, "The annotations of a Stockholm alignment change when it is written and read back",
              "stockholm: annotations", aln.annotations, b.annotations)
        check(b.column_annotations == aln.column_annotations, "The column annotations of a Stockholm alignment change when it is written and read back",
              "stockholm: column annotations", aln.column_annotations, b.column_annotations)
        got, kept = b.sequences[0].letter_annotations.get("secondary structure"), records[0].letter_annotations.get("secondary structure")
        check(got == kept, "A per-letter annotation of a Stockholm alignment changes when it is written and read back",
              "stockholm: letter annotations", kept, got)


REWRITE = {"exonerate": ("Exonerate", ("vulgar.exn", "cigar.exn")), "sam": ("Blat", (".sam",)), "sam ": ("SamBam", (".sam",)), "maf": ("MAF", (".maf",)),
           "psl": ("Blat", (".psl",)), "bed": ("Blat", (".bed",)), "chain": ("Blat", (".chain",)), "stockholm": ("Stockholm", (".sth", ".sto")), "a2m": ("Clustalw", (".a2m",)),
           "mauve": ("Mauve", (".xmfa",)), "nexus": ("Nexus", (".nex",)), "clustal": ("Clustalw", (".aln",)), "phylip": ("Phylip", (".phy",))}
FILES: dict = {}


def test_rewrite(p, fmt):
    """Read one of Biopython's own test files, write it in the same format, and read the result."""
    key = fmt
    fmt = fmt.strip()
    if key not in FILES:
        root = harness.upstream("Tests")
        folder, endings = REWRITE[key]
        FILES[key] = [] if root is None else sorted(str(q) for q in (root / folder).iterdir() if q.name.endswith(endings) and q.stat().st_size <= 150_000)
    if not FILES[key]:
        return
    path = FILES[key][p.int(0, len(FILES[key]) - 1)]
    name = os.path.basename(path)
    style = []
    if fmt == "exonerate":
        style = [p.pick(["vulgar", "cigar"])]
    harness.note("file", f"Tests/{REWRITE[key][0]}/{name}")
    harness.feature("rewrite", fmt, name)
    harness.code(f"alignments = Align.parse('Tests/{REWRITE[key][0]}/{name}', {fmt!r})", "stream = io.StringIO()", f"Align.write(alignments, stream, {fmt!r}{', ' + repr(style[0]) if style else ''})",
                 f"back = list(Align.parse(io.StringIO(stream.getvalue()), {fmt!r}))", imports=["import io", "from Bio import Align"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            first = list(Align.parse(path, fmt))
        except Exception:  # noqa: BLE001
            return  # some test files are damaged on purpose; the align_files target reports what reading them does
        if not first:
            return
        stream = io.StringIO()
        with harness.rejects(ValueError, NexusError) as r:
            Align.write(Align.parse(path, fmt), stream, fmt, *style)
        if not r.ok:
            return
        with harness.rejects() as r:
            back = list(Align.parse(io.StringIO(stream.getvalue()), fmt))
    why = "Biopython reads this file. What it writes for the same alignments must be a file that it can read, with the same alignments."
    check(r.ok, f"Biopython cannot read the {fmt} file that it wrote from one of its own test files", f"rewrite {fmt}: readable", "the alignments", repr(r.error)[:200])
    if not r.ok:
        return
    check(len(back) == len(first), f"A {fmt} test file holds another number of alignments after Biopython writes it again", f"rewrite {fmt}: number of alignments", len(first), len(back))
    if len(back) != len(first):
        return
    lossy = fmt == "exonerate" and style == ["cigar"] and "cigar" not in name.replace("vulgar_cigar", "vulgar")  # cigar lines do not store introns and frame shifts
    for i, (a, b) in enumerate(zip(first, back)):
        if a.coordinates is None or b.coordinates is None:
            check(a.coordinates is None and b.coordinates is None, f"A read without a position gets one when a {fmt} file is written again", f"rewrite {fmt}: unmapped stays unmapped")
            continue
        if not lossy:
            check(np.array_equal(a.coordinates, b.coordinates), f"The coordinates of an alignment change when a {fmt} test file is written again", f"rewrite {fmt}: coordinates",
                  a.coordinates.tolist(), b.coordinates.tolist())
        ids_a = [getattr(q, "id", None) for q in a.sequences]
        ids_b = [getattr(q, "id", None) for q in b.sequences]
        if fmt not in ("phylip", "clustal"):  # these formats cut or pad names
            check(all(x is None or x == y for x, y in zip(ids_a, ids_b)), f"The names of the sequences change when a {fmt} test file is written again", f"rewrite {fmt}: names", ids_a, ids_b)
        if i >= 40:
            break


MODES += [("rewrite", f) for f in REWRITE]


# --------------------------------------------------------------------------- one alignment as text


def blocks(aln):
    """The aligned blocks of a pairwise alignment. Two adjacent gaps can come in either order in a file, so gaps are not compared."""
    return [[[int(a), int(b)] for a, b in row] for row in aln.aligned]


def test_aligner_result(p):
    """The best local alignment of two related sequences, formatted as text without a file: plain sequences have no names, records have names and qualities."""
    fmt = p.pick(["sam", "sam", "chain", "psl"])
    n = p.int(40, 160)
    target = dna(p, 16) + "".join("ACGT"[(i * i + i // 3 + i // 7) % 4] for i in range(n))
    query, i = [], 0
    while i < len(target):  # a relative of the target: some letters differ, some are lost, some are new
        change = p.int(0, 31)
        if change == 1:
            query.append(p.pick("ACGT"))
        elif change == 2:
            i += p.int(1, 6)
        elif change == 3:
            query.append(dna(p, p.int(1, 6)))
        query.append(target[i:i + 1])
        i += 1
    query = "".join(query)
    strand = p.pick(["+", "-"])
    if strand == "-":
        query = revcomp(query)
    form = p.pick(["str", "Seq", "record", "record with qualities"])
    md, header = fmt == "sam" and p.bool(), fmt == "sam" and p.bool()  # the header is optional
    header = header or md  # without a header, the reader fails on every MD tag: the pairwise mode reports that
    options = dict(mode="local", match_score=2, mismatch_score=-3, open_gap_score=-5, extend_gap_score=-1)
    make = {"str": ("target", "query", lambda t, q: (t, q)), "Seq": ("Seq(target)", "Seq(query)", lambda t, q: (Seq(t), Seq(q))),
            "record": ("SeqRecord(Seq(target), id='chr1')", "SeqRecord(Seq(query), id='read1')", lambda t, q: (SeqRecord(Seq(t), id="chr1"), SeqRecord(Seq(q), id="read1"))),
            "record with qualities": ("SeqRecord(Seq(target), id='chr1')", "SeqRecord(Seq(query), id='read1', letter_annotations={'phred_quality': [i % 40 for i in range(len(query))]})",
                                      lambda t, q: (SeqRecord(Seq(t), id="chr1"), SeqRecord(Seq(q), id="read1", letter_annotations={"phred_quality": [i % 40 for i in range(len(q))]})))}[form]
    harness.feature("text", fmt, form, strand, md)
    harness.note("one alignment as text", dict(format=fmt, sequences=form, strand=strand, md=md, header=header))
    call = f"format(alignment, {fmt!r})" if not md else "alignment.format('sam', md=True)"
    harness.code(f"target = {target!r}", f"query = {query!r}", f"aligner = Align.PairwiseAligner({', '.join(f'{k}={v!r}' for k, v in options.items())})",
                 f"alignment = aligner.align({make[0]}, {make[1]}, strand={strand!r})[0]", f"text = {call}", *(["name = getattr(alignment.target, 'id', 'target')", "text = f'@SQ\\tSN:{name}\\tLN:{len(target)}\\n' + text"] if header else []),
                 f"back = Align.read(io.StringIO(text), {fmt!r})",
                 "print(alignment.aligned.tolist())", "print(back.aligned.tolist())", imports=IMPORTS)
    alignment = Align.PairwiseAligner(**options).align(*make[2](target, query), strand=strand)[0]
    with harness.rejects(strict=True) as r:
        text = alignment.format("sam", md=True) if md else format(alignment, fmt)
        if header:
            text = f"@SQ\tSN:{getattr(alignment.target, 'id', 'target')}\tLN:{len(target)}\n{text}"
        back = Align.read(io.StringIO(text), fmt)
    if not r.ok:
        return
    check(blocks(back) == blocks(alignment), f"The aligned blocks of an alignment change when it is formatted as {fmt} and read back", f"text {fmt}: aligned blocks", blocks(alignment), blocks(back))
    if form.startswith("record"):
        check((back.target.id, back.query.id) == ("chr1", "read1"), f"The names change when an alignment is formatted as {fmt} and read back", f"text {fmt}: names", ("chr1", "read1"),
              (back.target.id, back.query.id))
    if fmt == "sam":
        read = str(back.query.seq)
        check(read == query, "The query letters change when an alignment is formatted as SAM and read back", "text sam: query letters", query, read)
        if form.endswith("qualities"):
            want, got = [i % 40 for i in range(len(query))], list(back.query.letter_annotations.get("phred_quality", []))
            check(got == want, "The base qualities change when an alignment is formatted as SAM and read back", "text sam: base qualities", want, got)
    if md:
        want = "".join(target[a:b] for a, b in blocks(alignment)[0])
        with harness.rejects(strict=True) as r:
            got = "".join(str(back.target.seq[a:b]) for a, b in blocks(back)[0])
        if r.ok:
            check(got == want, "The target letters rebuilt from the SAM MD tag differ from the target under the alignment", "text sam: MD tag gives the target letters", want, got)


def test_translated(p):
    """A protein aligned to a coding sequence, written as an Exonerate line: three bases of the one sequence stand for one residue of the other."""
    fmt = p.pick(["vulgar", "cigar"])
    protein_row = p.int(0, 1)  # 0: the protein is the target
    residue, base = p.int(0, 5), 3 * p.int(0, 5) + p.int(0, 2)
    points = [(residue, base)]
    for k in range(2 * p.int(1, 3) - 1):  # matches with one gap between two of them
        if k % 2 == 0:
            size = p.int(3, 20)
            residue, base = residue + size, base + 3 * size
        elif p.bool():
            residue += p.int(1, 5)
        else:
            base += 3 * p.int(1, 5)
        points.append((residue, base))
    reverse = p.bool()
    protein_length, length = residue + p.int(0, 4), base + p.int(0, 9)
    bases = [length - b if reverse else b for _r, b in points]
    residues = [r for r, _b in points]
    want = [residues, bases] if protein_row == 0 else [bases, residues]
    records = [SeqRecord(Seq("M" * protein_length), id="protein1", annotations={"molecule_type": "protein"}), SeqRecord(Seq("ACG" * (length // 3 + 1))[:length], id="gene1", annotations={"molecule_type": "DNA"})]
    codes = [f"SeqRecord(Seq('M' * {protein_length}), id='protein1', annotations={{'molecule_type': 'protein'}})",
             f"SeqRecord(Seq('ACG' * {length // 3 + 1})[:{length}], id='gene1', annotations={{'molecule_type': 'DNA'}})"]
    if protein_row:
        records, codes = records[::-1], codes[::-1]
    harness.feature("translated", fmt, protein_row, reverse, len(points))
    harness.note("translated alignment", dict(format=fmt, protein="query" if protein_row else "target", coordinates=want))
    harness.code(f"alignment = Alignment([{', '.join(codes)}], np.array({want!r}))", "alignment.score = 100.0", "stream = io.StringIO()", f"Align.write(alignment, stream, 'exonerate', {fmt!r})",
                 "stream.seek(0)", "back = Align.read(stream, 'exonerate')", "print(back.coordinates.tolist())", imports=IMPORTS)
    alignment = Alignment(records, np.array(want))
    alignment.score = 100.0
    stream = io.StringIO()
    with harness.rejects(strict=True) as r:
        Align.write(alignment, stream, "exonerate", fmt)
        stream.seek(0)
        back = Align.read(stream, "exonerate")
    if not r.ok:
        return
    check(back.coordinates.tolist() == want, f"The coordinates of a protein aligned to DNA change when the alignment is written as an Exonerate {fmt} line and read back",
          f"translated {fmt}: coordinates", want, back.coordinates.tolist())


CONVERTED = ["fasta", "clustal", "phylip", "stockholm", "maf"]  # formats that need nothing but names and rows


def test_converted(p):
    """Format conversion: an alignment comes from the aligner or from a file, and goes into a file of another format."""
    source = p.pick(["PairwiseAligner", "fasta", "clustal", "phylip", "stockholm", "maf"])
    fmt = p.pick([f for f in CONVERTED if f != source])
    n = 2 if source == "PairwiseAligner" else p.int(2, 4)
    base = dna(p, p.int(8, 70))
    letters = [base] + ["".join(c for c in base if p.int(0, 7)) or base for _ in range(n - 1)]  # relatives that lost some letters
    names = [f"seq{i + 1}" for i in range(n)]
    harness.feature("converted", source, fmt)
    harness.setting("from", source, "PairwiseAligner")
    harness.setting("to", fmt, "fasta")
    if source == "PairwiseAligner":
        harness.code(f"a, b = [SeqRecord(Seq(s), id=name) for s, name in zip({letters!r}, {names!r})]",
                     "aligner = Align.PairwiseAligner(match_score=1, mismatch_score=-1, gap_score=-1)", "alignment = aligner.align(a, b)[0]", imports=IMPORTS)
        a, b = [SeqRecord(Seq(s), id=name) for s, name in zip(letters, names)]
        aln = Align.PairwiseAligner(match_score=1, mismatch_score=-1, gap_score=-1).align(a, b)[0]
    else:
        rows = [letters[0]]
        for s in letters[1:]:  # put each letter below an equal letter of the first row
            row, at = [], 0
            for c in s:
                k = base.index(c, at)
                row.append("-" * (k - at) + c)
                at = k + 1
            rows.append("".join(row).ljust(len(base), "-"))
        made = Alignment([SeqRecord(Seq(r.replace("-", "")), id=nm) for r, nm in zip(rows, names)], Alignment.parse_printed_alignment([r.encode() for r in rows])[1])
        made.annotations, made.column_annotations = {}, {}
        file = io.StringIO()
        Align.write(made, file, source)
        text = file.getvalue()
        harness.code(f"text = {text!r}", f"alignment = Align.read(io.StringIO(text), {source!r})", imports=IMPORTS)
        aln = Align.read(io.StringIO(text), source)
    want = [str(aln[i]) for i in range(n)]
    harness.code("stream = io.StringIO()", f"Align.write(alignment, stream, {fmt!r})", "stream.seek(0)", f"back = Align.read(stream, {fmt!r})",
                 "print([str(back[i]) for i in range(len(back))])")
    stream = io.StringIO()
    Align.write(aln, stream, fmt)  # any error is a finding: a file of this format holds names and rows, and both are there
    stream.seek(0)
    back = Align.read(stream, fmt)
    have = [str(back[i]) for i in range(len(back))]
    check(have == want, f"The rows of an alignment change when it is converted to {fmt}", f"converted to {fmt}: rows", want, have)
    ids = [s.id for s in back.sequences]
    check(ids == names, f"The sequence names change when an alignment is converted to {fmt}", f"converted to {fmt}: names", names, ids)


def one_match(p, strand=True):
    """A target, a query and one alignment with a gap on each side or none"""
    chrom = dna(p, p.int(20, 60))
    a = p.int(0, 5)
    first, gap, second = p.int(1, 6), p.pick([0, 2, -2]), p.int(1, 6)
    steps = [(a, 0), (a + first, first)]
    if gap > 0:
        steps.append((steps[-1][0] + gap, steps[-1][1]))
    elif gap < 0:
        steps.append((steps[-1][0], steps[-1][1] - gap))
    steps.append((steps[-1][0] + second, steps[-1][1] + second))
    query = dna(p, steps[-1][1])
    target, letters = [x[0] for x in steps], [x[1] for x in steps]
    if strand and p.bool():
        letters = [len(query) - x for x in letters]
    return chrom, query, [target, letters]


def test_sam_tags(p):
    """What belongs to an alignment or a reference, and not to the coordinates"""
    chrom, query, coordinates = one_match(p)
    tags = {"NM": p.int(0, 9), "XS": p.pick("+-A"), "de": p.int(1, 99) / 100, "XT": p.pick(["unique", "a:b", "two words"]), "XN": -p.int(1, 9)}
    tags = {k: v for k, v in tags.items() if p.bool()}
    about = {"alternate_locus": "*", "names": ["1", "NC_000001.11"], "assembly": "GRCh38", "MD5": "6aef897c3d6ff0c78aff06ac189178dd", "species": "human", "topology": p.pick(["linear", "circular"]),
             "URI": "ftp://example.org/x.fa"}
    about = {k: v for k, v in about.items() if p.bool()}
    mate = p.pick([None, "chr1", "chr2"])
    target = SeqRecord(Seq(chrom), id="chr1", description=p.pick(["", "first chromosome"]), annotations=about)
    other = SeqRecord(Seq(None, length=90), id="chr2")
    alignment = Alignment([target, SeqRecord(Seq(query), id="read1")], np.array(coordinates))
    alignment.annotations, alignment.score = dict(tags), float(p.int(0, 99))
    quality = harness.setting("mapq", p.pick([None, 0, 60]), None)
    if quality is not None:
        alignment.mapq = quality
    if mate:
        alignment.rnext, alignment.pnext = mate, p.int(0, 15)
    harness.code(f"target = SeqRecord(Seq({chrom!r}), id='chr1', description={target.description!r}, annotations={about!r})", "other = SeqRecord(Seq(None, length=90), id='chr2')",
                 f"alignment = Alignment([target, SeqRecord(Seq({query!r}), id='read1')], np.array({coordinates!r}))", f"alignment.annotations, alignment.score = {tags!r}, {alignment.score}",
                 *([f"alignment.mapq = {quality}"] if quality is not None else []), *([f"alignment.rnext, alignment.pnext = {mate!r}, {alignment.pnext}"] if mate else []),
                 "alignments = Alignments([alignment])", "alignments.targets = [target, other]", "stream = io.StringIO()", "Align.write(alignments, stream, 'sam')", "print(stream.getvalue())", "stream.seek(0)",
                 "back = Align.parse(stream, 'sam')", "print(back.targets[0].annotations)", "print(next(back).annotations)", imports=IMPORTS)
    data = Alignments([alignment])
    data.targets = [target, other]
    stream = io.StringIO()
    Align.write(data, stream, "sam")
    stream.seek(0)
    back = Align.parse(stream, "sam")
    got = back.targets[0]
    check((got.id, got.description, len(got), [t.id for t in back.targets]) == ("chr1", target.description, len(chrom), ["chr1", "chr2"]), "The reference sequences of a SAM file change", "sam: references",
          ("chr1", target.description, len(chrom)), (got.id, got.description, len(got)))
    for key, value in about.items():
        check(got.annotations.get(key) == value, f"The {key} of a reference changes when a SAM file is written and read back", f"sam: {key} of a reference", value, got.annotations)
    found = next(back)
    check(getattr(found, "annotations", {}) == tags, "The tags of an alignment change when it is written as SAM and read back", "sam: tags", tags, getattr(found, "annotations", {}))
    check(found.score == alignment.score, "The score of an alignment changes when it is written as SAM and read back", "sam: score", alignment.score, found.score)
    if mate:
        check((found.rnext, found.pnext) == (mate, alignment.pnext), "The position of the mate changes when an alignment is written as SAM and read back", "sam: mate", (mate, alignment.pnext), (found.rnext, found.pnext))
    if quality is not None:
        check(found.mapq == quality, "The mapping quality changes when an alignment is written as SAM and read back", "sam: mapping quality", quality, found.mapq)


COLUMNS = [("string", "chrom"), ("uint", "chromStart"), ("uint", "chromEnd"), ("string", "name"), ("uint", "score"), ("char[1]", "strand"), ("uint", "thickStart"), ("uint", "thickEnd"), ("uint", "reserved"),
           ("int", "blockCount"), ("int[blockCount]", "blockSizes"), ("int[blockCount]", "chromStarts")]


def test_bed_columns(p):
    """Columns of a bigBed file beyond the region"""
    chrom, query, coordinates = one_match(p)
    bed = harness.setting("bedN", p.pick([12, 12, 9, 8, 6, 5, 4]), 12)
    more = {"string note": p.pick(["kinase", "two words"]), "int count": p.int(-9, 9), "float share": p.int(0, 99) / 4, "int[2] pair": [p.int(0, 9), p.int(0, 9)], "lstring text": "x" * p.int(1, 300)}
    more = {k: v for k, v in more.items() if p.bool()}
    table = 'table bed "test" ( ' + " ".join(f'{t} {n}; "{n}"' for t, n in COLUMNS[:bed]) + " " + " ".join(f'{k}; "{k}"' for k in more) + " )"
    extra = {k.split()[1]: v for k, v in more.items()}
    lo, hi = coordinates[0][0], coordinates[0][-1]
    thick = sorted((p.int(lo, hi), p.int(lo, hi)))
    given = {"score": p.int(0, 1000), "thickStart": thick[0], "thickEnd": thick[1], "itemRgb": p.pick(["255,0,0", "0", "12,34,56"])}
    kept = {k: v for k, v in given.items() if bed >= {"score": 5, "thickStart": 8, "thickEnd": 8, "itemRgb": 9}[k]}
    index = ["name"] if bed > 3 and p.bool() else []
    harness.setting("extraIndex", index, [])
    alignment = Alignment([SeqRecord(Seq(chrom), id="chr1"), SeqRecord(Seq(query), id="q1")], np.array(coordinates))
    alignment.annotations = extra
    for key, value in kept.items():
        setattr(alignment, key, value)
    harness.code(f"alignment = Alignment([SeqRecord(Seq({chrom!r}), id='chr1'), SeqRecord(Seq({query!r}), id='q1')], np.array({coordinates!r}))", f"alignment.annotations = {extra!r}",
                 *(f"alignment.{k} = {v!r}" for k, v in kept.items()), f"declaration = bigbed.AutoSQLTable.from_string({table!r})", "alignments = Alignments([alignment])", "alignments.targets = [alignment.target]",
                 "stream = tempfile.TemporaryFile()", f"Align.write(alignments, stream, 'bigbed', bedN={bed}, declaration=declaration, extraIndex={index})", "stream.seek(0)", "back = next(Align.parse(stream, 'bigbed'))",
                 "print(back.coordinates.tolist(), vars(back))", imports=[*IMPORTS, "from Bio.Align import bigbed"])
    data = Alignments([alignment])
    data.targets = [alignment.target]
    with tempfile.TemporaryFile() as stream:
        Align.write(data, stream, "bigbed", bedN=bed, declaration=bigbed.AutoSQLTable.from_string(table), extraIndex=index)
        stream.seek(0)
        back = next(Align.parse(stream, "bigbed"))
        names = [f.name for f in Align.parse(stream, "bigbed").declaration] if stream.seek(0) == 0 else []
    check(names == [n for _, n in COLUMNS[:bed]] + list(extra), "The declared columns of a bigBed file change", "bigbed: declaration", list(extra), names)
    for key, value in kept.items():
        got = getattr(back, key, None)
        check(got == value, f"The {key} of an alignment changes when it is written as bigBed and read back", f"bigbed: {key}", value, got)
    got = {k: back.annotations.get(k) for k in extra} if extra else {}
    check(got == extra, "The further columns of a bigBed file change when it is written and read back", "bigbed: further columns", extra, got)


def test_maf_lines(p):
    """The lines of a MAF block that do not hold letters"""
    n, width = p.int(2, 4), p.int(3, 20)
    rows = ["".join(p.pick("ACGT") for _ in range(width))] + ["".join(p.pick("ACGT-") for _ in range(width - 1)) + "A" for _ in range(n - 1)]
    lines = [f"a score={p.int(1, 99)}.000000" + p.pick(["", " pass=2"])]
    for i, row in enumerate(rows):
        size = len(row.replace("-", ""))
        name, start = f"sp{i}.chr{i + 1}", p.int(0, 9)
        lines.append(f"s {name} {start} {size} {'+' if i == 0 else p.pick('+-')} {start + size + p.int(0, 9)} {row}")
        if i and p.bool():
            lines.append(f"q {name} " + "".join("-" if c == "-" else p.pick("0123456789F") for c in row))
        if i and p.bool():
            lines.append(f"i {name} {p.pick('CINnMT')} {p.int(0, 99)} {p.pick('CINnMT')} {p.int(0, 99)}")
    for i in range(p.int(0, 2)):
        lines.append(f"e sp{n + i}.chr{n + i} {p.int(0, 20)} {p.int(1, 30)} {p.pick('+-')} {60 + p.int(0, 9)} {p.pick('CIMn')}")
    text = "##maf version=1 scoring=multiz\n" + "\n".join(lines) + "\n\n"
    fmt = p.pick(["maf", "bigmaf"])
    target = lines[1].split()
    harness.code(f"text = {text!r}", "alignment = next(Align.parse(io.StringIO(text), 'maf'))", "alignments = Alignments([alignment])", f"alignments.targets = [SeqRecord(Seq(None, length={target[5]}), id={target[1]!r})]",
                 f"stream = {'tempfile.TemporaryFile()' if fmt == 'bigmaf' else 'io.StringIO()'}", f"Align.write(alignments, stream, {fmt!r})", "stream.seek(0)", f"back = next(Align.parse(stream, {fmt!r}))",
                 "for x in (alignment, back):", "    print(x.annotations, [s.annotations for s in x.sequences])", imports=IMPORTS)
    alignment = next(Align.parse(io.StringIO(text), "maf"))
    data = Alignments([alignment])
    data.targets = [SeqRecord(Seq(None, length=int(target[5])), id=target[1])]

    def facts(x):
        about = dict(x.annotations)
        empty = [(r.id, len(r.seq), tuple(int(v) for v in part), status) for r, part, status in about.pop("empty", [])]
        return {"score": x.score, "annotations": about, "empty lines": empty, "names": [s.id for s in x.sequences], "sequence annotations": [s.annotations for s in x.sequences], "rows": [str(x[i]) for i in range(len(x))],
                "coordinates": x.coordinates.tolist()}

    want = facts(alignment)
    check(want["rows"] == rows, "The rows of a MAF block change when it is read", "maf block: rows", rows, want["rows"])
    given = [x.split() for x in lines]
    quality = {x[1]: x[2].replace("-", "") for x in given if x[0] == "q"}
    status = {x[1]: (x[2], int(x[3]), x[4], int(x[5])) for x in given if x[0] == "i"}
    got = [{s.id: s.annotations["quality"] for s in alignment.sequences if "quality" in s.annotations},
           {s.id: tuple(s.annotations[k] for k in ("leftStatus", "leftCount", "rightStatus", "rightCount")) for s in alignment.sequences if "leftStatus" in s.annotations}]
    check(got == [quality, status], "The quality or status lines of a MAF block are read wrong", "maf block: quality and status", [quality, status], got)
    with (tempfile.TemporaryFile() if fmt == "bigmaf" else io.StringIO()) as stream:
        Align.write(data, stream, fmt)
        stream.seek(0)
        found = facts(next(Align.parse(stream, fmt)))
    for key, value in want.items():
        check(found[key] == value, f"The {key} of a MAF block change when it is written as {fmt} and read back", f"{fmt} block: {key}", value, found[key])


EXTRA = [test_sam_tags, test_bed_columns, test_maf_lines]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    k = p.int(0, len(MODES) + len(EXTRA) - 1)
    if k >= len(MODES):
        harness.feature("extra", k)
        EXTRA[k - len(MODES)](p)
        return
    kind, fmt = MODES[k]
    harness.feature("mode", kind, fmt)
    {"pairwise": test_pairwise, "multiple": test_multiple, "rewrite": test_rewrite}[kind](p, fmt)
    if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        p.pick([test_aligner_result, test_translated])(p)
    if p.remaining() and p.int(0, 3) == 3:
        test_converted(p)


def seeds():
    """Per format, short inputs (defaults) and long inputs with mixed bytes, so that every option of a writer has a seed."""
    short = [bytes([j * 37 % 256] * (8 + 5 * j)) for j in range(4)]
    mixed = [bytes((j * 53 + k * (2 * j + 7) + (k * k) % 11) % 256 for k in range(60 + 30 * j)) for j in range(8)]
    return [fill + bytes([i]) for i in range(len(MODES) + len(EXTRA)) for fill in short + mixed]


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=10)
