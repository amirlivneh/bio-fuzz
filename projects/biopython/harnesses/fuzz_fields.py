#!/usr/bin/env python3
"""Fuzz single fields of files and small calls against the values that this target wrote.

The file targets change example files at random, so they rarely reach a field that no example has.
This target writes small, valid files itself and knows every value. The last byte picks the mode:

1. ``snapgene``: a circular or linear plasmid in SnapGene's format. The letters of every feature and
   primer, also of one with several segments, on the reverse strand or across the origin, and the
   qualifiers.
2. ``sam``: one read in a SAM file with every kind of CIGAR operation and optional field (integer,
   decimal, letter, text, hexadecimal, array). The aligned positions, clips and field values.
3. ``coding``: ``SeqFeature.translate`` with ``codon_start`` and ``transl_table`` qualifiers, on both
   strands, vs the translation of the letters that the feature covers.
4. ``matrix``: ``DistanceMatrix`` read and set by name or number, and the tree of two sequences.
5. ``genepop``: a GenePop file read by ``GenePop`` and by ``GenePop.LargeFileParser``.
6. ``words``: an alignment of two lists of words: every row, range and choice of columns.
7. ``twobit``: a genome in the .2bit format with unknown and masked regions: single letters and slices.
"""

import io
import struct
import tempfile
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Align, SeqIO
    from Bio.PopGen import GenePop
    from Bio.PopGen.GenePop import LargeFileParser
    from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
    from Bio.Seq import Seq
    from Bio.SeqFeature import SeqFeature, SimpleLocation

warnings.filterwarnings("ignore")
WHY = "A field that is read wrongly gives a wrong sequence, position or value, and nothing in the result shows it."
COMPLEMENT = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why, priority=priority)


def dna(p, low, high):
    return "".join(p.pick("ACGT") for _ in range(p.int(low, high)))


def reverse(s):
    return s[::-1].translate(COMPLEMENT)


# --- snapgene ---------------------------------------------------------------------------------------------------------


def snapgene(p):
    letters = dna(p, 30, 60)
    n, circular = len(letters), p.int(0, 3) != 0
    ring = letters + letters
    features, wants, primers, sites = [], [], [], []
    for number in range(p.int(1, 3)):
        backward = p.bool()
        count = p.int(1, 3)
        start = p.int(0, n - 1 if circular else n - 12)
        segments, covered = [], ""
        for _ in range(count):
            size = p.int(2, 6)
            if start + size > (n + n // 2 if circular else n) or (segments and start % n < segments[0][0] - 1 < start % n + size):
                break
            segments.append((start % n + 1, (start + size - 1) % n + 1))
            covered += ring[start:start + size]
            start += size + p.int(1, 4)
        if not segments:
            continue
        note = p.int(1, 99)
        names = [f"part{i}" if p.bool() else None for i in range(len(segments))]
        parts = "".join(f'<Segment range="{a}-{b}" type="standard"' + (f' name="{name}"' if name else "") + "/>" for (a, b), name in zip(segments, names))
        features.append(f'<Feature name="gene{number}" type="CDS" directionality="{2 if backward else 1}">{parts}'
                        f'<Q name="note"><V text="copy {number}"/></Q><Q name="codon_start"><V int="{note}"/></Q></Feature>')
        order = list(enumerate(names, 1))
        labels = [f"{len(names) - i + 1}:{name}" for i, name in reversed(order) if name] if backward else [f"{i}:{name}" for i, name in order if name]
        wants.append((f"gene{number}", reverse(covered) if backward else covered, len(segments), any(a > b for a, b in segments), backward, [note], [";".join(labels)] if labels else None))
    for number in range(p.int(0, 2)):
        size, backward = p.int(8, 12), p.bool()
        start = p.int(0, n - 1 if circular else n - size)
        end = (start + size - 1) % n
        primers.append(f'<Primer name="primer{number}"><BindingSite location="{start}-{end}" boundStrand="{int(backward)}"/></Primer>')
        covered = ring[start:start + size]
        sites.append((f"primer{number}", reverse(covered) if backward else covered, 1, start > end, backward))

    def packet(kind, body):
        return struct.pack(">BI", kind, len(body)) + body

    data = packet(9, struct.pack(">8sHHH", b"SnapGene", 1, 15, 19)) + packet(0, bytes([int(circular)]) + letters.encode())
    if features:
        data += packet(10, f"<Features>{''.join(features)}</Features>".encode())
    if primers:
        data += packet(5, f"<Primers>{''.join(primers)}</Primers>".encode())
    harness.note("plasmid", ("circular " if circular else "linear ") + letters)
    harness.note("features", features + primers)
    harness.feature("snapgene", circular, len(features), len(primers), any(w[3] for w in wants))
    harness.code(f"data = {data!r}", "record = SeqIO.read(io.BytesIO(data), 'snapgene')", "for feature in record.features:",
                 "    print(feature.qualifiers['label'], feature.location, feature.extract(record.seq))", imports=["import io", "from Bio import SeqIO"])
    record = SeqIO.read(io.BytesIO(data), "snapgene")
    check(str(record.seq) == letters and record.annotations.get("topology") == ("circular" if circular else "linear"), "A SnapGene file gives another sequence or topology than it holds",
          "snapgene: sequence", letters, str(record.seq))
    check([f.qualifiers["label"] for f in record.features] == [[w[0]] for w in wants + sites], "A SnapGene file gives other features than it holds", "snapgene: features",
          [w[0] for w in wants + sites], [f.qualifiers["label"][0] for f in record.features])
    for feature, (name, covered, count, across, backward, *rest) in zip(record.features, wants + sites):
        got = str(feature.extract(record.seq))
        if got != covered:
            harness.code(f"feature = next(f for f in record.features if f.qualifiers['label'] == [{name!r}])", "letters = str(feature.extract(record.seq))", "print(letters)")
        place = "across the origin" if across else "with several segments" if count > 1 else "with one segment"
        check(got == covered, f"A SnapGene feature {place} on the {'reverse' if backward else 'forward'} strand gives other letters than it covers",
              f"snapgene: letters of a feature {place} ({'reverse' if backward else 'forward'})", covered, got,
              why="Plasmid features are cut out and translated by their location. With the parts in the wrong order, a gene across the origin gives a wrong sequence.")
        if rest:
            seen = (feature.qualifiers.get("codon_start"), feature.qualifiers.get("parts"))
            check(seen == tuple(rest), "A qualifier of a SnapGene feature changes when it is read", "snapgene: qualifiers", tuple(rest), seen, harness.MID)


# --- sam --------------------------------------------------------------------------------------------------------------


def sam_tag(p):
    """An optional field of a SAM line: its text and the value it stands for."""
    kind = p.pick("iiffAZZHB")
    if kind == "i":
        value = p.int(-500, 500)
        return "XI", f"XI:i:{value}", value
    if kind == "f":
        value = p.int(-40, 40) / 8
        return "XF", f"XF:f:{value}", value
    if kind == "A":
        value = p.pick("ACGT+-")
        return "XA", f"XA:A:{value}", value
    if kind == "Z":
        value = p.pick(["BC01", "chr2,100,+,5M,60,0;", "12:30:15", "sample 7"])
        return "XZ", f"XZ:Z:{value}", value
    if kind == "H":
        value = bytes([p.int(160, 255)] + [p.int(0, 255) for _ in range(p.int(0, 3))])  # with a letter digit
        return "XH", f"XH:H:{value.hex().upper()}", value
    letter = p.pick("cCsSiIf")
    value = [p.int(0, 100) / 4 if letter == "f" else p.int(0, 100) for _ in range(p.int(1, 4))]
    return "XB", f"XB:B:{letter}," + ",".join(str(v) for v in value), value


def sam(p):
    start = p.int(0, 20)
    target, query, blocks, cigar, operations = start, 0, [], [], []
    hard = [p.int(1, 9) if p.int(0, 3) == 0 else 0 for _ in range(2)]
    soft = [p.int(1, 9) if p.int(0, 3) == 0 else 0 for _ in range(2)]
    query += soft[0]
    exact = p.bool()  # "=" and "X" instead of "M"
    count = p.int(1, 4)
    for k in range(count):
        for letter in ("=X" if exact and p.bool() else "=" if exact else "M"):
            size = p.int(1, 12)
            blocks.append(((target, target + size), (query, query + size)))
            cigar.append(f"{size}{letter}")
            operations.append(letter)
            target, query = target + size, query + size
        if k + 1 < count:
            letter, size = p.pick("IDN"), p.int(1, 9)
            cigar.append(f"{size}{letter}")
            operations.append(letter)
            target, query = target + size * (letter != "I"), query + size * (letter == "I")
    query += soft[1]
    text = "".join([f"{hard[0]}H" * bool(hard[0]), f"{soft[0]}S" * bool(soft[0]), *cigar, f"{soft[1]}S" * bool(soft[1]), f"{hard[1]}H" * bool(hard[1])])
    letters = "".join(p.pick("ACGT") for _ in range(query))
    backward = p.bool()
    tags = {name: (field, value) for name, field, value in (sam_tag(p) for _ in range(p.int(0, 1)))}
    line = "\t".join(["read1", str(16 * backward), "chr1", str(start + 1), "60", text, "*", "0", "0", letters, "*", *(field for field, _ in tags.values())])
    data = f"@SQ\tSN:chr1\tLN:{target + 10}\n{line}\n"
    harness.note("SAM file", data)
    harness.feature("sam", exact, backward, sorted(tags), "N" in operations)
    harness.code(f"data = {data!r}", "alignment = Align.read(io.StringIO(data), 'sam')", "print(alignment.aligned.tolist(), alignment.query.seq)",
                 "print(getattr(alignment, 'annotations', {}))", imports=["import io", "from Bio import Align"])
    alignment = Align.read(io.StringIO(data), "sam")
    if backward:
        blocks = [(t, (query - a, query - b)) for t, (a, b) in blocks]
    merged = []
    for t, q in blocks:
        if merged and merged[-1][0][1] == t[0] and merged[-1][1][1] == q[0]:
            merged[-1] = ((merged[-1][0][0], t[1]), (merged[-1][1][0], q[1]))
        else:
            merged.append((t, q))
    want = [[list(t) for t, _ in blocks], [list(q) for _, q in blocks]]
    joined = [[list(t) for t, _ in merged], [list(q) for _, q in merged]]
    got = alignment.aligned.tolist()
    check(got in (want, joined), "A read of a SAM file is aligned to other positions than its CIGAR text gives", "sam: aligned positions", joined, got)
    check(str(alignment.query.seq) == (reverse(letters) if backward else letters), "A read of a SAM file has other letters than the file gives", "sam: letters",
          reverse(letters) if backward else letters, str(alignment.query.seq))
    clips = tuple(alignment.query.annotations.get(k, 0) for k in ("hard_clip_left", "hard_clip_right"))
    check(clips == (tuple(hard[::-1]) if backward else tuple(hard)), "The hard clips of a SAM read are lost or on the wrong side", "sam: hard clips", tuple(hard), clips, harness.MID)
    if exact or "N" in operations:
        kept = bytes(getattr(alignment, "operations", b"")).decode()
        check(kept == "".join(operations), "The operations of a SAM read differ from its CIGAR text", "sam: operations", "".join(operations), kept, harness.MID)
    for name, (_field, value) in tags.items():
        got = getattr(alignment, "annotations", {}).get(name)
        got = got.tolist() if hasattr(got, "tolist") else got
        check(got == value, "An optional field of a SAM read has another value than the file gives", f"sam: optional field {name[1]}", value, got)


# --- coding -----------------------------------------------------------------------------------------------------------


def coding(p):
    table = p.pick([1, 11, 2, 4])
    offset, whole = p.int(0, 2), p.bool()
    frame = "ATG" + "".join(p.pick(["AAA", "CCC", "GGT", "TTC", "GAC", "TGG", "ATA", "TGA" if table in (2, 4) else "CTG"]) for _ in range(p.int(1, 9))) + "TAA"
    if whole:
        offset = 0
    gene = dna(p, 0, 0) + "".join(p.pick("ACGT") for _ in range(offset)) + frame
    left, right = dna(p, 0, 9), dna(p, 0, 9)
    backward = p.bool()
    genome = left + (reverse(gene) if backward else gene) + right
    qualifiers = {}
    if table != 1 or p.bool():
        qualifiers["transl_table"] = [p.pick([table, str(table)])]
    given = None
    if offset or p.bool():
        if p.bool():
            qualifiers["codon_start"] = [p.pick([offset + 1, str(offset + 1)])]
        else:
            given = offset
    kwargs = {} if given is None else {"start_offset": given}
    if not whole:
        kwargs["cds"] = False
    elif p.bool():
        kwargs["to_stop"] = True
    location = SimpleLocation(len(left), len(left) + len(gene), strand=-1 if backward else 1)
    harness.note("gene", dict(genome=genome, letters=gene, qualifiers=qualifiers, arguments=kwargs))
    harness.feature("coding", table, offset, whole, backward)
    harness.code(f"genome = Seq({genome!r})", f"feature = SeqFeature(SimpleLocation({len(left)}, {len(left) + len(gene)}, strand={-1 if backward else 1}), type='CDS', qualifiers={qualifiers!r})",
                 f"protein = str(feature.translate(genome{''.join(f', {k}={v!r}' for k, v in kwargs.items())}))", "print(protein)",
                 imports=["from Bio.Seq import Seq", "from Bio.SeqFeature import SeqFeature, SimpleLocation"])
    got = str(SeqFeature(location, type="CDS", qualifiers=qualifiers).translate(Seq(genome), **kwargs))
    want = str(Seq(frame).translate(table=table))
    if whole:
        want = "M" + want[1:-1]
    check(got == want, "SeqFeature.translate gives another protein than the letters of the feature", "coding: protein", want, got)


# --- matrix -----------------------------------------------------------------------------------------------------------


def matrix(p):
    names = [f"taxon{i}" for i in range(p.int(2, 5))]
    model = {}
    rows = []
    for i in range(len(names)):
        row = [p.int(1, 80) / 8 for _ in range(i)] + [0]
        rows.append(row)
        for j, value in enumerate(row):
            model[names[i], names[j]] = model[names[j], names[i]] = value
    dm = DistanceMatrix(list(names), [list(row) for row in rows])
    steps = [f"dm = DistanceMatrix({names!r}, {rows!r})"]
    for _ in range(p.int(0, 4)):
        i, j = p.int(0, len(names) - 1), p.int(0, len(names) - 1)
        value = p.int(1, 80) / 8
        how = p.pick(["pair", "pair", "row", "append", "delete"])
        if how == "pair" and i != j:
            key = (names[i], names[j]) if p.bool() else (i, j)
            dm[key] = value
            steps.append(f"dm[{key!r}] = {value}")
            model[names[i], names[j]] = model[names[j], names[i]] = value
        elif how == "row":
            row = [0 if k == i else p.int(1, 80) / 8 for k in range(len(names))]
            key = names[i] if p.bool() else i
            dm[key] = list(row)
            steps.append(f"dm[{key!r}] = {row!r}")
            for k, v in enumerate(row):
                model[names[i], names[k]] = model[names[k], names[i]] = v
        elif how == "append" and len(names) < 6:
            name = f"new{len(steps)}"
            row = [p.int(1, 80) / 8 for _ in names] + [0]
            dm.insert(name, list(row))
            steps.append(f"dm.insert({name!r}, {row!r})")
            names.append(name)
            for k, v in zip(names, row):
                model[name, k] = model[k, name] = v
        elif how == "delete" and len(names) > 2:
            key = names[i] if p.bool() else i
            del dm[key]
            steps.append(f"del dm[{key!r}]")
            names.pop(i)
    harness.note("steps", steps)
    harness.feature("matrix", len(names), len(steps))
    harness.code(*steps, "values = [[dm[a, b] for b in dm.names] for a in dm.names]", "print(dm.names, values)", imports=["from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor"])
    check(dm.names == names, "A distance matrix has other names after its rows changed", "matrix: names", names, dm.names)
    want = [[model[a, b] for b in names] for a in names]
    got = [[dm[a, b] for b in names] for a in names]
    check(got == want, "A distance matrix gives another value than the one that was stored", "matrix: values", want, got)
    rowwise = [dm[a] for a in names]
    check(rowwise == want, "A row of a distance matrix differs from its single values", "matrix: rows", want, rowwise)
    shown = str(dm).split("\n")
    check(len(shown) >= len(names) and all(line.split()[0] == name and [float(x) for x in line.split()[1:]] == [round(v, 6) for v in want[i][:i + 1]] for i, (line, name) in enumerate(zip(shown, names))),
          "The text of a distance matrix shows other values than the matrix has", "matrix: text", want, shown, harness.MID)
    if len(names) == 2:
        harness.code("tree = DistanceTreeConstructor().nj(dm)", "print(tree.distance(*dm.names))")
        tree = DistanceTreeConstructor().nj(dm)
        got = tree.distance(*names)
        check(sorted(t.name for t in tree.get_terminals()) == sorted(names) and abs(got - want[1][0]) < 1e-9, "The neighbor joining tree of two sequences has another distance than the matrix",
              "matrix: tree of two", want[1][0], got)


# --- genepop ----------------------------------------------------------------------------------------------------------


def genepop(p):
    width, ploidy = p.pick([2, 3]), p.pick([2, 2, 1])
    loci = [f"Locus{i + 1}" for i in range(p.int(1, 4))]
    populations = [[(f"Ind{k}{i}", [tuple(p.pick([None, p.int(1, 99)]) for _ in range(ploidy)) for _ in loci]) for i in range(p.int(1, 3))] for k in range(p.int(1, 3))]
    lines = ["Example file"] + ([", ".join(loci)] if p.bool() else loci)
    for people in populations:
        lines.append(p.pick(["Pop", "POP", "pop"]))
        lines += [f"{name}, " + " ".join("".join(f"{a or 0:0{width}d}" for a in alleles) for alleles in genotype) for name, genotype in people]
    text = "\n".join(lines) + "\n"
    harness.note("GenePop file", text)
    harness.feature("genepop", width, ploidy, len(populations))
    harness.code(f"text = {text!r}", "large = list(LargeFileParser.read(io.StringIO(text)).data_generator())", "print(large)", "record = GenePop.read(io.StringIO(text))", "print(record.populations)",
                 imports=["import io", "from Bio.PopGen import GenePop", "from Bio.PopGen.GenePop import LargeFileParser"])
    record = GenePop.read(io.StringIO(text))
    check(record.loci_list == loci and [[(name, list(g)) for name, g in people] for people in record.populations] == populations, "GenePop.read gives other genotypes than the file holds",
          "genepop: genotypes", populations, record.populations)
    large = LargeFileParser.read(io.StringIO(text))
    got = list(large.data_generator())
    want = [entry for people in populations for entry in [()] + people]
    check(large.loci_list == loci and got == want, "GenePop.LargeFileParser gives other genotypes than the file holds", "genepop: large file genotypes", want, got)


# --- words ------------------------------------------------------------------------------------------------------------


def words(p):
    vocabulary = ["the", "cell", "gene", "binds", "a", "protein", "not"]
    a = [p.pick(vocabulary) for _ in range(p.int(2, 9))]
    b = list(a)
    for _ in range(p.int(1, 4)):
        at = p.int(0, len(b) - 1)
        action = p.int(0, 2)
        if action == 0:
            b[at] = p.pick(vocabulary)
        elif action == 1:
            b.insert(at, p.pick(vocabulary))
        elif len(b) > 2:
            del b[at]
    harness.code(f"a = {a!r}", f"b = {b!r}", "alignment = Align.PairwiseAligner(match_score=2, mismatch_score=-1, open_gap_score=-2, extend_gap_score=-1).align(a, b)[0]",
                 imports=["from Bio import Align"])
    alignments = Align.PairwiseAligner(match_score=2, mismatch_score=-1, open_gap_score=-2, extend_gap_score=-1).align(a, b)
    alignment = alignments[0]
    points = alignment.coordinates.tolist()
    rows = []
    for which, sequence in enumerate((a, b)):
        row = []
        for k in range(len(points[0]) - 1):
            size = max(points[0][k + 1] - points[0][k], points[1][k + 1] - points[1][k])
            here = sequence[points[which][k]:points[which][k + 1]]
            row += here if here else [None] * size
        rows.append(row)
    columns = len(rows[0])
    harness.note("rows", rows)
    harness.feature("words", columns, len(points[0]))
    row = p.int(0, 1)
    start = p.int(0, columns - 1)
    stop = p.int(start + 1, columns)
    chosen = [p.int(0, columns - 1) for _ in range(p.int(1, 4))]
    harness.code(f"part = alignment[{row}, {start}:{stop}]", "print(part)", f"picked = alignment[{row}, {chosen!r}]", "print(picked)")
    check(alignment.length == columns and list(alignment[row]) == rows[row], "A row of an alignment of two lists differs from its aligned words", "words: row", rows[row], alignment[row])
    part = alignment[row, start:stop]
    check(list(part) == rows[row][start:stop], "A range of columns of an alignment of two lists gives other words than its rows", "words: range of columns", rows[row][start:stop], part)
    picked = alignment[row, chosen]
    check(list(picked) == [rows[row][c] for c in chosen], "Chosen columns of an alignment of two lists give other words than its rows", "words: chosen columns",
          [rows[row][c] for c in chosen], picked)
    one = [None if alignment[row, c] == "-" else alignment[row, c] for c in range(columns)]  # a gap is "-" for one column and None for several
    check(one == rows[row], "A single column of an alignment of two lists gives another word than its rows", "words: single column", rows[row], one)
    check(a == [w for w in rows[0] if w is not None] and b == [w for w in rows[1] if w is not None], "Reading an alignment of two lists changes the lists", "words: input unchanged",
          [a, b], rows)


# --- twobit -----------------------------------------------------------------------------------------------------------


def twobit(p):
    chromosomes = {}
    for number in range(p.int(1, 2)):
        letters = dna(p, 5, 60)
        for fill in (str.lower, lambda s: "N" * len(s)):
            for _ in range(p.int(0, 2)):
                a = p.int(0, len(letters) - 1)
                b = p.int(a + 1, len(letters))
                letters = letters[:a] + fill(letters[a:b]) + letters[b:]
        chromosomes[f"chr{number + 1}"] = letters

    def runs(flags):
        found = []
        for i, flag in enumerate(flags):
            if flag and found and sum(found[-1]) == i:
                found[-1][1] += 1
            elif flag:
                found.append([i, 1])
        return struct.pack(f"<I{2 * len(found)}I", len(found), *(r[0] for r in found), *(r[1] for r in found))

    bodies = []
    for letters in chromosomes.values():
        codes = ["TCAG".index(c) if c in "TCAG" else 0 for c in letters.upper()]
        codes += [0] * (-len(codes) % 4)
        packed = bytes(codes[i] << 6 | codes[i + 1] << 4 | codes[i + 2] << 2 | codes[i + 3] for i in range(0, len(codes), 4))
        bodies.append(struct.pack("<I", len(letters)) + runs([c in "Nn" for c in letters]) + runs([c.islower() for c in letters]) + struct.pack("<I", 0) + packed)
    data = struct.pack("<4I", 0x1A412743, 0, len(bodies), 0)
    offset = len(data) + sum(5 + len(name) for name in chromosomes)
    for name, body in zip(chromosomes, bodies):
        data += struct.pack("<B", len(name)) + name.encode() + struct.pack("<I", offset)
        offset += len(body)
    data += b"".join(bodies)
    harness.note("genome", chromosomes)
    harness.feature("twobit", len(chromosomes))
    picks = []
    for name, letters in chromosomes.items():
        n = len(letters)
        for _ in range(3):
            key = p.pick([p.int(-n, n - 1), slice(p.int(-n, n), p.int(-n, n), p.pick([None, 1, 2, 3, -1, -2])), slice(p.int(0, n - 1), None)])
            picks.append((name, key))
    harness.code(f"data = {data!r}", "stream = tempfile.TemporaryFile()", "stream.write(data)", "stream.seek(0)", "records = SeqIO.to_dict(SeqIO.parse(stream, 'twobit'))",
                 *[f"print(records[{name!r}].seq[{key!r}])" for name, key in picks], imports=["import tempfile", "from Bio import SeqIO"])
    with tempfile.TemporaryFile() as stream:
        stream.write(data)
        stream.seek(0)
        records = SeqIO.to_dict(SeqIO.parse(stream, "twobit"))
        check({k: str(r.seq) for k, r in records.items()} == chromosomes, "A .2bit genome gives other letters than it holds", "twobit: letters", chromosomes, {k: str(r.seq) for k, r in records.items()})
        for name, key in picks:
            got, want = str(records[name].seq[key]), chromosomes[name][key]
            if got != want:
                harness.code(f"part = str(records[{name!r}].seq[{key!r}])", "print(part)")
            stepped = isinstance(key, slice) and key.step not in (None, 1)
            check(got == want, f"A part of a .2bit genome{', taken with a step,' if stepped else ''} gives other letters than the genome holds", f"twobit: part{' with a step' if stepped else ''}", want, got)


MODES = [snapgene, sam, coding, matrix, genepop, words, twobit, snapgene, sam, coding]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode.__name__)
    harness.feature("mode", mode.__name__)
    mode(p)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes((29 * j + 31 * k + j * k + (k * k) % 13) % 256 for j in range(120 + 30 * (k % 4))) for k in range(16)]
    return [fill + bytes([m]) for m in range(7) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
