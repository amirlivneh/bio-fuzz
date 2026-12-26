#!/usr/bin/env python3
"""Fuzz the ways to call Biopython's pairwise aligner, and codon alignments of damaged genes.

The other alignment targets give the aligner plain text and set its scores one attribute at a
time. This target reaches the code around that: every kind of sequence object, the short
argument names, the built-in scoring schemes, sequences of words, and the reverse strand. Modes:

1. ``types``: the same two sequences as ``str``, ``bytes``, ``Seq``, ``MutableSeq``, ``SeqRecord``,
   an integer array and a list of letters give the same score and the same alignment.
2. ``short``: ``global_align`` and ``local_align`` with the short names (``m``, ``g``, ``i``, ``d``,
   ``o``, ``x``, ``e``, ``s``) and the schemes ``blastn``, ``megablast`` and ``blastp`` give the score
   of a ``PairwiseAligner`` whose attributes were set by their full names.
3. ``words``: two lists of words (three-letter amino acids) align like the same sequences written
   with one letter per word, and the printed alignment holds every word in order.
4. ``strand``: aligning to the reverse strand equals aligning to the reverse complement; rows,
   slices and ``numpy.array`` of such an alignment agree with its printed rows.
5. ``matrix``: ``substitution_matrices.Array`` built from a dictionary holds the values of the
   dictionary; ``MultipleSeqAlignment.substitutions`` equals the pair counts of the rows.
6. ``shift``: ``codonalign.build`` for a gene with a changed amino acid or a frameshift: every row
   without its gaps is still part of the nucleotide sequence.
"""

import itertools
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio import codonalign
    from Bio.Align import Alignment, MultipleSeqAlignment, PairwiseAligner, global_align, local_align, substitution_matrices
    from Bio.Data import CodonTable
    from Bio.Seq import MutableSeq, Seq, reverse_complement
    from Bio.SeqRecord import SeqRecord

warnings.filterwarnings("ignore")

HIGH, MID, LOW = harness.HIGH, harness.MID, harness.LOW
WHY = "The same sequences and the same scores must give the same alignment, however the caller passes them."
DNA = "ACGT"
PROTEIN = "ACDEFGHIKLMNPQRSTVWY"
WORDS = {"A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "G": "Gly", "K": "Lys", "L": "Leu", "S": "Ser", "T": "Thr", "W": "Trp"}
SCORES = [-5.0, -3.0, -2.5, -2.0, -1.0, -0.5, 0.0, 1.0, 2.0, 5.0]
GAPS = [-10.0, -5.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0]
SCHEMES = ["blastn", "megablast", "blastp"]
TABLE = CodonTable.generic_by_id[1]
SENSE = sorted(c for c in TABLE.forward_table if "U" not in c)


def check(cond, summary, name, expected=None, got=None, priority=HIGH, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, priority=priority, why=why)


def letters(p, alphabet, lo, hi):
    return "".join(p.pick(alphabet) for _ in range(p.int(lo, hi)))


def related(p, alphabet, lo=1, hi=14):
    """Two sequences that share most letters, so that the best alignment has matches and gaps."""
    a = letters(p, alphabet, lo, hi)
    b = []
    for c in a:
        op = p.int(0, 7)
        if op == 7:
            continue
        if op == 6:
            b.append(p.pick(alphabet))
        b.append(p.pick(alphabet) if op == 5 else c)
    return a, "".join(b) or p.pick(alphabet)


def plain_aligner(p):
    """An aligner with fuzzed scores, and the lines that build it."""
    aligner = PairwiseAligner()
    lines = ["aligner = PairwiseAligner()"]

    def put(name, value):
        setattr(aligner, name, value)
        lines.append(f"aligner.{name} = {value!r}")

    put("mode", harness.setting("mode", p.pick(["global", "local", "global"]), "global"))
    put("match_score", p.pick([1.0, 2.0, 5.0]))
    put("mismatch_score", p.pick([-3.0, -1.0, 0.0, -0.5]))
    kind = p.int(0, 3)
    if kind >= 1:
        put("open_gap_score", p.pick(GAPS[:-1]))
        put("extend_gap_score", p.pick(GAPS[3:]))
    if kind == 2 and aligner.mode == "global":
        put("end_gap_score", p.pick([0.0, -1.0]))
    if kind == 3:
        put("open_insertion_score", p.pick(GAPS[:-1]))
        put("extend_deletion_score", p.pick(GAPS[3:]))
    return aligner, lines


def coordinates(alignment):
    return np.asarray(alignment.coordinates).tolist()


# --- types ------------------------------------------------------------------------------------------------------------

FORMS = ["bytes", "Seq", "MutableSeq", "SeqRecord", "bytearray view", "int32 array", "list of letters"]


def convert(text, form):
    if form == "bytes":
        return text.encode(), f"{text.encode()!r}"
    if form == "Seq":
        return Seq(text), f"Seq({text!r})"
    if form == "MutableSeq":
        return MutableSeq(text), f"MutableSeq({text!r})"
    if form == "SeqRecord":
        return SeqRecord(Seq(text), id="rec"), f"SeqRecord(Seq({text!r}), id='rec')"
    if form == "bytearray view":
        return np.frombuffer(text.encode(), dtype=np.uint8).astype(np.int32), f"np.frombuffer({text.encode()!r}, dtype=np.uint8).astype(np.int32)"
    if form == "int32 array":
        return np.array([ord(c) for c in text], dtype=np.int32), f"np.array({[ord(c) for c in text]!r}, dtype=np.int32)"
    return list(text), f"{list(text)!r}"


def mode_types(p):
    a, b = related(p, DNA)
    aligner, lines = plain_aligner(p)
    form_a, form_b = p.pick(FORMS), p.pick(FORMS)
    if "list of letters" in (form_a, form_b):  # a list is numbered by its own letters, so both sides must be lists
        form_a = form_b = "list of letters"
    obj_a, code_a = convert(a, form_a)
    obj_b, code_b = convert(b, form_b)
    harness.note("sequences", (a, b))
    harness.note("passed as", (form_a, form_b))
    harness.code(*lines, f"a, b = {code_a}, {code_b}", "print(aligner.score(a, b), aligner.score(" + repr(a) + ", " + repr(b) + "))",
                 "print(aligner.align(a, b)[0])", imports=["import numpy as np", "from Bio.Align import PairwiseAligner", "from Bio.Seq import Seq, MutableSeq", "from Bio.SeqRecord import SeqRecord"])
    want = aligner.score(a, b)
    got = aligner.score(obj_a, obj_b)
    check(abs(got - want) < 1e-9, f"PairwiseAligner.score gives another score for a {form_a} and a {form_b} than for the same sequences as str", "types: score", want, got)
    text_alignments = aligner.align(a, b)
    alignments = aligner.align(obj_a, obj_b)
    check(abs(alignments.score - want) < 1e-9, f"PairwiseAligner.align gives another score for a {form_a} and a {form_b} than for the same sequences as str", "types: align score",
          want, alignments.score)
    count = len(text_alignments)
    if count == 0:  # a local alignment without a positive score
        check(len(alignments) == 0, "The number of best alignments depends on the type of the sequences", "types: number of alignments", 0, len(alignments))
        return
    check(len(alignments) == count, "The number of best alignments depends on the type of the sequences", "types: number of alignments", count, len(alignments))
    first = alignments[0]
    check(coordinates(first) == coordinates(text_alignments[0]), "The first best alignment depends on the type of the sequences", "types: first alignment",
          coordinates(text_alignments[0]), coordinates(first))
    text = repr(alignments)
    check(f"{count} alignment" in text and ("alignments" in text) == (count != 1), "repr() of the alignments states another number of alignments than len()", "types: repr",
          count, text, LOW)
    # Random access walks the list of alignments forwards, and starts again to go back.
    k = p.int(0, min(count, 6) - 1)
    forward = coordinates(alignments[k])
    last = coordinates(alignments[-1]) if count <= 50 else None
    again = coordinates(alignments[k])
    check(forward == again, "The same index gives another alignment after a later alignment was read", "types: index again", forward, again)
    check(forward == coordinates(text_alignments[k]), "Alignment number k depends on the type of the sequences", "types: alignment k", coordinates(text_alignments[k]), forward)
    if last is not None:
        every = [coordinates(x) for x in itertools.islice(iter(aligner.align(a, b)), 60)]
        check(last == every[-1], "Index -1 is not the last alignment of the iteration", "types: last alignment", every[-1], last)
        check(len(every) == count, "len() of the alignments is not the number of alignments that the iteration gives", "types: len", len(every), count)
    if count <= 50:  # an index past the end walks through every alignment, and two repeats can have millions
        with harness.rejects(strict=True):
            alignments[count]
            check(False, "An index past the last alignment is accepted", "types: index out of range", "IndexError", "an alignment", MID)
    # The printed form: both rows without gaps are the aligned parts of the sequences.
    printed = format(first, "")
    if form_a in ("Seq", "MutableSeq") and form_b in ("Seq", "MutableSeq"):  # bytes print as numbers, by design
        want_text = format(text_alignments[0], "")
        check(printed == want_text, "The printed alignment of Seq objects differs from the printed alignment of the same text", "types: printed",
              want_text, printed, LOW, "A caller who prints an alignment of Seq objects gets another layout than for text.")


# --- short ------------------------------------------------------------------------------------------------------------


def mode_short(p):
    scheme = harness.setting("scoring", p.pick([None, None] + SCHEMES), None)
    alphabet = PROTEIN if scheme == "blastp" else DNA
    a, b = related(p, alphabet)
    local = p.bool()
    strand = harness.setting("strand", p.pick(["+", "+", "-"]) if alphabet == DNA else "+", "+")
    reference = PairwiseAligner(scoring=scheme)
    reference.mode = "local" if local else "global"
    kwargs, shown = {}, []

    def use(short, value, **full):
        kwargs[short] = value
        shown.append(f"{short}={value!r}")
        for name, v in full.items():
            setattr(reference, name, v)

    if scheme is None and p.bool():
        m, mm = p.pick([1.0, 2.0, 5.0]), p.pick([-3.0, -1.0, 0.0])
        use("m", (m, mm), match_score=m, mismatch_score=mm)
    elif scheme is None and p.int(0, 3) == 3:
        matrix = substitution_matrices.load(p.pick(["NUC.4.4", "TRANS"]))
        use("s", matrix, substitution_matrix=matrix)
        shown[-1] = "s=matrix"
    # Later names override earlier ones, as attribute assignments in the same order do.
    for _ in range(p.int(0, 4)):
        short = p.pick(["g", "i", "d", "o", "x", "e"])
        if short in kwargs:
            continue
        pair = p.bool() and short != "g"
        v, w = p.pick(GAPS), p.pick(GAPS)
        if short == "g":
            use("g", v, gap_score=v)
        elif short == "i":
            use("i", (v, w), open_insertion_score=v, extend_insertion_score=w) if pair else use("i", v, insertion_score=v)
        elif short == "d":
            use("d", (v, w), open_deletion_score=v, extend_deletion_score=w) if pair else use("d", v, deletion_score=v)
        elif short == "o":
            use("o", (v, w), open_insertion_score=v, open_deletion_score=w) if pair else use("o", v, open_gap_score=v)
        elif short == "x":
            use("x", (v, w), extend_insertion_score=v, extend_deletion_score=w) if pair else use("x", v, extend_gap_score=v)
        elif not local:
            use("e", (v, w), end_insertion_score=v, end_deletion_score=w) if pair else use("e", v, end_gap_score=v)
    function = local_align if local else global_align
    args = [x for x in (scheme, strand if strand == "-" or p.bool() else None) if x is not None]
    if p.bool():
        args.reverse()
    call = f"{function.__name__}({a!r}, {b!r}" + "".join(f", {x!r}" for x in args) + "".join(f", {s}" for s in shown) + ")"
    harness.note("call", call)
    harness.code(*(["matrix = substitution_matrices.load(" + repr(kwargs["s"].alphabet and ("NUC.4.4" if len(kwargs["s"].alphabet) > 4 else "TRANS")) + ")"] if "s" in kwargs else []),
                 f"alignments = {call}", "print(alignments.score)", "print(alignments[0])",
                 imports=["from Bio.Align import global_align, local_align, substitution_matrices"])
    with harness.rejects(strict=True) as r:
        want = reference.score(a, b, strand)
    if not r.ok:
        return
    with harness.rejects(strict=True) as r:
        alignments = function(a, b, *args, **kwargs)
    check(r.ok, f"{function.__name__} refuses scores that PairwiseAligner accepts by their full names", "short: accepted", "a score", f"refused: {r.error}", MID)
    check(abs(alignments.score - want) < 1e-9, f"{function.__name__} with short argument names gives another score than PairwiseAligner with the full names", "short: score",
          want, alignments.score)
    if len(alignments) == 0:
        return
    first = alignments[0]
    target, query = first.target, first.query
    check(str(target) == a and str(query) == b, f"{function.__name__} returns an alignment of other sequences than it was given", "short: sequences", (a, b), (str(target), str(query)))
    # The alignment itself must be worth its score.
    c = first.coordinates
    used_b = reverse_complement(b) if strand == "-" else b
    rows = ["", ""]
    for (s0, e0), (s1, e1) in zip(zip(c[0][:-1], c[0][1:]), zip(c[1][:-1], c[1][1:])):
        if strand == "-":
            s1, e1 = len(b) - s1, len(b) - e1
        if e0 > s0 and e1 > s1:
            check(e0 - s0 == e1 - s1, "An aligned block has different lengths in the two sequences", "short: block lengths", e0 - s0, e1 - s1)
            rows[0] += a[s0:e0]
            rows[1] += used_b[s1:e1]
    if scheme is None and "s" not in kwargs and not any(k in kwargs for k in "gidoxe"):
        m, mm = kwargs.get("m", (1.0, 0.0))
        gaps = (0 if local else (len(a) - len(rows[0])) + (len(b) - len(rows[1])))
        if local:
            gaps = sum(1 for (s0, e0), (s1, e1) in zip(zip(c[0][:-1], c[0][1:]), zip(c[1][:-1], c[1][1:])) for _ in range(abs(e0 - s0) if e1 == s1 else abs(e1 - s1) if e0 == s0 else 0))
        recomputed = sum(m if x == y else mm for x, y in zip(*rows)) - gaps
        check(abs(recomputed - alignments.score) < 1e-9, "The score of the returned alignment, counted letter by letter, is not the reported score", "short: score of the alignment",
              alignments.score, recomputed)
    marked = first.format("", scoring=reference) if p.bool() else first.format("", reference)
    plain = first.format("")
    check(len(marked) == len(plain), "The printed alignment changes its layout when a scoring scheme marks the positive mismatches", "short: marked layout", plain, marked, MID)
    matrix = reference.substitution_matrix
    if matrix is not None:
        allowed = {(x, y) for x in matrix.alphabet for y in matrix.alphabet if matrix[x, y] > 0 and x != y}
        colons = sum(line.count(":") for line in marked.splitlines())
        positives = sum(1 for x, y in zip(*rows) if (x, y) in allowed)
        check(colons == positives, "The printed alignment marks another number of positive mismatches with ':' than the substitution matrix gives", "short: positive mismatches",
              positives, colons, MID)


# --- words ------------------------------------------------------------------------------------------------------------


def mode_words(p):
    a, b = related(p, "".join(WORDS), 1, 10)
    wa, wb = [WORDS[c] for c in a], [WORDS[c] for c in b]
    aligner, lines = plain_aligner(p)
    use_matrix = p.int(0, 3) == 3
    if use_matrix:
        names = tuple(WORDS.values())
        data = np.array([[p.pick(SCORES) for _ in names] for _ in names])
        data = (data + data.T) / 2
        aligner.substitution_matrix = substitution_matrices.Array(alphabet=names, dims=2, data=data)
        single = PairwiseAligner()
        for line in lines[1:]:
            name, value = line[len("aligner."):].split(" = ")
            if name not in ("match_score", "mismatch_score"):
                setattr(single, name, eval(value))  # noqa: S307 - a literal the harness wrote
        single.substitution_matrix = substitution_matrices.Array(alphabet="".join(WORDS), dims=2, data=data)
        lines.append(f"names = {names!r}")
        lines.append(f"aligner.substitution_matrix = substitution_matrices.Array(alphabet=names, dims=2, data=np.array({data.tolist()!r}))")
    else:
        single = aligner
    harness.note("words", (wa, wb))
    harness.code(*lines, f"alignments = aligner.align({wa!r}, {wb!r})", "print(alignments.score)", "print(alignments[0])",
                 imports=["import numpy as np", "from Bio.Align import PairwiseAligner, substitution_matrices"])
    want = single.score(a, b)
    got = aligner.score(wa, wb)
    check(abs(got - want) < 1e-9, "Two lists of words get another score than the same sequences written with one letter per word", "words: score", want, got)
    alignments = aligner.align(wa, wb)
    check(abs(alignments.score - want) < 1e-9, "align() of two lists of words reports another score than score()", "words: align score", want, alignments.score)
    if len(alignments) == 0:
        return
    first, reference = alignments[0], single.align(a, b)[0]
    check(coordinates(first) == coordinates(reference), "Two lists of words align differently from the same sequences written with one letter per word", "words: alignment",
          coordinates(reference), coordinates(first))
    if p.bool():
        try:
            printed = first.format("", scoring=aligner)
        except IndexError as exc:  # one message per word otherwise
            check(False, "Printing an alignment of words fails when a substitution matrix marks the positive mismatches", "words: printed with a matrix", "three lines",
                  f"IndexError: {exc}", MID, "format() looks up the upper-case form of each word, which the matrix does not hold.")
    else:
        printed = str(first)
    rows = printed.splitlines()
    check(len(rows) == 3, "The printed alignment of two lists of words does not have three lines", "words: lines", 3, len(rows), MID)
    top = [w for w in rows[0].split() if set(w) != {"-"}]
    bottom = [w for w in rows[2].split() if set(w) != {"-"}]
    c = first.coordinates
    check(top == wa[c[0][-1] - len(top): c[0][-1]] and len(top) >= c[0][-1] - c[0][0], "The first line of the printed alignment is not the aligned words of the first sequence in order",
          "words: printed words", wa[c[0][0]: c[0][-1]], top, MID, "The printed alignment shows words that are not next to the aligned part.")
    check(bottom == wb[c[1][-1] - len(bottom): c[1][-1]] and len(bottom) >= c[1][-1] - c[1][0], "The last line of the printed alignment is not the aligned words of the second sequence in order",
          "words: printed words", wb[c[1][0]: c[1][-1]], bottom, MID, "The printed alignment shows words that are not next to the aligned part.")
    # counts() of an alignment of words.
    with harness.rejects(strict=True) as r:
        counts = first.counts()
    if r.ok:
        ra = reference.counts()
        check((counts.identities, counts.mismatches, counts.gaps) == (ra.identities, ra.mismatches, ra.gaps), "counts() of an alignment of words differs from counts() of the same alignment of letters",
              "words: counts", (ra.identities, ra.mismatches, ra.gaps), (counts.identities, counts.mismatches, counts.gaps))


# --- strand -----------------------------------------------------------------------------------------------------------


def mode_strand(p):
    a, b = related(p, DNA, 2, 14)
    rc = reverse_complement(b)
    aligner, lines = plain_aligner(p)
    form = p.pick(["str", "Seq", "SeqRecord"])
    make = {"str": str, "Seq": Seq, "SeqRecord": lambda s: SeqRecord(Seq(s), id="rec")}[form]
    harness.note("sequences", (a, rc))
    harness.note("passed as", form)
    harness.code(*lines, f"alignment = aligner.align({a!r}, {rc!r}, strand='-')[0]", "print(alignment)", "print(alignment.coordinates)",
                 imports=["import numpy as np", "from Bio.Align import PairwiseAligner"])
    want = aligner.score(a, b)
    got = aligner.score(make(a), make(rc), strand="-")
    check(abs(got - want) < 1e-9, "The score on the reverse strand is not the score against the reverse complement", "strand: score", want, got)
    alignments = aligner.align(make(a), make(rc), strand="-")
    check(abs(alignments.score - want) < 1e-9, "align() on the reverse strand reports another score than the alignment to the reverse complement", "strand: align score", want, alignments.score)
    forward = aligner.align(a, b)
    check(len(alignments) == len(forward), "The reverse strand has another number of best alignments than the reverse complement", "strand: number", len(forward), len(alignments))
    if len(forward) == 0 or len(alignments) == 0:
        return
    first, ref = alignments[0], forward[0]
    c, cf = np.asarray(first.coordinates), np.asarray(ref.coordinates)
    check(c[0].tolist() == cf[0].tolist() and (len(b) - c[1]).tolist() == cf[1].tolist(), "The alignment on the reverse strand is not the alignment to the reverse complement, with mirrored coordinates",
          "strand: coordinates", cf.tolist(), c.tolist())
    rows = [str(ref[0]), str(ref[1])]
    got_rows = [str(first[0]), str(first[1])]
    check(got_rows == rows, "The rows of an alignment on the reverse strand differ from the rows of the alignment to the reverse complement", "strand: rows", rows, got_rows)
    width = len(rows[0])
    table = np.array(first)
    want_table = [list(r) for r in rows]
    check(table.shape == (2, width) and [[x.decode() for x in row] for row in table] == want_table, "numpy.array() of an alignment on the reverse strand differs from its rows", "strand: array",
          rows, ["".join(x.decode() for x in row) for row in table])
    as_text = np.array(first, dtype="U")
    check(["".join(row) for row in as_text] == rows, "numpy.array(alignment, dtype='U') differs from the rows of the alignment", "strand: array as text", rows, ["".join(r) for r in as_text])
    with harness.rejects(ValueError) as r:
        np.array(first, copy=False)
    check(not r.ok, "numpy.array(alignment, copy=False) returns an array, but an alignment has no array to share", "strand: copy=False", "ValueError", "an array", LOW)
    if width:
        i, j = sorted((p.int(0, width), p.int(0, width)))
        step = p.pick([1, 1, 2, 3])
        for row in (0, 1):
            with harness.rejects(strict=True) as r:
                part = first[row, i:j:step]
            if r.ok:
                check(str(part) == rows[row][i:j:step], "A slice of a row of an alignment on the reverse strand is not the slice of the printed row", "strand: row slice",
                      rows[row][i:j:step], str(part))
            picked = sorted({p.int(0, width - 1) for _ in range(3)})
            with harness.rejects(strict=True) as r:
                part = first[row, picked]
            if r.ok:
                check(str(part) == "".join(rows[row][k] for k in picked), "Columns of a row picked by a list of indices are not the letters of the printed row", "strand: row columns",
                      "".join(rows[row][k] for k in picked), str(part))
        with harness.rejects(strict=True) as r:
            sub = first[:, i:j]
        if r.ok and j > i:
            got_sub = [str(sub[0]), str(sub[1])]
            harness.code(f"columns = alignment[:, {i}:{j}]", "print(columns[0], columns[1])")
            check(got_sub == [rows[0][i:j], rows[1][i:j]], "A column range of an alignment on the reverse strand has other rows than the same range of the printed rows", "strand: columns",
                  [rows[0][i:j], rows[1][i:j]], got_sub)
    # Order: alignments of the same sequences compare by their coordinates.
    if len(alignments) == 0:
        return
    if len(alignments) >= 2:
        x, y = alignments[0], alignments[1]
        cx, cy = [tuple(t) for t in np.asarray(x.coordinates).T], [tuple(t) for t in np.asarray(y.coordinates).T]
        check((x < y) == (cx < cy) and (x <= y) == (cx <= cy) and (x > y) == (cx > cy) and (x >= y) == (cx >= cy) and (x != y) == (cx != cy) and (x == y) == (cx == cy),
              "Two alignments of the same sequences do not compare as their coordinates do", "strand: comparison", (cx < cy, cx > cy), (x < y, x > y), MID)
        check(x <= x and x >= x and not x < x and not x > x and x == x, "An alignment does not compare equal to itself", "strand: compare with itself", priority=MID)


# --- matrix -----------------------------------------------------------------------------------------------------------


def mode_matrix(p):
    kind = p.pick(["dict1", "dict2", "msa", "ufunc"])
    harness.feature("matrix", kind)
    Array = substitution_matrices.Array
    imports = ["import numpy as np", "from Bio.Align import substitution_matrices"]
    if kind == "dict1":
        keys = sorted({p.pick(["A", "C", "G", "T", "N"]) for _ in range(p.int(1, 5))})
        data = {k: p.pick(SCORES) for k in keys}
        harness.code(f"print(substitution_matrices.Array(data={data!r}))", imports=imports)
        m = Array(data=data)
        got = {k: float(m[k]) for k in keys}
        check(m.alphabet == "".join(keys) and got == data, "An Array built from a dictionary of letters does not hold the values of the dictionary", "matrix: from letters", data, got)
        check(dict(m.items()) == data and list(m.keys()) == keys and list(m.values()) == [data[k] for k in keys], "items(), keys() or values() of a 1-D Array differ from the dictionary it was built from",
              "matrix: items", data, dict(m.items()))
        check(all(k in m for k in keys) and "Z" not in m and m.get("Z", -7.0) == -7.0 and m.get(keys[0]) == data[keys[0]], "get() or 'in' of a 1-D Array is wrong", "matrix: get", priority=MID)
    elif kind == "dict2":
        long = p.bool()
        names = ["Ala", "Cys", "Gly", "Thr"] if long else ["A", "C", "G", "T"]
        data = {}
        for _ in range(p.int(1, 8)):
            data[(p.pick(names), p.pick(names))] = p.pick(SCORES)
        harness.code(f"print(substitution_matrices.Array(data={data!r}))", imports=imports)
        m = Array(data=data)
        used = sorted({x for key in data for x in key})
        check(list(m.alphabet) == used and m.shape == (len(used), len(used)), "An Array built from a dictionary of pairs has another alphabet than the letters of the pairs", "matrix: alphabet",
              used, list(m.alphabet))
        got = {(x, y): float(m[x, y]) for x in used for y in used}
        want = {(x, y): data.get((x, y), 0.0) for x in used for y in used}
        check(got == want, "An Array built from a dictionary of pairs does not hold the values of the dictionary", "matrix: from pairs", want, got)
        check(dict(m.items()) == want and dict(zip(m.keys(), m.values())) == want, "items(), keys() or values() of a 2-D Array differ from its cells",
              "matrix: items 2-D", want, dict(m.items()))
        row = m[used[0]]
        check([float(row[x]) for x in used] == [want[used[0], x] for x in used], "A row of a 2-D Array looked up by one letter is not that row", "matrix: row", priority=MID)
        text = format(m, p.pick(["", "%.1f", "%5.2f"])) if not long else str(m)
        check(all(name in text for name in used), "The printed Array does not show every letter", "matrix: printed", used, text, LOW)
        # A square array without dims takes its shape from the data.
        plain = np.array([[want[x, y] for y in used] for x in used])
        alphabet = tuple(used) if long else "".join(used)
        again = Array(alphabet=alphabet, data=plain)
        check(again.shape == plain.shape and np.array_equal(np.asarray(again), plain), "An Array built from a square array without dims does not hold the array", "matrix: from array",
              plain.tolist(), np.asarray(again).tolist())
    elif kind == "msa":
        count, width = p.int(2, 5), p.int(1, 8)
        rows = ["".join(p.pick("ACGT-") for _ in range(width)) for _ in range(count)]
        weights = [p.pick([None, 0.5, 2.0, 1.0]) for _ in range(count)]
        records = []
        for i, (row, w) in enumerate(zip(rows, weights)):
            rec = SeqRecord(Seq(row), id=f"s{i}")
            if w is not None:
                rec.annotations["weight"] = w
            records.append(rec)
        harness.note("rows", rows)
        harness.note("weights", weights)
        harness.code(f"rows, weights = {rows!r}, {weights!r}", "records = [SeqRecord(Seq(r), id=f's{i}') for i, r in enumerate(rows)]",
                     "for rec, w in zip(records, weights):", "    if w is not None: rec.annotations['weight'] = w", "print(MultipleSeqAlignment(records).substitutions)",
                     imports=["from Bio.Align import MultipleSeqAlignment", "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord"])
        msa = MultipleSeqAlignment(records)
        if set("".join(rows)) == {"-"}:
            return
        m = msa.substitutions
        present = sorted(set("".join(rows)) - {"-"})
        want = {(x, y): 0.0 for x in present for y in present}
        for i in range(count):
            for j in range(i):
                w = (1.0 if weights[i] is None else weights[i]) * (1.0 if weights[j] is None else weights[j])
                for x, y in zip(rows[i], rows[j]):
                    if x != "-" and y != "-":
                        want[x, y] += w / 2
                        want[y, x] += w / 2
        got = {(x, y): float(m[x, y]) for x in present for y in present}
        check(m.alphabet == "".join(present) and all(abs(got[k] - want[k]) < 1e-9 for k in want), "MultipleSeqAlignment.substitutions is not the weighted count of letter pairs in each column",
              "matrix: msa substitutions", want, got, why="Substitution counts are the input of every substitution matrix that a user estimates from an alignment.")
    else:
        size = p.int(1, 4)
        alphabet = DNA[:size]
        data = np.array([[p.pick(SCORES) for _ in range(size)] for _ in range(size)])
        m = Array(alphabet=alphabet, dims=2, data=data)
        other = Array(alphabet=alphabet, dims=2, data=data.T.copy())
        harness.code(f"m = substitution_matrices.Array({alphabet!r}, 2, np.array({data.tolist()!r}))", "out = substitution_matrices.Array(m.alphabet, 2)", "np.add(m, m.transpose(), out=out)",
                     "print(out)", imports=imports)
        out = Array(alphabet=alphabet, dims=2)
        result = np.add(m, other, out=out)
        check(result is out and np.array_equal(np.asarray(out), data + data.T) and out.alphabet == alphabet, "numpy.add(..., out=) on two Arrays does not write the sum into the given Array",
              "matrix: out=", (data + data.T).tolist(), np.asarray(out).tolist())
        np.add.at(m, (0, 0), 1.0)
        check(float(m[alphabet[0], alphabet[0]]) == data[0, 0] + 1.0, "numpy.add.at on an Array does not add in place", "matrix: add.at", data[0, 0] + 1.0, float(m[alphabet[0], alphabet[0]]), MID)
        total = np.sum(other)
        check(abs(float(total) - float(data.sum())) < 1e-9, "The sum of an Array is not the sum of its cells", "matrix: sum", float(data.sum()), float(total), MID)
        low, high = np.modf(other)
        check(isinstance(low, Array) and low.alphabet == alphabet and np.allclose(np.asarray(low) + np.asarray(high), data.T), "A NumPy function with two results does not return two Arrays that keep the alphabet",
              "matrix: two results", priority=MID)
        if size < 4:
            stranger = Array(alphabet=DNA[1: size + 1], dims=2)
            with harness.rejects(ValueError) as r:
                m + stranger
            check(not r.ok, "Arrays with different alphabets add without an error", "matrix: alphabets differ", "ValueError", "a sum", MID)
            with harness.rejects(ValueError) as r:
                np.add(other, other, out=stranger)
            check(not r.ok, "An Array with another alphabet is accepted as out=", "matrix: out alphabet differs", "ValueError", "a sum", MID)
        with harness.rejects(ValueError):
            Array(alphabet=alphabet, dims=p.pick([2, 1, 3, 0]), data=p.pick([None, data, data[0], data[:, :1]]))
        with harness.rejects(ValueError):
            Array(alphabet=p.pick([None, list(alphabet), alphabet]), data=p.pick([None, data[0], np.zeros((2, 2, 2)), np.zeros((1, 2))]))


# --- shift ------------------------------------------------------------------------------------------------------------

NAMES = ["Alpha", "Beta", "Gamma"]


def mode_shift(p):
    count = p.int(1, 3)
    anchor = harness.setting("anchor_len", p.pick([10, 2, 3, 4, 5]), 10)
    length = p.int(anchor, 4 * anchor) if p.bool() else p.int(2, 30)
    base = [p.pick(SENSE) for _ in range(length)]
    proteins, nucleotides, damage = [], [], []
    for _ in range(count):
        codons = list(base)
        protein = "".join(TABLE.forward_table[c] for c in codons)
        nuc = "".join(codons)
        what = p.pick(["none", "amino acid", "insert", "delete", "insert", "two"])
        for _ in range(2 if what == "two" else 1):
            if what == "amino acid":
                k = p.int(0, length - 1)
                protein = protein[:k] + p.pick("ACDEFGHIKLXMNPQRSTVWY") + protein[k + 1:]
            elif what in ("insert", "two"):
                k = p.int(0, len(nuc))
                nuc = nuc[:k] + p.pick(DNA) * p.pick([1, 2, 1]) + nuc[k:]
            elif what == "delete":
                k = p.int(0, len(nuc) - 1)
                nuc = nuc[:k] + nuc[k + p.pick([1, 2]):]
        proteins.append(protein)
        nucleotides.append(nuc)
        damage.append(what)
    flank = p.pick(["", "", "GG", "TTAGC"])
    nucleotides = [flank + s + flank[::-1] for s in nucleotides]
    complete = harness.setting("complete_protein", p.pick([False, False, True]), False)
    max_score = harness.setting("max_score", p.pick([10, 10, 0, 1, 2]), 10)
    by_dict = p.int(0, 4) == 4
    ids = [n.lower() for n in NAMES] if by_dict else NAMES
    harness.note("proteins", dict(zip(NAMES, proteins)))
    harness.note("nucleotide sequences", dict(zip(ids, nucleotides)))
    harness.note("damage", damage)
    corr = dict(zip(NAMES, ids)) if by_dict else None
    harness.code(f"pro = MultipleSeqAlignment([SeqRecord(Seq(s), id=n) for s, n in zip({proteins!r}, {NAMES[:count]!r})])",
                 f"nucs = [SeqRecord(Seq(s), id=n) for s, n in zip({nucleotides!r}, {ids[:count]!r})]",
                 f"print(codonalign.build(pro, nucs, corr_dict={corr and dict(list(corr.items())[:count])!r}, complete_protein={complete}, anchor_len={anchor}, max_score={max_score}))",
                 imports=["from Bio import codonalign", "from Bio.Align import MultipleSeqAlignment", "from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord"])
    pro = MultipleSeqAlignment([SeqRecord(Seq(s), id=n) for s, n in zip(proteins, NAMES)])
    nucs = [SeqRecord(Seq(s), id=n) for s, n in zip(nucleotides, ids)]
    if by_dict:
        corr = dict(list(corr.items())[:count])
        nucs = {rec.id: rec for rec in nucs} if p.bool() else nucs
    with harness.rejects(strict=True) as r:
        built = codonalign.build(pro, nucs, corr_dict=corr, complete_protein=complete, anchor_len=anchor, max_score=max_score)
    if not r.ok:
        return
    check(len(built) == count, "codonalign.build returns another number of rows than the protein alignment has", "shift: rows", count, len(built))
    whole = all(d in ("none", "amino acid") for d in damage)  # a frameshift adds columns to every row
    for i in range(count):
        row = str(built[i].seq)
        if whole:
            check(len(row) == 3 * length, "codonalign.build returns a row whose length is not three times the protein", "shift: row length", 3 * length, len(row))
            check(row.replace("-", "") in nucleotides[i], "A row of the codon alignment without its gaps is not part of the nucleotide sequence", "shift: part of the sequence",
                  nucleotides[i], row, why="The codon alignment then holds bases that the gene does not have, and every dN/dS value computed from it is wrong.")
        if whole and damage[i] == "none" and not flank and not complete:
            check(row == nucleotides[i], "codonalign.build changes an undamaged coding sequence", "shift: undamaged row", nucleotides[i], row)
    with harness.rejects(strict=True):
        str(built)
        built.get_aln_length()
        built.toMultipleSeqAlignment()


# --- unicode ----------------------------------------------------------------------------------------------------------

SCRIPTS = ["αβγδεζ", "ĄĆĘŁŃÓ", "日本語中文字", "АБВГДЕ", "AC" + "éß" + "αβ"]


def mode_unicode(p):
    """Text outside ASCII aligns like the same text with ASCII letters, and prints with its own letters."""
    alphabet = p.pick(SCRIPTS)
    why = ("The aligner accepts any text. Text with letters outside ASCII is printed by another code path, "
           "which must show the same alignment as the aligner found.")
    if p.int(0, 3) == 0:
        base = letters(p, alphabet, 2, 8)
        rows = []
        for _ in range(p.int(3, 4)):
            rows.append("".join("-" if p.int(0, 4) == 0 else c for c in base))
        rows[0] = base  # no column of gaps only
        if all(r.replace("-", "").isascii() for r in rows):
            return
        coords = np.array([[0] + list(np.cumsum([c != "-" for c in r])) for r in rows])
        sequences = [r.replace("-", "") for r in rows]
        harness.note("rows", rows)
        harness.code(f"alignment = Alignment({sequences!r}, np.array({coords.tolist()!r}))", "print(alignment)",
                     imports=["import numpy as np", "from Bio.Align import Alignment"])
        with harness.rejects(strict=True) as r:
            text = str(Alignment(sequences, coords))
        if r.ok:
            check(text == "\n".join(rows) + "\n", "A printed alignment of several texts outside ASCII shows other rows than the alignment holds",
                  "unicode: rows of several texts", "\n".join(rows) + "\n", text, why=why)
        return
    target, query = related(p, alphabet, 1, 10)
    if target.isascii() and query.isascii():
        return
    aligner, lines = plain_aligner(p)
    free = iter(c for c in "BDFGHIJKLMNOPQRSTUVWXYZ" if c not in alphabet)
    table = {}
    for c in target + query:
        if not c.isascii() and c not in table:
            table[c] = next(free)
    back = {v: k for k, v in table.items()}
    twin_target, twin_query = ("".join(table.get(c, c) for c in text) for text in (target, query))
    harness.note("texts", dict(target=target, query=query))
    harness.code(*lines, f"alignments = aligner.align({target!r}, {query!r})", "print(alignments.score)", "print(alignments[0])",
                 imports=["from Bio.Align import PairwiseAligner"])
    with harness.rejects(strict=True) as r:
        alignments = aligner.align(target, query)
        twins = aligner.align(twin_target, twin_query)
        score, twin_score = alignments.score, twins.score
        first, twin = alignments[0], twins[0]
        text = str(first)
        formatted = first.format()
    if not r.ok:
        return
    check(score == twin_score, "Text outside ASCII gets another alignment score than the same text with ASCII letters", "unicode: score",
          twin_score, score, why=why)
    check(coordinates(first) == coordinates(twin), "Text outside ASCII gets another first alignment than the same text with ASCII letters",
          "unicode: coordinates", coordinates(twin), coordinates(first), why=why)
    if coordinates(first) != coordinates(twin):
        return
    top, bottom = ("".join(back.get(c, c) for c in row) for row in (twin[0], twin[1]))
    if top.isascii() and bottom.isascii():
        return  # the aligned parts are ASCII, so they are printed in the layout for ASCII, with names and positions
    pattern = "".join("|" if a == b else "-" if "-" in (a, b) else "." for a, b in zip(top, bottom))
    want = f"{top}\n{pattern}\n{bottom}\n"
    check(text == want, "A printed alignment of text outside ASCII shows other rows than the alignment holds", "unicode: printed alignment",
          want, text, why=why)
    check(formatted == text, "format() and str() of an alignment of text outside ASCII differ", "unicode: format", text, formatted, why=why)
    check(first[0] == top and first[1] == bottom, "The rows of an alignment of text outside ASCII differ from the same alignment with ASCII letters",
          "unicode: rows", [top, bottom], [first[0], first[1]], why=why)


MODES = [mode_types, mode_short, mode_words, mode_strand, mode_matrix, mode_shift, mode_unicode]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = MODES[p.int(0, len(MODES) - 1)]
    harness.feature("mode", mode.__name__[5:])
    harness.note("mode", mode.__name__[5:])
    mode(p)


def seeds():
    out = []
    for mode in range(len(MODES)):
        for k in range(12):
            out.append(bytes([(5 * k + 11 * j + 3 * k * j + mode) % 256 for j in range(120)]) + bytes([mode]))  # Params reads integers from the end
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=20)
