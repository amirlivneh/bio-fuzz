#!/usr/bin/env python3
"""Fuzz what Biopython computes from an alignment (``Bio.Align.Alignment``) against the rows as plain text.

An alignment is a table: one row per sequence, with gaps so that related letters share a column.
The class stores only the sequences and the positions where gaps start and end, so every answer
(a letter, a column, a count) is computed from those positions. This target writes the table as
plain strings first, and compares every answer with the strings. Modes:

1. ``table``: single letters, row and column slices, sub-alignments, ``numpy.array(alignment)``,
   ``indices`` and ``inverse_indices``, ``frequencies``, ``substitutions``, and the identities,
   mismatches and gaps of ``counts()`` vs counts over the strings.
2. ``edit``: ``sort`` (by key, reversed), ``+`` (joining two alignments side by side),
   ``reverse_complement``, the comparison operators and the text formats.
3. ``map``: ``A.map(B)`` chains two pairwise alignments (target to query, query to a third
   sequence): two letters are aligned in the result exactly when they are aligned through the
   sequence in the middle.
4. ``reference``: ``from_alignments_with_same_reference`` merges pairwise alignments to one
   reference into one table: every sequence is kept, and every pair that was aligned stays aligned.
5. ``score``: for a ``PairwiseAligner`` with fuzzed scores, the best alignment's score equals
   ``aligner.score``, the score recomputed by ``counts(aligner)``, and the score from a copy of the
   aligner made with ``pickle``; the FOGSAA algorithm finds the same score as dynamic programming.
6. ``matrix``: ``substitution_matrices.Array`` (a NumPy array indexed by letters) vs NumPy:
   lookup by letter, arithmetic, ``select``, transposition, and reading back its printed form;
   every built-in matrix reads back from its printed form.
7. ``other_rows`` (after another mode): the same indexing for an alignment of lists (three-letter residue
   names, as in the tutorial) and for an alignment with a row on the reverse strand.
8. ``chains`` (after another mode): ``map`` through a middle sequence when an alignment is on the reverse strand,
   and ``mapall``, which turns a protein alignment into an alignment of the genes.
9. ``lifted`` (after another mode): ``mapall`` moves a genome alignment to newer assemblies, also when a region is reversed there.
"""

import io
import itertools
import pickle
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio.Align import Alignment, PairwiseAligner, substitution_matrices
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord

MODES = ["table", "edit", "map", "reference", "score", "matrix"]
WHY = ("Identity percentages, substitution counts and conserved columns are all read from an alignment. "
       "A wrong letter, column or count changes them with no error.")
IMPORTS = ["import numpy as np", "from Bio.Align import Alignment, PairwiseAligner, substitution_matrices", "from Bio.Seq import Seq",
           "from Bio.SeqRecord import SeqRecord"]
DNA, PROTEIN = "ACGT", "ACDEFGHIKLMNPQRSTVWY"
COMPLEMENT = str.maketrans("ACGT", "TGCA")
MATRICES = substitution_matrices.load()


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def table(p, letters=None, count=None, width=None):
    """Rows of a random alignment as strings; no column and no row is gaps only."""
    letters = letters or p.pick([DNA, DNA, PROTEIN])
    n, width = count or p.int(1, 5), width or p.int(1, 14)
    base = [p.pick(letters) for _ in range(width)]
    rows = []
    for _ in range(n):
        row = [c if p.int(0, 3) else p.pick(letters + "--") for c in base]
        if all(c == "-" for c in row):
            row[p.int(0, width - 1)] = base[0]
        rows.append(row)
    for j in range(width):
        if all(r[j] == "-" for r in rows):
            rows[p.int(0, n - 1)][j] = base[j]
    return ["".join(r) for r in rows]


def make(rows, names=None):
    names = names or [f"s{i + 1}" for i in range(len(rows))]
    records = [SeqRecord(Seq(r.replace("-", "")), id=nm) for r, nm in zip(rows, names)]
    return Alignment(records, Alignment.parse_printed_alignment([r.encode() for r in rows])[1])


def code(rows, *lines, names=None):
    harness.note("rows", rows)
    harness.code(f"rows = {rows!r}", f"names = {names or [f's{i + 1}' for i in range(len(rows))]!r}",
                 "records = [SeqRecord(Seq(row.replace('-', '')), id=name) for row, name in zip(rows, names)]",
                 "alignment = Alignment(records, Alignment.parse_printed_alignment([row.encode() for row in rows])[1])",
                 *lines, imports=IMPORTS)


def text(aln):
    return [str(aln[i]) for i in range(len(aln))]


def pairs(aln, i=0, j=1):
    """Positions (in row i, in row j) of the letters that share a column."""
    idx = aln.indices
    return {(int(a), int(b)) for a, b in zip(idx[i], idx[j]) if a >= 0 and b >= 0}


def mode_table(p):
    rows = table(p)
    n, width = len(rows), len(rows[0])
    i, j = p.int(0, n - 1), p.int(0, width - 1)
    a, b = sorted((p.int(0, width), p.int(0, width)))
    r1, r2 = sorted((p.int(0, n), p.int(0, n)))
    step = harness.setting("column step", p.pick([1, 1, 2, 3, -1]), 1)
    code(rows, f"print(alignment[{i}, {j}], alignment[{i}, {a}:{b}], alignment[:, {j}])", f"print(alignment[{r1}:{r2}, {a}:{b}])",
         "print(alignment.counts().identities, alignment.counts().mismatches, alignment.counts().gaps)", "print(alignment.substitutions)",
         "print(alignment.frequencies)", "print(alignment.indices)")
    aln = make(rows)
    check(aln.shape == (n, width) and len(aln) == n and aln.length == width, "An alignment reports another shape than its rows have", "table: shape",
          (n, width), aln.shape)
    check(text(aln) == rows, "The rows of an alignment differ from the rows it was built from", "table: rows", rows, text(aln))
    check(aln[i, j] == rows[i][j], f"alignment[{i}, {j}] is not the letter in that row and column", "table: one letter", rows[i][j], aln[i, j])
    check(aln[i, a:b] == rows[i][a:b], f"alignment[{i}, {a}:{b}] is not that part of the row", "table: row slice", rows[i][a:b], aln[i, a:b])
    if step != 1:
        check(aln[i, ::step] == rows[i][::step], f"alignment[{i}, ::{step}] is not every {step}th letter of the row", "table: row slice with a step",
              rows[i][::step], aln[i, ::step])
    column = "".join(r[j] for r in rows)
    check(aln[:, j] == column, f"alignment[:, {j}] is not that column", "table: column", column, aln[:, j])
    want = [r[a:b] for r in rows[r1:r2]]
    keep = [k for k in range(b - a) if any(w[k] != "-" for w in want)]  # an alignment holds no column of gaps only
    want = ["".join(w[k] for k in keep) for w in want]
    if r1 < r2 and keep:
        with harness.rejects(strict=True) as r:
            part = aln[r1:r2, a:b]
            got = text(part)
        if r.ok:
            check(got == want, "A block of rows and columns taken from an alignment does not hold those letters", "table: block", want, got)
    array = np.array(aln, dtype="U")
    check(array.tolist() == [list(r) for r in rows], "numpy.array(alignment) does not hold the letters of the rows", "table: as array",
          [list(r) for r in rows], array.tolist())
    # indices: for every row, the position in the sequence of each column, -1 for a gap
    want_idx = []
    for r in rows:
        pos, line = 0, []
        for c in r:
            line.append(-1 if c == "-" else pos)
            pos += c != "-"
        want_idx.append(line)
    check(aln.indices.tolist() == want_idx, "alignment.indices does not give the sequence position of each column", "table: indices", want_idx,
          aln.indices.tolist())
    inverse = [[col for col, x in enumerate(line) if x >= 0] for line in want_idx]
    got_inverse = [list(map(int, x)) for x in aln.inverse_indices]
    check(got_inverse == inverse, "alignment.inverse_indices does not give the column of each letter", "table: inverse indices", inverse, got_inverse)
    freq = aln.frequencies
    want_freq = {c: [sum(r[k] == c for r in rows) for k in range(width)] for c in sorted(set("".join(rows)))}
    got_freq = {c: [int(x) for x in v] for c, v in freq.items()}
    check({c: v for c, v in got_freq.items() if any(v)} == want_freq, "alignment.frequencies does not count the letters of each column", "table: frequencies",
          want_freq, got_freq)
    if n >= 2:
        ident = mism = gaps = 0
        subs = {}
        for x, y in itertools.combinations(range(n), 2):
            for u, v in zip(rows[x], rows[y]):
                if u == "-" and v == "-":
                    continue
                if u == "-" or v == "-":
                    gaps += 1
                elif u == v:
                    ident += 1
                    subs[u, v] = subs.get((u, v), 0) + 1
                else:
                    mism += 1
                    subs[u, v] = subs.get((u, v), 0) + 1
        counts = aln.counts()
        got = (counts.identities, counts.mismatches, counts.gaps)
        check(got == (ident, mism, gaps), "counts() gives other numbers of identities, mismatches and gaps than the rows hold",
              "table: identities, mismatches, gaps", (ident, mism, gaps), got)
        check(counts.aligned == ident + mism, "counts().aligned is not identities plus mismatches", "table: aligned", ident + mism, counts.aligned)
        matrix = aln.substitutions
        got_subs = {(u, v): int(matrix[u, v]) for u in matrix.alphabet for v in matrix.alphabet if matrix[u, v]}
        check(got_subs == subs, "alignment.substitutions does not count the letter pairs of the rows", "table: substitutions", subs, got_subs)


def mode_edit(p):
    letters = p.pick([DNA, DNA, PROTEIN])
    rows = table(p, letters)
    n, width = len(rows), len(rows[0])
    names = [p.pick(["b", "a", "d", "c", "e"]) + str(i) for i in range(n)]
    other = table(p, letters, count=n)
    reverse = harness.setting("reverse", p.bool(), False)
    by_gaps = harness.setting("sort key", p.pick(["id", "id", "gaps"]), "id") == "gaps"
    fmt = p.pick(["", "fasta", "clustal", "phylip", "psl", "bed", "sam", "maf", "exonerate", "a2m", "stockholm", "nexus", "mauve", "chain", "tabular"])
    code(rows, f"other = {other!r}", "second = Alignment([SeqRecord(Seq(row.replace('-', '')), id=name) for row, name in zip(other, names)], "
         "Alignment.parse_printed_alignment([row.encode() for row in other])[1])", "print(alignment + second)",
         f"alignment.sort({'key=lambda record: len(record), ' if by_gaps else ''}reverse={reverse})", "print(alignment)", names=names)
    aln, second = make(rows, names), make(other, names)
    joined = aln + second
    want = [x + y for x, y in zip(rows, other)]
    check(text(joined) == want, "Adding two alignments does not put their rows side by side", "edit: addition", want, text(joined))
    check(aln == make(rows, names) and not aln != make(rows, names), "An alignment is not equal to an alignment built from the same rows", "edit: equality")
    if rows != other:
        ordered = [aln < second, aln == second, aln > second]
        check(sum(ordered) == 1 and (aln <= second) == (ordered[0] or ordered[1]) and (aln >= second) == (ordered[2] or ordered[1]),
              "The comparison operators of two alignments contradict each other", "edit: comparisons", "exactly one of <, ==, >", ordered,
              priority=harness.MID)
    if letters == DNA:
        with harness.rejects(strict=True) as r:
            rc = text(aln.reverse_complement())
        if r.ok:
            want = [x[::-1].translate(COMPLEMENT) for x in rows]
            check(rc == want, "reverse_complement() of an alignment is not the reverse complement of each row", "edit: reverse complement", want, rc)
    with harness.rejects():
        format(aln, fmt), str(aln), repr(aln)
        if n == 2:
            aln.format("psl"), aln.format("sam"), aln.aligned
    before = dict(zip(names, rows))
    ungapped = {nm: len(r.replace("-", "")) for nm, r in before.items()}
    key = (lambda rec: len(rec)) if by_gaps else None
    aln.sort(key=key, reverse=reverse)
    got_names = [s.id for s in aln.sequences]
    if by_gaps:
        lengths = [ungapped[nm] for nm in got_names]
        check(lengths == sorted(lengths, reverse=reverse), "sort(key=...) does not order the rows by the key", "edit: sort by key",
              sorted(lengths, reverse=reverse), lengths)
    else:
        check(got_names == sorted(names, reverse=reverse), "sort() does not order the rows by sequence id", "edit: sort by id",
              sorted(names, reverse=reverse), got_names)
    check(text(aln) == [before[nm] for nm in got_names], "sort() moves the sequence ids but not their rows", "edit: sort keeps each row with its id",
          [before[nm] for nm in got_names], text(aln))


def mode_map(p):
    letters = DNA
    first = table(p, letters, count=2)            # target T over query Q
    q = first[1].replace("-", "")
    # second alignment: Q over a third sequence R, built on the letters of Q
    top, bottom = [], []
    for c in q:
        kind = p.int(0, 5)
        if kind == 0:
            top.append(c), bottom.append("-")
        else:
            if kind == 1:
                top.append("-"), bottom.append(p.pick(letters))
            top.append(c), bottom.append(c if p.int(0, 3) else p.pick(letters))
    second = ["".join(top), "".join(bottom)]
    if not second[1].replace("-", ""):
        return
    harness.note("target over query", first)
    harness.note("query over third", second)
    harness.code(f"first, second = {first!r}, {second!r}",
                 "build = lambda rows: Alignment([Seq(row.replace('-', '')) for row in rows], Alignment.parse_printed_alignment([row.encode() for row in rows])[1])",
                 "print(build(first).map(build(second)))", imports=IMPORTS)
    a, b = make(first, ["T", "Q"]), make(second, ["Q", "R"])
    with harness.rejects(strict=True) as r:
        mapped = a.map(b)
    if not r.ok:
        return
    via = {}
    for t, x in pairs(a):
        via[x] = t
    want = {(via[x], y) for x, y in pairs(b) if x in via}
    with harness.rejects(strict=True) as r:
        got = pairs(mapped)
    if not r.ok:
        return
    check(got == want, "A.map(B) aligns other letters than the ones aligned through the middle sequence", "map: composition", sorted(want), sorted(got))
    check(str(mapped.target.seq if hasattr(mapped.target, "seq") else mapped.target) == first[0].replace("-", "")
          and str(mapped.query.seq if hasattr(mapped.query, "seq") else mapped.query) == second[1].replace("-", ""),
          "A.map(B) does not keep the target of A and the query of B", "map: sequences")


def mode_reference(p):
    letters = DNA
    ref = "".join(p.pick(letters) for _ in range(p.int(1, 12)))
    alns, shown = [], []
    for k in range(p.int(1, 4)):
        top, bottom = [], []
        for c in ref:
            kind = p.int(0, 6)
            if kind == 0:
                top.append(c), bottom.append("-")
            else:
                if kind == 1:
                    for _ in range(p.int(1, 2)):
                        top.append("-"), bottom.append(p.pick(letters))
                top.append(c), bottom.append(c if p.int(0, 3) else p.pick(letters))
        rows = ["".join(top), "".join(bottom)]
        if not rows[1].replace("-", ""):
            continue
        shown.append(rows)
        alns.append(make(rows, ["ref", f"q{k + 1}"]))
    if not alns:
        return
    harness.note("pairwise alignments to the reference", shown)
    harness.code(f"pairs = {shown!r}",
                 "alignments = [Alignment([Seq(row.replace('-', '')) for row in rows], Alignment.parse_printed_alignment([row.encode() for row in rows])[1]) for rows in pairs]",
                 "print(Alignment.from_alignments_with_same_reference(alignments))", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        msa = Alignment.from_alignments_with_same_reference(alns)
        got_rows = text(msa)
    if not r.ok:
        return
    check(len(msa) == len(alns) + 1, "The merged alignment does not have one row for the reference and one for each query", "reference: rows",
          len(alns) + 1, len(msa))
    check(got_rows[0].replace("-", "") == ref, "The merged alignment changes the reference sequence", "reference: reference kept", ref, got_rows[0])
    for k, aln in enumerate(alns):
        want_query = shown[k][1].replace("-", "")
        check(got_rows[k + 1].replace("-", "") == want_query, "The merged alignment changes a query sequence", "reference: query kept", want_query,
              got_rows[k + 1])
        want, got = pairs(aln), pairs(msa, 0, k + 1)
        check(got == want, "The merged alignment aligns a query to other reference positions than its pairwise alignment does",
              "reference: pairs kept", sorted(want), sorted(got))


def mode_score(p):
    letters = p.pick([DNA, DNA, PROTEIN[:6]])
    s1 = "".join(p.pick(letters) for _ in range(p.int(1, 10)))
    s2 = "".join(p.pick(letters) for _ in range(p.int(1, 10)))
    aligner = PairwiseAligner()
    settings = {"mode": harness.setting("mode", p.pick(["global", "global", "local"]), "global")}
    values = [-3.0, -2.0, -1.0, -0.5, 0.0, 1.0, 2.0]
    settings["match_score"] = harness.setting("match_score", p.pick([1.0, 2.0, 3.0]), 1.0)
    settings["mismatch_score"] = harness.setting("mismatch_score", p.pick([0.0, -1.0, -2.0, -0.5]), 0.0)
    for name in ("open_gap_score", "extend_gap_score"):
        settings[name] = harness.setting(name, p.pick([0.0, -1.0, -2.0, -3.0, -0.5]), 0.0)
    extra = p.pick([None, None, "open_left_gap_score", "extend_right_gap_score", "open_internal_insertion_score", "extend_internal_deletion_score",
                    "end_gap_score", "open_end_deletion_score", "internal_gap_score", "left_insertion_score", "right_deletion_score",
                    "end_insertion_score", "extend_left_deletion_score"])
    if extra:
        settings[extra] = harness.setting(extra, p.pick(values[:5]), 0.0)
    wildcard = harness.setting("wildcard", p.pick([None, None, "A"]), None)
    use_matrix = letters != DNA and harness.setting("substitution_matrix", p.pick([None, "BLOSUM62", "PAM250"]), None)
    lines = ["aligner = PairwiseAligner()"] + [f"aligner.{k} = {v!r}" for k, v in settings.items()]
    with harness.rejects(strict=True) as r:
        for k, v in settings.items():
            setattr(aligner, k, v)
        if wildcard:
            aligner.wildcard = wildcard
            lines.append(f"aligner.wildcard = {wildcard!r}")
        if use_matrix:
            aligner.substitution_matrix = MATRICES and substitution_matrices.load(use_matrix)
            lines.append(f"aligner.substitution_matrix = substitution_matrices.load({use_matrix!r})")
    if not r.ok:
        return
    harness.note("sequences", (s1, s2))
    harness.code(*lines, f"alignments = aligner.align({s1!r}, {s2!r})", "alignment = alignments[0]",
                 "print(alignment.score, aligner.score(alignment.target, alignment.query), alignment.counts(aligner).score)", "print(alignment)",
                 imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        score = aligner.score(s1, s2)
        alignments = aligner.align(s1, s2)
        best = alignments[0] if len(alignments) else None
    if not r.ok:
        return
    str(aligner), repr(aligner)
    with harness.rejects(strict=True) as r:
        clone = pickle.loads(pickle.dumps(aligner))
        again = clone.score(s1, s2)
    if r.ok:
        check(abs(again - score) < 1e-9, "A PairwiseAligner copied with pickle gives another score", "score: pickle", score, again)
    if best is None:
        return
    check(abs(best.score - score) < 1e-9, "The best alignment's score differs from aligner.score for the same sequences", "score: align equals score",
          score, best.score)
    with harness.rejects(strict=True) as r:
        counted = best.counts(aligner).score
    if r.ok and not wildcard:
        check(abs(counted - best.score) < 1e-9, "counts(aligner).score differs from the score of the alignment that the aligner returned",
              "score: counts recompute the score", best.score, counted)
    plain = best.counts()
    rows = text(best)
    if settings["mode"] == "global":
        ident = sum(u == v and u != "-" for u, v in zip(*rows))
        gaps = sum((u == "-") != (v == "-") for u, v in zip(*rows))
        check((plain.identities, plain.gaps) == (ident, gaps), "counts() of an alignment from the aligner disagrees with its printed rows",
              "score: counts match the rows", (ident, gaps), (plain.identities, plain.gaps))
        if not extra and not wildcard and len(alignments) < 200:
            fogsaa = pickle.loads(pickle.dumps(aligner))
            with harness.rejects(strict=True) as r, warnings.catch_warnings(record=True) as warned:
                warnings.simplefilter("always")
                fogsaa.mode = "fogsaa"
                harness.code("aligner.mode = 'fogsaa'", f"print(aligner.score({s1!r}, {s2!r}))")
                other = fogsaa.score(s1, s2)
            # FOGSAA warns when the scores are outside the range in which it is exact.
            if r.ok and not warned and not use_matrix:
                check(abs(other - score) < 1e-9, "The FOGSAA algorithm finds another optimal score than dynamic programming", "score: fogsaa equals global",
                      score, other, priority=harness.MID)


def mode_matrix(p):
    kind = p.pick(["built", "built", "loaded"])
    if kind == "loaded":
        name = p.pick(MATRICES)
        harness.note("matrix", name)
        harness.code(f"matrix = substitution_matrices.load({name!r})", "import io",
                     "print((substitution_matrices.read(io.StringIO(format(matrix))) == matrix).all())", imports=IMPORTS)
        matrix = substitution_matrices.load(name)
        with harness.rejects(strict=True) as r:
            back = substitution_matrices.read(io.StringIO(format(matrix)))
        if r.ok:
            check(back.alphabet == matrix.alphabet and np.allclose(np.array(back), np.array(matrix), atol=0.051),
                  f"The built-in matrix {name} changes when it is printed and read back", "matrix: built-in read back", priority=harness.MID)
        u, v = p.pick(matrix.alphabet), p.pick(matrix.alphabet)
        i, j = matrix.alphabet.index(u), matrix.alphabet.index(v)
        check(matrix[u, v] == np.array(matrix)[i, j] == matrix[i, j], "A matrix gives another value by letter than by position", "matrix: letter lookup")
        return
    alphabet = p.pick(["ACGT", "ACGT", "TGCA", "ABC", "XY", "ACDEFGHIKL"])
    dims = harness.setting("dims", p.pick([2, 2, 1]), 2)
    size = len(alphabet)
    data = p.floats(size ** dims, -9, 9).round().reshape((size,) * dims)
    other = p.floats(size ** dims, -9, 9).round().reshape((size,) * dims)
    sub = "".join(c for c in alphabet if p.bool()) or alphabet[:1]
    if p.bool():
        sub = sub[::-1]
    op = p.pick(["+", "-", "*", "maximum", "negative", "abs", "sum", "T", "scalar"])
    harness.note("alphabet", alphabet)
    harness.note("data", data.tolist())
    harness.code(f"matrix = substitution_matrices.Array({alphabet!r}, dims={dims}, data=np.array({data.tolist()!r}))",
                 f"print(matrix.select({sub!r}))", "print(format(matrix))", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        a = substitution_matrices.Array(alphabet, dims=dims, data=data.copy())
        b = substitution_matrices.Array(alphabet, dims=dims, data=other.copy())
    if not r.ok:
        return
    u, v = p.pick(alphabet), p.pick(alphabet)
    i, j = alphabet.index(u), alphabet.index(v)
    if dims == 2:
        check(a[u, v] == data[i, j] == a[i, j], "A matrix gives another value by letter than the data it was built from", "matrix: letter lookup",
              data[i, j], a[u, v])
        row = a[u]
        check(np.array_equal(np.array(row), data[i]) and row.alphabet == alphabet, "A row taken by letter differs from the data", "matrix: row lookup",
              data[i].tolist(), np.array(row).tolist())
    else:
        check(a[u] == data[i] == a[i], "A one-dimensional array gives another value by letter than the data it was built from", "matrix: letter lookup",
              data[i], a[u])
    with harness.rejects(strict=True) as r:
        if op == "+":
            got, want = a + b, data + other
        elif op == "-":
            got, want = a - b, data - other
        elif op == "*":
            got, want = a * b, data * other
        elif op == "maximum":
            got, want = np.maximum(a, b), np.maximum(data, other)
        elif op == "negative":
            got, want = -a, -data
        elif op == "abs":
            got, want = abs(a), abs(data)
        elif op == "sum":
            got, want = a.sum(), data.sum()
        elif op == "T":
            got, want = a.T, data.T
        else:
            got, want = 2 * a + 1, 2 * data + 1
    if r.ok:
        check(np.array_equal(np.array(got), want), f"Arithmetic on a letter-indexed array ({op}) differs from NumPy on the same numbers", "matrix: arithmetic",
              np.asarray(want).tolist(), np.array(got).tolist())
        if op not in ("sum",):
            check(getattr(got, "alphabet", None) == alphabet, f"Arithmetic on a letter-indexed array ({op}) loses its alphabet", "matrix: alphabet kept",
                  alphabet, getattr(got, "alphabet", None), priority=harness.MID)
    with harness.rejects(strict=True) as r:
        picked = a.select(sub)
    if r.ok:
        idx = [alphabet.index(c) for c in sub]
        want = data[np.ix_(idx, idx)] if dims == 2 else data[idx]
        check(picked.alphabet == sub and np.array_equal(np.array(picked), want), "select() does not return the entries of the chosen letters",
              "matrix: select", want.tolist(), np.array(picked).tolist())
    with harness.rejects(strict=True) as r:
        printed = format(a)
        back = substitution_matrices.read(io.StringIO(printed))
    if r.ok:
        check(back.alphabet == alphabet and np.array_equal(np.array(back), data), "A letter-indexed array changes when it is printed and read back",
              "matrix: read back", data.tolist(), np.array(back).tolist())
    with harness.rejects():
        a.format("%.1f" if dims == 1 else ""), str(a), repr(a)
    keys = list(alphabet) if dims == 1 else [(x, y) for x in alphabet for y in alphabet]
    flat = dict(zip(keys, data.ravel().tolist()))
    harness.code("print(pickle.loads(pickle.dumps(matrix)), matrix.transpose(), matrix.copy())", imports=["import pickle"])
    with harness.rejects(strict=True) as r:
        listed, pickled, flipped, copied = dict(a.items()), pickle.loads(pickle.dumps(a)), a.transpose(), a.copy()
    if r.ok:
        check(listed == flat and dict(zip(a.keys(), a.values())) == flat, "items(), keys() or values() of a letter-indexed array differ from its data", "matrix: items", flat, listed)
        check(pickled.alphabet == alphabet and np.array_equal(np.array(pickled), data), "A letter-indexed array changes when it is pickled", "matrix: pickle",
              data.tolist(), np.array(pickled).tolist())
        check(np.array_equal(np.array(flipped), data.T) and np.array_equal(np.array(copied), data) and copied.alphabet == alphabet,
              "transpose() or copy() of a letter-indexed array gives other values", "matrix: transpose and copy", data.T.tolist(), np.array(flipped).tolist())
    harness.code(f"matrix.update({{{keys[0]!r}: 1.5}})")
    with harness.rejects(strict=True) as r:
        a.update({keys[0]: 1.5})
    if r.ok:
        flat[keys[0]] = 1.5
        check(np.array(a).ravel().tolist() == list(flat.values()), "update() of a letter-indexed array changes other entries than the ones it is given", "matrix: update",
              list(flat.values()), np.array(a).ravel().tolist())


RUN = {"table": mode_table, "edit": mode_edit, "map": mode_map, "reference": mode_reference, "score": mode_score, "matrix": mode_matrix}


THREE = {"A": "ALA", "C": "CYS", "G": "GLY", "T": "THR"}


def other_rows(p):
    """Rows and columns of an alignment whose sequences are lists, or with a row on the reverse strand, against a plain table."""
    kind = p.pick(["lists", "reverse strand"])
    rows = table(p, DNA, count=p.int(2, 3), width=p.int(4, 20))
    n, width = len(rows), len(rows[0])
    coordinates = Alignment.parse_printed_alignment([r.encode() for r in rows])[1]
    harness.feature("other rows", kind)
    harness.note("rows", rows)
    plain = [r.replace("-", "") for r in rows]
    back = None
    if kind == "lists":
        want = [[THREE.get(c) for c in r] for r in rows]
        sequences = [[THREE[c] for c in s] for s in plain]
        source = repr(sequences)
        sequences = [list(s) for s in sequences]
    else:
        want = list(rows)
        back = p.int(0, n - 1)
        if not any(rows[back][k] != "-" and any(rows[m][k] != "-" for m in range(n) if m != back) for k in range(width)):
            return  # nothing aligns to this row, so its coordinates alone do not say which strand it is on
        coordinates[back] = len(plain[back]) - coordinates[back]
        plain[back] = plain[back][::-1].translate(COMPLEMENT)
        sequences, source = [Seq(s) for s in plain], f"[Seq(s) for s in {plain!r}]"
    harness.code(f"alignment = Alignment({source}, np.array({coordinates.tolist()!r}))", imports=IMPORTS)
    aln = Alignment(sequences, coordinates)

    def pick(line, columns):
        return "".join(line[k] for k in columns) if isinstance(line, str) else [line[k] for k in columns]

    i, j = p.int(0, n - 1), p.int(0, width - 1)
    a, b = sorted((p.int(0, width), p.int(0, width)))
    step = p.pick([2, 3, -1])
    chosen = sorted({p.int(0, width - 1) for _ in range(p.int(1, 4))})
    letter = want[i][j] if want[i][j] is not None else "-"
    for name, call, get, expected in (
        ("row", f"alignment[{i}]", lambda: aln[i], want[i]),
        ("one letter", f"alignment[{i}, {j}]", lambda: aln[i, j], letter),
        ("row slice", f"alignment[{i}, {a}:{b}]", lambda: aln[i, a:b], want[i][a:b]),
        ("row slice with a step", f"alignment[{i}, ::{step}]", lambda: aln[i, ::step], want[i][::step]),
        ("chosen columns of a row", f"alignment[{i}, {chosen}]", lambda: aln[i, chosen], pick(want[i], chosen)),
        ("block", f"alignment[:, {a}:{b}][{i}]", lambda: aln[:, a:b][i], want[i][a:b]),
        ("every second column", f"alignment[:, ::2][{i}]", lambda: aln[:, ::2][i], want[i][::2]),
    ):
        if name in ("block", "every second column"):
            picked = range(a, b) if name == "block" else range(0, width, 2)
            keep = [k for k in picked if any(w[k] not in (None, "-") for w in want)]  # a column of gaps only may go away
            if len(keep) < len(picked) or not keep:
                continue
            # A block that holds a reverse row next to gaps only comes back empty. The align_files target reports this bug for any alignment.
            if name == "block" and back is not None and any(want[back][k] != "-" for k in picked) and not any(
                    want[back][k] != "-" and any(want[m][k] != "-" for m in range(n) if m != back) for k in picked):
                continue
        got = get()
        if got != expected:
            harness.code(f"part = {call}", "print(part)")
        what = "lists" if kind == "lists" else "sequences with a reverse strand"
        check(got == expected, f"{name.capitalize()} of an alignment of {what} is wrong", f"{kind}: {name}", expected, got)


def over(p, seq, strand, gaps=(0, 1, 2, -1, -2)):
    """An alignment of `seq` with a second sequence, on the given strand of it: coordinates, second sequence, and the matching positions."""
    top, bottom, i, j, other, match = [0], [0], 0, 0, "", {}
    while i < len(seq):
        size = p.int(2, 8)
        for c in seq[i:i + size]:
            match[i], i, j = j, i + 1, j + 1
            other += c if p.int(0, 7) else p.pick(DNA)
        top.append(i), bottom.append(j)
        gap = p.pick(gaps)
        if i < len(seq) and gap > 0:
            j, other = j + gap, other + "".join(p.pick(DNA) for _ in range(gap))
        elif gap < 0 and i - gap < len(seq):
            i -= gap
        if (i, j) != (top[-1], bottom[-1]):
            top.append(i), bottom.append(j)
    bottom = np.array(bottom)
    if strand == "-":
        other, bottom = other[::-1].translate(COMPLEMENT), len(other) - bottom
        match = {a: len(other) - 1 - b for a, b in match.items()}
    return np.array([top, bottom.tolist()]), other, match


def chains(p):
    """``map`` when an alignment is on the reverse strand, and ``mapall``: a protein alignment turned into one of the genes."""
    if p.bool():
        first, second = p.pick("+-"), p.pick("+-")
        target = "".join(p.pick(DNA) for _ in range(p.int(4, 30)))
        c1, middle, m1 = over(p, target, first)
        c2, last, m2 = over(p, middle, second)
        harness.feature("chain", first, second)
        harness.note("strands", first + second)
        harness.code(f"first = Alignment([Seq({target!r}), Seq({middle!r})], np.array({c1.tolist()}))",
                     f"second = Alignment([Seq({middle!r}), Seq({last!r})], np.array({c2.tolist()}))", "mapped = first.map(second)",
                     "found = sorted([int(a), int(b)] for a, b in zip(*mapped.indices) if a >= 0 and b >= 0)", imports=IMPORTS)
        want = sorted((a, m2[b]) for a, b in m1.items() if b in m2)
        if not want:
            return
        mapped = Alignment([Seq(target), Seq(middle)], c1).map(Alignment([Seq(middle), Seq(last)], c2))
        got = sorted(pairs(mapped))
        check(got == want, "A.map(B) aligns other letters than the ones aligned through the middle sequence when one of them is on the reverse strand",
              "map: composition (reverse strand)" if "-" in first + second else "map: composition", want, got)
        return
    rows = table(p, PROTEIN, count=p.int(2, 4), width=p.int(3, 12))
    genes, lines, parts, want = [], [], [], []
    for row in rows:
        size, skip = len(row.replace("-", "")), p.pick([0, 0, 0, 5])
        gene = "".join(p.pick(DNA) for _ in range(skip + 3 * size))
        codons = iter([gene[k:k + 3] for k in range(skip, len(gene), 3)])
        want.append("".join("---" if c == "-" else next(codons) for c in row))
        genes.append(gene), parts.append([[0, size], [skip, len(gene)]])
    harness.feature("mapall", len(rows))
    code(rows, f"genes, parts = {genes!r}, {parts!r}", "to_genes = [Alignment([record.seq, Seq(gene)], np.array(part)) for record, gene, part in zip(records, genes, parts)]",
         "codons = alignment.mapall(to_genes)", "found = [str(codons[i]) for i in range(len(codons))]")
    aln = make(rows)
    codons = aln.mapall([Alignment([record.seq, Seq(gene)], np.array(part)) for record, gene, part in zip(aln.sequences, genes, parts)])
    got = text(codons)
    check(got == want, "mapall() turns a protein alignment into another alignment of the genes than the codons give", "mapall: codons", want, got)


def lifted(p):
    """``mapall`` as the tutorial uses it: every row of a genome alignment is moved to a newer assembly of its genome."""
    rows = table(p, DNA, count=2, width=p.int(4, 24))
    aln = make(rows)
    plain = [r.replace("-", "") for r in rows]
    strands = [p.pick("++-"), p.pick("++-")]
    # Letters that are new in both assemblies at one place have no defined order, so only the first one gets new letters.
    lifts = [over(p, plain[0], strands[0]), over(p, plain[1], strands[1], gaps=(0, 0, -1, -2))]
    harness.feature("lift", *strands)
    harness.note("strands in the new assemblies", strands)
    code(rows, f"new = {[o[1] for o in lifts]!r}  # the same regions in newer assemblies", f"parts = {[o[0].tolist() for o in lifts]}",
         "lifts = [Alignment([record.seq, Seq(text)], np.array(part)) for record, text, part in zip(records, new, parts)]", "lifted = alignment.mapall(lifts)",
         "found = sorted([int(a), int(b)] for a, b in zip(*lifted.indices) if a >= 0 and b >= 0)")
    want = sorted((lifts[0][2][i], lifts[1][2][j]) for i, j in pairs(aln) if i in lifts[0][2] and j in lifts[1][2])
    try:
        got = sorted(pairs(aln.mapall([Alignment([Seq(s), Seq(o[1])], o[0]) for s, o in zip(plain, lifts)])))
    except ValueError as e:
        got = f"ValueError: {e}"  # the alignment that mapall() made contradicts itself
    check(got == want, "mapall() aligns other letters than the lifted rows share" + (" when a region is reversed in the new assembly" if "-" in strands else ""),
          "mapall: lifted rows" + (" (reverse strand)" if "-" in strands else ""), want, got)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode)
    RUN[mode](p)
    if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        other_rows(p)
    if p.remaining() and p.int(0, 3) == 3:
        (lifted if p.int(0, 2) == 2 else chains)(p)


def seeds():
    """Per mode, short inputs (defaults) and long inputs with mixed bytes, so that every option has a seed."""
    short = [bytes([j * 41 % 256] * (10 + 7 * j)) for j in range(5)]
    mixed = [bytes((j * 53 + k * (2 * j + 7) + (k * k) % 11) % 256 for k in range(60 + 30 * j)) for j in range(8)]
    return [fill + bytes([i]) for i in range(len(MODES)) for fill in short + mixed]


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=10)
