#!/usr/bin/env python3
"""Fuzz what Biotite does with alignments: multiple alignment, CIGAR, identity, A3M, FASTA and profiles.

Each input is a random gapped alignment of two to six sequences (or sequences for
``align_multiple``) and the options of the function under test. The references are plain counts over
the text of the alignment. Checks:

1. ``align_multiple`` keeps every sequence complete and in order, for any gap penalty and guide tree.
2. A pairwise alignment written as a CIGAR string reads back as the same alignment.
3. Identities, terminal gaps, gap removal and the alignment score equal counts over the columns.
4. ``SequenceProfile`` counts, probabilities, log-odds and consensus follow from the columns.
5. An alignment written to FASTA or A3M reads back as the same alignment.
"""

import io

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence as seq
    import biotite.sequence.align as align
    import biotite.sequence.io.fasta as fasta
    import biotite.sequence.phylo as phylo

IMPORTS = ["import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align", "import biotite.sequence.phylo as phylo",
           "import biotite.sequence.io.fasta as fasta"]
WHY = "Everything computed from an alignment (identity, conservation, mapped positions) rests on these columns."


def rows(alignment):
    """Gapped text of an alignment, from its trace alone."""
    return ["".join("-" if i == -1 else str(s[int(i)]) for i in alignment.trace[:, k]) for k, s in enumerate(alignment.sequences)]


def draw_rows(p, pool, count):
    """``count`` gapped strings of equal length without an empty column; every row has a symbol."""
    width = p.int(1, 14)
    base = btgen.letters(p, pool, width, width)
    out = []
    for _ in range(count):
        row = [p.pick(pool) if p.int(0, 4) == 4 else c for c in base]
        for _ in range(p.int(0, 3)):
            start = p.int(0, width - 1)
            for i in range(start, min(width, start + p.int(1, 4))):
                row[i] = "-"
        if p.int(0, 3) == 3:  # an end gap
            k = p.int(1, width)
            row[:k] = "-" * k
        if set(row) == {"-"}:
            row[p.int(0, width - 1)] = p.pick(pool)
        out.append(row)
    keep = [i for i in range(width) if any(r[i] != "-" for r in out)]
    return ["".join(r[i] for i in keep) for r in out]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.int(0, 5)
    protein = p.bool()
    pool = btgen.PROT if protein else btgen.NUC
    cls = seq.ProteinSequence if protein else seq.NucleotideSequence
    if mode == 0:
        return multiple(p, pool, cls)
    text = draw_rows(p, pool, 2 if mode == 1 else p.int(2, 6))
    harness.note("alignment", "\n".join(text))
    harness.code(f"alignment = align.Alignment.from_strings({text!r}, seq.{cls.__name__})", imports=IMPORTS)
    alignment = align.Alignment.from_strings(text, cls)
    harness.check(rows(alignment) == text == alignment.get_gapped_sequences(), "Alignment.from_strings does not keep the gapped strings", check="from_strings round trip",
                  expected=text, got=alignment.get_gapped_sequences(), why=WHY)
    [None, cigar, columns, profile, files, scores][mode](p, alignment, text, cls)


def multiple(p, pool, cls):
    first = btgen.letters(p, pool, 1, 16)
    texts = [first] + [btgen.related(p, first, pool, 18) if p.int(0, 3) else btgen.letters(p, pool, 1, 16) for _ in range(p.int(1, 4))]
    n = len(texts)
    gap = p.pick([-1, -5, (-5, -1), (-2, -2), (-10, 0)])
    terminal = harness.setting("terminal_penalty", p.bool(), True)
    if p.bool():
        matrix, src = (p.int(1, 5), p.int(-5, 0)), None
    elif cls is seq.ProteinSequence:
        matrix, src = align.SubstitutionMatrix.std_protein_matrix(), "align.SubstitutionMatrix.std_protein_matrix()"
    else:
        matrix, src = align.SubstitutionMatrix.std_nucleotide_matrix(), "align.SubstitutionMatrix.std_nucleotide_matrix()"
    kwargs, more = {}, ""
    if p.int(0, 2) == 2:
        d = np.zeros((n, n))
        for i in range(n):
            for j in range(i):
                d[i, j] = d[j, i] = p.int(0, 9)
        kwargs["distances"], more = d, f", distances=np.array({d.tolist()})"
    harness.note("sequences", texts)
    harness.code(f"sequences = [seq.{cls.__name__}(s) for s in {texts!r}]",
                 f"alignment, order, tree, distances = align.align_multiple(sequences, {src or matrix}, gap_penalty={gap}, terminal_penalty={terminal}{more})",
                 "print(alignment)", "print(order)", imports=IMPORTS)
    sequences = [cls(s) for s in texts]
    with harness.rejects(ValueError) as r:  # sequences without anything in common have no finite distance
        alignment, order, tree, distances = align.align_multiple(sequences, matrix, gap_penalty=gap, terminal_penalty=terminal, **kwargs)
    if not r.ok:
        return
    got = rows(alignment)
    harness.check([g.replace("-", "") for g in got] == texts, "align_multiple loses or reorders symbols of a sequence", check="multiple: made of the inputs",
                  expected=texts, got=got, why=WHY)
    harness.check(not any(set(c) == {"-"} for c in zip(*got)), "align_multiple returns a column of gaps only", check="multiple: no empty column", got=got, why=WHY,
                  priority=harness.MID)
    harness.check(sorted(np.asarray(order).tolist()) == list(range(n)), "align_multiple returns an order that does not name every sequence once",
                  check="multiple: order", expected=list(range(n)), got=np.asarray(order).tolist(), why=WHY)
    harness.check(sorted(phylo.get_leaves(tree)) == list(range(n)), "align_multiple returns a guide tree without some of the sequences", check="multiple: tree leaves",
                  expected=list(range(n)), got=sorted(phylo.get_leaves(tree)), why=WHY)
    d = np.asarray(distances)
    harness.check(np.array_equal(d, d.T), "align_multiple returns distances that are not symmetric", check="multiple: symmetric distances", got=d.tolist(), why=WHY)
    if n == 2 and not kwargs:  # one pair: nothing progressive about it
        best = align.align_optimal(*sequences, matrix, gap_penalty=gap, terminal_penalty=terminal, score_only=True)
        have = align.score(alignment, matrix, gap, terminal)
        harness.check(have == best, "align_multiple of two sequences is not an optimal alignment of them", check="multiple of two is optimal", expected=best, got=have, why=WHY)


def cigar(p, alignment, text, cls):
    ref, sgm = (0, 1) if p.bool() else (1, 0)
    options = dict(distinguish_matches=p.bool(), hard_clip=p.bool(), include_terminal_gaps=p.bool())
    as_string = p.bool()
    lo, hi = (p.int(0, 3), p.int(0, 3)) if p.bool() else (0, 0)  # symbols outside of the alignment are clipped
    width = len(text[0])
    if lo + hi < width:
        harness.code(f"alignment = alignment[{lo}:{width - hi}]")
        alignment = alignment[lo: width - hi]
    else:
        lo = hi = 0
    before = [sum(c != "-" for c in t[:lo]) for t in text]
    text = [t[lo: width - hi] for t in text]
    a, b = text[ref], text[sgm]
    cols = [i for i in range(len(a)) if a[i] != "-" and b[i] != "-"]
    if not cols:
        return
    harness.code(f"cigar = align.write_alignment_to_cigar(alignment, {ref}, {sgm}, {', '.join(f'{k}={v}' for k, v in options.items())}, as_string={as_string})", "print(cigar)")
    out = align.write_alignment_to_cigar(alignment, ref, sgm, as_string=as_string, **options)
    # A CIGAR starts and ends at the segment. Reference positions outside of it are left out unless asked for.
    inside = [i for i, c in enumerate(b) if c != "-"]
    first, last = inside[0], inside[-1]
    kept = [i for i in range(len(a)) if options["include_terminal_gaps"] or first <= i <= last]
    want = ["".join(a[i] for i in kept), "".join(b[i] for i in kept)]
    position = before[ref] + sum(c != "-" for c in a[: kept[0]])
    segment = alignment.sequences[sgm]
    if options["hard_clip"]:
        segment = segment[before[sgm]: before[sgm] + sum(c != "-" for c in want[1])]
    harness.code(f"print(align.read_alignment_from_cigar(cigar, {position}, alignment.sequences[{ref}], seq.{cls.__name__}({str(segment)!r})))")
    again = align.read_alignment_from_cigar(out, position, alignment.sequences[ref], segment)
    harness.check(rows(again) == want, "An alignment changes when it is written as a CIGAR string and read back", check="CIGAR round trip", expected=want, got=rows(again),
                  why="CIGAR strings are how SAM and BAM files store alignments; a wrong one moves every base after it.")


def count_identity(texts, mode):
    cols = list(zip(*texts))
    if mode == "not_terminal":
        first = max(min(i for i, c in enumerate(t) if c != "-") for t in texts)
        last = min(max(i for i, c in enumerate(t) if c != "-") for t in texts)
        length = last + 1 - first
    elif mode == "all":
        length = len(cols)
    else:
        length = min(len(t.replace("-", "")) for t in texts)
    matches = sum(len(set(c)) == 1 and c[0] != "-" for c in cols)
    return None if length <= 0 else matches / length


def columns(p, alignment, text, cls):
    mode = harness.setting("mode", p.pick(["not_terminal", "all", "shortest"]), "not_terminal")
    harness.code(f"print(align.get_sequence_identity(alignment, {mode!r}), align.get_pairwise_sequence_identity(alignment, {mode!r}))",
                 "print(align.find_terminal_gaps(alignment))", "print(align.remove_gaps(alignment))")
    want = count_identity(text, mode)
    if want is not None:
        got = align.get_sequence_identity(alignment, mode)
        harness.check(abs(got - want) < 1e-6, "get_sequence_identity gives the wrong identity", check=f"identity ({mode})", expected=want, got=got, why=WHY)
    pairs = [[count_identity([a, b], mode) for b in text] for a in text]
    if all(v is not None for row in pairs for v in row):
        got = align.get_pairwise_sequence_identity(alignment, mode)
        harness.check(np.allclose(got, pairs, atol=1e-6), "get_pairwise_sequence_identity gives the wrong identities", check=f"pairwise identity ({mode})",
                      expected=pairs, got=np.asarray(got).tolist(), why=WHY)
    first = max(min(i for i, c in enumerate(t) if c != "-") for t in text)
    last = min(max(i for i, c in enumerate(t) if c != "-") for t in text)
    if first <= last:
        got = tuple(int(x) for x in align.find_terminal_gaps(alignment))
        harness.check(got == (first, last + 1), "find_terminal_gaps gives the wrong columns", check="terminal gaps", expected=(first, last + 1), got=got, why=WHY)
        got = rows(align.remove_terminal_gaps(alignment))
        want = [t[first: last + 1] for t in text]
        harness.check(got == want, "remove_terminal_gaps keeps the wrong columns", check="remove terminal gaps", expected=want, got=got, why=WHY)
    keep = [i for i, c in enumerate(zip(*text)) if "-" not in c]
    got, want = rows(align.remove_gaps(alignment)), ["".join(t[i] for i in keep) for t in text]
    harness.check(got == want, "remove_gaps keeps the wrong columns", check="remove gaps", expected=want, got=got, why=WHY)
    # slicing and selecting sequences
    lo, hi = p.int(0, len(text[0])), p.int(0, len(text[0]))
    step = p.pick([None, 2, -1])
    harness.code(f"print(alignment[{lo}:{hi}:{step}])")
    got, want = rows(alignment[lo:hi:step]), [t[lo:hi:step] for t in text]
    harness.check(got == want, "Slicing an alignment gives the wrong columns", check="alignment slice", expected=want, got=got, why=WHY)
    pick = [p.int(0, len(text) - 1) for _ in range(p.int(1, 3))]
    harness.code(f"print(alignment[:, {pick}])")
    got, want = rows(alignment[:, pick]), [text[i] for i in pick]
    harness.check(got == want, "Selecting sequences of an alignment gives the wrong rows", check="alignment rows", expected=want, got=got, why=WHY)
    codes = align.get_codes(alignment)
    alph = alignment.sequences[0].alphabet
    want = [[-1 if c == "-" else s.alphabet.encode(c) for c in t] for s, t in zip(alignment.sequences, text)]
    harness.check(np.asarray(codes).tolist() == want, "get_codes gives the wrong codes", check="codes", expected=want, got=np.asarray(codes).tolist(), why=WHY)
    want = [[None if c == "-" else c for c in t] for t in text]
    got = [[None if c is None else str(c) for c in t] for t in align.get_symbols(alignment)]
    harness.check(got == want, "get_symbols gives the wrong symbols", check="symbols", expected=want, got=got, why=WHY)
    del alph


def profile(p, alignment, text, cls):
    pseudo = harness.setting("pseudocount", p.pick([0, 1, 5]), 0)
    harness.code("profile = seq.SequenceProfile.from_alignment(alignment)", "print(profile)", "print(profile.to_consensus())",
                 f"print(profile.probability_matrix({pseudo}), profile.log_odds_matrix(pseudocount={pseudo}))")
    prof = seq.SequenceProfile.from_alignment(alignment)
    symbols = [str(x) for x in prof.alphabet.get_symbols()]
    want = [[sum(t[i] == s for t in text) for s in symbols] for i in range(len(text[0]))]
    harness.check(prof.symbols.tolist() == want, "SequenceProfile.from_alignment counts the wrong symbols", check="profile counts", got=prof.symbols.tolist(), expected=want, why=WHY)
    gaps = [sum(t[i] == "-" for t in text) for i in range(len(text[0]))]
    harness.check(prof.gaps.tolist() == gaps, "SequenceProfile.from_alignment counts the wrong gaps", check="profile gaps", got=prof.gaps.tolist(), expected=gaps, why=WHY)
    counts, k = np.array(want, dtype=float), len(symbols)
    ppm = (counts + pseudo / k) / (counts.sum(1, keepdims=True) + pseudo)
    got = prof.probability_matrix(pseudo)
    harness.check(np.allclose(got, ppm, rtol=1e-5, atol=1e-7), "SequenceProfile.probability_matrix does not follow its formula", check="profile probabilities",
                  expected=ppm.tolist(), got=got.tolist(), why=WHY)
    background = None
    if p.bool():
        w = np.array([p.int(1, 9) for _ in range(k)], dtype=float)
        background = w / w.sum()
    with np.errstate(divide="ignore"):
        want = np.log2(ppm / (background if background is not None else 1 / k))
    got = prof.log_odds_matrix(background, pseudo)
    harness.check(np.allclose(got, want, rtol=1e-4, atol=1e-5), "SequenceProfile.log_odds_matrix does not follow its formula", check="profile log-odds",
                  expected=want.tolist(), got=got.tolist(), why=WHY)
    query = "".join(p.pick(text)[i] for i in range(len(text[0]))).replace("-", symbols[0])
    s = cls(query)
    if s.alphabet == prof.alphabet:
        product = float(np.prod([ppm[i][symbols.index(c)] for i, c in enumerate(query)]))
        got = float(prof.sequence_probability(s, pseudo))
        harness.code(f"print(profile.sequence_probability(seq.{cls.__name__}({query!r}), {pseudo}))")
        harness.check(abs(got - product) <= 1e-5 * product + 1e-12, "SequenceProfile.sequence_probability is not the product of the probabilities",
                      check="profile sequence probability", expected=product, got=got, why=WHY)
        total = float(sum(want[i][symbols.index(c)] for i, c in enumerate(query)))
        got = float(prof.sequence_score(s, background, pseudo))
        harness.check(got == total or abs(got - total) < 1e-3, "SequenceProfile.sequence_score is not the sum of the log-odds", check="profile sequence score",
                      expected=total, got=got, why=WHY)
    consensus = prof.to_consensus(as_general=p.bool())
    harness.check(len(consensus) == len(text[0]), "SequenceProfile.to_consensus has the wrong length", check="consensus length", expected=len(text[0]), got=len(consensus), why=WHY)
    for i, c in enumerate(consensus):
        top = {s for s, x in zip(symbols, prof.symbols[i]) if x == prof.symbols[i].max()}
        if cls is seq.NucleotideSequence:
            named = {str(x) for x in seq.NucleotideSequence.unambiguous_alphabet().get_symbols()}
            meaning = {"R": "AG", "Y": "CT", "W": "AT", "S": "CG", "M": "AC", "K": "GT", "H": "ACT", "B": "CGT", "V": "ACG", "D": "AGT", "N": "ACGT"}
            ok = set(meaning.get(str(c), str(c))) == top or str(c) in top
            del named
        else:
            ok = str(c) in top or (len(top) > 1 and str(c) in "BZX")
        harness.check(ok, "SequenceProfile.to_consensus picks a symbol that is not the most common one", check="consensus symbol", expected=sorted(top), got=str(c), why=WHY)


def files(p, alignment, text, cls):
    if p.bool():
        names = [f"s{i}" for i in range(len(text))]
        harness.code("file = fasta.FastaFile()", f"fasta.set_alignment(file, alignment, {names!r})", "print(file)", f"print(fasta.get_alignment(file, seq_type=seq.{cls.__name__}))")
        file = fasta.FastaFile(chars_per_line=p.pick([None, 80, 3, 1]))
        fasta.set_alignment(file, alignment, names)
        buffer = io.StringIO()
        file.write(buffer)
        again = fasta.get_alignment(fasta.FastaFile.read(io.StringIO(buffer.getvalue())), seq_type=cls)
        harness.check(rows(again) == text, "An alignment changes when it is written to FASTA and read back", check="FASTA alignment round trip", expected=text, got=rows(again), why=WHY)
        return
    couples = [["".join(c) for c in zip(*(c for c in zip(text[0], t) if c != ("-", "-")))] for t in text[1:]]
    pairs = [align.Alignment.from_strings(c, cls) for c in couples]
    query, labels = "query", [f"t{i}" for i in range(len(pairs))]
    harness.code("pairs = [align.Alignment.from_strings(c, seq.%s) for c in %r]" % (cls.__name__, couples), "file = fasta.FastaFile()",
                 f"fasta.set_a3m_alignments(file, pairs, {query!r}, {labels!r})", "print(file)", f"for a in fasta.get_a3m_alignments(file, seq_type=seq.{cls.__name__}): print(a)")
    file = fasta.FastaFile()
    with harness.rejects(strict=True) as r:
        fasta.set_a3m_alignments(file, pairs, query, labels)
    if not r.ok:
        return
    again = fasta.get_a3m_alignments(file, seq_type=cls)
    harness.check(len(again) == len(pairs), "An A3M file gives another number of alignments than were written", check="A3M count", expected=len(pairs), got=len(again), why=WHY)
    for x, a in zip(again, pairs):
        want = list(zip(*rows(a)))
        got = list(zip(*rows(x)))
        # the order of an insertion next to a deletion is not stored in A3M
        harness.check([c for c in got if "-" not in c] == [c for c in want if "-" not in c] and sorted(got) == sorted(want),
                      "An alignment changes when it is written to A3M and read back", check="A3M round trip", expected=rows(a), got=rows(x), why=WHY)


def scores(p, alignment, text, cls):
    match, mismatch = p.int(1, 6), p.int(-6, 0)
    affine = p.bool()
    opening = p.pick([-1, -3, -10])
    extend = max(opening, p.pick([-1, 0, -2])) if affine else opening
    gap = (opening, extend) if affine else opening
    harness.code(f"print(align.score(alignment, ({match}, {mismatch}), {gap}, True))")
    want = 0
    for i in range(len(text[0])):
        for a in range(len(text)):
            for b in range(a):
                x, y = text[a][i], text[b][i]
                if x != "-" and y != "-":
                    want += match if x == y else mismatch
    for t in text:  # each row pays for its own gaps
        k = 0
        for c in t + "x":
            if c == "-":
                k += 1
            elif k:
                want += opening + extend * (k - 1)
                k = 0
    if len(text) == 2:
        got = align.score(alignment, (match, mismatch), gap, True)
        harness.check(got == want, "score() does not add up the columns of the alignment", check="alignment score", expected=want, got=got, why=WHY)
    else:  # the pairs of matches of a wider alignment, with gaps of no cost
        harness.output("score", align.score(alignment, (match, mismatch), gap, p.bool()))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(6))
