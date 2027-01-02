#!/usr/bin/env python3
"""Fuzz scikit-bio's sequence objects against plain Python text and Biopython.

Each input is a DNA, RNA or protein sequence of ordinary length, with gaps, ambiguous letters and metadata
for each position. Checks:

1. Complement, reverse complement, transcription and GC content equal Biopython's.
2. Searching, counting, k-mers, slicing, replacing and joining equal the same operation on text.
3. Motifs, gap and ambiguity masks equal a regular expression on the text.
4. Metadata of each position and of intervals stay with their letters when the sequence is reversed, cut or joined.
5. The genetic codes translate as Biopython does, in all six frames and with every start and stop setting.
"""

import itertools
import re

import numpy as np
from Bio.Data import CodonTable
from Bio.Seq import Seq
from Bio.SeqUtils import gc_fraction
from skgen import DEGENERATE, IUPAC, LETTERS, equal, exact, rng, sequence

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import DNA, RNA, GeneticCode, Protein, Sequence, SubstitutionMatrix

TYPES = {"DNA": DNA, "RNA": RNA, "Protein": Protein}
IMPORTS = ["from skbio import DNA, RNA, GeneticCode, Protein, Sequence"]
WHY = "Sequence operations are the first step of an analysis: every later step uses the wrong letters or positions."


def draw(p, gen, kinds=("DNA", "RNA", "Protein"), gaps=True):
    kind = p.pick(kinds)
    letters = sequence(gen, p.int(20, 150), kind, p.pick([0, 0, 0.05]), p.pick([0, 0, 0.1]) if gaps else 0)
    harness.note("sequence", f"{kind}: {letters}")
    harness.feature(kind, "-" in letters)
    return kind, letters


def bases(p, gen):
    kind, s = draw(p, gen, ("DNA", "RNA"))
    seq = TYPES[kind](s)
    harness.code(f"seq = {kind}({s!r})", imports=IMPORTS)
    bio = Seq(s)
    bio_complement = bio.complement() if kind == "DNA" else bio.complement_rna()
    harness.code("print(str(seq.complement()), str(seq.reverse_complement()))")
    exact(str(seq.complement()), str(bio_complement), "complement differs from Biopython", "complement equals Biopython", WHY)
    exact(str(seq.reverse_complement()), str(bio_complement)[::-1], "reverse_complement differs from Biopython", "reverse complement equals Biopython", WHY)
    exact(str(seq.complement(reverse=True)), str(bio_complement)[::-1], "complement(reverse=True) differs from Biopython", "complement(reverse=True) equals Biopython", WHY)
    exact(bool(seq.is_reverse_complement(seq.reverse_complement())), True, "A sequence is not the reverse complement of its reverse complement", "is_reverse_complement", WHY)
    if kind == "DNA":
        harness.code("print(str(seq.transcribe()))")
        exact(str(seq.transcribe()), str(bio.transcribe()), "transcribe differs from Biopython", "transcribe equals Biopython", WHY)
    else:
        harness.code("print(str(seq.reverse_transcribe()))")
        exact(str(seq.reverse_transcribe()), str(bio.back_transcribe()), "reverse_transcribe differs from Biopython", "reverse_transcribe equals Biopython", WHY)
    harness.code("print(seq.gc_content(), seq.gc_frequency())")
    exact(int(seq.gc_frequency()), s.count("G") + s.count("C") + s.count("S"), "gc_frequency does not count G, C and S", "gc_frequency", WHY)
    if "-" not in s:  # Biopython leaves gaps out of the length
        equal(seq.gc_content(), gc_fraction(s, "ignore"), "gc_content differs from Biopython's gc_fraction", "gc_content equals Biopython", WHY)


def masks(p, gen):
    kind, s = draw(p, gen)
    seq = TYPES[kind](s)
    harness.code(f"seq = {kind}({s!r})", imports=IMPORTS)
    ambiguous, plain = DEGENERATE[kind], LETTERS[kind] + ("OU" if kind == "Protein" else "")
    for name, letters in [("gaps", "-."), ("degenerates", ambiguous), ("definites", plain), ("nondegenerates", plain)]:
        harness.code(f"print(seq.{name}().tolist())")
        exact(getattr(seq, name)().tolist(), [c in letters for c in s], f"{name}() marks the wrong positions", f"{name} mask", WHY)
        exact(bool(getattr(seq, f"has_{name}")()), any(c in letters for c in s), f"has_{name}() disagrees with the letters", f"has_{name}", WHY)
    harness.code("print(str(seq.degap()))")
    exact(str(seq.degap()), s.replace("-", ""), "degap removes the wrong letters", "degap", WHY)
    how = p.pick(["wild", "gap", "del"])
    wild = {"wild": "X" if kind == "Protein" else "N", "gap": "-", "del": ""}[how]
    harness.code(f"print(str(seq.to_definites({how!r})))")
    exact(str(seq.to_definites(how)), "".join(wild if c in ambiguous else c for c in s), f"to_definites({how!r}) changes the wrong letters", f"to_definites {how}", WHY)
    least = p.int(1, 4)
    patterns = [("purine-run", "[AGR]"), ("pyrimidine-run", "[CTUY]")] if kind != "Protein" else [("N-glycosylation", None)]
    for name, group in patterns:
        ignore = p.bool()
        harness.code(f"print([str(seq[m]) for m in seq.find_motifs({name!r}, min_length={least}{', ignore=seq.gaps()' if ignore else ''})])")
        found = [(m.start, m.stop) for m in seq.find_motifs(name, min_length=least, ignore=seq.gaps() if ignore else None)]
        if group:
            gap = "-*" if ignore else ""
            want = [m.span(1) for m in re.finditer(f"({group}(?:{gap}{group}){{{least - 1},}})", s)]
        else:
            letter = "[^PX-]" if ignore else "[^PX]"
            continue_ = "-*" if ignore else ""
            want = [m.span(1) for m in re.finditer(f"(N{continue_}{letter}{continue_}[ST]{continue_}{letter})", s)] if least <= 4 else []
        exact(found, want, f"find_motifs({name!r}) finds other places than a regular expression", f"find_motifs {name}", WHY)
    if kind != "Protein" and sum(c in ambiguous for c in s) <= 4:
        few = s[:60]
        n = int(np.prod([len(IUPAC.get(c, "x")) for c in few]))
        if n <= 256:
            harness.code("print(sorted(map(str, seq[:60].expand_degenerates())))")
            options = [IUPAC.get(c, c).replace("T", "T" if kind == "DNA" else "U") for c in few]
            exact(sorted(map(str, seq[:60].expand_degenerates())), sorted("".join(x) for x in itertools.product(*options)),
                  "expand_degenerates does not give every definite version once", "expand_degenerates", WHY)
            one = "".join(o[int(gen.integers(len(o)))] for o in options)
            exact(bool(seq[:60].to_regex().fullmatch(one)), True, "to_regex does not match a definite version of the sequence", "to_regex", WHY)


def search(p, gen):
    kind, s = draw(p, gen)
    seq = TYPES[kind](s)
    start = p.int(0, len(s) - 5)
    part = s[start:start + p.int(1, 4)]
    lo, hi = sorted((p.int(0, len(s)), p.int(0, len(s))))
    if p.bool():
        lo, hi = None, None
    harness.code(f"seq = {kind}({s!r})", f"print(seq.count({part!r}, {lo}, {hi}))", imports=IMPORTS)
    exact(int(seq.count(part, lo, hi)), s.count(part, lo, hi), "count differs from counting in text", "count equals str.count", WHY)
    if s.find(part, lo, hi) >= 0:
        harness.code(f"print(seq.index({part!r}, {lo}, {hi}))")
        exact(int(seq.index(part, lo, hi)), s.index(part, lo, hi), "index differs from searching in text", "index equals str.index", WHY)
    exact(part in seq, True, "`in` does not find a part of the sequence", "in", WHY)
    k, overlap = p.int(1, 6), p.bool()
    kmers = [s[i:i + k] for i in range(0, len(s) - k + 1, 1 if overlap else k)]
    harness.code(f"print([str(x) for x in seq.iter_kmers({k}, overlap={overlap})])")
    exact([str(x) for x in seq.iter_kmers(k, overlap=overlap)], kmers, "iter_kmers gives other k-mers than slicing text", "iter_kmers", WHY)
    harness.code(f"print(seq.kmer_frequencies({k}, overlap={overlap}))")
    exact({a: int(b) for a, b in seq.kmer_frequencies(k, overlap=overlap).items()}, {x: kmers.count(x) for x in kmers}, "kmer_frequencies counts wrong", "kmer_frequencies", WHY)
    relative = seq.kmer_frequencies(k, overlap=overlap, relative=True)
    equal([relative[x] for x in sorted(relative)], [kmers.count(x) / len(kmers) for x in sorted(set(kmers))], "kmer_frequencies(relative=True) is wrong", "relative kmer_frequencies", WHY)
    harness.code("print(seq.frequencies())")
    exact({a: int(b) for a, b in seq.frequencies().items()}, {c: s.count(c) for c in s}, "frequencies counts wrong", "frequencies", WHY)
    chars = {s[0], s[-1], LETTERS[kind][0]}
    got = seq.frequencies(chars, relative=True)
    equal([got[c] for c in sorted(chars)], [s.count(c) / len(s) for c in sorted(chars)], "frequencies(chars, relative=True) is wrong", "relative frequencies of chars", WHY)
    index, unique = Sequence(s).to_indices(mask_gaps=False)
    exact("".join(unique[i] for i in index), s, "to_indices does not decode to the sequence", "to_indices round trip", WHY)
    if kind == "Protein":
        matrix = SubstitutionMatrix.by_name(p.pick(["BLOSUM62", "PAM250", "BLOSUM45"]))
        index = seq.to_indices(matrix, mask_gaps=True)
        want = [matrix.alphabet.index(c) if c in matrix.alphabet else -1 for c in s]
        exact(np.ma.filled(index, -1).tolist(), [-1 if c == "-" else w for c, w in zip(s, want)], "to_indices(matrix) looks up other letters", "to_indices of a matrix", WHY)


def compare(p, gen):
    kind, s = draw(p, gen)
    other = "".join(c if gen.random() > 0.2 else str(gen.choice(list(LETTERS[kind]))) for c in s)
    a, b = TYPES[kind](s), TYPES[kind](other)
    harness.code(f"a, b = {kind}({s!r}), {kind}({other!r})", "print(a.match_frequency(b), a.mismatch_frequency(b, relative=True), a.distance(b))", imports=IMPORTS)
    equals = [x == y for x, y in zip(s, other)]
    exact(a.matches(b).tolist(), equals, "matches marks the wrong positions", "matches", WHY)
    exact(a.mismatches(b).tolist(), [not e for e in equals], "mismatches marks the wrong positions", "mismatches", WHY)
    exact(int(a.match_frequency(b)), sum(equals), "match_frequency is wrong", "match_frequency", WHY)
    equal(a.mismatch_frequency(b, relative=True), 1 - sum(equals) / len(s), "mismatch_frequency(relative=True) is wrong", "mismatch_frequency", WHY)
    equal(a.distance(b), 1 - sum(equals) / len(s), "distance is not the Hamming distance", "distance is Hamming", WHY)


def edit(p, gen):
    """Slices, replaced letters and joins, each with metadata of the positions."""
    kind, s = draw(p, gen)
    n = len(s)
    quality = gen.integers(0, 40, n)
    seq = TYPES[kind](s, metadata={"id": "s1", "description": "test"}, positional_metadata={"quality": quality})
    harness.code("import numpy as np", f"seq = {kind}({s!r}, metadata={{'id': 's1'}}, positional_metadata={{'quality': {quality.tolist()}}})", imports=IMPORTS)
    lo, hi = sorted((p.int(0, n - 1), p.int(1, n)))
    step = p.pick([1, 1, 2, -1, 3])
    kinds = {
        "slice": (slice(lo, hi + 1, step) if step > 0 else slice(None, None, -1)),
        "indices": sorted({int(gen.integers(n)) for _ in range(5)}),
        "mask": gen.random(n) < 0.5,
        "one": lo,
        "parts": [slice(a, a + int(gen.integers(1, 6))) if gen.random() < 0.6 else a for a in (int(x) for x in gen.integers(0, n, 3))] + [slice(0, 2)],
    }
    how = p.pick(list(kinds))
    key = kinds[how]
    if how == "slice" and not s[key]:
        return
    if how == "mask" and not key.any():
        return
    got = seq[key]
    if how == "parts":
        key = np.concatenate([np.arange(n)[x if isinstance(x, slice) else slice(x, x + 1)] for x in key])
    want = np.array(list(s))[key]
    source = f"np.array({key.tolist()})" if how == "mask" else repr(kinds[how])
    harness.code(f"part = seq[{source}]", "print(str(part), part.positional_metadata['quality'].tolist())")
    exact(str(got), "".join(np.atleast_1d(want)), "Indexing a sequence selects other letters than indexing an array", f"index by {how}: letters", WHY)
    exact(got.positional_metadata["quality"].tolist(), np.atleast_1d(quality[key]).tolist(), "Indexing a sequence selects metadata of other positions", f"index by {how}: positional metadata", WHY)
    exact(got.metadata.get("id"), "s1", "Indexing a sequence loses its metadata", f"index by {how}: metadata", WHY)
    letter = LETTERS[kind][p.int(0, 3)]
    where = gen.random(n) < 0.2
    exact(str(seq.replace(where, letter)), "".join(letter if w else c for c, w in zip(s, where)), "replace changes the wrong positions", "replace by mask", WHY)
    exact(str(seq.replace([slice(lo, hi)], letter)), s[:lo] + letter * (hi - lo) + s[hi:], "replace changes the wrong positions", "replace by slices", WHY)
    least = p.int(1, 5)
    runs = [m.group() for m in re.finditer("[^-]+", s) if len(m.group()) >= least]
    harness.code(f"print([str(x) for x in seq.iter_contiguous(~seq.gaps(), min_length={least})])")
    exact([str(x) for x in seq.iter_contiguous(~seq.gaps(), min_length=least)], runs, "iter_contiguous gives other parts than the text between gaps", "iter_contiguous", WHY)
    exact([str(x) for x in seq.iter_contiguous(seq.gaps(), min_length=least, invert=True)], runs, "iter_contiguous(invert=True) gives other parts than the text between gaps", "iter_contiguous inverted", WHY)
    joined = TYPES[kind].concat([seq[:lo], seq[lo:]])
    exact(str(joined), s, "concat of the two halves differs from the sequence", "concat: letters", WHY)
    exact(joined.positional_metadata["quality"].tolist(), quality.tolist(), "concat mixes up the metadata of the positions", "concat: positional metadata", WHY)
    mask = gen.random(n) < 0.3
    exact(seq.lowercase(mask), "".join(c.lower() if m else c for c, m in zip(s, mask)), "lowercase changes the wrong positions", "lowercase", WHY)
    back = TYPES[kind](seq.lowercase(mask), lowercase="was_lower")
    exact(str(back), s, "Reading lower-case letters changes the sequence", "lowercase: letters read back", WHY)
    exact(back.positional_metadata["was_lower"].tolist(), [bool(m) and c.isalpha() for c, m in zip(s, mask)], "Reading lower-case letters marks other positions", "lowercase: positions read back", WHY)


def features(p, gen):
    """Reverse complement of a sequence with metadata of positions and intervals."""
    kind, s = draw(p, gen, ("DNA", "RNA"), gaps=False)
    n = len(s)
    quality = gen.integers(0, 40, n)
    seq = TYPES[kind](s, positional_metadata={"quality": quality})
    harness.code(f"seq = {kind}({s!r}, positional_metadata={{'quality': {quality.tolist()}}})", imports=IMPORTS)
    wanted = []
    for i in range(p.int(1, 4)):
        cuts = sorted(int(x) for x in gen.choice(n + 1, 2 * p.int(1, 2), replace=False))
        bounds = [(cuts[j], cuts[j + 1]) for j in range(0, len(cuts), 2)]
        fuzzy = [(bool(gen.random() < 0.3), bool(gen.random() < 0.3)) for _ in bounds]
        seq.interval_metadata.add(bounds, fuzzy, {"gene": f"g{i}"})
        harness.code(f"seq.interval_metadata.add({bounds}, {fuzzy}, {{'gene': 'g{i}'}})")
        wanted.append((f"g{i}", sorted((n - b, n - a, fb, fa) for (a, b), (fa, fb) in zip(bounds, fuzzy))))
    back = seq.reverse_complement()
    harness.code("back = seq.reverse_complement()", "print([(f.metadata['gene'], f.bounds, f.fuzzy) for f in back.interval_metadata.query()])")
    exact(back.positional_metadata["quality"].tolist(), quality[::-1].tolist(), "reverse_complement does not reverse the metadata of the positions", "reverse complement: positional metadata", WHY)
    got = sorted((f.metadata["gene"], sorted((a, b, bool(x), bool(y)) for (a, b), (x, y) in zip(f.bounds, f.fuzzy))) for f in back.interval_metadata.query())
    exact(got, wanted, "reverse_complement puts a feature on other positions", "reverse complement: intervals", WHY)


def codon_table(number):
    return CodonTable.unambiguous_rna_by_id[number]


CODES = [n for n in sorted(CodonTable.unambiguous_rna_by_id) if n not in (7, 8)]


def translate(p, gen):
    number = p.pick([1, 1, *CODES])
    kind = p.pick(["RNA", "DNA"])
    s = sequence(gen, p.int(30, 150), kind)
    start, stop = p.pick(["ignore", "optional", "require"]), p.pick(["ignore", "optional", "require"])
    harness.setting("start", start, "ignore"), harness.setting("stop", stop, "ignore")
    seq = TYPES[kind](s)
    harness.code(f"seq = {kind}({s!r})", f"code = GeneticCode.from_ncbi({number})", imports=IMPORTS)
    harness.note("genetic code", number)
    with harness.rejects(ValueError) as known:
        code = GeneticCode.from_ncbi(number)
    if not known.ok:  # Biopython has newer tables
        return
    table = codon_table(number)
    rna = s.replace("T", "U")
    pair = str.maketrans("ACGU", "UGCA")
    starts = {"".join(c) for c in itertools.product("UCAG", repeat=3) if str(code._starts)[["".join(x) for x in itertools.product("UCAG", repeat=3)].index("".join(c))] == "M"}
    proteins = []
    for frame in (1, 2, 3, -1, -2, -3):
        strand = rna if frame > 0 else rna.translate(pair)[::-1]
        codons = [strand[i:i + 3] for i in range(abs(frame) - 1, len(strand) - 2, 3)]
        # a codon that is both an amino acid and a stop counts as the amino acid
        amino = [table.forward_table.get(c, "*") for c in codons]
        first = next((i for i, c in enumerate(codons) if c in starts), None)
        want = amino
        if start != "ignore" and first is not None:
            want = ["M", *amino[first + 1:]]
        failed = start == "require" and first is None
        if stop != "ignore" and not failed:
            if "*" in want:
                want = want[:want.index("*")]
            elif stop == "require":
                failed = True
        expected = "error" if failed else "".join(want)
        argument = "seq" if kind == "RNA" else "seq.transcribe()"
        try:
            got = str(code.translate(seq if kind == "RNA" else seq.transcribe(), frame, start=start, stop=stop))
        except ValueError:
            got = "error"
        proteins.append(expected)
        if got != expected:
            harness.code(f"print(code.translate({argument}, {frame}, start={start!r}, stop={stop!r}))")
        exact(got, expected, f"Translation with genetic code {number} differs from the codon table in Biopython", "translate equals Biopython", WHY)
    if "error" not in proteins:
        harness.code(f"print([str(x) for x in seq.translate_six_frames({number}, start={start!r}, stop={stop!r})])")
        exact([str(x) for x in seq.translate_six_frames(number, start=start, stop=stop)], proteins, "translate_six_frames differs from six translations", "six frames", WHY)


def built(p, gen):
    """The same sequence from bytes, arrays and other sequences, and no later change of the source reaches it"""
    kind, s = draw(p, gen)
    cls = TYPES[kind]
    copy = harness.setting("copy", p.pick([None, None, True]), None)
    sources = {
        "bytes": (s.encode(), f"{s.encode()!r}"),
        "bytearray": (bytearray(s.encode()), f"bytearray({s.encode()!r})"),
        "codes": (np.frombuffer(s.encode(), np.uint8).copy(), f"np.frombuffer({s.encode()!r}, np.uint8).copy()"),
        "letters": (np.array(list(s), "|S1"), f"np.array(list({s!r}), '|S1')"),
        "every second": (np.repeat(np.frombuffer(s.encode(), np.uint8), 2)[::2], f"np.repeat(np.frombuffer({s.encode()!r}, np.uint8), 2)[::2]"),
        "sequence": (Sequence(s), None),
        "same type": (cls(s), None),
    }
    how = p.pick(list(sources))
    source, shown = sources[how]
    if shown is None:
        source = (Sequence if how == "sequence" else cls)(s, metadata={"id": "s1"}, positional_metadata={"quality": range(len(s))})
        source.interval_metadata.add([(0, 3)], metadata={"gene": "g"})
        shown = f"{'Sequence' if how == 'sequence' else kind}({s!r}, metadata={{'id': 's1'}}, positional_metadata={{'quality': range({len(s)})}})"
    harness.code("import numpy as np", f"source = {shown}", imports=IMPORTS)
    harness.code(f"seq = {kind}(source, copy={copy})", "print(str(seq), seq.metadata)")
    seq = cls(source, copy=copy)
    exact(str(seq), s, f"A sequence made from {how} has other letters", f"sequence from {how}", WHY)
    if isinstance(source, Sequence):
        got = (seq.metadata, seq.positional_metadata["quality"].tolist(), [(i.bounds, i.metadata) for i in seq.interval_metadata.query()])
        exact(got, ({"id": "s1"}, list(range(len(s))), [([(0, 3)], {"gene": "g"})]), "A sequence made from another one has other metadata", "sequence from a sequence: metadata", WHY)
        seq.metadata["id"] = "changed"
        exact(source.metadata["id"], "s1", "A change of the new sequence changes the one it was made from", "sequence from a sequence: shared metadata", WHY)
    elif how != "bytes":
        source[0] = b"-" if how == "letters" else ord("-")
        harness.code(f"source[0] = {'b' + repr('-') if how == 'letters' else ord('-')}", "print(str(seq))")
        exact(str(seq), s, f"A later change of the {how} changes the sequence", f"sequence from {how}: shared memory", WHY)


MODES = [built, bases, masks, search, compare, edit, features, translate]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=8))
