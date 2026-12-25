#!/usr/bin/env python3
"""Fuzz Biotite's sequence annotations against a plain list of labelled positions.

Each input is a sequence with a start position and a few features. The model of a feature is the set
of positions it covers. Checks:

1. Slicing an annotated sequence keeps exactly the covered positions inside the slice, marks the cut
   ends, and keeps the symbol of every position.
2. The reverse complement covers the mirrored positions on the other strand; doing it twice gives the original.
3. Reading and writing the sequence of a feature equals joining its positions in reading order.
4. Adding, deleting, comparing and copying features behave like a set.
"""

import btgen

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence as seq

IMPORTS = ["import numpy as np", "import biotite.sequence as seq"]
WHY = "Features say where the genes are. A shifted or lost position changes the gene that is analyzed."
Loc = seq.Location
D = Loc.Defect
COMPLEMENT = dict(zip("ACGT", "TGCA"))
DEFECTS = [D.NONE, D.NONE, D.MISS_LEFT, D.MISS_RIGHT, D.BEYOND_LEFT, D.BEYOND_RIGHT, D.UNK_LOC, D.BETWEEN, D.MISS_LEFT | D.BEYOND_RIGHT]


def code_of(f):
    locs = ", ".join(f"seq.Location({x.first}, {x.last}, seq.Location.Strand.{x.strand.name}, seq.Location.Defect({x.defect.value}))" for x in sorted(f.locs, key=lambda x: (x.first, x.last)))
    return f"seq.Feature({f.key!r}, [{locs}], {f.qual!r})"


def table(annotation):
    return sorted((f.key, sorted((x.first, x.last, x.strand.name, x.defect.value) for x in f.locs), sorted(f.qual.items())) for f in annotation)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    text = btgen.letters(p, btgen.NUC, 1, 30)
    start = harness.setting("sequence_start", p.pick([1, 1, 0, 10, -5]), 1)
    end = start + len(text)  # exclusive
    feats = []
    for n in range(p.int(0, 4)):
        strand = p.pick([Loc.Strand.FORWARD, Loc.Strand.REVERSE])
        locs, at = [], start
        for _ in range(p.pick([1, 1, 2, 3])):
            if at >= end:
                break
            a = p.int(at, end - 1)
            b = p.int(a, end - 1)
            locs.append(Loc(a, b, strand, p.pick(DEFECTS)))
            at = b + 1
        feats.append(seq.Feature(p.pick(["gene", "CDS"]), locs, {"id": str(n)}))
    harness.note("sequence", f"{text} starting at {start}")
    harness.code(f"annotated = seq.AnnotatedSequence(seq.Annotation([{', '.join(map(code_of, feats))}]), seq.NucleotideSequence({text!r}), sequence_start={start})", imports=IMPORTS)
    annotated = seq.AnnotatedSequence(seq.Annotation(feats), seq.NucleotideSequence(text), start)
    [slicing, reverse, by_feature, as_set][p.int(0, 3)](p, annotated, text, start, end, feats)


def slicing(p, annotated, text, start, end, feats):
    lo = None if p.int(0, 4) == 4 else p.int(start, end)
    hi = None if p.int(0, 4) == 4 else p.int(start, end + 1)
    a, b = start if lo is None else lo, end if hi is None else min(hi, end)
    if b < a:
        return
    harness.code(f"part = annotated[{lo}:{hi}]", "print(part)", "print(part.annotation)")
    part = annotated[lo:hi]
    got = (str(part.sequence), part.sequence_start)
    harness.check(got == (text[a - start: b - start], a), "Slicing an annotated sequence gives the wrong symbols or start", check="slice: sequence", expected=(text[a - start: b - start], a), got=got, why=WHY)
    want = []
    for f in feats:
        locs = []
        for x in f.locs:
            first, last, defect = max(x.first, a), min(x.last, b - 1), x.defect
            if first > last:
                continue
            if x.first < a:
                defect |= D.MISS_LEFT
            if x.last > b - 1:
                defect |= D.MISS_RIGHT
            locs.append((first, last, x.strand.name, defect.value))
        if locs:
            want.append((f.key, sorted(locs), sorted(f.qual.items())))
    harness.check(table(part.annotation) == sorted(want), "Slicing an annotated sequence keeps the wrong part of a feature", check="slice: features", expected=sorted(want),
                  got=table(part.annotation), why=WHY)
    if b > a:
        i = p.int(a, b - 1)
        harness.check(str(part[i]) == text[i - start], "A position of an annotated sequence holds another symbol after slicing", check="slice: position", expected=text[i - start], got=str(part[i]), why=WHY)


def reverse(p, annotated, text, start, end, feats):
    new = harness.setting("sequence_start of the result", p.pick([1, start, 7]), 1)
    harness.code(f"rev = annotated.reverse_complement(sequence_start={new})", "print(rev)", "print(rev.annotation)", f"print(rev.reverse_complement(sequence_start={start}) == annotated)")
    rev = annotated.reverse_complement(sequence_start=new)
    want = "".join(COMPLEMENT[c] for c in reversed(text))
    harness.check((str(rev.sequence), rev.sequence_start) == (want, new), "reverse_complement gives the wrong sequence", check="reverse complement: sequence", expected=(want, new),
                  got=(str(rev.sequence), rev.sequence_start), why=WHY)
    for f in feats:
        mirrored = [g for g in rev.annotation if g.qual == f.qual]
        harness.check(len(mirrored) == 1, "reverse_complement loses a feature", check="reverse complement: features", expected=1, got=len(mirrored), why=WHY)
        a, b = str(annotated[f]), str(rev[mirrored[0]])
        harness.check(a == b, "A feature has another sequence after reverse_complement", check="reverse complement: feature sequence", expected=a, got=b, why=WHY)
    twice = rev.reverse_complement(sequence_start=start)
    harness.check(table(twice.annotation) == table(feats) and str(twice.sequence) == text, "Two reverse complements do not give the original", check="reverse complement twice", expected=table(feats),
                  got=table(twice.annotation), why=WHY)
    harness.check(twice == annotated, "Two reverse complements do not compare equal to the original", check="reverse complement twice: ==", why=WHY)


def by_feature(p, annotated, text, start, end, feats):
    if not feats:
        return
    f = p.pick(feats)
    forward = next(iter(f.locs)).strand == Loc.Strand.FORWARD
    spots = [i for x in sorted(f.locs, key=lambda x: x.first) for i in range(x.first, x.last + 1)]
    want = "".join(text[i - start] for i in spots)
    if not forward:
        want = "".join(COMPLEMENT[c] for c in reversed(want))
    harness.code(f"feature = {code_of(f)}", "print(annotated[feature])")
    got = str(annotated[f])
    harness.check(got == want, "Indexing with a feature gives the wrong sequence", check="feature sequence", expected=want, got=got, why=WHY)
    new = "".join(p.pick(btgen.NUC) for _ in spots)
    harness.code(f"annotated[feature] = seq.NucleotideSequence({new!r})", "print(annotated[feature], annotated.sequence)")
    annotated[f] = seq.NucleotideSequence(new)
    harness.check(str(annotated[f]) == new, "Writing the sequence of a feature and reading it gives another sequence", check="feature assignment", expected=new, got=str(annotated[f]), why=WHY)
    rest = [i for i in range(start, end) if i not in spots]
    harness.check(all(str(annotated[i]) == text[i - start] for i in rest), "Writing the sequence of a feature changes positions outside of it", check="feature assignment: other positions",
                  expected=text, got=str(annotated.sequence), why=WHY)
    if p.bool():
        lo = p.int(start, end - 1)
        hi = p.int(lo, end)
        part = "".join(p.pick(btgen.NUC) for _ in range(hi - lo))
        before = str(annotated.sequence)
        harness.code(f"annotated[{lo}:{hi}] = seq.NucleotideSequence({part!r})", "print(annotated.sequence)")
        annotated[lo:hi] = seq.NucleotideSequence(part)
        want = before[: lo - start] + part + before[hi - start:]
        harness.check(str(annotated.sequence) == want, "Assigning to a slice of an annotated sequence writes to the wrong positions", check="slice assignment", expected=want,
                      got=str(annotated.sequence), why=WHY)


def as_set(p, annotated, text, start, end, feats):
    a = annotated.annotation
    harness.code("a = annotated.annotation", "print(a.get_location_range(), len(a))", "print(eval(repr(annotated.annotation), {**vars(seq)}) == a)")
    harness.check(len(a) == len(feats) and all(f in a for f in feats), "An annotation does not hold its features", check="annotation: contains", expected=len(feats), got=len(a), why=WHY)
    if feats:
        want = (min(x.first for f in feats for x in f.locs), max(x.last for f in feats for x in f.locs) + 1)
        harness.check(a.get_location_range() == want, "get_location_range gives the wrong range", check="annotation: range", expected=want, got=a.get_location_range(), why=WHY)
    b = a.copy()
    extra = seq.Feature("exon", [Loc(start, start)], {"x": None})
    b.add_feature(extra)
    harness.check(len(a) == len(feats) and len(b) == len(feats) + 1 and a != b, "Changing a copy of an annotation changes the original", check="annotation: copy", expected=len(feats), got=len(a), why=WHY)
    b.del_feature(extra)
    harness.check(a == b and a + extra == seq.Annotation(feats + [extra]), "Adding and deleting features does not behave like a set", check="annotation: add and delete", why=WHY)
    whole = annotated.copy()
    if len(text):
        whole.sequence[0] = "A" if text[0] != "A" else "C"
        harness.check(str(annotated.sequence) == text, "Changing a copy of an annotated sequence changes the original", check="annotated sequence: copy", expected=text, got=str(annotated.sequence), why=WHY)
    order = sorted(feats)
    keys = [(f.get_location_range()[0], -f.get_location_range()[1]) for f in order]
    harness.check(keys == sorted(keys), "Features do not sort by position", check="annotation: order", expected=sorted(keys), got=keys, why=WHY)
    names = {n: getattr(seq, n) for n in ("Annotation", "Feature", "Location")}
    try:
        again = eval(repr(a), names)  # noqa: S307 - the text is Biotite's own repr
    except (NameError, SyntaxError) as exc:
        again = exc
    harness.check(again == a, "The repr of an annotation is not the code that builds it", check="annotation: repr", expected=table(a), got=repr(a), why=WHY, priority=harness.LOW)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(5))
