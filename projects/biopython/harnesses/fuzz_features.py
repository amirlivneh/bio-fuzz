#!/usr/bin/env python3
"""Fuzz Biopython's feature locations and ``SeqRecord`` editing against direct string operations.

Each input builds a DNA record with features (simple, joined, on either strand, with fuzzy ends)
and picks an operation. It checks:

1. ``location.extract`` returns the letters the location names: each part sliced, reverse
   complemented on the minus strand, and joined in order; ``len(location)`` is the number of letters.
2. A location survives its GenBank text form (``join(1..5,8..>12)``, ``complement(...)``):
   ``Location.fromstring`` of that text is the same location.
3. Slicing a record keeps exactly the features that lie inside the slice, shifted, and they still
   extract the same letters.
4. ``record.reverse_complement()`` keeps every feature on the same letters, and doing it twice
   returns the original record.
5. Adding two records keeps the features of both, the second shifted by the length of the first.
"""

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio.Seq import Seq, reverse_complement
    from Bio.SeqIO.InsdcIO import _insdc_location_string
    from Bio.SeqFeature import AfterPosition, BeforePosition, CompoundLocation, ExactPosition, Location, SeqFeature, SimpleLocation
    from Bio.SeqRecord import SeqRecord

WHY = ("Features say where genes and coding regions are. A feature that moves or extracts other letters "
       "gives the wrong gene sequence and the wrong protein.")


def draw_simple(p, lo, hi, strand):
    a = p.int(lo, hi - 1)
    b = p.int(a + 1, hi)
    start = BeforePosition(a) if p.int(0, 8) == 0 else ExactPosition(a)
    end = AfterPosition(b) if p.int(0, 8) == 0 else ExactPosition(b)
    return SimpleLocation(start, end, strand)


def draw_location(p, n):
    strand = p.pick([1, 1, -1, None])
    k = p.pick([1, 1, 2, 3])
    if k == 1 or n < 2 * k:
        return draw_simple(p, 0, n, strand)
    cuts = sorted({p.int(1, n - 1) for _ in range(k - 1)})
    bounds = [0, *cuts, n]
    parts = [draw_simple(p, bounds[i], bounds[i + 1], strand) for i in range(len(bounds) - 1)]
    if len(parts) == 1:
        return parts[0]
    return CompoundLocation(parts[::-1] if strand == -1 else parts)


def letters(location, s):
    out = []
    for part in location.parts:
        piece = s[int(part.start):int(part.end)]
        out.append(reverse_complement(piece) if part.strand == -1 else piece)
    return "".join(out)


def describe(features):
    return [(f.type, str(f.location)) for f in features]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    n = p.int(1, 40)
    s = "".join(p.pick("ACGT") for _ in range(n))
    features = [SeqFeature(draw_location(p, n), type=p.pick(["gene", "CDS", "exon"]), id=f"f{i}") for i in range(p.int(1, 4))]
    record = SeqRecord(Seq(s), id="rec", features=features, annotations={"molecule_type": "DNA"})
    op = p.pick(["extract", "text", "slice", "reverse", "add"])
    harness.feature("op", op)
    harness.note("sequence", s)
    harness.note("features", describe(features))
    build = [f"record = SeqRecord(Seq({s!r}), id='rec', annotations={{'molecule_type': 'DNA'}})"]
    build += [f"record.features.append(SeqFeature(Location.fromstring({_insdc_location_string(f.location, n)!r}, {n}), type={f.type!r}))"
              for f in features if f.location.strand is not None]
    imports = ["from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord", "from Bio.SeqFeature import SeqFeature, Location"]

    if op == "extract":
        harness.code(*build, "for f in record.features:", "    print(f.location, f.extract(record.seq), len(f))", imports=imports)
        for f in features:
            want = letters(f.location, s)
            got = str(f.extract(record.seq))
            harness.check(got == want, "extract returns different letters from the ones the location names", check="extract",
                          expected=want, got=got, why=WHY)
            got = str(f.location.extract(s))
            harness.check(got == want, "location.extract on a plain string returns different letters from the ones the "
                          "location names", check="extract from str", expected=want, got=got, why=WHY)
            harness.check(len(f.location) == len(want), "len(location) is not the number of letters it covers",
                          check="location length", expected=len(want), got=len(f.location), why=WHY)
    elif op == "text":
        for f in features:
            if f.location.strand is None:
                continue
            text = _insdc_location_string(f.location, n)
            harness.note("GenBank location text", text)
            harness.code(f"loc = Location.fromstring({text!r}, {n})", "print(loc, repr(loc))", imports=["from Bio.SeqFeature import Location"])
            back = Location.fromstring(text, n)
            harness.check(str(back) == str(f.location), "A location changes when written as text and read back",
                          check="location text round trip", expected=repr(f.location), got=repr(back), why=WHY)
            harness.check(letters(back, s) == letters(f.location, s), "A location read back from its text extracts other letters",
                          check="location text keeps letters", expected=letters(f.location, s), got=letters(back, s), why=WHY)
    elif op == "slice":
        a = p.int(0, n - 1)
        b = p.int(a + 1, n)
        harness.note("slice", (a, b))
        harness.code(*build, f"part = record[{a}:{b}]", "for f in part.features:", "    print(f.type, f.location, f.extract(part.seq))", imports=imports)
        part = record[a:b]
        inside = [f for f in features if a <= int(f.location.start) and int(f.location.end) <= b]
        want = [(f.type, letters(f.location, s)) for f in inside]
        got = [(f.type, str(f.extract(part.seq))) for f in part.features]
        harness.check(got == want, "Slicing a record loses, adds or moves features: the kept features do not extract the "
                      "same letters as before", check="slice keeps inner features", expected=want, got=got, why=WHY)
    elif op == "reverse":
        harness.code(*build, "rc = record.reverse_complement()", "for f, g in zip(record.features, rc.features[::-1]):",
                     "    print(f.location, f.extract(record.seq), '|', g.location, g.extract(rc.seq))", imports=imports)
        rc = record.reverse_complement()
        stranded = [f for f in features if f.location.strand in (1, -1)]
        want = sorted((f.type, letters(f.location, s)) for f in stranded)
        got = sorted((f.type, str(f.extract(rc.seq))) for f in rc.features if f.location.strand in (1, -1))
        harness.check(got == want, "After reverse_complement the features no longer cover the same letters",
                      check="reverse complement keeps features", expected=want, got=got, why=WHY)
        twice = rc.reverse_complement()
        harness.check(str(twice.seq) == s and sorted(describe(twice.features)) == sorted(describe(features)),
                      "Reverse complementing a record twice does not return the original features",
                      check="reverse complement twice", expected=sorted(describe(features)), got=sorted(describe(twice.features)), why=WHY)
    else:
        harness.code(*build, "both = record + record", "for f in both.features:", "    print(f.location, f.extract(both.seq))", imports=imports)
        both = record + record
        want = [(f.type, letters(f.location, s)) for f in features] * 2
        got = [(f.type, str(f.extract(both.seq))) for f in both.features]
        harness.check(got == want and str(both.seq) == s + s, "Adding two records loses or moves features",
                      check="add keeps features", expected=want, got=got, why=WHY)
        starts = [int(f.location.start) for f in both.features[len(features):]]
        harness.check(starts == [int(f.location.start) + n for f in features], "Features of the second record are not "
                      "shifted by the length of the first", check="add shifts features",
                      expected=[int(f.location.start) + n for f in features], got=starts, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input)
