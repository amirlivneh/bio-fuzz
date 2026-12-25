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
6. ``record.reverse_complement(...)`` and ``record.translate(...)`` keep, drop or replace the id, name,
   description, cross references, features, annotations and per-letter annotations as each argument says.
7. ``translate(cds=True)`` returns the protein of a complete coding sequence and refuses an incomplete one.
"""

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio.Data import CodonTable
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
    op = p.pick(["extract", "text", "slice", "reverse", "add", "inherit", "cds"])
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
    elif op == "inherit":
        how = p.pick(["reverse_complement", "translate"])
        body = s if how == "reverse_complement" else (s + "AC")[: max(3, len(s) // 3 * 3)]
        quality = [p.int(0, 40) for _ in body] if p.bool() else None
        record = SeqRecord(Seq(body), id="rec", name="nm", description="desc", dbxrefs=["DB:1"], features=features if how == "reverse_complement" else [],
                           annotations={"molecule_type": "DNA", "source": "x"}, letter_annotations={"phred": quality} if quality else None)
        out_len = len(body) if how == "reverse_complement" else len(body) // 3
        new_feature = SeqFeature(SimpleLocation(0, 1, 1), type="misc")
        new_letters = {"q": list(range(out_len))}
        kwargs = {}
        for name, new in (("id", "new"), ("name", "new"), ("description", "new"), ("dbxrefs", ["X:1"]), ("features", [new_feature]),
                          ("annotations", {"note": "n"}), ("letter_annotations", new_letters)):
            choice = p.pick(["default", "default", True, False, "new"])
            if choice != "default":
                kwargs[name] = new if choice == "new" else choice
        harness.note("record call", dict(method=how, sequence=body, quality=quality, arguments={k: (v if isinstance(v, (bool, str)) else "a new value") for k, v in kwargs.items()}))
        shown = ", ".join(f"{k}={v!r}" if isinstance(v, (bool, str)) or k != "features" else "features=[SeqFeature(SimpleLocation(0, 1, 1), type='misc')]" for k, v in kwargs.items())
        harness.code(f"record = SeqRecord(Seq({body!r}), id='rec', name='nm', description='desc', dbxrefs=['DB:1'], annotations={{'molecule_type': 'DNA', 'source': 'x'}}"
                     + (f", letter_annotations={{'phred': {quality!r}}})" if quality else ")"),
                     f"out = record.{how}({shown})", "print(out.id, out.name, out.description, out.dbxrefs, out.annotations, out.letter_annotations, len(out.features))",
                     imports=imports + ["from Bio.SeqFeature import SimpleLocation"])
        refuse = how == "translate" and (kwargs.get("features") is True or (quality is not None and kwargs.get("letter_annotations") is True))
        with harness.rejects(TypeError) as r:
            out = getattr(record, how)(**{k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in kwargs.items()})
        why = ("These arguments say which labels the new record keeps. A label that is kept, dropped or replaced against the argument "
               "puts the wrong name or annotation on a sequence.")
        if refuse:
            harness.check(not r.ok, "translate keeps features or per-letter annotations, which no longer fit the protein", check="inherit refuses",
                          expected="TypeError", got="a record", why=why)
            return
        harness.check(r.ok, f"{how} refuses documented arguments", check="inherit accepts", expected="a record", got=repr(r.error), why=why)
        if not r.ok:
            return
        defaults = {"id": False, "name": False, "description": False, "dbxrefs": False, "annotations": False,
                    "features": how == "reverse_complement", "letter_annotations": how == "reverse_complement"}
        asked = {k: kwargs.get(k, defaults[k]) for k in defaults}
        want = {}
        for name, old, empty in (("id", "rec", "<unknown id>"), ("name", "nm", "<unknown name>"), ("description", "desc", "<unknown description>"),
                                 ("dbxrefs", ["DB:1"], [])):
            want[name] = old if asked[name] is True else empty if asked[name] is False else asked[name]
        notes = dict(record.annotations) if asked["annotations"] is True else {} if asked["annotations"] is False else dict(asked["annotations"])
        if how == "translate":
            notes["molecule_type"] = "protein"
        want["annotations"] = notes
        if isinstance(asked["letter_annotations"], dict):
            want["letter_annotations"] = asked["letter_annotations"]
        elif asked["letter_annotations"] and quality:
            want["letter_annotations"] = {"phred": quality[::-1]}
        else:
            want["letter_annotations"] = {}
        want["features"] = 1 if isinstance(asked["features"], list) else len(record.features) if asked["features"] else 0
        got = {"id": out.id, "name": out.name, "description": out.description, "dbxrefs": list(out.dbxrefs), "annotations": dict(out.annotations),
               "letter_annotations": {k: list(v) for k, v in out.letter_annotations.items()}, "features": len(out.features)}
        for name in want:
            harness.check(got[name] == want[name], f"{how} does not keep, drop or replace the {name.replace('_', ' ')} as its argument says",
                          check=f"inherit {name}", expected=want[name], got=got[name], why=why)
        harness.check(record.id == "rec" and record.dbxrefs == ["DB:1"] and record.annotations == {"molecule_type": "DNA", "source": "x"}
                      and len(record.features) == (len(features) if how == "reverse_complement" else 0),
                      f"{how} changes the record it is called on", check="inherit leaves the source", expected="the same record",
                      got=[record.id, record.dbxrefs, record.annotations], why=why)
    elif op == "cds":
        table = CodonTable.unambiguous_dna_by_id[p.pick([1, 2, 11])]
        sense = sorted(table.forward_table)
        middle = [p.pick(sense) for _ in range(p.int(0, 6))]
        start = p.pick(sorted(table.start_codons))
        stop = p.pick(sorted(table.stop_codons))
        flaw = p.pick(["", "", "", "no start", "no stop", "inner stop", "length"])
        if flaw == "no start":
            start = next(c for c in sense if c not in table.start_codons)
        elif flaw == "no stop":
            stop = sense[0]
        elif flaw == "inner stop":
            middle.insert(p.int(0, len(middle)), sorted(table.stop_codons)[0])
        cds = start + "".join(middle) + stop + ("A" if flaw == "length" else "")
        lower = p.bool()
        cds = cds.lower() if lower else cds
        harness.feature("cds", flaw, table.id)
        harness.note("coding sequence", cds)
        harness.code(f"print(SeqRecord(Seq({cds!r})).translate(table={table.id}, cds=True).seq)", imports=imports)
        with harness.rejects(CodonTable.TranslationError) as r:
            protein = str(SeqRecord(Seq(cds), id="cds").translate(table=table.id, cds=True).seq)
        if flaw:
            harness.check(not r.ok, f"translate(cds=True) accepts a coding sequence with a flaw ({flaw})", check="cds refuses", expected="TranslationError",
                          got=protein if r.ok else None, why="cds=True promises that the sequence is one complete coding sequence, so a broken one must not give a protein.")
            return
        want = "M" + "".join(table.forward_table[c] for c in middle)
        harness.check(r.ok and protein == want, "translate(cds=True) gives another protein than the codons of the coding sequence",
                      check="cds protein", expected=want, got=protein if r.ok else repr(r.error), why=WHY)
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
