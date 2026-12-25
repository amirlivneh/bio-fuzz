#!/usr/bin/env python3
"""Fuzz Biopython's ``Seq`` against the definitions of the operations.

Each input builds a DNA, RNA or protein sequence (with ambiguity codes, lower case and gaps) and
picks an operation and its settings. It checks:

1. ``complement`` and ``reverse_complement`` against the IUPAC complement table, and that applying
   them twice gives the sequence back; ``transcribe`` and ``back_transcribe`` are inverses.
2. ``translate`` against the NCBI codon table chosen by the input, for every setting: table id or
   name, ``to_stop``, ``stop_symbol``, ``gap``, DNA or RNA input, ``Seq`` or ``MutableSeq`` or the
   module-level function on a plain string.
3. ``count``, ``find``, ``startswith``, ``split``, slicing and ``in`` against Python's ``str``.
4. ``gc_fraction`` and ``count_overlap`` against a direct count.
"""

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio.Data import CodonTable
    from Bio.Seq import MutableSeq, Seq, translate
    from Bio.SeqUtils import gc_fraction

DNA_COMP = dict(zip("ACGTMRWSYKVHDBN", "TGCAKYWSRMBDHVN"))
TABLE_IDS = sorted(CodonTable.unambiguous_dna_by_id)
WHY = "Every downstream analysis (primers, proteins, variant effects) starts from these basic operations."


def draw_seq(p, alphabet, max_len):
    return "".join(p.pick(alphabet) for _ in range(p.int(0, max_len)))


def ref_complement(s, rna):
    out = []
    for c in s:
        u = c.upper()
        if u == "U":
            u = "T"
        if u in DNA_COMP:
            r = DNA_COMP[u]
            if rna and r == "T":
                r = "U"
            out.append(r if c.isupper() else r.lower())
        else:
            out.append(c)
    return "".join(out)


def ref_translate(s, table, to_stop, stop_symbol, gap):
    """Translate unambiguous codons straight from the table's dictionary."""
    s = s.upper().replace("U", "T")
    out = []
    for i in range(0, len(s) - len(s) % 3, 3):
        codon = s[i:i + 3]
        if gap and codon == gap * 3:
            out.append(gap)
        elif codon in table.forward_table:  # a codon that is both a stop and an amino acid is read as the amino acid
            out.append(table.forward_table[codon])
        else:
            if to_stop:
                break
            out.append(stop_symbol)
    return "".join(out)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    op = p.pick(["complement", "translate", "string", "gc"])
    harness.feature("op", op)
    kind = p.pick(["Seq", "MutableSeq"])
    make = Seq if kind == "Seq" else MutableSeq

    if op == "complement":
        rna = p.bool()
        letters = ("ACGU" if rna else "ACGT") + p.pick(["", "", "MRWSYKVHDBN", "acgn", "-"])
        s = draw_seq(p, letters, 40)
        harness.note("sequence", s)
        harness.note("type", f"{kind}, {'RNA' if rna else 'DNA'}")
        seq = make(s)
        names = ("complement_rna", "reverse_complement_rna") if rna else ("complement", "reverse_complement")
        harness.code(f"s = {kind}({s!r})", f"print(s.{names[0]}())", f"print(s.{names[1]}())",
                     imports=["from Bio.Seq import Seq, MutableSeq"])
        want = ref_complement(s, rna)
        got = str(getattr(seq, names[0])())
        harness.check(got == want, f"{kind}.{names[0]} does not give the IUPAC complement", check="complement",
                      expected=want, got=got, why=WHY)
        got = str(getattr(seq, names[1])())
        harness.check(got == want[::-1], f"{kind}.{names[1]} is not the reversed complement", check="reverse complement",
                      expected=want[::-1], got=got, why=WHY)
        twice = str(getattr(getattr(seq, names[1])(), names[1])())
        harness.check(twice == s, f"Applying {names[1]} twice does not give the sequence back",
                      check="reverse complement twice", expected=s, got=twice, why=WHY)
        if not rna and "-" not in s:
            back = str(make(s).transcribe().back_transcribe())
            harness.check(back == s, "transcribe then back_transcribe changes the sequence", check="transcribe round trip",
                          expected=s, got=back, why=WHY)

    elif op == "translate":
        table_id = p.pick(TABLE_IDS)
        table = CodonTable.unambiguous_dna_by_id[table_id]
        spec = table_id if p.bool() else table.names[0]
        spec = harness.setting("table", spec, "Standard")
        rna = p.bool()
        gap = harness.setting("gap", p.pick([None, None, "-"]), None)
        dual = any(c in table.forward_table for c in table.stop_codons)  # to_stop is refused for such tables
        to_stop = harness.setting("to_stop", p.bool() and not dual, False)
        stop_symbol = harness.setting("stop_symbol", p.pick(["*", "*", "@", "X"]), "*")
        codons = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT"]
        parts = []
        for _ in range(p.int(0, 12)):
            parts.append("---" if gap and p.int(0, 6) == 0 else p.pick(codons))
        s = "".join(parts)
        if p.int(0, 4) == 0:
            s = s.lower()
        if rna:
            s = s.replace("T", "U").replace("t", "u")
        how = p.pick(["method", "function on str", "function on Seq"])
        kwargs = dict(table=spec, stop_symbol=stop_symbol, to_stop=to_stop, gap=gap)
        harness.note("sequence", s)
        harness.note("call", f"{how}, {kind}, {kwargs}")
        harness.code(f"print(translate({s!r}, **{kwargs!r}))" if how == "function on str" else
                     f"print({kind}({s!r}).translate(**{kwargs!r}))",
                     imports=["from Bio.Seq import Seq, MutableSeq, translate"])
        if how == "method":
            got = str(make(s).translate(**kwargs))
        elif how == "function on str":
            got = translate(s, **kwargs)
        else:
            got = str(translate(make(s), **kwargs))
        want = ref_translate(s, table, to_stop, stop_symbol, gap)
        harness.check(got == want, f"translate gives a different protein from NCBI codon table {table_id} ({table.names[0]})",
                      check="translate matches codon table", expected=want, got=got,
                      why="A wrong amino acid or a missed stop codon changes the predicted protein with no error.")

    elif op == "string":
        letters = p.pick(["ACGT", "ACGTN", "ACDEFGHIKLMNPQRSTVWY", "AC"])
        s, sub = draw_seq(p, letters, 40), draw_seq(p, letters, 4)
        seq = make(s)
        harness.note("sequence", s)
        harness.note("sub", sub)
        what = p.pick(["count", "find", "rfind", "startswith", "endswith", "in", "slice", "split", "count_overlap", "strip"])
        harness.feature("string op", what)
        arg = p.pick([sub, Seq(sub), MutableSeq(sub)]) if sub else sub
        a, b = p.int(-45, 45), p.int(-45, 45)
        if what in ("count", "find", "rfind", "startswith", "endswith"):
            bounds = p.pick([(), (a,), (a, b)])
            if what == "count" and not sub:
                return
            harness.code(f"s = {kind}({s!r})", f"print(s.{what}({sub!r}, *{bounds!r}), {s!r}.{what}({sub!r}, *{bounds!r}))",
                         imports=["from Bio.Seq import Seq, MutableSeq"])
            got, want = getattr(seq, what)(arg, *bounds), getattr(s, what)(sub, *bounds)
        elif what == "in":
            if not sub:
                return
            harness.code(f"print({sub!r} in {kind}({s!r}))", imports=["from Bio.Seq import Seq, MutableSeq"])
            got, want = arg in seq, sub in s
        elif what == "slice":
            step = p.pick([None, None, 1, -1, 2, -2, 3])
            harness.code(f"print({kind}({s!r})[{a}:{b}:{step}])", imports=["from Bio.Seq import Seq, MutableSeq"])
            got, want = str(seq[a:b:step]), s[a:b:step]
        elif what == "split":
            if not sub:
                return
            harness.code(f"print({kind}({s!r}).split({sub!r}))", imports=["from Bio.Seq import Seq, MutableSeq"])
            got, want = [str(x) for x in seq.split(arg)], s.split(sub)
        elif what == "strip":
            harness.code(f"print({kind}({s!r}).strip({sub!r}))", imports=["from Bio.Seq import Seq, MutableSeq"])
            got, want = (str(seq.strip(arg)), s.strip(sub)) if sub else (str(seq.strip()), s.strip())
        else:
            if not sub:
                return
            harness.code(f"print({kind}({s!r}).count_overlap({sub!r}))", imports=["from Bio.Seq import Seq, MutableSeq"])
            got, want = seq.count_overlap(arg), sum(s.startswith(sub, i) for i in range(len(s)))
        harness.check(got == want, f"{kind}.{what} disagrees with the same operation on a Python string",
                      check=f"{what} matches str", expected=want, got=got, why=WHY)

    else:
        s = draw_seq(p, p.pick(["ACGT", "ACGTacgt", "ACGTSWN", "ACGU"]), 60)
        ambiguous = harness.setting("ambiguous", p.pick(["remove", "ignore", "weighted"]), "remove")
        harness.note("sequence", s)
        harness.code(f"print(gc_fraction({s!r}, ambiguous={ambiguous!r}))", imports=["from Bio.SeqUtils import gc_fraction"])
        got = gc_fraction(make(s) if p.bool() else s, ambiguous=ambiguous)
        u = s.upper()
        weights = {"G": 1.0, "C": 1.0, "S": 1.0, "W": 0.0, "N": 0.5, "A": 0.0, "T": 0.0, "U": 0.0}
        if ambiguous == "remove":
            gc, n = sum(u.count(c) for c in "GCS"), sum(u.count(c) for c in "ACGTUSW")
        elif ambiguous == "ignore":
            gc, n = sum(u.count(c) for c in "GCS"), len(u)
        else:
            gc, n = sum(weights[c] for c in u), len(u)
        want = gc / n if n else 0
        harness.check(abs(got - want) < 1e-9, "gc_fraction disagrees with a direct count of G, C and S",
                      check="gc fraction", expected=want, got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(4))
