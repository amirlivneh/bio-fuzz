#!/usr/bin/env python3
"""Fuzz Biotite's wrappers of the ViennaRNA programs against programs that live inside the harness.

No program starts (see ``fakeproc.py``). Each stand-in prints a secondary structure and energies that
the harness chose, in the layout of the real program (copied from ViennaRNA 2.5.1), and records what
Biotite sent it. Checks:

1. ``fold``, ``subopt``, ``pkplex``, ``lfold``: the program gets the sequence and the constraint
   line, which has each constraint at its position (two constraints on one base are refused); structure, energy and the position of a local structure are those of the output.
2. ``cofold``, ``multifold``, ``duplex``, ``plex``: the same for several strands, where a base pair
   is (strand, position, strand, position).
3. ``alifold``, ``lalifold``, ``aliduplex``: the program gets the alignment; the base pairs of one
   sequence are the consensus pairs moved from alignment columns to its own positions.
4. ``eval``: the program gets the structure over the full sequence, also for a local structure.
5. ``plot``: the coordinates are those of the file that ``RNAplot`` wrote.
6. ``from_pairs``: ``from_base_pairs`` keeps exactly the pairs of bases that can pair.
7. ``draw``: ``plot_nucleotide_secondary_structure`` sends only the nested pairs to ``RNAplot``, and
   the figure shows each base, the backbone and each pair at the positions that ``RNAplot`` gave.
"""

import os
import types
from pathlib import Path

import btgen
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.application.viennarna as vrna
    import biotite.sequence as seq
    import biotite.sequence.align as align
    import biotite.structure.graphics as sgraphics
    import biotite.structure.graphics.rna as rna_plot

import fakeproc
from fakeproc import TOOLS

rna_plot.shutil = types.SimpleNamespace(which=TOOLS.which)  # the drawing function looks for RNAplot by itself
FIGURE = plt.figure(figsize=(4, 3), dpi=40)

IMPORTS = ["import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align", "import biotite.application.viennarna as vrna"]
WHY = ("A predicted RNA structure is a list of base pairs. A pair that is moved by one position, assigned to the wrong strand or lost, or an energy "
       "taken from the wrong number of the output, gives another fold than the program predicted.")
OPEN, CLOSE = "([{<", ")]}>"
CANONICAL = {"AT", "TA", "GC", "CG", "GT", "TG"}


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def parse(text: str) -> list[tuple[int, int]]:
    """Base pairs of dot-bracket text (positions count every character but ``&``)."""
    stacks, out, i = {}, [], 0
    for c in text:
        if c == "&":
            continue
        if c in OPEN:
            stacks.setdefault(OPEN.index(c), []).append(i)
        elif c in CLOSE:
            out.append((stacks[CLOSE.index(c)].pop(), i))
        i += 1
    return sorted(out)


def structure(p, n: int, knot: bool = False) -> str:
    out, depth = [], 0
    for i in range(n):
        left = n - i
        if depth and (left <= depth or p.int(0, 3) == 0):
            out.append(")")
            depth -= 1
        elif left > depth + 1 and p.int(0, 2) == 0:
            out.append("(")
            depth += 1
        else:
            out.append(".")
    if knot:
        dots = [i for i, c in enumerate(out) if c == "."]
        if len(dots) >= 2:
            i, j = sorted((p.pick(dots), p.pick(dots)))
            if i != j:
                out[i], out[j] = "[", "]"
    return "".join(out)


def split(text: str, lengths: list[int]) -> str:
    """``text`` with ``&`` between the strands."""
    parts, start = [], 0
    for n in lengths:
        parts.append(text[start:start + n])
        start += n
    return "&".join(parts)


def energy(p) -> float:
    return p.pick([0.0, -0.1, -5.8, -15.5, -123.45, 2.3, 10.0, -1.2, -99.99])


def rna(p, lo=1, hi=24) -> str:
    return btgen.letters(p, "ACGT", lo, hi)


def strand_pairs(text: str, lengths, starts=None):
    """Pairs as (strand, position, strand, position), sorted."""
    bounds = np.cumsum([0] + list(lengths))
    out = []
    for i, j in parse(text):
        a, b = int(np.searchsorted(bounds, i, side="right") - 1), int(np.searchsorted(bounds, j, side="right") - 1)
        out.append((a, i - int(bounds[a]) + (starts[a] if starts else 0), b, j - int(bounds[b]) + (starts[b] if starts else 0)))
    return sorted(out)


def constraint_arrays(p, n: int):
    """Keyword arguments for constraints, their source code, and the constraint line they stand for (None if two collide)."""
    line, kwargs, shown, clash = ["."] * n, {}, [], False
    if p.int(0, 2) == 0 and n >= 2:
        text = structure(p, n)
        pairs = parse(text)
        if p.int(0, 5) == 0 and len(pairs) > 1:
            pairs = [(j, i) for i, j in pairs]
        kwargs["pairs"] = np.array(pairs, dtype=int).reshape(-1, 2)
        shown.append(f"pairs=np.array({pairs!r}, dtype=int).reshape(-1, 2)")
        for i, j in pairs:
            line[min(i, j)], line[max(i, j)] = "(", ")"
    for key, char in (("paired", "|"), ("unpaired", "x"), ("downstream", "<"), ("upstream", ">")):
        if p.int(0, 3):
            continue
        index = sorted({p.int(0, n - 1) for _ in range(p.int(0, 3))})
        as_mask = p.bool()
        if as_mask:
            mask = np.zeros(n, dtype=bool)
            mask[index] = True
            kwargs[key] = mask
            shown.append(f"{key}=np.isin(np.arange({n}), {index!r})")
        else:
            kwargs[key] = np.array(index, dtype=int)
            shown.append(f"{key}=np.array({index!r}, dtype=int)")
        for i in index:
            clash = clash or line[i] != "."
            line[i] = char
    return kwargs, shown, None if clash else "".join(line)


def fmt(e: float) -> str:
    return f"({e:6.2f})"


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    TOOLS.reset()
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    mode(p)


# --------------------------------------------------------------------------- one sequence


def single(p):
    which = p.pick(["fold", "subopt", "pkplex", "lfold"])
    harness.feature("app", which)
    text = rna(p)
    n = len(text)
    sequence = seq.NucleotideSequence(text)
    temperature = p.pick([37, 37, 25.5, 0])
    kwargs, shown, line = ({}, [], None)
    if which in ("fold", "subopt") and p.bool():
        kwargs, shown, line = constraint_arrays(p, n)
        has_constraints = bool(kwargs)
        if p.bool():
            kwargs["enforce"] = True
            shown.append("enforce=True")
    else:
        has_constraints = False
    options = {"fold": [("noLP", None), ("dangles", 2), ("maxBPspan", 30), ("circ", None)], "subopt": [("sorted", None), ("noGU", None)],
               "pkplex": [("noLP", None), ("salt", 1.0)], "lfold": [("gquad", None), ("dangles", 0)]}[which]
    for key, value in options:
        if p.int(0, 4) == 0:
            kwargs[key] = value
            shown.append(f"{key}={value!r}")
    if which == "lfold":
        kwargs["max_span"] = p.pick([150, 30, 5])
        shown.append(f"max_span={kwargs['max_span']}")
        local = []
        for _ in range(p.int(0, 4)):
            length = p.int(1, n)
            start = p.int(0, n - length)
            local.append((structure(p, length), energy(p), start))
        total = energy(p)
        out = "".join(f"{s} {fmt(e)} {start + 1:4d}\n" for s, e, start in local) + f"{text.replace('T', 'U')}\n {fmt(total)}\n"
        want = [(s, e, (start, start + len(s))) for s, e, start in local]
    elif which == "subopt":
        kwargs["energy_range"] = p.pick([1.0, 0.5, 5])
        shown.append(f"energy_range={kwargs['energy_range']}")
        found = [(structure(p, n), energy(p)) for _ in range(p.int(0, 5))]
        out = f"{text.replace('T', 'U')} {-5.8:6.2f} {kwargs['energy_range']:6.2f}\n" + "".join(f"{s} {e:6.2f}\n" for s, e in found)
        want = [(s, e, None) for s, e in found]
    else:
        s, e = structure(p, n, knot=which == "pkplex"), energy(p)
        out = f"{text.replace('T', 'U')}\n{s} {fmt(e)}\n"
        want = [(s, e, None)]
    seen = {}

    def program(run):
        seen["stdin"], seen["run"] = run.stdin, run
        return out.encode()

    name = {"fold": "RNAfold", "subopt": "RNAsubopt", "pkplex": "RNAPKplex", "lfold": "RNALfold"}[which]
    cls = {"fold": vrna.FoldApp, "subopt": vrna.SuboptApp, "pkplex": vrna.PKplexApp, "lfold": vrna.LfoldApp}[which]
    TOOLS.install(name, program, f"{name} 2.5.1")
    harness.note(f"{name} prints", out)
    harness.code(f"sequence = seq.NucleotideSequence({text!r})", f"print(vrna.{cls.__name__}().run(sequence, temperature={temperature}{''.join(', ' + s for s in shown)}).result())", imports=IMPORTS)
    with harness.rejects(ValueError, strict=True) as r:
        future = cls().run(sequence, temperature=temperature, **kwargs)
    if has_constraints:
        check(r.ok == (line is not None), "A constraint on a base that already has one is accepted, or constraints on separate bases are refused", "constraints: conflict",
              "accepted" if line is not None else "refused", "accepted" if r.ok else repr(r.error), harness.MID)
    if not r.ok:
        return
    result = future.result()
    harness.note("command", repr(seen["run"]))
    want_stdin = f"{text}\n" + (f"{line}\n" if has_constraints else "")
    check(seen["stdin"].decode() == want_stdin, f"{name} does not get the sequence and the constraint line", "single: standard input", want_stdin, seen["stdin"].decode())
    run = seen["run"]
    check(float(run.after("-T")) == temperature, f"{name} does not get the given temperature", "single: temperature", temperature, repr(run), harness.MID)
    check(run.has("-C") == has_constraints and run.has("--enforceConstraint") == bool(kwargs.get("enforce")), f"{name} gets the wrong constraint flags", "single: constraint flags",
          (has_constraints, bool(kwargs.get("enforce"))), repr(run), harness.MID)
    results = result if isinstance(result, list) else [result]
    got = [(x.dot_bracket, x.free_energy, x.span) for x in results]
    check(got == want, f"The result is not the structure, energy and position that {name} printed", "single: result", want, got)
    for x, (s, _, span) in zip(results, want):
        pairs = [(i + (span[0] if span else 0), j + (span[0] if span else 0)) for i, j in parse(s)]
        got_pairs = sorted(map(tuple, x.base_pairs().tolist()))
        check(got_pairs == pairs, "base_pairs() does not give the pairs of the structure at their positions in the sequence", "single: base pairs", pairs, got_pairs)
        check(x.sequence is sequence or x.sequence == sequence, "The result refers to another sequence", "single: sequence", priority=harness.MID)


# --------------------------------------------------------------------------- several strands


def strands(p):
    which = p.pick(["cofold", "multifold", "duplex", "plex"])
    harness.feature("app", which)
    count = p.int(2, 4) if which == "multifold" else 2
    texts = [rna(p, 1, 14) for _ in range(count)]
    sequences = [seq.NucleotideSequence(t) for t in texts]
    temperature = p.pick([37, 37, 20])
    lengths = [len(t) for t in texts]
    name = {"cofold": "RNAcofold", "multifold": "RNAmultifold", "duplex": "RNAduplex", "plex": "RNAplex"}[which]
    cls = {"cofold": vrna.CofoldApp, "multifold": vrna.MultifoldApp, "duplex": vrna.DuplexApp, "plex": vrna.PlexApp}[which]

    def local(p):
        """A duplex of two local stretches: its text, the output line and the spans."""
        spans = []
        for n in lengths:
            size = p.int(1, n)
            start = p.int(0, n - size)
            spans.append((start, start + size))
        pairs = min(p.int(0, 4), spans[0][1] - spans[0][0], spans[1][1] - spans[1][0])
        a = "(" * pairs + "." * (spans[0][1] - spans[0][0] - pairs)
        b = "." * (spans[1][1] - spans[1][0] - pairs) + ")" * pairs
        e = energy(p)
        line = f"{a}&{b} {spans[0][0] + 1:3d},{spans[0][1]:<3d} : {spans[1][0] + 1:3d},{spans[1][1]:<3d} {fmt(e)}"
        return f"{a}&{b}", line, spans, e

    if which in ("cofold", "multifold"):
        s, e = split(structure(p, sum(lengths)), lengths), energy(p)
        out = "&".join(t.replace("T", "U") for t in texts) + f"\n{s} {fmt(e)}\n"
        want = [(s, e, None)]
        want_stdin = "&".join(texts) + "\n"
    elif which == "duplex":
        s, line, spans, e = local(p)
        out = line + "\n"
        want = [(s, e, spans)]
        want_stdin = f"{texts[0]}\n{texts[1]}\n"
    else:
        want, out = [], ""
        for _ in range(p.int(0, 3)):
            s, line, spans, e = local(p)
            out += line + f" i:{spans[0][1]},j:{spans[1][0] + 1} <{e - 0.5:6.2f}>\n"
            want.append((s, e, spans))
        out += "\n"
        want_stdin = f"{texts[0]}\n{texts[1]}\n"
    seen = {}

    def program(run):
        seen["stdin"], seen["run"] = run.stdin, run
        return out.encode()

    TOOLS.install(name, program, f"{name} 2.5.1")
    harness.note(f"{name} prints", out)
    arguments = "sequences" if which == "multifold" else "sequences[0], sequences[1]"
    harness.code(f"sequences = [seq.NucleotideSequence(t) for t in {texts!r}]", f"result = vrna.{cls.__name__}().run({arguments}, temperature={temperature}).result()", "print(result)",
                 imports=IMPORTS)
    future = cls().run(sequences, temperature=temperature) if which == "multifold" else cls().run(sequences[0], sequences[1], temperature=temperature)
    result = future.result()
    harness.note("command", repr(seen["run"]))
    check(seen["stdin"].decode() == want_stdin, f"{name} does not get the given strands", "strands: standard input", want_stdin, seen["stdin"].decode())
    results = result if isinstance(result, list) else [result]
    got = [(x.dot_bracket, x.free_energy, x.spans) for x in results]
    check(got == want, f"The result is not the structure, energy and positions that {name} printed", "strands: result", want, got)
    for x, (s, _, spans) in zip(results, want):
        segments = [len(part) for part in s.split("&")]
        pairs = strand_pairs(s, segments, [a for a, _ in spans] if spans else None)
        got_pairs = [tuple(row) for row in x.base_pairs().tolist()]
        check(got_pairs == pairs, "base_pairs() does not give each pair as (strand, position, strand, position) in the full strands", "strands: base pairs", pairs, got_pairs)
    if results and p.bool():
        evaluate_result(p, results[0], texts)


# --------------------------------------------------------------------------- RNAeval


def evaluate(p):
    text = rna(p, 1, 20)
    n = len(text)
    sequence = seq.NucleotideSequence(text)
    if p.bool():
        length = p.int(1, n)
        start = p.int(0, n - length)
        folded = vrna.FoldedRNA(sequence, structure(p, length, knot=p.bool()), energy(p), (start, start + length))
    else:
        folded = vrna.FoldedRNA(sequence, structure(p, n, knot=p.bool()), None)
    harness.code(f"folded = vrna.FoldedRNA(seq.NucleotideSequence({text!r}), {folded.dot_bracket!r}, {folded.free_energy}, {folded.span})", imports=IMPORTS)
    evaluate_result(p, folded, [text])


def evaluate_result(p, folded, texts):
    e = energy(p)
    seen = {}

    def program(run):
        seen["stdin"] = run.stdin
        sequence_line, structure_line = run.stdin.decode().splitlines()[:2]
        return f"{sequence_line}\n{structure_line} {fmt(e)}\n".encode()

    TOOLS.install("RNAeval", program, "RNAeval 2.5.1")
    harness.code("print(vrna.EvalApp().run(folded).result())  # RNAeval prints the energy " + fmt(e))
    result = vrna.EvalApp().run(folded, **({"dangles": 2} if p.bool() else {})).result()
    many = isinstance(folded, vrna.CofoldedRNA)
    spans = (folded.spans if many else [folded.span]) or [None] * len(texts)
    spans = [s for s in spans] if many else [folded.span]
    parts = folded.dot_bracket.split("&") if many else [folded.dot_bracket]
    padded = []
    for part, text, span in zip(parts, texts, spans if spans[0] is not None or many else [None]):
        nested = "".join(c if c in ".()" else "." for c in part)
        padded.append(nested if span is None else "." * span[0] + nested + "." * (len(text) - span[1]))
    want_stdin = "&".join(texts) + "\n" + "&".join(padded) + "\n"
    check(seen["stdin"].decode() == want_stdin, "RNAeval does not get the structure over the full length of each strand", "eval: standard input", want_stdin, seen["stdin"].decode())
    check(result.free_energy == e, "The energy is not the one that RNAeval printed", "eval: energy", e, result.free_energy)
    check(sorted(map(tuple, result.base_pairs().tolist())) == sorted(map(tuple, type(folded)(*([folded.sequences] if many else [folded.sequence]),
                                                                                              "&".join("".join(c if c in ".()" else "." for c in part) for part in parts), None,
                                                                                              folded.spans if many else folded.span).base_pairs().tolist())),
          "The evaluated structure has other base pairs than the nested part of the given structure", "eval: base pairs", priority=harness.MID)


# --------------------------------------------------------------------------- alignments


def alignment(p, lo=2, hi=4, width_hi=16):
    """An alignment of RNA rows: (Alignment, gapped rows, source code)."""
    width, count = p.int(1, width_hi), p.int(lo, hi)
    rows = []
    for _ in range(count):
        rows.append("".join("-" if p.int(0, 5) == 0 else p.pick("ACGT") for _ in range(width)))
    sequences = [seq.NucleotideSequence(r.replace("-", "")) for r in rows]
    trace = align.Alignment.trace_from_strings(rows)
    return align.Alignment(sequences, trace, None), rows, f"align.Alignment([seq.NucleotideSequence(r.replace('-', '')) for r in {rows!r}], align.Alignment.trace_from_strings({rows!r}), None)"


def own_positions(rows, column_pairs, index):
    """Consensus pairs of alignment columns as positions in sequence ``index``; pairs that touch a gap are left out."""
    row = rows[index]
    position = [-1 if c == "-" else sum(x != "-" for x in row[:k]) for k, c in enumerate(row)]
    return [(position[i], position[j]) for i, j in column_pairs if position[i] != -1 and position[j] != -1]


def alignments(p):
    which = p.pick(["alifold", "lalifold", "aliduplex"])
    harness.feature("app", which)
    ali, rows, source = alignment(p)
    width = len(rows[0])
    temperature = p.pick([37, 37, 42])
    seen = {}
    if which == "aliduplex":
        ali2, rows2, source2 = alignment(p, lo=len(rows), hi=len(rows))
        width2 = len(rows2[0])
        spans = []
        for n in (width, width2):
            size = p.int(1, n)
            start = p.int(0, n - size)
            spans.append((start, start + size))
        pairs = min(p.int(0, 4), spans[0][1] - spans[0][0], spans[1][1] - spans[1][0])
        s = "(" * pairs + "." * (spans[0][1] - spans[0][0] - pairs) + "&" + "." * (spans[1][1] - spans[1][0] - pairs) + ")" * pairs
        e = energy(p)
        out = f"{len(rows)} sequences; length of alignment {width}.\n{len(rows)} sequences; length of alignment {width2}.\n{s} {spans[0][0] + 1:3d},{spans[0][1]:<3d} : {spans[1][0] + 1:3d},{spans[1][1]:<3d} {fmt(e)}\n"

        def program(run):
            seen["files"] = [Path(f).read_text() for f in run.command[-2:]]
            seen["run"] = run
            return out.encode()

        TOOLS.install("RNAaliduplex", program, "RNAaliduplex 2.5.1")
        harness.note("RNAaliduplex prints", out)
        harness.code(f"a = {source}", f"b = {source2}", f"result = vrna.AliduplexApp().run(a, b, temperature={temperature}).result()", "print(result, result.base_pairs())", imports=IMPORTS)
        result = vrna.AliduplexApp().run(ali, ali2, temperature=temperature).result()
        for text, given in zip(seen["files"], (rows, rows2)):
            got_rows = [line.split()[1] for line in text.splitlines()[1:] if len(line.split()) == 2 and line.split()[0].isdigit()]
            joined = ["".join(got_rows[k::len(given)]) for k in range(len(given))]
            check(text.startswith("CLUSTAL") and joined == given, "RNAaliduplex does not get the rows of the given alignment", "alignments: input file", given, joined)
        check((result.dot_bracket, result.free_energy, result.spans) == (s, e, spans), "The result is not the structure, energy and positions that RNAaliduplex printed",
              "alignments: duplex result", (s, e, spans), (result.dot_bracket, result.free_energy, result.spans))
        want = strand_pairs(s, [len(x) for x in s.split("&")], [a for a, _ in spans])
        got = [tuple(r) for r in result.base_pairs().tolist()]
        check(got == want, "base_pairs() does not give each pair as (strand, column, strand, column)", "alignments: duplex pairs", want, got)
        k = p.int(0, len(rows) - 1)
        both = (rows, rows2)
        want_k = []
        for a, i, b, j in want:
            pi = own_positions(both[a], [(i, i)], k)
            pj = own_positions(both[b], [(j, j)], k)
            if pi and pj:
                want_k.append((a, pi[0][0], b, pj[0][0]))
        got_k = [tuple(r) for r in result.base_pairs_of(k).tolist()]
        check(got_k == want_k, "base_pairs_of() does not move the consensus pairs to the positions of the chosen sequence", "alignments: duplex pairs of one sequence", want_k, got_k)
        return
    kwargs, shown, line, has_constraints = {}, [], None, False
    if which == "alifold":
        if p.bool():
            kwargs, shown, line = constraint_arrays(p, width)
            has_constraints = bool(kwargs)
        s, e, cov = structure(p, width), energy(p), p.pick([0.0, -1.5, 0.75])
        out = f"{len(rows)} sequences; length of alignment {width}.\n{rows[0].replace('-', '_').replace('T', 'U')}\n{s} ({e + cov:6.2f} = {e:6.2f} + {cov:6.2f})\n"
        want = [(s, e, cov, None)]
        name, cls = "RNAalifold", vrna.AlifoldApp
    else:
        kwargs["max_span"] = p.pick([70, 10])
        shown.append(f"max_span={kwargs['max_span']}")
        want, out = [], f"{len(rows)} sequences; length of alignment {width}.\n"
        for _ in range(p.int(0, 3)):
            length = p.int(1, width)
            start = p.int(0, width - length)
            s, e, cov = structure(p, length), energy(p), p.pick([0.0, -1.5])
            out += f"{s} ({e + cov:6.2f} = {e:6.2f} + {cov:6.2f}) {start + 1:4d} - {start + length:4d}\n"
            want.append((s, e, cov, (start, start + length)))
        out += rows[0].replace("-", "_").replace("T", "U") + "\n"
        name, cls = "RNALalifold", vrna.LalifoldApp

    def program(run):
        seen["file"] = fakeproc.read_fasta(Path(run.command[-1]).read_text())
        seen["stdin"], seen["run"] = run.stdin, run
        return out.encode()

    TOOLS.install(name, program, f"{name} 2.5.1")
    harness.note(f"{name} prints", out)
    harness.code(f"alignment = {source}", f"result = vrna.{cls.__name__}().run(alignment, temperature={temperature}{''.join(', ' + x for x in shown)}).result()", "print(result)", imports=IMPORTS)
    with harness.rejects(ValueError, strict=True) as r:
        future = cls().run(ali, temperature=temperature, **kwargs)
    if has_constraints:
        check(r.ok == (line is not None), "A constraint on a column that already has one is accepted, or constraints on separate columns are refused", "constraints: conflict",
              "accepted" if line is not None else "refused", "accepted" if r.ok else repr(r.error), harness.MID)
    if not r.ok:
        return
    result = future.result()
    harness.note("command", repr(seen["run"]))
    want_file = [(str(i), row) for i, row in enumerate(rows)]
    check(seen["file"] == want_file, f"{name} does not get the rows of the given alignment", "alignments: input file", want_file, seen["file"])
    if which == "alifold":
        check((seen["stdin"] or b"").decode().strip() == (line if has_constraints else ""), "RNAalifold does not get the constraint line", "alignments: constraint line",
              line if has_constraints else "", seen["stdin"])
    results = result if isinstance(result, list) else [result]
    got = [(x.dot_bracket, x.free_energy, x.covariance_energy, x.span) for x in results]
    check(got == want, f"The result is not the structure, energies and position that {name} printed", "alignments: result", want, got)
    k = p.int(0, len(rows) - 1)
    for x, (s, _, _, span) in zip(results, want):
        columns = [(i + (span[0] if span else 0), j + (span[0] if span else 0)) for i, j in parse(s)]
        got_pairs = sorted(map(tuple, x.base_pairs().tolist()))
        check(got_pairs == columns, "base_pairs() does not give the consensus pairs at their alignment columns", "alignments: base pairs", columns, got_pairs)
        want_k = own_positions(rows, columns, k)
        got_k = [tuple(r) for r in x.base_pairs_of(k).tolist()]
        check(got_k == want_k, "base_pairs_of() does not move the consensus pairs to the positions of the chosen sequence", "alignments: pairs of one sequence", want_k, got_k)
        many = vrna.CofoldedAlignment.from_single(x)
        want_many = [(0, i, 0, j) for i, j in columns]
        check([tuple(r) for r in many.base_pairs().tolist()] == sorted(want_many), "CofoldedAlignment.from_single changes the base pairs", "alignments: from_single", sorted(want_many),
              many.base_pairs().tolist(), harness.MID)


# --------------------------------------------------------------------------- RNAplot


def plot(p):
    n = p.int(1, 20)
    text = structure(p, n)
    layout = p.pick(list(vrna.PlotApp.Layout))
    xy = np.round(np.random.default_rng(p.int(0, 999)).uniform(-200, 200, (n, 2)), 2)
    pairs = parse(text)
    seen = {}

    def program(run):
        seen["run"], seen["input"] = run, Path(run.after("-i")).read_text()
        partner = {i: j for i, j in pairs} | {j: i for i, j in pairs}
        body = "# Vienna RNA Package 2.5.1, XRNA output\n# CreationDate: Thu Dec 24 14:47:43 2026\n\n# Options: \n"
        body += "".join(f"{i + 1} N {xy[i, 0]:6.2f} {xy[i, 1]:6.2f} {int(i in partner)} {partner.get(i, -1) + 1}\n" for i in range(n))
        Path(run.cwd, "rna.ss").write_text(body)
        return b""

    TOOLS.install("RNAplot", program, "RNAplot 2.5.1")
    by_pairs = p.bool()
    harness.code(f"print(vrna.PlotApp().run({'base_pairs=np.array(' + repr(pairs) + ', dtype=int).reshape(-1, 2), length=' + str(n) if by_pairs else 'dot_bracket=' + repr(text)}, "
                 f"layout_type=vrna.PlotApp.Layout.{layout.name}).result())", imports=IMPORTS)
    if by_pairs:
        future = vrna.PlotApp().run(base_pairs=np.array(pairs, dtype=int).reshape(-1, 2), length=n, layout_type=layout)
    else:
        future = vrna.PlotApp().run(dot_bracket=text, layout_type=layout)
    result = future.result()
    check(seen["input"].split() == ["N" * n, text], "RNAplot does not get the given structure", "plot: input file", ["N" * n, text], seen["input"].split())
    check(seen["run"].after("-t") == str(int(layout)), "RNAplot does not get the given layout", "plot: layout", int(layout), repr(seen["run"]), harness.MID)
    check(np.asarray(result).reshape(-1, 2).shape == (n, 2) and np.allclose(np.asarray(result).reshape(-1, 2), xy), "The coordinates are not those that RNAplot wrote", "plot: coordinates",
          xy.tolist(), np.asarray(result).tolist())
    check(not os.path.exists(seen["run"].cwd), "The working folder of RNAplot is left behind", "plot: folder removed", priority=harness.LOW)


def draw(p):
    """Draw a secondary structure: RNAplot gets the nested pairs only, and the figure shows every base and pair at the positions that RNAplot gave."""
    n = p.int(2, 16)
    text = structure(p, n, knot=p.bool())
    pairs = sorted(parse(text))
    nested = text.replace("[", ".").replace("]", ".")
    xy = np.round(np.random.default_rng(p.int(0, 999)).uniform(-200, 200, (n, 2)), 2)
    labels = [p.pick("ACGU") for _ in range(n)]
    angle = p.pick([0, 0, 90, 180, 33])
    draw_knots = p.bool()
    order = p.pick([None, None, "given"])
    seen = {}

    def program(run):
        seen["input"] = Path(run.after("-i")).read_text()
        body = "# Vienna RNA Package 2.5.1, XRNA output\n# CreationDate: Thu Dec 24 14:47:43 2026\n\n# Options: \n"
        body += "".join(f"{i + 1} N {xy[i, 0]:6.2f} {xy[i, 1]:6.2f} 0 0\n" for i in range(n))
        Path(run.cwd, "rna.ss").write_text(body)
        return b""

    TOOLS.install("RNAplot", program, "RNAplot 2.5.1")
    knotted = np.array([text[i] == "[" for i, _ in pairs], dtype=int)
    FIGURE.clf()
    ax = FIGURE.add_subplot(111)
    harness.code("import matplotlib.pyplot as plt", "import biotite.structure.graphics as graphics", "fig, ax = plt.subplots()",
                 f"graphics.plot_nucleotide_secondary_structure(ax, {labels!r}, np.array({pairs!r}, dtype=int).reshape(-1, 2), {n}, angle={angle}, draw_pseudoknots={draw_knots}, "
                 f"pseudoknot_order={'None' if order is None else 'np.array(' + repr(knotted.tolist()) + ')'})  # structure {text}", imports=IMPORTS)
    harness.feature("draw", angle, draw_knots, order, "[" in text)
    sgraphics.plot_nucleotide_secondary_structure(ax, labels, np.array(pairs, dtype=int).reshape(-1, 2), n, angle=angle, draw_pseudoknots=draw_knots,
                                                  pseudoknot_order=None if order is None else knotted)
    FIGURE.canvas.draw()
    if order is None:  # Biotite finds the pseudoknots itself: any largest set of pairs that do not cross is right
        kept = set(parse(seen["input"].split()[1]))
        crossing = lambda a, b: a[0] < b[0] < a[1] < b[1] or b[0] < a[0] < b[1] < a[1]  # noqa: E731
        best = max(bin(m).count("1") for m in range(1 << len(pairs))
                   if not any(crossing(pairs[i], pairs[j]) for i in range(len(pairs)) for j in range(i) if m >> i & 1 and m >> j & 1))
        check(seen["input"].split()[0] == "N" * n and kept <= set(pairs) and len(kept) == best, "RNAplot does not get a largest set of pairs that do not cross", "draw: input file",
              f"{best} of the pairs {pairs}", seen["input"].split())
        knotted = np.array([pair not in kept for pair in pairs], dtype=int)
    else:
        check(seen["input"].split() == ["N" * n, nested], "RNAplot does not get the structure without the pairs that are marked as pseudoknot", "draw: input file", ["N" * n, nested],
              seen["input"].split())
    turn = np.deg2rad(angle)
    spot = xy @ np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]).T
    bases = [(t.get_text(), *t.get_position()) for t in ax.texts[:n]]
    want = [(labels[i], spot[i, 0], spot[i, 1]) for i in range(n)]
    check(len(bases) == n and all(b[0] == w[0] and np.allclose(b[1:], w[1:], atol=1e-6) for b, w in zip(bases, want)), "The drawing does not show each base at the position that RNAplot gave, "
          "turned by the given angle", "draw: bases", want, bases)
    lines = ax.lines
    backbone = np.column_stack([lines[0].get_xdata(), lines[0].get_ydata()])
    check(np.allclose(backbone, spot, atol=1e-6), "The backbone of the drawing does not run through the bases in order", "draw: backbone", spot.tolist(), backbone.tolist())
    drawn = [((float(l.get_xdata()[0]), float(l.get_ydata()[0])), (float(l.get_xdata()[1]), float(l.get_ydata()[1])), l.get_linestyle()) for l in lines[1:]]
    want_pairs = [((spot[i, 0], spot[i, 1]), (spot[j, 0], spot[j, 1]), "-" if not k else "--" if draw_knots else "None") for (i, j), k in zip(pairs, knotted)]
    same = len(drawn) == len(want_pairs) and all(np.allclose(d[:2], w[:2], atol=1e-6) and d[2] == w[2] for d, w in zip(drawn, want_pairs))
    check(same, "The drawing does not connect the two bases of each pair (solid for nested pairs, dashed or hidden for pseudoknots)", "draw: pairs", want_pairs, drawn)
    numbers = [t.get_text() for t in ax.texts[n:]]
    check(numbers == [str(i + 1) for i in range(0, n, 2)], "The drawing does not number every second base", "draw: numbers", [str(i + 1) for i in range(0, n, 2)], numbers, harness.MID)


# --------------------------------------------------------------------------- results built from base pairs


def from_pairs(p):
    if p.bool():
        text = rna(p, 2, 20)
        n = len(text)
        s = structure(p, n, knot=p.bool())
        pairs = parse(s)
        order = p.pick([None, 0, 1])
        harness.code(f"print(vrna.FoldedRNA.from_base_pairs(seq.NucleotideSequence({text!r}), np.array({pairs!r}, dtype=int).reshape(-1, 2), max_pseudoknot_order={order}))", imports=IMPORTS)
        folded = vrna.FoldedRNA.from_base_pairs(seq.NucleotideSequence(text), np.array(pairs, dtype=int).reshape(-1, 2), max_pseudoknot_order=order)
        want = sorted((i, j) for i, j in pairs if text[i] + text[j] in CANONICAL)
        crossing = any(a < c < b < d for a, b in want for c, d in want)
        got = parse(folded.dot_bracket)
        if order == 0 and crossing:
            check(set(got) < set(want) and len(got) == len(want) - 1, "from_base_pairs with max_pseudoknot_order=0 does not drop exactly the crossing pair", "from_pairs: nested only",
                  want, got, harness.MID)
        else:
            check(got == want and len(folded.dot_bracket) == n, "from_base_pairs does not keep exactly the pairs of bases that can pair", "from_pairs: sequence", want, (folded.dot_bracket, got))
        check(sorted(map(tuple, folded.base_pairs().tolist())) == got, "base_pairs() and the dot-bracket text of one result disagree", "from_pairs: base_pairs", got,
              folded.base_pairs().tolist())
        many = vrna.CofoldedRNA.from_single(folded)
        check([tuple(r) for r in many.base_pairs().tolist()] == [(0, i, 0, j) for i, j in got], "CofoldedRNA.from_single changes the base pairs", "from_pairs: from_single",
              [(0, i, 0, j) for i, j in got], many.base_pairs().tolist(), harness.MID)
    else:
        ali, rows, source = alignment(p)
        width = len(rows[0])
        pairs = parse(structure(p, width))
        harness.code(f"alignment = {source}", f"print(vrna.FoldedAlignment.from_base_pairs(alignment, np.array({pairs!r}, dtype=int).reshape(-1, 2)))", imports=IMPORTS)
        folded = vrna.FoldedAlignment.from_base_pairs(ali, np.array(pairs, dtype=int).reshape(-1, 2))
        want = sorted((i, j) for i, j in pairs if any(row[i] + row[j] in CANONICAL for row in rows))
        got = parse(folded.dot_bracket)
        check(got == want and len(folded.dot_bracket) == width, "from_base_pairs does not keep exactly the column pairs that can pair in at least one sequence", "from_pairs: alignment",
              want, (folded.dot_bracket, got))


MODES = [single, strands, alignments, evaluate, plot, from_pairs, draw]

if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(len(MODES)))
