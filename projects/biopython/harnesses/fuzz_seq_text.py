#!/usr/bin/env python3
"""Fuzz the text methods of ``Seq`` and sequences whose letters are only partly known.

``seq`` checks the biology (complement, translation). This target checks two other things.

1. ``text``: a ``Seq`` or ``MutableSeq`` behaves like the Python string with the same letters for
   ``strip``, ``lstrip``, ``rstrip``, ``removeprefix``, ``removesuffix``, ``join``, ``index``,
   ``rindex``, ``find``, ``rfind``, ``replace``, ``split``, ``rsplit``, ``startswith``,
   ``endswith``, ``upper``, ``lower``, ``*``, ``+``, the comparison operators and ``search``, when
   the argument is a string, bytes, a ``Seq`` or a ``MutableSeq``. ``MutableSeq`` edits in place
   (item and slice assignment, ``insert``, ``pop``, ``remove``, ``reverse``, ``extend``,
   ``append``) match the same edits on a Python list.
2. ``partial``: Biopython can hold a sequence of known length whose letters are known only in some
   regions (a chromosome with one loaded gene) or not at all. Slicing, joining, repeating,
   changing case, replacing letters, complementing and transcribing such a sequence must give the
   letters and the unknown regions that the same steps give on a plain list of letters, and
   reading an unknown position must fail instead of returning a letter.
3. ``lazy``: a sequence may keep its letters in a file and load them on demand. Biopython offers a
   base class for such storage, with the methods of ``bytes``. Each of those methods, and each
   ``Seq`` method on top of such storage, must give the result that the loaded letters give.

Some inputs also read UniProt XML entries that this target writes, and compare every name, note,
site, reference and database link with what it wrote.
"""

import io

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio.Seq import MutableSeq, Seq, SequenceDataAbstractBaseClass, UndefinedSequenceError
    from Bio.SeqFeature import UnknownPosition
    from Bio.SeqIO.UniprotIO import UniprotIterator

WHY = ("Sequences are cut, joined and searched in every analysis. A text method that differs from Python's, or an unknown region that "
       "turns into letters, gives wrong sequences with no error.")
IMPORTS = ["from Bio.Seq import MutableSeq, Seq"]
LETTERS = "ACGTNacgt"
COMPLEMENT = str.maketrans("ACGTNacgtUu", "TGCANtgcaAa")
COMPLEMENT_RNA = str.maketrans("ACGTNacgtUu", "UGCANugcaAa")


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def word(p, max_len, letters=LETTERS):
    return "".join(p.pick(letters) for _ in range(p.int(0, max_len)))


def wrap(p, text):
    """The same letters as a str, bytes, Seq or MutableSeq, and the code that builds it."""
    kind = p.pick(["str", "str", "bytes", "Seq", "MutableSeq"])
    if kind == "str":
        return text, repr(text)
    if kind == "bytes":
        return text.encode(), repr(text.encode())
    return (Seq(text), f"Seq({text!r})") if kind == "Seq" else (MutableSeq(text), f"MutableSeq({text!r})")


def plain(value):
    """A result as plain Python data: sequences become strings."""
    if isinstance(value, (Seq, MutableSeq)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return type(value)(plain(v) for v in value)
    return value


def mode_text(p):
    text = word(p, 16)
    mutable = harness.setting("class", p.pick(["Seq", "Seq", "MutableSeq"]), "Seq") == "MutableSeq"
    make = MutableSeq if mutable else Seq
    cls = "MutableSeq" if mutable else "Seq"
    op = p.pick(["strip", "lstrip", "rstrip", "removeprefix", "removesuffix", "join", "index", "rindex", "find", "rfind", "replace", "split",
                 "rsplit", "startswith", "endswith", "case", "repeat", "add", "compare", "search", "count", "contains", "edit"])
    harness.feature("op", op, mutable)
    harness.note("sequence", text)
    seq = make(text)
    arg_text = word(p, 3) if p.bool() else text[:p.int(0, 3)] if p.bool() else text[-p.int(1, 3):]
    arg, arg_code = wrap(p, arg_text)
    start, end = p.pick([None, 0, 1, 3, -2]), p.pick([None, 2, 5, -1, 40])
    bounds = () if start is None and end is None else (start,) if end is None else (start, end)
    if op in ("strip", "lstrip", "rstrip"):
        chars = p.pick([None, arg])
        code_ = f"{cls}({text!r}).{op}({'' if chars is None else arg_code})"
        call, want = (lambda: getattr(seq, op)(chars)), getattr(text, op)(None if chars is None else arg_text)
    elif op in ("removeprefix", "removesuffix"):
        code_ = f"{cls}({text!r}).{op}({arg_code})"
        call, want = (lambda: getattr(seq, op)(arg)), getattr(text, op)(arg_text)
    elif op == "join":
        parts = [word(p, 4) for _ in range(p.int(0, 4))]
        wrapped = [wrap(p, x) for x in parts]
        wrapped = [w for w in wrapped if not isinstance(w[0], bytes)]  # join takes strings and sequences
        parts = [plain(w[0]) for w in wrapped]
        code_ = f"{cls}({text!r}).join([{', '.join(w[1] for w in wrapped)}])"
        call, want = (lambda: seq.join([w[0] for w in wrapped])), text.join(parts)
    elif op in ("index", "rindex", "find", "rfind", "count", "startswith", "endswith"):
        code_ = f"{cls}({text!r}).{op}({arg_code}{''.join(f', {b}' for b in bounds)})"
        call = lambda: getattr(seq, op)(arg, *bounds)  # noqa: E731
        try:
            want = getattr(text, op)(arg_text, *bounds)
        except ValueError:
            want = ValueError
        if op == "count" and not arg_text:
            return  # Python counts the empty string between all letters; Biopython documents another answer
    elif op == "replace":
        new_text = word(p, 3)
        new, new_code = wrap(p, new_text)
        code_ = f"{cls}({text!r}).replace({arg_code}, {new_code})"
        call, want = (lambda: seq.replace(arg, new)), text.replace(arg_text, new_text)
        if not arg_text:
            return
    elif op in ("split", "rsplit"):
        sep = p.pick([None, arg])
        maxsplit = harness.setting("maxsplit", p.pick([-1, -1, 0, 1, 2]), -1)
        if sep is not None and not arg_text:
            return
        code_ = f"{cls}({text!r}).{op}({'None' if sep is None else arg_code}, {maxsplit})"
        call, want = (lambda: getattr(seq, op)(sep, maxsplit)), getattr(text, op)(None if sep is None else arg_text, maxsplit)
    elif op == "case":
        which = p.pick(["upper", "lower", "isupper", "islower"])
        code_ = f"{cls}({text!r}).{which}()"
        call, want = (lambda: getattr(seq, which)()), getattr(text, which)()
    elif op == "repeat":
        k = p.int(-1, 4)
        side = p.pick(["seq * k", "k * seq", "seq *= k"])
        code_ = f"seq = {cls}({text!r}); k = {k}; print({side})" if side != "seq *= k" else f"seq = {cls}({text!r}); seq *= {k}; print(seq)"
        want = text * k

        def call():
            if side == "seq * k":
                return seq * k
            if side == "k * seq":
                return k * seq
            other = make(text)
            other *= k
            return other
    elif op == "add":
        if isinstance(arg, bytes):
            return
        side = p.pick(["seq + x", "x + seq"])
        code_ = f"{cls}({text!r}) + {arg_code}" if side == "seq + x" else f"{arg_code} + {cls}({text!r})"
        call, want = (lambda: seq + arg if side == "seq + x" else arg + seq), (text + arg_text if side == "seq + x" else arg_text + text)
    elif op == "compare":
        if isinstance(arg, bytes):
            return
        sign = p.pick(["<", "<=", ">", ">=", "==", "!="])
        code_ = f"{cls}({text!r}) {sign} {arg_code}"
        import operator
        fn = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq, "!=": operator.ne}[sign]
        call, want = (lambda: fn(seq, arg)), fn(text, arg_text)
    elif op == "contains":
        code_ = f"{arg_code} in {cls}({text!r})"
        call, want = (lambda: arg in seq), arg_text in text
    elif op == "search":
        subs = sorted({w for w in (word(p, 3, "ACGT") for _ in range(p.int(1, 3))) if w})
        if not subs:
            return
        code_ = f"list({cls}({text!r}).search({subs!r}))"
        call = lambda: sorted(plain(list(seq.search(subs))))  # noqa: E731
        want = sorted((i, s) for s in subs for i in range(len(text)) if text.startswith(s, i))
    else:  # edit: MutableSeq edits in place vs a list
        seq, model, steps = MutableSeq(text), list(text), []
        for _ in range(p.int(1, 5)):
            step = p.pick(["set", "slice", "insert", "pop", "remove", "reverse", "extend", "append", "del"])
            i, letter, piece = p.int(-3, max(len(model), 1)), p.pick("ACGT"), word(p, 3, "ACGT")
            steps.append((step, i, letter, piece))
        harness.note("edits", steps)
        harness.code(f"seq = MutableSeq({text!r})", *[
            {"set": f"seq[{i}] = {c!r}", "slice": f"seq[{i}:{i + 2}] = {s!r}", "insert": f"seq.insert({i}, {c!r})", "pop": f"seq.pop({i})",
             "remove": f"seq.remove({c!r})", "reverse": "seq.reverse()", "extend": f"seq.extend({s!r})", "append": f"seq.append({c!r})",
             "del": f"del seq[{i}]"}[step] for step, i, c, s in steps], "print(seq)", imports=IMPORTS)
        for step, i, c, s in steps:
            outcomes = []
            for target in (model, seq):
                try:
                    if step == "set":
                        target[i] = c
                    elif step == "slice":
                        target[i:i + 2] = list(s) if target is model else s
                    elif step == "insert":
                        target.insert(i, c)
                    elif step == "pop":
                        target.pop(i)
                    elif step == "remove":
                        target.remove(c)
                    elif step == "reverse":
                        target.reverse()
                    elif step == "extend":
                        target.extend(list(s) if target is model else s)
                    elif step == "append":
                        target.append(c)
                    else:
                        del target[i]
                    outcomes.append(None)
                except (IndexError, ValueError) as exc:
                    outcomes.append(type(exc).__name__)
            check(outcomes[0] == outcomes[1], f"MutableSeq.{step} fails where the same edit of a list works, or the other way round", "text: edit refused",
                  outcomes[0], outcomes[1], priority=harness.MID)
            check(str(seq) == "".join(model), f"A MutableSeq differs from a list of letters after the same edit ({step})", "text: edit", "".join(model), str(seq))
        return
    harness.code(f"print({code_})", imports=IMPORTS)
    try:
        got = plain(call())
    except ValueError:
        got = ValueError
    except TypeError as exc:
        if harness.is_refusal(exc):
            return
        raise
    check(got == want, f"{cls}.{op} gives another result than the same method of the Python string with the same letters", f"text: {op}", want, got)


# --------------------------------------------------------------------------- partially defined sequences


def ranges_of(model):
    out, start = [], None
    for i, c in enumerate(model + [None]):
        if c is not None and start is None:
            start = i
        elif c is None and start is not None:
            out.append((start, i))
            start = None
    return tuple(out)


def build(model):
    """(Seq, code) for a list of letters where None is an unknown letter."""
    n = len(model)
    runs = {a: "".join(model[a:b]) for a, b in ranges_of(model)}
    if len(runs) == 1 and 0 in runs and len(runs[0]) == n:
        return Seq(runs[0]), f"Seq({runs[0]!r})"
    if not runs:
        return Seq(None, length=n), f"Seq(None, length={n})"
    return Seq(runs, length=n), f"Seq({runs!r}, length={n})"


def draw_model(p):
    n = p.int(0, 16)
    kind = p.pick(["partial", "partial", "undefined", "defined"])
    if kind == "undefined":
        return [None] * n
    return [p.pick("ACGTacgt") if kind == "defined" or p.int(0, 2) else None for _ in range(n)]


def compare(seq, model, step):
    check(len(seq) == len(model), f"A partly known sequence has the wrong length after {step}", "partial: length", len(model), len(seq))
    want = ranges_of(model)
    raw = tuple((int(a), int(b)) for a, b in seq.defined_ranges)
    got = []
    for a, b in raw:  # the same regions, with empty ones dropped and touching ones joined
        if a == b:
            continue
        if got and got[-1][1] == a:
            got[-1] = (got[-1][0], b)
        else:
            got.append((a, b))
    got = tuple(got)
    check(got == want, f"The known regions of a partly known sequence are wrong after {step}", "partial: known regions", want, got)
    if model:
        check(seq.defined == (want == ((0, len(model)),)), f"`defined` is wrong after {step}", "partial: defined flag", priority=harness.MID)
    for a, b in want:
        letters = bytes(seq[a:b]).decode()
        check(letters == "".join(model[a:b]), f"The known letters of a partly known sequence are wrong after {step}", "partial: known letters",
              "".join(model[a:b]), letters)
    for i, c in enumerate(model):
        if c is None:
            try:
                value = seq[i]
            except UndefinedSequenceError:
                continue
            check(False, f"Reading an unknown position returns a letter after {step}", "partial: unknown position is refused", "UndefinedSequenceError", value)
            break
    check(raw == want, f"defined_ranges lists an empty region, or two regions that touch, after {step}", "partial: known regions are joined and not empty",
          want, raw, priority=harness.LOW)


def mode_partial(p):
    model = draw_model(p)
    seq, code_ = build(model)
    lines = [f"seq = {code_}"]
    harness.note("sequence (None = unknown)", "".join(c or "?" for c in model))
    compare(seq, model, "it is built")
    for _ in range(p.int(1, 4)):
        op = p.pick(["slice", "slice", "add", "radd", "mul", "upper", "lower", "replace", "complement", "reverse_complement", "transcribe",
                     "back_transcribe", "complement_rna", "add text", "radd text"])
        harness.feature("partial op", op)
        if op == "slice":
            a, b = p.pick([None, 0, 1, 2, 5, 9, -1, -3, 20]), p.pick([None, 0, 3, 6, 12, -1, -4, 20])
            step = harness.setting("step", p.pick([None, None, 2, 3, -1, -2]), None)
            key = slice(a, b, step)
            line, want = f"seq = seq[{'' if a is None else a}:{'' if b is None else b}{'' if step is None else f':{step}'}]", model[key]
            fn = lambda s: s[key]  # noqa: E731
        elif op in ("add", "radd"):
            other = draw_model(p)
            other_seq, other_code = build(other)
            line = f"seq = seq + {other_code}" if op == "add" else f"seq = {other_code} + seq"
            want = model + other if op == "add" else other + model
            fn = (lambda s: s + other_seq) if op == "add" else (lambda s: other_seq + s)
        elif op in ("add text", "radd text"):
            text = word(p, 4, "ACGT")
            line = f"seq = seq + {text!r}" if op == "add text" else f"seq = {text!r} + seq"
            want = model + list(text) if op == "add text" else list(text) + model
            fn = (lambda s: s + text) if op == "add text" else (lambda s: text + s)
        elif op == "mul":
            k = p.int(0, 3)
            line, want, fn = f"seq = seq * {k}", model * k, (lambda s: s * k)
        elif op in ("upper", "lower"):
            line, want = f"seq = seq.{op}()", [None if c is None else getattr(c, op)() for c in model]
            fn = lambda s: getattr(s, op)()  # noqa: E731
        elif op == "replace":
            old, new = p.pick("ACGTacgt"), p.pick("ACGTNn")
            line, want = f"seq = seq.replace({old!r}, {new!r})", [new if c == old else c for c in model]
            fn = lambda s: s.replace(old, new)  # noqa: E731
        elif op in ("complement", "complement_rna"):
            table = COMPLEMENT if op == "complement" else COMPLEMENT_RNA
            line, want = f"seq = seq.{op}()", [None if c is None else c.translate(table) for c in model]
            fn = lambda s: getattr(s, op)()  # noqa: E731
        elif op == "reverse_complement":
            line, want = "seq = seq.reverse_complement()", [None if c is None else c.translate(COMPLEMENT) for c in model][::-1]
            fn = lambda s: s.reverse_complement()  # noqa: E731
        elif op == "transcribe":
            line, want = "seq = seq.transcribe()", [None if c is None else c.replace("T", "U").replace("t", "u") for c in model]
            fn = lambda s: s.transcribe()  # noqa: E731
        else:
            line, want = "seq = seq.back_transcribe()", [None if c is None else c.replace("U", "T").replace("u", "t") for c in model]
            fn = lambda s: s.back_transcribe()  # noqa: E731
        lines.append(line)
        harness.code(*lines, "print(repr(seq), seq.defined_ranges)", imports=IMPORTS)
        harness._CTX.code = harness._CTX.code[-(len(lines) + 1):]  # one reproducer, for the steps so far
        with harness.rejects(strict=True) as r:
            seq = fn(seq)
        if not r.ok:
            return
        model = want
        compare(seq, model, op)
    with harness.rejects():
        repr(seq), hash(seq) if seq.defined else None, MutableSeq(seq) if seq.defined else None
    if seq.defined and model:
        check(str(seq) == "".join(model), "A sequence whose letters are all known does not give them as text", "partial: text", "".join(model), str(seq))


class Lazy(SequenceDataAbstractBaseClass):
    """Letters that are read on demand, as a file-backed sequence does."""

    def __init__(self, stored: bytes):
        self.stored = stored
        super().__init__()

    def __len__(self):
        return len(self.stored)

    def __getitem__(self, key):
        return self.stored[key]


LAZY_SETUP = ["class Lazy(SequenceDataAbstractBaseClass):", "    def __init__(self, stored):", "        self.stored = stored", "        super().__init__()",
              "    def __len__(self):", "        return len(self.stored)", "    def __getitem__(self, key):", "        return self.stored[key]"]


def outcome(fn):
    """The result of a call, or the type of error it raises."""
    try:
        return plain(fn())
    except (ValueError, TypeError, IndexError, UndefinedSequenceError, OverflowError) as error:
        return type(error).__name__


def mode_lazy(p):
    text = word(p, 14)
    loaded = text.encode()
    lazy = Lazy(loaded)
    other = word(p, 4).encode()
    start = p.pick([None, 0, 1, -2, 5])
    end = p.pick([None, 3, -1, 20])
    count = p.int(-1, 3)
    table = bytes.maketrans(b"ACGT", b"TGCA")
    data_calls = {
        "bytes": lambda d: bytes(d),
        "hash": lambda d: hash(d),
        "==": lambda d: d == other, "<": lambda d: d < other, "<=": lambda d: d <= other, ">": lambda d: d > other, ">=": lambda d: d >= other,
        "+": lambda d: d + other, "radd": lambda d: other + d, "*": lambda d: d * count, "in": lambda d: other in d,
        "decode": lambda d: d.decode("ASCII"),
        "count": lambda d: d.count(other, start, end), "find": lambda d: d.find(other, start, end), "rfind": lambda d: d.rfind(other, start, end),
        "index": lambda d: d.index(other, start, end), "rindex": lambda d: d.rindex(other, start, end),
        "startswith": lambda d: d.startswith(other, start, end), "endswith": lambda d: d.endswith(other, start, end),
        "split": lambda d: d.split(other or None, count), "rsplit": lambda d: d.rsplit(other or None, count),
        "strip": lambda d: d.strip(other or None), "lstrip": lambda d: d.lstrip(other or None), "rstrip": lambda d: d.rstrip(other or None),
        "removeprefix": lambda d: d.removeprefix(other), "removesuffix": lambda d: d.removesuffix(other),
        "upper": lambda d: d.upper(), "lower": lambda d: d.lower(), "isupper": lambda d: d.isupper(), "islower": lambda d: d.islower(),
        "replace": lambda d: d.replace(other, b"N"), "translate": lambda d: d.translate(table, other),
    }
    name = p.pick(sorted(data_calls))
    harness.note("lazy", dict(letters=text, method=name, argument=other, start=start, end=end, count=count))
    harness.code(*LAZY_SETUP, f"data = Lazy({loaded!r})", f"# method {name} with argument {other!r}, start {start}, end {end}, count {count}",
                 imports=["from Bio.Seq import Seq, SequenceDataAbstractBaseClass"])
    got, want = outcome(lambda: data_calls[name](lazy)), outcome(lambda: data_calls[name](loaded))
    check(got == want, f"A sequence that loads its letters on demand gives another result for {name} than its loaded letters", f"lazy: storage method {name} equals bytes", want, got)
    check(lazy.defined is True and lazy.defined_ranges == (((0, len(text)),) if text else ()), "Storage that holds every letter does not report all of them as known",
          "lazy: all letters are reported as known", ((0, len(text)),), (lazy.defined, lazy.defined_ranges))

    # The same letters behind a Seq: every Seq method must agree with a Seq of loaded letters.
    argument, _ = wrap(p, other.decode())
    seq_calls = {
        "str": lambda q: str(q), "len": lambda q: len(q), "==": lambda q: q == argument, "<": lambda q: q < argument, ">=": lambda q: q >= argument,
        "+": lambda q: q + argument, "radd": lambda q: argument + q, "*": lambda q: q * count, "in": lambda q: argument in q,
        "item": lambda q: q[start or 0], "slice": lambda q: q[start:end], "step": lambda q: q[::-1],
        "count": lambda q: q.count(argument), "count_overlap": lambda q: q.count_overlap(argument), "find": lambda q: q.find(argument, start or 0),
        "rfind": lambda q: q.rfind(argument), "index": lambda q: q.index(argument), "startswith": lambda q: q.startswith(argument), "endswith": lambda q: q.endswith(argument),
        "split": lambda q: q.split(argument or None), "rsplit": lambda q: q.rsplit(argument or None, count), "strip": lambda q: q.strip(argument or None),
        "lstrip": lambda q: q.lstrip(argument or None), "rstrip": lambda q: q.rstrip(argument or None), "removeprefix": lambda q: q.removeprefix(argument),
        "removesuffix": lambda q: q.removesuffix(argument), "upper": lambda q: q.upper(), "lower": lambda q: q.lower(), "isupper": lambda q: q.isupper(), "islower": lambda q: q.islower(),
        "replace": lambda q: q.replace(argument, "N"), "complement": lambda q: q.complement(), "reverse_complement": lambda q: q.reverse_complement(),
        "transcribe": lambda q: q.transcribe(), "translate": lambda q: q.translate(), "hash": lambda q: hash(q), "join": lambda q: q.join([argument, argument]),
        "search": lambda q: list(q.search([argument])) if len(argument) else [], "mutable": lambda q: MutableSeq(q), "bytes": lambda q: bytes(q),
        "defined": lambda q: (q.defined, q.defined_ranges),
    }
    name = p.pick(sorted(seq_calls))
    harness.note("lazy Seq method", name)
    harness.code(f"seq = Seq(Lazy({loaded!r}))", f"# Seq method {name} with argument {argument!r}, start {start}, end {end}, count {count}")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got, want = outcome(lambda: seq_calls[name](Seq(lazy))), outcome(lambda: seq_calls[name](Seq(text)))
    check(got == want, f"A Seq over letters that load on demand gives another result for {name} than a Seq of the same letters", f"lazy: Seq method {name} equals a plain Seq", want, got)


AMINO = "ACDEFGHIKLMNPQRSTVWY"
UNIPROT_WHY = "UniProt entries carry the known sites, isoforms, partners and literature of a protein. A site at another position, or a note that is lost, misleads the experiment that is planned from it."


def uniprot_entry(p):
    """One or two UniProt XML entries, written here in the layout of UniProt: the record holds each site at its position and each note, name and reference."""
    entries, wants = [], []
    for number in range(p.int(1, 2)):
        length = p.int(30, 120)
        letters = "".join(AMINO[(i * i + 3 * i + number) % 20] for i in range(length))
        accession = f"P0000{number + 1}"
        lines, want, refs = [], {}, [f"Swiss-Prot:{accession}", f"Swiss-Prot:TEST{number}_HUMAN", "NCBI Taxonomy:9606"]
        lines += [f'<entry dataset="Swiss-Prot" created="1988-08-01" modified="2020-02-26" version="{p.int(1, 200)}">', f"<accession>{accession}</accession>", f"<name>TEST{number}_HUMAN</name>",
                  "<protein><recommendedName><fullName>Test protein &amp; factor</fullName><shortName>TP</shortName></recommendedName></protein>",
                  '<gene><name type="primary">TST1</name><name type="synonym">TSTA</name></gene>',
                  '<organism><name type="scientific">Homo sapiens</name><name type="common">Human</name><dbReference type="NCBI Taxonomy" id="9606"/><lineage><taxon>Eukaryota</taxon><taxon>Homo</taxon></lineage></organism>']
        want.update(gene_name_primary="TST1", gene_name_synonym=["TSTA"], organism="Homo sapiens (Human)", taxonomy=["Eukaryota", "Homo"], recommendedName_fullName=["Test protein & factor"])
        if p.bool():
            place = p.pick(["mitochondrion", "plasmid", "chloroplast"])
            lines.append(f'<geneLocation type="{place}"/>')
            want["geneLocation"] = [place]
        journals = []
        for k in range(p.int(0, 2)):
            first = p.int(1, 900)
            lines.append(f'<reference key="{k + 1}"><citation type="journal article" date="1999" name="J. Test" volume="{k + 7}" first="{first}" last="{first + 9}"><title>Title {k}</title>'
                         f'<authorList><person name="Doe J."/><person name="Roe R."/></authorList><dbReference type="PubMed" id="{1000 + k}"/></citation>'
                         "<scope>NUCLEOTIDE SEQUENCE</scope><source><tissue>Brain</tissue></source></reference>")
            journals.append((f"J. Test {k + 7}:{first}-{first + 9}(1999)", f"Title {k}", "Doe J., Roe R.", str(1000 + k)))
            refs.append(f"PubMed:{1000 + k}")
        for kind in sorted({p.pick(["function", "interaction", "alternative products", "mass spectrometry", "online information", "subcellular location", "tissue specificity"]) for _ in range(p.int(0, 4))}):
            key = "comment_" + kind.replace(" ", "")
            if kind == "interaction":
                partners = [f"EBI-{p.int(1, 99)}" for _ in range(2)]
                lines.append(f'<comment type="interaction"><interactant intactId="{partners[0]}"><id>P1</id></interactant><interactant intactId="{partners[1]}"><id>P2</id></interactant></comment>')
                want["comment_interaction_intactId"] = list(dict.fromkeys(partners))
            elif kind == "alternative products":
                count = p.int(1, 3)
                lines.append('<comment type="alternative products"><event type="alternative splicing"/>'
                             + "".join(f"<isoform><id>{accession}-{i + 1}</id><name>{i + 1}</name></isoform>" for i in range(count)) + "</comment>")
                want[key + "_isoform"] = [f"{accession}-{i + 1}" for i in range(count)]
            elif kind == "mass spectrometry":
                a = p.int(1, length - 1)
                b = p.int(a + 1, length)
                where = p.pick(["range", "range", "none"])
                location = f'<location><begin position="{a}"/><end position="{b}"/></location>' if where == "range" else ""
                lines.append(f'<comment type="mass spectrometry" mass="{1000 + a}.5" method="MALDI">{location}</comment>')
                want[key] = [f"{a - 1}..{b}:{1000 + a}.5|MALDI" if where == "range" else f"undefined:{1000 + a}.5|MALDI"]
            elif kind == "online information":
                lines.append('<comment type="online information" name="Atlas"><link uri="http://atlas.example.org/TST1"/><text>Entry</text></comment>')
                want[key] = ["Atlas@http://atlas.example.org/TST1"]
            elif kind == "subcellular location":
                lines.append('<comment type="subcellular location"><subcellularLocation><location>Nucleus</location><topology>Single-pass</topology></subcellularLocation></comment>')
                want.update({key + "_location": ["Nucleus"], key + "_topology": ["Single-pass"]})
            else:
                lines.append(f'<comment type="{kind}"><text>Known {kind} &lt; 5 kDa.</text></comment>')
                want[key] = [f"Known {kind} < 5 kDa."]
        if p.bool():
            half = length // 2
            lines.append(f'<dbReference type="PDB" id="1ABC"><property type="method" value="X-ray"/><property type="resolution" value="2.28 A"/><property type="chains" value="A/C=1-{half}, B={half + 1}-{length}"/></dbReference>')
            refs.append("PDB:1ABC")
        words = [w for w in ("3D-structure", "Kinase", "Membrane") if p.bool()]
        lines += [f'<keyword id="KW-{i}">{w}</keyword>' for i, w in enumerate(words)]
        if words:
            want["keywords"] = words
        sites = []
        for _ in range(p.int(0, 4)):
            form = p.pick(["position", "range", "less than", "greater than", "uncertain", "unknown"])
            a = p.int(2, length - 2)
            b = p.int(a + 1, length)
            begin, end = f'<begin position="{a}"/>', f'<end position="{b}"/>'
            start, stop = ("ExactPosition", a - 1), ("ExactPosition", b)
            if form == "position":
                sites.append(("modified residue", start, ("ExactPosition", a)))
                lines.append(f'<feature type="modified residue" description="Phosphoserine"><location><position position="{a}"/></location></feature>')
                continue
            if form == "less than":
                begin, start = f'<begin position="{a}" status="less than"/>', ("BeforePosition", a - 1)
            elif form == "greater than":
                end, stop = f'<end position="{b}" status="greater than"/>', ("AfterPosition", b)
            elif form == "uncertain":
                begin, start = f'<begin position="{a}" status="uncertain"/>', ("UncertainPosition", a - 1)
            elif form == "unknown":
                begin, start = '<begin status="unknown"/>', ("UnknownPosition", None)
            sites.append(("domain", start, stop))
            lines.append(f'<feature type="domain" description="SH3"><location>{begin}{end}</location></feature>')
        wrapped = "\n".join(letters[i:i + 60] for i in range(0, length, 60))
        lines += [f'<sequence length="{length}" mass="{110 * length}" checksum="ABC" modified="1988-08-01" version="1">\n{wrapped}\n</sequence>', "</entry>"]
        want.update(sequence_length=length, sequence_mass=110 * length)
        entries.append("\n".join(lines))
        wants.append((accession, letters, want, journals, sites, sorted(set(refs))))
    text = '<?xml version="1.0" encoding="UTF-8"?>\n<uniprot xmlns="http://uniprot.org/uniprot">\n' + "\n".join(entries) + "\n</uniprot>\n"
    raw = p.bool()
    harness.feature("uniprot", len(entries), raw)
    harness.note("UniProt XML", text, limit=3000)
    harness.code(f"text = {text!r}", f"records = list(UniprotIterator(io.BytesIO(text.encode()), return_raw_comments={raw}))", "for record in records:",
                 "    print(record.id, record.seq, record.dbxrefs, record.annotations, [(f.type, f.location) for f in record.features])", imports=["import io", "from Bio.SeqIO.UniprotIO import UniprotIterator"])

    def same(cond, summary, name, expected, got):
        harness.check(bool(cond), summary, check=f"uniprot: {name}", expected=expected, got=got, why=UNIPROT_WHY, priority=harness.MID)

    with harness.rejects(strict=True) as r:
        records = list(UniprotIterator(io.BytesIO(text.encode()), return_raw_comments=raw))
    if not r.ok:
        return
    same([rec.id for rec in records] == [w[0] for w in wants], "A UniProt XML file gives other entries than it holds", "entries", [w[0] for w in wants], [rec.id for rec in records])
    for rec, (_accession, letters, want, journals, sites, refs) in zip(records, wants):
        same(str(rec.seq) == letters, "The sequence of a UniProt XML entry changes", "sequence", letters, str(rec.seq))
        got = {k: rec.annotations.get(k) for k in want}
        same(got == want, "A name or note of a UniProt XML entry is lost or changed", "names and notes", {k: v for k, v in want.items() if got[k] != v}, {k: v for k, v in got.items() if want[k] != v})
        found = [(f.type, *((type(x).__name__, None if isinstance(x, UnknownPosition) else int(x)) for x in (f.location.start, f.location.end))) for f in rec.features]
        same(found == sites, "A site of a UniProt XML entry is at another position", "sites", sites, found)
        papers = [(x.journal, x.title, x.authors, x.pubmed_id) for x in rec.annotations.get("references", [])]
        same(papers == journals, "A reference of a UniProt XML entry is lost or changed", "references", journals, papers)
        same(rec.dbxrefs == refs, "The database links of a UniProt XML entry are not the ones in the file", "database links", refs, rec.dbxrefs)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(["text", "partial", "lazy"])
    harness.feature("mode", mode)
    {"text": mode_text, "partial": mode_partial, "lazy": mode_lazy}[mode](p)
    if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        uniprot_entry(p)


def seeds():
    short = [bytes([j * 29 % 256] * (6 + 3 * j)) + bytes([j % 23]) for j in range(24)]
    # Long inputs with mixed bytes: every option of a mode gets a seed, not only its default.
    mixed = [bytes((j * 53 + k * (2 * j + 7) + (k * k) % 11) % 256 for k in range(40 + 12 * j)) + bytes([j % 23]) for j in range(23)]
    return [fill + bytes([i]) for i in range(3) for fill in short + mixed]


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=10)
