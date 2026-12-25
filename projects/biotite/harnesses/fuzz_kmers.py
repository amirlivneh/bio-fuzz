#!/usr/bin/env python3
"""Fuzz Biotite's k-mer machinery (alphabets, tables, selectors, similarity rules) against dictionaries.

Each input is one to three reference sequences, a query, k, an optional spacing, masks and the
settings of one selector. The references are written with plain Python dictionaries and loops.
Checks:

1. ``KmerAlphabet`` codes and decodes like the positional number system it documents, and refuses
   codes that do not exist.
2. ``KmerTable`` and ``BucketKmerTable`` hold and match exactly the positions a dictionary holds,
   also with masks, spacing, similarity rules, merged tables and after pickling.
3. ``MinimizerSelector``, ``SyncmerSelector``, ``CachedSyncmerSelector`` and ``MincodeSelector`` select
   the positions their definitions select.
"""

import pickle

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence as seq
    import biotite.sequence.align as align

IMPORTS = ["import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align"]
WHY = "K-mer matches seed every fast sequence search: a missing match is a missed homolog, an extra one wastes time or misleads."


def kmers_of(codes, size, offsets):
    """(position, k-mer code) of every k-mer: the symbols at the given offsets as digits, first digit highest."""
    out = []
    for i in range(len(codes) - offsets[-1]):
        value = 0
        for o in offsets:
            value = value * size + codes[i + o]
        out.append((i, value))
    return out


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.int(0, 5)
    protein = p.bool()
    pool = btgen.PROT if protein else btgen.NUC
    cls = seq.ProteinSequence if protein else seq.NucleotideSequence
    alph = cls.unambiguous_alphabet()
    k = p.int(2, 3 if protein else 5)
    spacing, offsets = None, list(range(k))
    if p.int(0, 2) == 2:
        offsets = [0]
        for _ in range(k - 1):
            offsets.append(offsets[-1] + p.int(1, 3))
        spacing = offsets if p.bool() else "".join("1" if i in offsets else "0" for i in range(offsets[-1] + 1))
    harness.setting("spacing", spacing, None)
    refs = [btgen.letters(p, pool, 0 if p.int(0, 5) == 5 else 8, 30) for _ in range(p.int(1, 3))]
    query = btgen.related(p, refs[0], pool, 32) or pool[0]
    harness.note("references and query", (refs, query))
    harness.code(f"alphabet = seq.{cls.__name__}.unambiguous_alphabet()", f"kmer_alphabet = align.KmerAlphabet(alphabet, {k}, {spacing!r})",
                 f"references = [seq.{cls.__name__}(s) for s in {refs!r}]", f"query = seq.{cls.__name__}({query!r})", imports=IMPORTS)
    kalph = align.KmerAlphabet(alph, k, spacing)
    ref_codes = [cls(s).code.tolist() for s in refs]
    q_codes = cls(query).code.tolist()
    args = (p, cls, alph, kalph, k, spacing, offsets, refs, query, ref_codes, q_codes)
    if mode == 0:
        alphabet(*args)
    elif mode <= 3:
        tables(*args)
    else:
        selectors(*args)


def alphabet(p, cls, alph, kalph, k, spacing, offsets, refs, query, ref_codes, q_codes):
    size = len(alph)
    harness.code("print(kmer_alphabet.create_kmers(query.code))")
    if len(q_codes) > offsets[-1]:
        got = kalph.create_kmers(cls(query).code).tolist()
        want = [v for _, v in kmers_of(q_codes, size, offsets)]
        harness.check(got == want, "KmerAlphabet.create_kmers gives the wrong codes", check="create_kmers", expected=want, got=got, why=WHY)
        harness.check(kalph.kmer_array_length(len(q_codes)) == len(want), "KmerAlphabet.kmer_array_length does not match create_kmers", check="kmer_array_length",
                      expected=len(want), got=kalph.kmer_array_length(len(q_codes)), why=WHY)
        split = kalph.split(np.array(want, dtype=np.int64))
        digits = [[q_codes[i + o] for o in offsets] for i, _ in kmers_of(q_codes, size, offsets)]
        harness.check(split.tolist() == digits, "KmerAlphabet.split does not undo create_kmers", check="split", expected=digits, got=split.tolist(), why=WHY)
        fused = kalph.fuse(np.array(digits))
        harness.check(np.asarray(fused).tolist() == want, "KmerAlphabet.fuse does not undo split", check="fuse", expected=want, got=np.asarray(fused).tolist(), why=WHY)
        symbols = kalph.decode(want[0])
        harness.check([str(x) for x in symbols] == [query[o] for o in offsets] and kalph.encode(symbols) == want[0], "KmerAlphabet.decode and encode disagree",
                      check="encode and decode", expected=want[0], got=(list(map(str, symbols)), kalph.encode(symbols)), why=WHY)
    harness.check(len(kalph) == size ** k, "KmerAlphabet has the wrong length", check="alphabet length", expected=size ** k, got=len(kalph), why=WHY)
    # codes that do not exist must be refused, not turned into another k-mer
    bad = [p.int(0, size - 1) for _ in range(k)]
    bad[p.int(0, k - 1)] = size + p.pick([0, 1, 100])
    harness.code(f"print(kmer_alphabet.fuse(np.array({bad})))  # the alphabet has {size} symbols: codes 0 to {size - 1}")
    try:
        value = kalph.fuse(np.array(bad))
    except (seq.AlphabetError, ValueError):
        value = None
    harness.check(value is None, "KmerAlphabet.fuse accepts a symbol code that the alphabet does not have", check="fuse refuses unknown codes",
                  expected="AlphabetError", got=None if value is None else int(value), why="The result is the code of a different k-mer, so a mistake in the caller turns into wrong matches.", priority=harness.MID)
    over = size ** k + p.pick([0, 1])
    try:
        value = kalph.split(over)
    except (seq.AlphabetError, ValueError):
        value = None
    harness.check(value is None, "KmerAlphabet.split accepts a k-mer code that does not exist", check="split refuses unknown codes", expected="AlphabetError",
                  got=value, why=WHY, priority=harness.MID)


def table_dict(table, kmers):
    return {int(x): sorted(map(tuple, table[int(x)].tolist())) for x in kmers}


def tables(p, cls, alph, kalph, k, spacing, offsets, refs, query, ref_codes, q_codes):
    size = len(alph)
    bucket = p.bool()
    Table, name = (align.BucketKmerTable, "BucketKmerTable") if bucket else (align.KmerTable, "KmerTable")
    ids = [p.pick([i, 100 - i]) + 7 * i for i in range(len(refs))] if p.bool() else list(range(len(refs)))
    masks = None
    if p.bool():
        masks = [np.array([p.int(0, 5) == 5 for _ in s], dtype=bool) for s in refs]
    usable = [i for i, s in enumerate(refs) if len(s) > offsets[-1]]
    refs, ref_codes, ids = [refs[i] for i in usable], [ref_codes[i] for i in usable], [ids[i] for i in usable]
    masks = [masks[i] for i in usable] if masks else None
    if not refs or len(q_codes) <= offsets[-1]:
        return
    extra, kwargs = "", {}
    if bucket:
        kwargs["n_buckets"] = harness.setting("n_buckets", p.pick([None, 1, 7, 1009]), None)
        extra = f", n_buckets={kwargs['n_buckets']}"
    want: dict[int, list] = {}
    for n, codes in enumerate(ref_codes):
        for i, v in kmers_of(codes, size, offsets):
            if masks is None or not any(masks[n][i + o] for o in offsets):
                want.setdefault(v, []).append((ids[n], i))
    want = {v: sorted(x) for v, x in want.items()}
    how = p.int(0, 3)
    sequences = [cls(s) for s in refs]
    build = f"table = align.{name}.from_sequences({k}, [references[i] for i in {usable}], {ids}, {None if masks is None else '[' + ', '.join(btgen.lit(m) for m in masks) + ']'}, spacing={spacing!r}{extra})"
    if how == 1:
        if masks is None:
            build = f"table = align.{name}.from_kmers(kmer_alphabet, [kmer_alphabet.create_kmers(references[i].code) for i in {usable}], {ids}{extra})"
    harness.code(build, "print(table)")
    if how == 1 and masks is None:
        table = Table.from_kmers(kalph, [kalph.create_kmers(s.code) for s in sequences], ids, **kwargs)
    elif how == 2:
        parts = [Table.from_sequences(k, [s], [i], None if masks is None else [masks[n]], spacing=spacing, **({"n_buckets": 101} if bucket else {}))
                 for n, (s, i) in enumerate(zip(sequences, ids))]
        harness.code("# the same table, merged from one table for each sequence (from_tables)")
        table = Table.from_tables(parts)
    else:
        table = Table.from_sequences(k, sequences, ids, masks, spacing=spacing, **kwargs)
    if p.int(0, 3) == 3:
        harness.code("import pickle; table = pickle.loads(pickle.dumps(table))")
        table = pickle.loads(pickle.dumps(table))
    probe = sorted(want) + [p.int(0, size ** k - 1)]
    got = table_dict(table, probe)
    expected = {v: want.get(v, []) for v in probe}
    harness.check(got == expected, f"{name} holds other positions than the sequences have", check=f"{name}: positions", expected=expected, got=got, why=WHY)
    if not bucket:
        harness.check(table.get_kmers().tolist() == sorted(want), "KmerTable lists the wrong k-mers", check="KmerTable: get_kmers",
                      expected=sorted(want), got=table.get_kmers().tolist(), why=WHY)
        harness.check(table.count(np.array(probe)).tolist() == [len(expected[v]) for v in probe], "KmerTable counts the wrong number of positions", check="KmerTable: count",
                      expected=[len(expected[v]) for v in probe], got=table.count(np.array(probe)).tolist(), why=WHY)
    # matching a query
    rule = None
    q_mask = np.array([p.int(0, 5) == 5 for _ in query], dtype=bool) if p.bool() else None
    matrix, threshold = None, 0
    if p.int(0, 2) == 2 and size ** k <= 4 ** 5:
        values = np.random.default_rng(p.int(0, 255)).integers(-3, 6, (size, size))
        values = np.tril(values) + np.tril(values, -1).T
        matrix, threshold = align.SubstitutionMatrix(alph, alph, values), p.int(-2, 12)
        rule = align.ScoreThresholdRule(matrix, threshold)
        harness.code(f"rule = align.ScoreThresholdRule(align.SubstitutionMatrix(alphabet, alphabet, {btgen.lit(values)}), {threshold})")
    hits = []
    scored = matrix.score_matrix() if matrix is not None else None
    digits = {v: tuple(kalph.split(v).tolist()) for v in want} if rule else {}
    for i, v in kmers_of(q_codes, size, offsets):
        if q_mask is not None and any(q_mask[i + o] for o in offsets):
            continue
        if rule is None:
            near = [v] if v in want else []
        else:
            mine = [q_codes[i + o] for o in offsets]
            near = [w for w, d in digits.items() if sum(int(scored[a][b]) for a, b in zip(mine, d)) >= threshold]
        hits += [(i, r, j) for w in near for r, j in want[w]]
    harness.code(f"print(table.match(query, {'rule' if rule else None}, {None if q_mask is None else btgen.lit(q_mask)}))")
    got = sorted(map(tuple, table.match(cls(query), rule, q_mask).tolist()))
    harness.check(got == sorted(hits), f"{name}.match does not return the k-mer matches", check=f"{name}: match", expected=sorted(hits), got=got, why=WHY)
    if q_mask is None and rule is None:
        other_kw = {"n_buckets": table.n_buckets} if bucket else {}
        other = Table.from_sequences(k, [cls(query)], [55], spacing=spacing, **other_kw)
        got = sorted(map(tuple, table.match_table(other).tolist()))
        harness.code(f"print(table.match_table(align.{name}.from_sequences({k}, [query], [55], spacing={spacing!r}{', n_buckets=table.n_buckets' if bucket else ''})))")
        expected = sorted((55, i, r, j) for i, r, j in hits)
        harness.check(got == expected, f"{name}.match_table does not return the k-mer matches", check=f"{name}: match_table", expected=expected, got=got, why=WHY)


def selectors(p, cls, alph, kalph, k, spacing, offsets, refs, query, ref_codes, q_codes):
    size = len(alph)
    text = query if len(query) > 12 else (query * 13)[:26]
    codes = cls(text).code.tolist()
    kind = p.pick(["minimizer", "syncmer", "cached", "mincode"])
    permute = p.bool()
    perm = align.RandomPermutation() if permute else None
    source = "align.RandomPermutation()" if permute else "None"

    def key(v):
        if not permute:
            return v
        x = (v * align.RandomPermutation.LCG_A + align.RandomPermutation.LCG_C) % 2 ** 64
        return x - 2 ** 64 if x >= 2 ** 63 else x

    if kind in ("syncmer", "cached") and (spacing is not None or size ** k > 9000):
        kind = "minimizer"
    values = kmers_of(codes, size, offsets)
    harness.code(f"sequence = seq.{cls.__name__}({text!r})")
    if kind == "minimizer":
        window = p.int(2, 6)
        if window > len(values):
            return
        harness.code(f"selector = align.MinimizerSelector(kmer_alphabet, {window}, {source})")
        selector = align.MinimizerSelector(kalph, window, perm)
        want = sorted({min(values[i: i + window], key=lambda x: (key(x[1]), x[0])) for i in range(len(values) - window + 1)})
    elif kind == "mincode":
        compression = p.pick([1, 1.5, 2, 4, 10])
        harness.code(f"selector = align.MincodeSelector(kmer_alphabet, {compression}, {source})")
        selector = align.MincodeSelector(kalph, compression, perm)
        lo, hi = (0, size ** k - 1) if not permute else (perm.min, perm.max)
        limit = lo + (hi - lo + 1) / compression
        if any(abs(key(v) - limit) <= max(1e-9 * abs(hi - lo), 1) for _, v in values):
            return  # on the threshold: rounding decides
        want = [(i, v) for i, v in values if key(v) < limit]
    else:
        s = p.int(2, k) if k > 2 else 2
        if s >= k:
            return
        places = k - s + 1
        offset = tuple(sorted({p.int(0, places - 1) for _ in range(p.int(1, 2))}))
        Selector = align.SyncmerSelector if kind == "syncmer" else align.CachedSyncmerSelector
        harness.code(f"selector = align.{Selector.__name__}(alphabet, {k}, {s}, {source}, {offset})")
        selector = Selector(alph, k, s, perm, offset)
        want = []
        for i, v in values:
            inner = [key(x) for _, x in kmers_of(codes[i: i + k], size, list(range(s)))]
            if inner.index(min(inner)) in offset:
                want.append((i, v))
    harness.setting("permutation", source, "None")
    harness.code("print(selector.select(sequence))")
    pos, found = selector.select(cls(text))
    got = list(zip(np.asarray(pos).tolist(), np.asarray(found).tolist()))
    harness.check(got == want, f"{type(selector).__name__} selects other k-mers than its definition", check=f"{type(selector).__name__} selection", expected=want, got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(6))
