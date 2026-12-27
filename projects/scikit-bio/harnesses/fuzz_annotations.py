#!/usr/bin/env python3
"""Fuzz scikit-bio's metadata: ``IntervalMetadata`` of sequences and ``SampleMetadata`` tables, and BLAST tables.

Each input is a set of interval features, a table of samples with numbers, words and missing values, or a table of BLAST hits. Plain
lists, pandas and SQLite are the references. Checks:

1. Adding, querying, sorting, dropping, merging and concatenating interval features gives what the same steps on a list give. A
   sequence that is sliced or joined keeps its features at the right letters.
2. Filtering and merging a table of samples gives the rows and columns that pandas gives, in the documented order.
3. A table of samples or BLAST hits written as text and read again keeps every value and the type of each column.
"""

import io
import tempfile

import numpy as np
from skgen import equal, exact, ids, rng, sequence

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import pandas as pd
    import skbio
    from skbio import DNA
    from skbio.metadata import IntervalMetadata, SampleMetadata

IMPORTS = ["import io", "import numpy as np", "import pandas as pd", "import skbio", "from skbio import DNA", "from skbio.metadata import IntervalMetadata, SampleMetadata"]
WHY = "Annotations tell what a stretch of a sequence or a sample is. Lost or shifted annotations point to the wrong place."
GENES = ["recA", "sagA", "gyrB"]


def feature(gen, length):
    cuts = sorted(int(x) for x in gen.choice(length + 1, int(gen.choice([2, 2, 4])), replace=False))
    bounds = list(zip(cuts[::2], cuts[1::2]))
    return bounds, [(bool(gen.random() < 0.2), bool(gen.random() < 0.2)) for _ in bounds], {"gene": str(gen.choice(GENES)), "n": int(gen.integers(3))}


def listed(im):
    return sorted((list(map(tuple, i.bounds)), list(map(tuple, i.fuzzy)), sorted(i.metadata.items())) for i in im.query())


def as_list(features):
    return sorted((b, f, sorted(m.items())) for b, f, m in features)


SHOW = "print(sorted((i.bounds, i.fuzzy, sorted(i.metadata.items())) for i in {}.query()))"


def intervals(p, gen):
    length = p.int(20, 200)
    model = [feature(gen, length) for _ in range(p.int(1, 8))]
    harness.code(f"im = IntervalMetadata({length})", *(f"im.add({b!r}, {f!r}, {m!r})" for b, f, m in model), imports=IMPORTS)
    im = IntervalMetadata(length)
    for bounds, fuzzy, about in model:
        im.add(bounds, fuzzy, dict(about))
    exact(listed(im), as_list(model), "features are different after adding them", "intervals: add", WHY)
    for _ in range(p.int(1, 5)):
        step = p.pick(["query", "query", "gene", "drop", "keep", "change", "sort"])
        gene = str(gen.choice(GENES))
        a, b = sorted(int(x) for x in gen.choice(length + 1, 2, replace=False))
        hit = [m for m in model if any(s < b and a < e for s, e in m[0])]
        if step == "query":
            harness.code(f"print(sorted((i.bounds, i.fuzzy, sorted(i.metadata.items())) for i in im.query([({a}, {b})], {{'gene': {gene!r}}})))")
            found = sorted((list(i.bounds), list(i.fuzzy), sorted(i.metadata.items())) for i in im.query([(a, b)], {"gene": gene}))
            exact(found, as_list(m for m in hit if m[2]["gene"] == gene), "query finds other features than those that overlap", "intervals: query", WHY)
        elif step == "gene":
            harness.code(f"print(im.query(metadata={{'gene': {gene!r}}}))")
            exact(len(list(im.query(metadata={"gene": gene}))), sum(m[2]["gene"] == gene for m in model), "query by metadata finds another number of features", "intervals: query by metadata", WHY)
        elif step in ("drop", "keep"):
            negate = step == "keep"
            harness.code(f"im.drop(list(im.query([({a}, {b})])), negate={negate})", SHOW.format("im"))
            im.drop(list(im.query([(a, b)])), negate=negate)
            model = hit if negate else [m for m in model if m not in hit]
        elif step == "change" and model:
            k = int(gen.integers(len(model)))
            if sum(m == model[k] for m in model) > 1:
                continue
            new = feature(gen, length)
            harness.code(f"i = next(i for i in im.query() if (i.bounds, i.fuzzy, i.metadata) == {model[k]!r})", f"i.bounds, i.fuzzy, i.metadata = {new[0]!r}, {new[1]!r}, {new[2]!r}", SHOW.format("im"))
            i = next(i for i in im.query() if (i.bounds, i.fuzzy, i.metadata) == model[k])
            i.bounds, i.fuzzy, i.metadata = new[0], new[1], dict(new[2])
            model[k] = new
        else:
            up = p.bool()
            harness.code(f"im.sort(ascending={up})", "print([(i.bounds[0][0], i.bounds[-1][1]) for i in im._intervals])")
            im.sort(ascending=up)
            exact([(i.bounds[0][0], i.bounds[-1][1]) for i in im._intervals], sorted(((m[0][0][0], m[0][-1][1]) for m in model), reverse=not up), "sort gives another order than the coordinates", "intervals: sort", WHY)
        exact(listed(im), as_list(model), "the features are different after a change", f"intervals: {step}", WHY)
    size = p.int(10, 60)
    second = [feature(gen, size) for _ in range(p.int(0, 3))]
    harness.code(f"other = IntervalMetadata({size})", *(f"other.add({b!r}, {f!r}, {m!r})" for b, f, m in second), "both = IntervalMetadata.concat([im, other])", SHOW.format("both"))
    other = IntervalMetadata(size)
    for bounds, fuzzy, about in second:
        other.add(bounds, fuzzy, dict(about))
    both = IntervalMetadata.concat([im, other])
    exact((both.upper_bound, listed(both)), (length + size, as_list(model + [([(s + length, e + length) for s, e in b], f, m) for b, f, m in second])), "concat does not shift the features of the second part by the length of the first", "intervals: concat", WHY)


def annotated_sequence(p, gen):
    """Joining two sequences keeps each feature on its letters."""
    parts, models = [], []
    for name in ("a", "b"):
        letters = sequence(gen, p.int(15, 80))
        model = [feature(gen, len(letters)) for _ in range(p.int(1, 4))]
        im = IntervalMetadata(len(letters))
        harness.code(f"im = IntervalMetadata({len(letters)})", *(f"im.add({b!r}, {f!r}, {m!r})" for b, f, m in model), f"{name} = DNA({letters!r}, interval_metadata=im)", imports=IMPORTS)
        for bounds, fuzzy, about in model:
            im.add(bounds, fuzzy, dict(about))
        parts.append(DNA(letters, interval_metadata=im))
        models.append((letters, model))
    harness.code("both = DNA.concat([a, b])", "print(sorted((i.metadata['gene'], i.metadata['n'], ''.join(str(both[s:e]) for s, e in i.bounds)) for i in both.interval_metadata.query()))")
    both = DNA.concat(parts)
    got = sorted((i.metadata["gene"], i.metadata["n"], "".join(str(both)[s:e] for s, e in i.bounds)) for i in both.interval_metadata.query())
    want = sorted((m["gene"], m["n"], "".join(letters[s:e] for s, e in b)) for letters, model in models for b, _, m in model)
    exact(got, want, "the features of joined sequences are on other letters", "intervals: joined sequences", WHY)


WORDS = ["gut", "skin", "tongue", "left palm", "it's", "a,b", "Yes", "ph 7"]


def table(gen, n, prefix, names):
    columns, code = {}, []
    for j in range(int(gen.integers(1, 4))):
        name = f"{prefix}{j}"
        kind = str(gen.choice(["int", "float", "word"]))
        if kind == "word":
            values = [str(gen.choice(WORDS)) for _ in range(n)]
        else:
            values = [float(x) for x in (gen.integers(0, 50, n) if kind == "int" else np.round(gen.normal(0, 10, n), int(gen.integers(1, 12))))]
        missing = gen.random(n) < 0.15
        missing[0] = False
        columns[name] = [np.nan if m else v for v, m in zip(values, missing)]
        code.append(f"{name!r}: [{', '.join('np.nan' if m else repr(v) for v, m in zip(values, missing))}]")
    frame = pd.DataFrame(columns, index=pd.Index(names, name="id"))
    return frame, f"pd.DataFrame({{{', '.join(code)}}}, index=pd.Index({names!r}, name='id'))"


def cells(frame):
    return [[None if pd.isna(v) else v if isinstance(v, str) else float(v) for v in row] for row in frame.values.tolist()]


def samples(p, gen):
    names = [str(x) for x in gen.permutation(ids(p.int(3, 10), "sample."))]
    frame, source = table(gen, len(names), "x", names)
    harness.code(f"md = SampleMetadata({source})", imports=IMPORTS)
    md = SampleMetadata(frame)
    keep = [names[int(i)] for i in gen.permutation(len(names))[: p.int(1, len(names))]]
    harness.code(f"part = md.filter_ids({keep!r})", "print(part.to_dataframe())")
    part = md.filter_ids(keep)
    want = frame.loc[[x for x in names if x in keep]]
    exact((list(part.ids), cells(part.to_dataframe())), (list(want.index), cells(want)), "filter_ids gives other rows, or another order than the table", "samples: filter_ids", WHY)
    column = str(gen.choice(list(frame.columns)))
    values = frame[column].dropna()
    text = values.iloc[0] if isinstance(values.iloc[0], str) else None
    # A limit between two values: SQLite can read a decimal number in the query one rounding step away from Python's number.
    limit = None
    if text is None:
        steps = np.unique(values.to_numpy(dtype=float))
        at = (len(steps) - 1) // 2
        limit = float((steps[at] + steps[at + 1]) / 2 if len(steps) > 1 else steps[0] - 1)
    where = f'"{column}" = \'{text.replace(chr(39), chr(39) * 2)}\'' if text is not None else f'"{column}" > {limit!r}'
    harness.code(f"print(sorted(md.get_ids({where!r})))")
    hits = frame[column] == text if text is not None else frame[column] > limit
    exact(sorted(md.get_ids(where)), sorted(frame.index[hits]), "get_ids finds other samples than pandas", "samples: get_ids", WHY)
    others, codes = [], []
    for k in range(p.int(1, 2)):
        some = [names[int(i)] for i in gen.permutation(len(names))[: max(1, len(names) - k - 1)]]
        a, b = table(gen, len(some), "yz"[k], some)
        others.append(a)
        codes.append(f"SampleMetadata({b})")
    shared = [x for x in names if all(x in o.index for o in others)]
    if shared:
        harness.code(f"merged = md.merge({', '.join(codes)})", "print(merged.to_dataframe())")
        merged = md.merge(*(SampleMetadata(o) for o in others)).to_dataframe()
        want = pd.concat([frame.loc[shared], *(o.loc[shared] for o in others)], axis=1)
        exact((list(merged.columns), sorted(merged.index)), (list(want.columns), sorted(want.index)), "merge gives other columns or samples", "samples: merge", WHY)
        exact(list(merged.index), shared, "merge does not keep the order of the first table", "samples: order after merge", WHY)
        exact(cells(merged), cells(want), "merge gives a sample other values", "samples: values after merge", WHY)


def sample_file(p, gen):
    names = ids(p.int(2, 8), "sample.")
    frame, source = table(gen, len(names), "x", names)
    md = SampleMetadata(frame)
    harness.code(f"md = SampleMetadata({source})", imports=IMPORTS)
    if p.int(0, 3) == 0:
        harness.code("file = io.StringIO()", "md.write(file)", "print(file.closed)")
        file = io.StringIO()
        md.write(file)
        exact(file.closed, False, "writing a table of samples closes the file object of the caller, so the text is lost", "samples file: file stays open", WHY)
    with tempfile.TemporaryDirectory() as folder:
        harness.code("md.save('samples.tsv')", "again = SampleMetadata.read('samples.tsv')", "print(again.to_dataframe())")
        again = SampleMetadata.read(md.save(f"{folder}/samples.tsv"))
    exact([(k, v.type) for k, v in again.columns.items()], [(k, v.type) for k, v in md.columns.items()], "a table of samples has other column types after writing and reading", "samples file: types", WHY)
    exact(list(again.ids), names, "a table of samples has other names after writing and reading", "samples file: names", WHY)
    numbers = [c for c in frame.columns if frame[c].dtype.kind == "f"]
    words = [c for c in frame.columns if c not in numbers]
    exact(cells(again.to_dataframe()[words]), cells(frame[words]), "a table of samples has other words after writing and reading", "samples file: words", WHY)
    equal(again.to_dataframe()[numbers].to_numpy(dtype=float), frame[numbers].to_numpy(dtype=float), "a table of samples has other numbers after writing and reading", "samples file: numbers", WHY, rtol=1e-12)


COLUMNS = ["qseqid", "sseqid", "pident", "length", "mismatch", "gapopen", "qstart", "qend", "sstart", "send", "evalue", "bitscore"]
TITLES = ["query acc.ver", "subject acc.ver", "% identity", "alignment length", "mismatches", "gap opens", "q. start", "q. end", "s. start", "s. end", "evalue", "bit score"]


def blast(p, gen):
    rows = []
    for _ in range(p.int(1, 6)):
        n = int(gen.integers(20, 900))
        rows.append([f"query{int(gen.integers(9))}", f"gi|{int(gen.integers(1e6))}|ref|NC_{int(gen.integers(1e5))}.1|", f"{gen.uniform(60, 100):.3f}", n, int(gen.integers(0, 9)), int(gen.integers(0, 3)), 1, n, int(gen.integers(1, 9999)), int(gen.integers(1, 9999)),
                     str(gen.choice(["0.0", "3e-50", "1.2", "7.1e-05"])), f"{gen.uniform(20, 900):.1f}"])
    lines = "".join("\t".join(map(str, r)) + "\n" for r in rows)
    if p.bool():
        harness.code(f"text = {lines!r}", "table = skbio.io.read(io.StringIO(text), format='blast+6', into=pd.DataFrame, default_columns=True)", "print(table.values.tolist())", imports=IMPORTS)
        got, want = skbio.io.read(io.StringIO(lines), format="blast+6", into=pd.DataFrame, default_columns=True), COLUMNS
    else:
        text = f"# BLASTN 2.14.0+\n# Query: query1\n# Database: nt\n# Fields: {', '.join(TITLES)}\n# {len(rows)} hits found\n{lines}# BLAST processed 1 queries\n"
        harness.code(f"text = {text!r}", "table = skbio.io.read(io.StringIO(text), format='blast+7', into=pd.DataFrame)", "print(table.values.tolist())", imports=IMPORTS)
        got, want = skbio.io.read(io.StringIO(text), format="blast+7", into=pd.DataFrame), ["qaccver", "saccver", *COLUMNS[2:]]
    exact(list(got.columns), want, "a BLAST table is read with other columns", "blast table: columns", WHY)
    exact(got.iloc[:, :2].values.tolist(), [r[:2] for r in rows], "a BLAST table is read with other names", "blast table: names", WHY)
    equal(got.iloc[:, 2:].to_numpy(dtype=float), [[float(x) for x in r[2:]] for r in rows], "a BLAST table is read with other numbers", "blast table: numbers", WHY)


MODES = [intervals, intervals, annotated_sequence, samples, samples, sample_file, blast]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
