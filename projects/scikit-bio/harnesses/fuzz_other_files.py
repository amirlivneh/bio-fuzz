#!/usr/bin/env python3
"""Fuzz scikit-bio's files for results: protein embeddings, ordinations, matrices, BIOM tables, QSEQ reads and BLAST columns.

Each input is one ordinary object. scikit-bio writes and reads it again, or reads a table that this harness wrote by the
published layout. Checks:

1. Nothing is lost: the same number of objects, names, letters and values.
2. scikit-bio recognizes the format of its own files without being told.
3. BLAST tables may have any of the columns that the reader lists, with the values that BLAST+ writes there.
"""

import io

import numpy as np
import pandas as pd
from skgen import equal, exact, ids, rng

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio
    from skbio import DistanceMatrix, OrdinationResults, Sequence, Table
    from skbio.embedding import ProteinEmbedding, ProteinVector
    from skbio.io import BLAST7FormatError
    from skbio.stats.distance import PairwiseMatrix, SymmetricMatrix

IMPORTS = ["import io", "import numpy as np", "import pandas as pd", "import skbio"]
WHY = "Results move between programs and notebooks in these files. What is lost here is missing from every later step."


def embeddings(p, gen):
    """A file with the embeddings of several proteins"""
    cls = p.pick([ProteinEmbedding, ProteinVector])
    n, width = p.int(1, 8), p.int(2, 6)
    names = ["".join(gen.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=int(gen.integers(5, 40)))) for _ in range(n)]
    values = [np.round(gen.normal(size=(len(s) if cls is ProteinEmbedding else 1, width)), 3).astype(p.pick([np.float32, np.float64])) for s in names]
    harness.code(f"proteins = {names!r}", f"objects = [{cls.__name__}(np.ones(({'len(s)' if cls is ProteinEmbedding else '1'}, {width})), s) for s in proteins]", "file = io.BytesIO()", "skbio.io.write((x for x in objects), format='embed', into=file)", "file.seek(0)", f"back = [str(x) for x in skbio.io.read(file, format='embed', constructor={cls.__name__})]", "print(back)", imports=[*IMPORTS, f"from skbio.embedding import {cls.__name__}"])
    file = io.BytesIO()
    skbio.io.write((cls(v, s) for v, s in zip(values, names)), format="embed", into=file)
    file.seek(0)
    back = list(skbio.io.read(file, format="embed", constructor=cls))
    for a, v in zip(back, values):
        equal(np.asarray(a.embedding, dtype=float), v.reshape(np.shape(a.embedding)).astype(float), "An embedding has other values after writing and reading", "embed: values", WHY)
    exact([str(a) for a in back], names, "A file of embeddings does not give back the proteins that were written", "embed: proteins", WHY, priority=harness.HIGH)


def one_embedding(p, gen):
    cls = p.pick([ProteinEmbedding, ProteinVector])
    s = "".join(gen.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=p.int(5, 40)))
    v = np.round(gen.normal(size=(len(s) if cls is ProteinEmbedding else 1, p.int(2, 6))), 3)
    harness.code("file = io.BytesIO()", f"{cls.__name__}(np.array({v.tolist()}), {s!r}).write(file)", "file.seek(0)", f"back = {cls.__name__}.read(file)", "print(back)", imports=[*IMPORTS, f"from skbio.embedding import {cls.__name__}"])
    file = io.BytesIO()
    cls(v, s).write(file)
    file.seek(0)
    back = cls.read(file)
    exact(str(back), s, "An embedding has another sequence after writing and reading", "embed: one protein", WHY)
    equal(np.asarray(back.embedding, dtype=float).ravel(), v.ravel(), "An embedding has other values after writing and reading", "embed: one protein's values", WHY)


def ordination(p, gen):
    n, d, k = p.int(3, 8), p.int(2, 6), p.int(1, 4)
    draw = lambda *shape: gen.normal(size=shape) * 10.0 ** p.int(-6, 3)
    parts = {"eigvals": np.sort(np.abs(draw(k)))[::-1], "samples": draw(n, k)}
    if p.bool():
        parts["features"] = draw(d, k)
    if p.bool():
        parts["proportion_explained"] = parts["eigvals"] / parts["eigvals"].sum()
    if p.bool():
        parts["biplot_scores"] = draw(2, k)
    if p.bool():
        parts["sample_constraints"] = draw(n, k)
    names = {"sample_ids": ids(n), "feature_ids": [f"taxon {i}" for i in range(d)] if "features" in parts else None}
    harness.code(f"parts = {{k: np.array(v) for k, v in {dict((k, v.tolist()) for k, v in parts.items())!r}.items()}}", f"result = skbio.OrdinationResults('PCoA', 'Principal Coordinate Analysis', **parts, **{names!r})", "file = io.StringIO()", "result.write(file)", "file.seek(0)", "back = skbio.OrdinationResults.read(file)", "print(back)", imports=IMPORTS)
    frames = dict(parts)
    result = OrdinationResults("PCoA", "Principal Coordinate Analysis", **frames, **names)
    file = io.StringIO()
    result.write(file)
    file.seek(0)
    back = OrdinationResults.read(file)
    for name in ("eigvals", "samples", "features", "proportion_explained", "biplot_scores", "sample_constraints"):
        got = getattr(back, name)
        harness.check((got is None) == (name not in parts), f"{name} appears or disappears after writing and reading", check="ordination file: parts", why=WHY)
        if got is not None:
            equal(np.asarray(got, dtype=float), parts[name], f"{name} has other values after writing and reading", "ordination file: values", WHY)
    exact([str(x) for x in back.sample_ids], names["sample_ids"], "The samples have other names after writing and reading", "ordination file: names", WHY)
    if names["feature_ids"]:
        exact([str(x) for x in back.feature_ids], names["feature_ids"], "The features have other names after writing and reading", "ordination file: names", WHY)


def matrices(p, gen):
    """Matrices as HDF5 and text, and BIOM tables, read with and without the name of the format"""
    n = p.int(2, 9)
    values = np.round(gen.random((n, n)) * 10.0 ** p.int(-3, 3), 6)
    cls = p.pick([DistanceMatrix, SymmetricMatrix, PairwiseMatrix, Table])
    names = [f"{x}é" for x in ids(n)] if p.bool() else ids(n)
    if cls in (DistanceMatrix, SymmetricMatrix):
        values = values + values.T
    if cls in (DistanceMatrix, PairwiseMatrix):
        np.fill_diagonal(values, 0)
    kind = "biom" if cls is Table else p.pick(["binary_dm", "lsmat"])
    named = p.bool()
    harness.feature(cls.__name__, kind, named)
    build = "skbio.Table(values, names, names)" if cls is Table else f"{cls.__name__}(values, names)"
    file = "io.StringIO()" if kind == "lsmat" else "io.BytesIO()"
    harness.code(f"values, names = np.array({values.tolist()}), {names!r}", f"file = {file}", f"{build}.write(file, format={kind!r})", "file.seek(0)", f"back = {'skbio.Table' if cls is Table else cls.__name__}.read(file{', format=' + repr(kind) if named else ''})", "print(back)", imports=[*IMPORTS, "from skbio.stats.distance import DistanceMatrix, PairwiseMatrix, SymmetricMatrix"])
    if cls is Table:
        values[gen.random((n, n)) < 0.3] = 0
        values[:, 0] += 1
        values[0] += 1
    item = Table(values, names, names) if cls is Table else cls(values, names)
    file = io.StringIO() if kind == "lsmat" else io.BytesIO()
    item.write(file, format=kind)
    file.seek(0)
    back = cls.read(file, **({"format": kind} if named else {}))
    if cls is Table:
        got, order = back.matrix_data.toarray(), list(back.ids())
    else:
        got, order = np.array([[back[a, b] for b in names] for a in names]), list(back.ids)
    exact([str(x) for x in order], names, "The names change when the file is written and read", f"{kind}: names", WHY)
    equal(got, values, "The values change when the file is written and read", f"{kind}: values", WHY)


def qseq(p, gen):
    """Reads of an Illumina machine, by the layout of the QSEQ format"""
    n = p.int(1, 5)
    rows, want = [], []
    for i in range(n):
        size = int(gen.integers(5, 30))
        letters, quality = "".join(gen.choice(list("ACGT"), size=size)), gen.integers(2, 41, size=size)
        place = [int(x) for x in gen.integers([1, 1, 1, -5, 0], [900, 9, 120, 2000, 2000])]
        passed, read = int(gen.integers(0, 2)), int(gen.integers(1, 3))
        rows.append("\t".join(["HWI-EAS1", *map(str, place), "0", str(read), letters, "".join(chr(q + 64) for q in quality), str(passed)]))
        want.append([letters, quality.tolist(), *place, read, passed])
    text, keep = "\n".join(rows) + "\n", p.bool()
    harness.code(f"text = {text!r}", f"reads = list(skbio.io.read(io.StringIO(text), format='qseq', variant='illumina1.3', filter={keep}))", "print(reads)", imports=IMPORTS)
    got = [[str(s), s.positional_metadata["quality"].tolist(), *(s.metadata[k] for k in ("run_number", "lane_number", "tile_number", "x", "y", "read_number"))] for s in skbio.io.read(io.StringIO(text), format="qseq", variant="illumina1.3", filter=keep)]
    exact(got, [w[:-1] for w in want if w[-1] or not keep], "A read of a QSEQ file has other letters, qualities or positions", "qseq: reads", WHY)
    one = p.int(1, n)
    exact(str(Sequence.read(io.StringIO(text), format="qseq", variant="illumina1.3", seq_num=one)), want[one - 1][0], "seq_num gives another read", "qseq: seq_num", WHY)


TEXT = {
    "stitle": ("subject title", ["RecName: Full=Hemoglobin subunit alpha", "protein #3 of the cluster [Escherichia coli]", "beta-lactamase", "5'-nucleotidase, partial"]),
    "staxids": ("subject tax ids", ["9606", "562;83333"]),
    "sscinames": ("subject sci names", ["Homo sapiens", "Escherichia coli;Escherichia coli K-12"]),
    "sstrand": ("subject strand", ["plus", "minus"]),
    "frames": ("query/sbjct frames", ["1/1", "2/-1"]),
}
NUMBERS = {"qlen": "query length", "slen": "subject length", "nident": "identical", "positive": "positives", "gaps": "gaps", "ppos": "% positives", "qcovs": "% query coverage per subject", "qcovhsp": "% query coverage per hsp", "score": "score", "bitscore": "bit score", "evalue": "evalue", "qframe": "query frame"}


def blast_columns(p, gen):
    """The columns that people add with -outfmt "6 qseqid sseqid ..." """
    chosen = ["qseqid", "sseqid", *[str(x) for x in gen.permutation([*TEXT, *NUMBERS, "btop"])[: p.int(1, 5)]]]
    rows = []
    for i in range(p.int(1, 5)):
        row = [f"query{i}", f"NP_00{i}.1"]
        for name in chosen[2:]:
            if name in TEXT:
                row.append(str(gen.choice(TEXT[name][1])))
            elif name == "btop":
                row.append("".join(f"{gen.integers(1, 90)}{a}" for a in gen.choice(["AG", "-C", "TA"], size=int(gen.integers(0, 3)))) + str(gen.integers(1, 90)))
            else:
                row.append(str(gen.choice(["1e-30", "0.0", "3.2e-05", "0.41"])) if name == "evalue" else str(gen.integers(1, 500)))
        rows.append(row)
    lines, seven = "".join("\t".join(r) + "\n" for r in rows), p.bool()
    if seven:
        fields = ["query id", "subject id", *[TEXT[c][0] if c in TEXT else "BTOP" if c == "btop" else NUMBERS[c] for c in chosen[2:]]]
        text, options = f"# BLASTP 2.15.0+\n# Query: query0\n# Database: nr\n# Fields: {', '.join(fields)}\n# {len(rows)} hits found\n{lines}# BLAST processed 1 queries\n", {"format": "blast+7"}
    else:
        text, options = lines, {"format": "blast+6", "columns": chosen}
    harness.code(f"text = {text!r}", f"table = skbio.io.read(io.StringIO(text), into=pd.DataFrame, **{options!r})", "print(table.to_dict('list'))", imports=IMPORTS)
    titles = [r[chosen.index("stitle")] for r in rows] if "stitle" in chosen else []
    try:
        table = skbio.io.read(io.StringIO(text), into=pd.DataFrame, **options)
    except (ValueError, BLAST7FormatError) as error:
        # One name for each cause, because the error depends on the other columns.
        if seven and any("#" in t for t in titles):
            exact(f"{type(error).__name__}: {error}", titles, "The title of a hit is cut at a number sign", "blast columns: title", WHY, priority=harness.MID)
        elif "btop" in chosen:
            exact(f"{type(error).__name__}: {error}", [r[chosen.index("btop")] for r in rows], "The BTOP column of a BLAST table is read as a number", "blast columns: BTOP", WHY, priority=harness.MID)
        raise
    if titles:
        exact([str(x) for x in table["stitle"]], titles, "The title of a hit is cut at a number sign", "blast columns: title", WHY, priority=harness.MID)
    if "btop" in chosen:
        exact([str(x) for x in table["btop"]], [r[chosen.index("btop")] for r in rows], "The BTOP column of a BLAST table is read as a number", "blast columns: BTOP", WHY, priority=harness.MID)
    exact(list(table.columns), chosen, "A BLAST table is read with other columns", "blast columns: names", WHY)
    for i, name in enumerate(chosen):
        want = [r[i] for r in rows]
        if name in NUMBERS:
            equal(table[name].to_numpy(dtype=float), [float(x) for x in want], "A BLAST table is read with other numbers", "blast columns: numbers", WHY)
        elif name not in ("stitle", "btop"):
            exact([str(x) for x in table[name]], want, "A BLAST table is read with other text", "blast columns: text", WHY)


MODES = [embeddings, one_embedding, ordination, matrices, matrices, qseq, blast_columns, blast_columns]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
