#!/usr/bin/env python3
"""Fuzz scikit-bio's tables of samples and the statistics that read them.

Each input is a small study: samples with words, numbers and missing values, coordinates or counts. Checks:

1. The columns of ``SampleMetadata`` give the values of the table. Filters and merges keep the kind of every column and
   the reason why a value is missing ("not collected", "not applicable"), also through a file.
2. The trajectories of ``skbio.stats.gradient`` equal their definitions, also with the coordinates that ``pcoa`` gives.
3. Confidence limits (``chao1_ci``, ``esty_ci``, ``confidence_bound``) equal the published formulas and SciPy.
4. ``paired_subsamples`` gives samples that differ in one category and agree in all others.
"""

import tempfile

import numpy as np
import pandas as pd
from scipy import stats
from skgen import equal, exact, ids, rng

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import DistanceMatrix
    from skbio.diversity import alpha
    from skbio.metadata import SampleMetadata
    from skbio.stats import gradient
    from skbio.stats.ordination import pcoa
    from skbio.stats.power import confidence_bound, paired_subsamples

IMPORTS = ["import numpy as np", "import pandas as pd"]
WHY = "The samples of a study get other values than the table has, without an error."
TERMS = ["not applicable", "missing", "not collected", "not provided", "restricted access"]


def plain(values):
    return [None if pd.isna(v) else v if isinstance(v, str) else round(float(v), 9) for v in values]


def study(p, gen, terms=False):
    """({column: values}, names of the samples, code of the table)"""
    names = [str(x) for x in gen.permutation(ids(p.int(4, 10), "sample."))]
    n = len(names)
    columns, code = {}, []
    for i in range(p.int(1, 4)):
        kind = p.pick(["words", "numbers", "one word", "names"])
        values = {"words": [str(gen.choice(["gut", "skin", "tongue"])) for _ in range(n)], "numbers": [float(gen.integers(0, 30)) / 4 for _ in range(n)],
                  "one word": ["gut"] * n, "names": [f"person {j}" for j in range(n)]}[kind]
        lost = gen.random(n) < p.pick([0, 0.3])
        lost[0] = False
        gap = [str(gen.choice(TERMS)) if terms and kind != "numbers" else np.nan for _ in range(n)]
        columns[f"c{i}"] = [g if m else v for v, m, g in zip(values, lost, gap)]
        code.append(f"'c{i}': [{', '.join('np.nan' if v is np.nan else repr(v) for v in columns[f'c{i}'])}]")
    return columns, names, f"pd.DataFrame({{{', '.join(code)}}}, index=pd.Index({names!r}, name='id'))"


def columns(p, gen):
    data, names, source = study(p, gen)
    harness.code(f"md = SampleMetadata({source})", imports=IMPORTS + ["from skbio.metadata import SampleMetadata"])
    md = SampleMetadata(pd.DataFrame(data, index=pd.Index(names, name="id")))
    exact([md.id_count, md.column_count, list(md.columns)], [len(names), len(data), list(data)], "SampleMetadata counts the samples or columns wrong", "columns: count", WHY)
    name = p.pick(list(data))
    values = data[name]
    kind = "categorical" if any(isinstance(v, str) for v in values) else "numeric"
    empty = [i for i, v in zip(names, values) if v is np.nan]
    harness.code(f"column = md.get_column({name!r})", "print(column.to_series().tolist(), column.type, column.get_ids(where_values_missing=True))")
    column = md.get_column(name)
    exact(plain(column.to_series()), plain(values), "get_column gives other values than the table", "columns: values", WHY)
    exact([column.type, column.name, column.has_missing_values(), sorted(column.get_ids(where_values_missing=True))], [kind, name, bool(empty), sorted(empty)], "A column has another type or other missing values than the table", "columns: missing values", WHY)
    who = p.pick(names)
    exact(plain([column.get_value(who)]), plain([values[names.index(who)]]), "get_value gives the value of another sample", "columns: get_value", WHY)
    harness.code("print(column.drop_missing_values().to_series())")
    full = column.drop_missing_values()
    exact([list(full.ids), plain(full.to_series())], [[i for i in names if i not in empty], [v for v in plain(values) if v is not None]], "drop_missing_values gives other samples", "columns: drop_missing_values", WHY)
    options = {}
    for key, choices in (("column_type", [None, None, "categorical", "numeric"]), ("drop_all_unique", [False, True]), ("drop_zero_variance", [False, True]), ("drop_all_missing", [False, True])):
        options[key] = harness.setting(key, p.pick(choices), choices[0])

    def stays(values):
        seen = [v for v in values if v is not np.nan]
        is_text = any(isinstance(v, str) for v in values)
        if options["column_type"] and options["column_type"] != ("categorical" if is_text else "numeric"):
            return False
        return not (options["drop_all_unique"] and len(set(seen)) == len(seen)) and not (options["drop_zero_variance"] and len(set(seen)) < 2)

    harness.code(f"print(list(md.filter_columns(**{options!r}).columns))")
    exact(list(md.filter_columns(**options).columns), [k for k, v in data.items() if stays(v)], "filter_columns keeps other columns", "columns: filter_columns", WHY)


def reasons(p, gen):
    """INSDC terms say why a value is missing. The documented option encode_missing gives them back."""
    data, names, source = study(p, gen, terms=True)
    harness.code(f"table = {source}", "md = SampleMetadata(table, default_missing_scheme='INSDC:missing')", imports=IMPORTS + ["from skbio.metadata import SampleMetadata"])
    table = pd.DataFrame(data, index=pd.Index(names, name="id"))
    md = SampleMetadata(table, default_missing_scheme="INSDC:missing")
    words = [k for k, v in data.items() if any(isinstance(x, str) for x in v)]
    exact([[v is None or v in TERMS for v in plain(md.to_dataframe()[k])] for k in words], [[v in TERMS for v in data[k]] for k in words], "A term for a missing value is not read as missing", "reasons: read", WHY)
    keep = sorted(names[: p.int(2, len(names))])
    how = p.pick(["filter_ids", "filter_columns", "merge", "column", "none"])
    harness.feature(how)
    if how == "filter_ids":
        harness.code(f"new = md.filter_ids({keep!r})")
        new = md.filter_ids(keep)
    elif how == "filter_columns":
        harness.code("new = md.filter_columns(drop_all_missing=True)")
        new = md.filter_columns(drop_all_missing=True)
    elif how == "merge":
        harness.code("new = md.merge(SampleMetadata(pd.DataFrame({'extra': 1.0}, index=table.index)))")
        new = md.merge(SampleMetadata(pd.DataFrame({"extra": 1.0}, index=table.index)))
    elif how == "column":
        harness.code(f"new = md.get_column('c0').filter_ids({keep!r})")
        new = md.get_column("c0").filter_ids(keep)
    else:
        harness.code("new = md")
        new = md
    if how == "column":
        harness.code("schemes = [new.missing_scheme]", "print(schemes)")
        schemes = [new.missing_scheme]
    else:
        harness.code("schemes = [new.columns[name].missing_scheme for name in table]", "print(schemes)")
        schemes = [new.columns[name].missing_scheme for name in table]
    exact(schemes, ["INSDC:missing"] * len(schemes), "A filter or merge of samples resets how missing values are coded", "reasons: scheme after a filter or merge", "The file written afterwards does not say any more that values are missing for a reason.")
    if words:
        name = p.pick(words)
        if p.bool():
            harness.code("md.save('samples.tsv')", "md = SampleMetadata.load('samples.tsv')")
            with tempfile.TemporaryDirectory() as folder:
                md = SampleMetadata.load(md.save(f"{folder}/samples.tsv"))
        harness.code(f"found = [None if pd.isna(v) else v for v in md.to_dataframe(encode_missing=True)[{name!r}]]", "print(found)")
        exact([None if pd.isna(v) else v for v in md.to_dataframe(encode_missing=True)[name]], data[name], "to_dataframe(encode_missing=True) and save lose the reason why a value is missing", "reasons: encode_missing", "Every 'not collected' and 'not applicable' of a study becomes an empty cell, also in the saved file.")


# ----------------------------------------------------------------------- trajectories


def steps(rows):
    return np.linalg.norm(np.diff(rows, axis=0), axis=1)


def trajectory(kind, rows, window):
    """(values, info) of one group, from the documentation of each class."""
    if len(rows) == 1:
        value = np.linalg.norm(rows)
        return [value], {"avg": {"avg": value}, "trajectory": {"2-norm": value}}.get(kind, {"mean": value, "std": 0})
    if kind == "avg":
        out = np.linalg.norm(rows - rows.mean(axis=0), axis=1)
        return out, {"avg": out.mean()}
    out = steps(rows)
    if kind == "trajectory":
        return out, {"2-norm": np.linalg.norm(out)}
    if len(rows) == 2:
        return out, {"mean": out[0], "std": 0}
    if kind == "diff":
        out = np.diff(out)
    elif len(out) > window:  # the mean of the next values minus the value; the last value is repeated at the end
        long = np.concatenate([out, np.repeat(out[-1], window)])
        out = np.array([long[i + 1: i + 1 + window].mean() - long[i] for i in range(len(out))])
    return out, {"mean": out.mean(), "std": out.std()}


CLASSES = {"avg": "AverageGradientANOVA", "trajectory": "TrajectoryGradientANOVA", "diff": "FirstDifferenceGradientANOVA", "wdiff": "WindowDifferenceGradientANOVA"}


def trajectories(p, gen):
    kind = p.pick(list(CLASSES))
    n, width = p.int(6, 14), p.int(3, 6)
    names = ids(n, "s")
    groups = [f"g{i % 2}" if p.bool() else f"g{int(gen.integers(3))}" for i in range(n)]
    days = [int(x) for x in gen.permutation(40)[:n]]
    axes, weighted = p.int(2, width), harness.setting("weighted", p.bool(), False)
    window = p.int(1, 3)
    ordination = p.int(0, 5) == 5
    points = gen.normal(size=(n, width)).round(3)
    harness.code(f"points = np.array({points.tolist()!r})", f"table = pd.DataFrame({{'diet': {groups!r}, 'day': {days!r}}}, index={names!r})", imports=IMPORTS + [f"from skbio.stats.gradient import {CLASSES[kind]}"])
    if ordination:
        d = np.linalg.norm(points[:, None] - points[None], axis=2)
        harness.code("d = np.linalg.norm(points[:, None] - points[None], axis=2)", f"result = pcoa(DistanceMatrix((d + d.T) / 2, {names!r}))", "coordinates, explained = result.samples, result.proportion_explained", imports=["from skbio import DistanceMatrix", "from skbio.stats.ordination import pcoa"])
        result = pcoa(DistanceMatrix((d + d.T) / 2, names))
        coordinates, explained = result.samples, result.proportion_explained
    else:
        explained = np.sort(gen.integers(1, 40, size=width))[::-1].astype(float)
        harness.code(f"coordinates = pd.DataFrame(points, index={names!r})", f"explained = np.array({explained.tolist()})")
        coordinates = pd.DataFrame(points, index=names)
    options = {"trajectory_categories": ["diet"], "sort_category": "day", "axes": axes, "weighted": weighted, **({"window_size": window} if kind == "wdiff" else {})}
    table = pd.DataFrame({"diet": groups, "day": days}, index=names)
    harness.code(f"runner = {CLASSES[kind]}(coordinates, explained, table, **{options!r})", "result = runner.get_trajectories().categories[0]", "print(result.probability, [(g.name, list(g.trajectory), g.info) for g in result.groups or []])")
    runner = getattr(gradient, CLASSES[kind])(coordinates, explained, table, **options)
    result = runner.get_trajectories().categories[0]
    want, values = {}, []
    for name in sorted(set(groups)):
        order = sorted((d, i) for i, (d, g) in enumerate(zip(days, groups)) if g == name)
        rows = np.asarray(coordinates)[[i for _, i in order], :axes] * np.asarray(explained)[:axes]
        when = np.array([d for d, _ in order], dtype=float)
        if weighted and len(rows) > 1:  # each sample times the mean step of the days divided by its own step
            rows[1:] *= ((when[-1] - when[0]) / (len(when) - 1) / np.diff(when))[:, None]
        want[name] = trajectory(kind, rows, window)
        values.append(np.asarray(want[name][0]))
    if len(want) == 1 or any(len(v) == 1 for v in values):  # no ANOVA, and then the result has no groups
        exact([result.probability, result.groups, bool(result.message)], [None, None, True], "Trajectories without an ANOVA do not say why", "trajectories: message", WHY)
        return
    found = {g.name: g for g in result.groups}
    if any(np.ptp(v) > 1e-6 for v in values):  # two samples are equally far from their mean: no spread, no p-value
        equal(result.probability, stats.f_oneway(*values).pvalue, "The p-value of the trajectories differs from SciPy's ANOVA", f"trajectories {kind}: p-value", WHY)
    for name in want:
        equal(np.asarray(found[name].trajectory, dtype=float), want[name][0], "The trajectory of a group differs from its definition", f"trajectories {kind}", WHY)
        equal([float(np.ravel(found[name].info[k])[0]) for k in want[name][1]], list(want[name][1].values()), "The summary of a trajectory differs from its definition", f"trajectories {kind}: summary", WHY)


# ----------------------------------------------------------------------- confidence limits


def limits(p, gen):
    if p.bool():
        n = p.int(4, 12)
        x = (gen.random(n) * 0.6 + 0.2).round(3)
        level = harness.setting("alpha", p.pick([0.05, 0.01, 0.1]), 0.05)
        harness.code(f"bound = float(confidence_bound(np.array({x.tolist()}), alpha={level}))", "print(bound)", imports=IMPORTS + ["from skbio.stats.power import confidence_bound"])
        low, high = stats.t.interval(1 - level, n - 1, x.mean(), stats.sem(x))
        equal(float(confidence_bound(x, alpha=level)), float((high - low) / 2), "confidence_bound is wider than the confidence interval of the mean", "confidence_bound", "The limits around every power estimate are too wide, most of all with few runs.")
        return
    counts = np.array([int(x) for x in gen.choice([1, 1, 1, 2, 2, 3, 5, 9, 20], size=p.int(5, 25))])
    z = harness.setting("zscore", p.pick([1.96, 2.576]), 1.96)
    corrected = harness.setting("bias_corrected", p.bool(), True)
    n, seen, f1, f2 = int(counts.sum()), len(counts), int((counts == 1).sum()), int((counts == 2).sum())
    harness.code(f"counts = np.array({counts.tolist()})", imports=IMPORTS + ["from skbio.diversity.alpha import chao1_ci, esty_ci"])
    if p.int(0, 4) == 0:
        harness.code("print([float(x) for x in esty_ci(counts)])")
        middle, half = f1 / n, 1.959963985 * np.sqrt((f1 * (n - f1) + 2 * n * f2) / n ** 3)
        equal(alpha.esty_ci(counts), [middle - half, middle + half], "esty_ci differs from the formula of Esty", "esty_ci", WHY)
        return
    # EstimateS user guide, equations 5, 6, 7, 13 and 14
    if not f1:
        q = np.exp(-n / seen)
        spread = z * np.sqrt(seen * q / (1 - q))
        want = [max(seen, seen / (1 - q) - spread), seen / (1 - q) + spread]
    else:
        if f2 and not corrected:
            r = f1 / f2
            estimate, variance = seen + f1 ** 2 / (2 * f2), f2 * (r ** 2 / 2 + r ** 3 + r ** 4 / 4)
        else:
            estimate = seen + f1 * (f1 - 1) / (2 * (f2 + 1))
            variance = f1 * (f1 - 1) / (2 * (f2 + 1)) + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2) + f1 ** 2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4) if f2 else f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1 ** 4 / (4 * estimate)
        extra = estimate - seen
        want = [seen, seen] if extra == 0 else [seen + extra / np.exp(z * np.sqrt(np.log(1 + variance / extra ** 2))), seen + extra * np.exp(z * np.sqrt(np.log(1 + variance / extra ** 2)))]
    harness.code(f"limits = [float(x) for x in chao1_ci(counts, bias_corrected={corrected}, zscore={z})]", "print(limits)")
    plain_form = f1 and f2 and not corrected
    equal([float(x) for x in alpha.chao1_ci(counts, bias_corrected=corrected, zscore=z)], [float(x) for x in want], "chao1_ci differs from the formula in the EstimateS guide that it cites", "chao1_ci: without bias correction" if plain_form else "chao1_ci", "The confidence limits of the species richness are too narrow." if plain_form else WHY, priority=harness.LOW if plain_form else harness.HIGH)


def paired(p, gen):
    n = p.int(6, 16)
    names = ids(n, "s")
    control = ["sex", "age"][: p.int(1, 2)]
    data = {"diet": [str(gen.choice(["meat", "plants"])) for _ in names], "sex": [str(gen.choice(["f", "m"])) for _ in names], "age": [str(gen.choice(["30s", "40s"])) for _ in names]}
    table = pd.DataFrame(data, index=names)
    if table["diet"].nunique() < 2:
        return
    counts = [part["diet"].value_counts().reindex(["meat", "plants"], fill_value=0).min() for _, part in table.groupby(control[0] if len(control) == 1 else control)]
    most = int(sum(counts))
    if not most:  # no pair at all
        return
    seed = p.int(0, 99)
    harness.code(f"table = pd.DataFrame({data!r}, index={names!r})", f"ids = [list(map(str, x)) for x in paired_subsamples(table, 'diet', {control!r}, seed={seed})]", "print(ids)", imports=IMPORTS + ["from skbio.stats.power import paired_subsamples"])
    found = [list(map(str, x)) for x in paired_subsamples(table, "diet", control, seed=seed)]
    exact([sorted({data["diet"][names.index(i)] for i in x}) for x in found], [["meat"], ["plants"]], "paired_subsamples puts a sample into another group", "paired_subsamples: groups", WHY)
    exact([[tuple(table.loc[i, control]) for i in x] for x in found[1:]], [[tuple(table.loc[i, control]) for i in found[0]]], "paired_subsamples pairs samples that differ in a control category", "paired_subsamples: pairs", WHY)
    harness.check(all(len(set(x)) == len(x) <= most for x in found), "paired_subsamples uses a sample twice", check="paired_subsamples: once", expected=most, got=found, why=WHY)


MODES = [columns, reasons, trajectories, trajectories, limits, paired]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
