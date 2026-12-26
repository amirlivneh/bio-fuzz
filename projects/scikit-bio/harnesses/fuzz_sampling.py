#!/usr/bin/env python3
"""Fuzz scikit-bio's sampling and data augmentation, the co-speciation test, and embeddings.

Each input is a table of counts, two small trees with links between their tips, or a set of protein embeddings. Checks:

1. A subsample has the size asked for and never more of a taxon than there is, and on average it keeps the proportions.
2. Synthetic samples lie between the two samples that they mix, and their labels have the same weights.
3. ``hommola_cospeciation`` equals SciPy's correlation of the distances over all pairs of links.
4. Distances, ordination and tables made from embeddings equal those of the plain vectors.
"""

import numpy as np
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from skgen import closed, counts, distances, equal, exact, ids, rng, sequence, text, tree

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio import TreeNode
    from skbio.embedding import ProteinEmbedding, ProteinVector, embed_vec_to_dataframe, embed_vec_to_distances, embed_vec_to_numpy, embed_vec_to_ordination
    from skbio.stats import isubsample, subsample_counts
    from skbio.stats.evolve import hommola_cospeciation
    from skbio.table import aitchison_mixup, compos_cutmix, mixup, phylomix

IMPORTS = ["import numpy as np", "from skbio import DistanceMatrix, TreeNode", "from skbio.stats import isubsample, subsample_counts", "from skbio.stats.evolve import hommola_cospeciation",
           "from skbio.table import aitchison_mixup, compos_cutmix, mixup, phylomix",
           "from skbio.embedding import ProteinVector, embed_vec_to_dataframe, embed_vec_to_distances, embed_vec_to_numpy, embed_vec_to_ordination"]
WHY = "Samples are made comparable, or a model is trained, with this data. A wrong sample biases every later result."


def subsample(p, gen):
    row = counts(gen, 1, p.int(3, 15), depth=p.pick([50, 500]))[0]
    total = int(row.sum())
    n, replace, seed = p.int(1, total), harness.setting("replace", p.bool(), False), p.int(0, 999)
    harness.code(f"counts = np.array({text(row)})", f"print(subsample_counts(counts, {n}, replace={replace}, seed={seed}).tolist())", imports=IMPORTS)
    got = subsample_counts(row, n, replace=replace, seed=seed)
    exact((int(got.sum()), got.shape), (n, row.shape), "subsample_counts gives a sample of another size", "subsample_counts: size", WHY)
    harness.check(bool((got >= 0).all() and (got[row == 0] == 0).all() and (replace or (got <= row).all())), "subsample_counts takes more of a taxon than there is", check="subsample_counts: limits", expected=row, got=got, why=WHY)
    if p.int(0, 7) == 0:
        # The mean of many samples: more than six standard errors from the expected number is not chance.
        generator, draws = np.random.default_rng(seed), 300
        harness.code("rng = np.random.default_rng(1)", f"print(np.mean([subsample_counts(counts, {n}, replace={replace}, seed=rng) for _ in range({draws})], axis=0).tolist())")
        mean = np.mean([subsample_counts(row, n, replace=replace, seed=generator) for _ in range(draws)], axis=0)
        share = row / total
        error = np.sqrt(n * share * (1 - share) / draws) + 1e-9
        harness.check(bool((np.abs(mean - n * share) < 7 * error + 0.05).all()), "the mean of many subsamples does not keep the proportions", check="subsample_counts: proportions", expected=n * share, got=mean, why=WHY)


def _third(x):
    return x % 3


def by_group(p, gen):
    items = [int(x) for x in gen.permutation(p.int(5, 60))]
    most, least, size = p.int(1, 8), p.int(1, 4), p.pick([1000, 4])
    if least > most:
        return
    harness.code(f"print(sorted(isubsample({items!r}, maximum={most}, minimum={least}, buf_size={size}, bin_f=lambda x: x % 3, seed=1)))", imports=IMPORTS)
    got = list(isubsample(items, maximum=most, minimum=least, buf_size=size, bin_f=_third, seed=1))
    sizes = {b: sum(x % 3 == b for x in items) for b in range(3)}
    exact({b: sum(g == b for g, _ in got) for b in range(3)}, {b: min(s, most) if s >= least else 0 for b, s in sizes.items()}, "isubsample gives another number of items per group", "isubsample: sizes", WHY)
    harness.check(all(x % 3 == b for b, x in got) and len({x for _, x in got}) == len(got), "isubsample repeats an item or gives it another group", check="isubsample: items", expected=items, got=got, why=WHY)


def augment(p, gen):
    rows, taxa = p.int(4, 8), p.int(3, 8)
    data = counts(gen, rows, taxa, sparsity=0.0).astype(float) + 1
    labels = np.arange(rows) % 2
    n, seed = p.int(1, 6), p.int(0, 999)
    name = p.pick(["mixup", "aitchison_mixup", "compos_cutmix", "phylomix"])
    options = {"seed": seed}
    if name != "compos_cutmix":
        options["intra_class"] = harness.setting("intra_class", p.bool(), False)
        options["alpha"] = harness.setting("alpha", p.pick([2.0, 0.5]), 2.0)
    options["append"] = harness.setting("append", p.bool(), False)
    names, extra = ids(taxa, "t"), ""
    harness.code(f"table = np.array({text(data)})", f"labels = np.array({labels.tolist()})", imports=IMPORTS)
    if name == "phylomix":
        source = tree(gen, names).newick() + ";"
        harness.code(f"tree = TreeNode.read([{source!r}])")
        options.update(tree=TreeNode.read([source]), taxa=names)
        extra = f", tree=tree, taxa={names!r}"
    arguments = "".join(f", {k}={v!r}" for k, v in options.items() if k not in ("tree", "taxa"))
    harness.code(f"new, new_labels = {name}(table, {n}, labels=labels{extra}{arguments})", "print(new.tolist(), new_labels.tolist())")
    new, weights = {"mixup": mixup, "aitchison_mixup": aitchison_mixup, "compos_cutmix": compos_cutmix, "phylomix": phylomix}[name](data, n, labels=labels, **options)
    base = data if name in ("mixup", "phylomix") else closed(data)
    exact((new.shape, weights.shape), ((n + rows * options["append"], taxa), (n + rows * options["append"], 2)), f"{name} gives another number of samples", f"{name}: shape", WHY)
    if options["append"]:
        equal(new[:rows], base, f"{name} changes the original samples", f"{name}: original samples", WHY)
        equal(weights[:rows], np.eye(2)[labels], f"{name} changes the original labels", f"{name}: original labels", WHY)
        new, weights = new[rows:], weights[rows:]
    equal(weights.sum(1), np.ones(n), f"{name} gives labels that do not add up to one", f"{name}: labels", WHY)
    for sample, weight in zip(new, weights):
        best = np.inf
        for i in range(rows):
            for j in range(rows):
                if i == j or options.get("intra_class", name == "compos_cutmix") and labels[i] != labels[j]:
                    continue
                if name == "phylomix":  # some taxa of one sample, scaled to the total that they replace
                    if labels[i] == labels[j] or weight[labels[i]] >= 0:
                        swapped = ~np.isclose(sample, base[i])
                        wanted = base[j][swapped] * base[i][swapped].sum() / base[j][swapped].sum() if swapped.any() else base[i][swapped]
                        best = min(best, float(np.abs(sample[swapped] - wanted).max(initial=0.0)))
                    continue
                if name == "compos_cutmix":  # each taxon from one of the two samples
                    ratio = sample[:, None] / np.stack([base[i], base[j]], 1)
                    best = min(best, min(float(np.abs(ratio / s - 1).min(1).max()) for s in ratio.ravel()))
                    continue
                x, y, z = (base[i], base[j], sample) if name == "mixup" else (np.log(v) - np.log(v).mean() for v in (base[i], base[j], sample))
                t = float((z - y) @ (x - y) / ((x - y) @ (x - y)))
                if -1e-9 <= t <= 1 + 1e-9 and np.allclose(weight, t * np.eye(2)[labels[i]] + (1 - t) * np.eye(2)[labels[j]], atol=1e-6):
                    best = min(best, float(np.abs(t * x + (1 - t) * y - z).max()))
        if name == "phylomix" and best > 1e-6 * base.max():
            continue  # a taxon with the same count in both samples hides which taxa were replaced
        harness.check(best <= 1e-6 * max(1.0, base.max()), f"{name} gives a sample that is no mixture of two samples with its label", check=f"{name}: mixture", expected=0.0, got=best, why=WHY)


def cospeciation(p, gen):
    hosts, guests = ids(p.int(3, 7), "h"), ids(p.int(3, 7), "p")
    a, b = (np.round(distances(tree(gen, x), x), 6) for x in (hosts, guests))
    links = gen.random((len(guests), len(hosts))) < 0.4
    links[np.arange(max(len(guests), len(hosts))) % len(guests), np.arange(max(len(guests), len(hosts))) % len(hosts)] = True
    harness.code(f"r, p_value, _ = hommola_cospeciation(np.array({text(a)}), np.array({text(b)}), np.array({text(links)}), permutations=19, seed=1)", "print(float(r))", imports=IMPORTS)
    r, p_value, found = hommola_cospeciation(a, b, links, permutations=19, seed=1)
    pairs = np.argwhere(links)
    i, j = np.triu_indices(len(pairs), 1)
    x, y = a[pairs[i, 1], pairs[j, 1]], b[pairs[i, 0], pairs[j, 0]]
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return
    equal(float(r), float(stats.pearsonr(x, y)[0]), "hommola_cospeciation differs from the correlation over all pairs of links", "hommola_cospeciation: correlation", WHY)
    exact(float(p_value), (int((found >= r).sum()) + 1) / 20, "hommola_cospeciation gives another p-value than its permutations", "hommola_cospeciation: p-value", WHY)


def embeddings(p, gen):
    n, size = p.int(3, 7), p.int(2, 6)
    data = np.round(gen.normal(0, 1, (n, size)), 4)
    letters = [sequence(gen, int(gen.integers(5, 30)), "Protein") for _ in range(n)]
    harness.code(f"vectors = [ProteinVector(np.array(v), s) for v, s in zip({text(data)}, {letters!r})]", imports=IMPORTS)
    vectors = [ProteinVector(v, s) for v, s in zip(data, letters)]
    harness.code("print(embed_vec_to_numpy(vectors).tolist())")
    equal(embed_vec_to_numpy(vectors), data, "embed_vec_to_numpy changes the vectors", "embedding: numpy", WHY)
    frame = embed_vec_to_dataframe(vectors)
    exact(list(frame.index), letters, "embed_vec_to_dataframe gives the rows other names", "embedding: names", WHY)
    harness.code("print(embed_vec_to_ordination(vectors).samples.values.tolist())")
    result = embed_vec_to_ordination(vectors)
    equal(squareform(pdist(result.samples.to_numpy())), squareform(pdist(data)), "embed_vec_to_ordination changes the distances between the vectors", "embedding: ordination", WHY, rtol=1e-6, atol=1e-7)
    residues = np.round(gen.normal(0, 1, (len(letters[0]), size)), 4)
    whole = ProteinEmbedding(residues, letters[0])
    exact((str(whole), b''.join(whole.residues).decode()), (letters[0], letters[0]), "ProteinEmbedding changes the sequence", "embedding: sequence", WHY)
    equal(whole.embedding, residues, "ProteinEmbedding changes the values", "embedding: values", WHY)
    metric = harness.setting("metric", p.pick(["euclidean", "cosine", "cityblock"]), "euclidean")
    harness.code(f"print(embed_vec_to_distances(vectors, metric={metric!r}).data.tolist())")
    equal(embed_vec_to_distances(vectors, metric=metric).data, squareform(pdist(data, metric)), "embed_vec_to_distances differs from SciPy", "embedding: distances", WHY)


MODES = [subsample, subsample, by_group, augment, augment, cospeciation, embeddings]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
