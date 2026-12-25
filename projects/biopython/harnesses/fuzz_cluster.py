#!/usr/bin/env python3
"""Fuzz Biopython's clustering library (``Bio.Cluster``, a C extension) against NumPy.

Each input is a small data matrix with optional missing values and weights, and the settings of
one routine. Checks:

1. ``distancematrix``: all eight distances equal their formulas over the values both rows have
   (rank correlations vs SciPy).
2. ``pca``: mean + coordinates x components gives the data back.
3. ``kcluster``: every cluster id is in range, ``clustercentroids`` equals the mean (or median)
   of the members of each cluster, and the error is the sum of the distances to the centroids.
   ``clusterdistance`` equals its definition from the distances between items or centroids.
4. ``treecluster``: a tree of n items has n - 1 nodes, cutting it into k gives k clusters, and the
   node distances of single, complete and average linkage never decrease and equal SciPy's.
   ``scale`` divides them by the largest, and ``sort`` returns every item once.
5. ``kmedoids``: every item is assigned to a medoid, each medoid is assigned to itself, and the
   error is the sum of the distances to the medoids.

``somcluster`` runs with every distance function, for crashes.
"""

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np
    import scipy.cluster.hierarchy
    import scipy.stats

    from Bio import Cluster

DISTS = "ebcauxsk"
WHY = "Clusters of genes or samples are read as biology; a wrong distance or centroid changes which items group together."


def distance(x, y, weight, dist):
    """The distance between two rows without missing values, or None where a correlation is not defined or the weights of ranks matter."""
    total = weight.sum()
    if dist == "e":
        return float((weight * (x - y) ** 2).sum() / total)
    if dist == "b":
        return float((weight * np.abs(x - y)).sum() / total)
    if dist in "sk":
        if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2 or (weight != 1).any():
            return None
        return 1.0 - float((scipy.stats.spearmanr if dist == "s" else scipy.stats.kendalltau)(x, y)[0])
    if dist in "ca":
        x, y = x - (weight * x).sum() / total, y - (weight * y).sum() / total
    size = float((weight * x * x).sum()), float((weight * y * y).sum())
    if min(size) < 1e-3:
        return None
    r = float((weight * x * y).sum()) / (size[0] * size[1]) ** 0.5
    return 1.0 - (abs(r) if dist in "ax" else r)


def close(a, b):
    return abs(a - b) <= 1e-7 * max(1.0, abs(a), abs(b))


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    routine = p.pick(["distancematrix", "pca", "kcluster", "treecluster", "kmedoids", "somcluster"])
    rows, cols = p.int(2, 8), p.int(1, 6)
    values = p.floats(rows * cols, -100.0, 100.0).reshape(rows, cols)
    use_mask = harness.setting("missing values", p.int(0, 3) == 3, False)
    mask = np.ones((rows, cols), dtype=np.int32)
    if use_mask:
        for _ in range(p.int(1, 3)):
            mask[p.int(0, rows - 1), p.int(0, cols - 1)] = 0
    weight = np.array([p.pick([1.0, 0.5, 2.0, 3.0]) for _ in range(cols)]) if harness.setting("weights", p.bool(), False) else np.ones(cols)
    dist = harness.setting("dist", p.pick(DISTS), "e")
    transpose = harness.setting("transpose", p.int(0, 4) == 4 and cols >= 2, False)  # clustering one item is refused
    harness.feature("routine", routine, dist, use_mask, transpose)
    harness.note("routine", routine)
    harness.note("data", values.tolist())
    harness.note("mask", mask.tolist())
    harness.note("weight", weight.tolist())
    harness.code(f"data = np.array({values.tolist()})", f"mask = np.array({mask.tolist()}, dtype=np.int32)", f"weight = np.array({weight.tolist()})",
                 imports=["import numpy as np", "from Bio import Cluster"])

    if routine == "distancematrix":
        harness.code(f"print(Cluster.distancematrix(data, mask=mask, weight=weight, dist={dist!r}))")
        got = Cluster.distancematrix(values, mask=mask, weight=weight, dist=dist)
        harness.check(len(got) == rows and all(len(got[i]) == i for i in range(rows)), "distancematrix returns the wrong shape", check="distance matrix shape")
        if dist in "eb":
            for i in range(rows):
                for j in range(i):
                    both = (mask[i] * mask[j]).astype(bool)
                    if not both.any():
                        continue
                    diff = values[i, both] - values[j, both]
                    want = float((weight[both] * (diff * diff if dist == "e" else np.abs(diff))).sum() / weight[both].sum())
                    harness.check(abs(got[i][j] - want) <= 1e-9 * max(1.0, abs(want)), f"distancematrix(dist={dist!r}) differs from the weighted "
                                  f"mean of {'squared' if dist == 'e' else 'absolute'} differences", check=f"distance {dist}", expected=want,
                                  got=float(got[i][j]), why=WHY)
        else:
            for i in range(rows):
                for j in range(i):
                    both = (mask[i] * mask[j]).astype(bool)
                    want = distance(values[i, both], values[j, both], weight[both], dist) if both.any() else None
                    harness.check(want is None or close(got[i][j], want), f"distancematrix(dist={dist!r}) differs from the formula of this distance",
                                  check=f"distance {dist}", expected=want, got=float(got[i][j]), why=WHY)
        return
    if routine == "pca":
        harness.code("mean, coordinates, components, eigenvalues = Cluster.pca(data)", "print(mean + coordinates @ components - data)")
        mean, coords, comps, eig = Cluster.pca(values)
        back = mean + coords @ comps
        scale = float(np.abs(values).max()) + 1.0
        harness.check(np.allclose(back, values, atol=1e-7 * scale), "pca does not reproduce the data from mean, coordinates and components",
                      check="pca reconstructs the data", expected=values, got=back, why=WHY)
        harness.check(all(eig[i] >= eig[i + 1] - 1e-9 * scale for i in range(len(eig) - 1)), "pca eigenvalues are not in decreasing order",
                      check="pca eigenvalues sorted", got=eig)
        return
    n = cols if transpose else rows
    if routine == "kcluster":
        k = p.int(1, n)
        method = harness.setting("method", p.pick("am"), "a")
        harness.code(f"print(Cluster.kcluster(data, nclusters={k}, mask=mask, weight=weight, transpose={transpose}, npass=2, method={method!r}, dist={dist!r}))")
        w = weight if not transpose else np.ones(rows)
        table = values.T if transpose else values
        npass = p.int(1, 3)
        ids, error, nfound = Cluster.kcluster(values, nclusters=k, mask=mask, weight=w, transpose=transpose, npass=npass, method=method, dist=dist)
        harness.check(len(ids) == n and all(0 <= int(c) < k for c in ids) and nfound >= 1, "kcluster returns a cluster id outside 0..k-1",
                      check="kcluster ids in range", expected=k, got=list(map(int, ids)), why=WHY)
        cdata, cmask = Cluster.clustercentroids(values, mask=mask, clusterid=ids, method=method, transpose=transpose)
        if not use_mask and not transpose:
            for c in sorted(set(map(int, ids))):
                members = values[np.asarray(ids) == c]
                want = members.mean(axis=0) if method == "a" else np.median(members, axis=0)
                harness.check(np.allclose(cdata[c], want, atol=1e-9 * (1 + float(np.abs(values).max()))),
                              f"clustercentroids differs from the {'mean' if method == 'a' else 'median'} of the cluster's members",
                              check=f"centroid {method}", expected=want, got=cdata[c], why=WHY)
        how = p.pick("amsxv")
        got = Cluster.clusterdistance(values, mask=mask, weight=w, index1=[0], index2=[n - 1], method=how, dist=dist, transpose=transpose)
        if use_mask:
            return
        want = distance(table[0], table[n - 1], w, dist)
        harness.check(want is None or close(got, want), "clusterdistance of two clusters of one item each is not the distance of the items",
                      check="clusterdistance of single items", expected=want, got=got, why=WHY)
        first = [i for i in range(n) if p.bool()] or [0]  # below: tail draws
        second = [i for i in range(n) if i not in first] or [n - 1]
        harness.code(f"print(Cluster.clusterdistance(data, mask=mask, weight={'weight' if not transpose else f'np.ones({rows})'}, index1={first}, index2={second}, "
                     f"method={how!r}, dist={dist!r}, transpose={transpose}))")
        got = Cluster.clusterdistance(values, mask=mask, weight=w, index1=first, index2=second, method=how, dist=dist, transpose=transpose)
        if how in "am":
            middle = np.mean if how == "a" else np.median
            want = distance(middle(table[first], axis=0), middle(table[second], axis=0), w, dist)
        else:
            pairs = [distance(table[i], table[j], w, dist) for i in first for j in second]
            want = None if None in pairs else {"s": min, "x": max, "v": np.mean}[how](pairs)
        harness.check(want is None or close(got, want), "clusterdistance differs from its definition", check=f"clusterdistance {how}", expected=want, got=got, why=WHY)
        centers = cdata.T if transpose else cdata
        parts = [distance(table[i], centers[int(c)], w, dist) for i, c in enumerate(ids)]
        if None not in parts:
            harness.code(f"ids, error, nfound = Cluster.kcluster(data, nclusters={k}, mask=mask, weight={'weight' if not transpose else f'np.ones({rows})'}, "
                         f"transpose={transpose}, npass={npass}, method={method!r}, dist={dist!r})",
                         f"centers, _ = Cluster.clustercentroids(data, mask=mask, clusterid=ids, method={method!r}, transpose={transpose})", "print(ids, error, centers)")
            harness.check(error < 1e300, "kcluster returns the largest floating-point number as the error of its solution", check="kcluster error is set",
                          expected=sum(parts), got=error, priority=harness.MID, why="The error is compared between runs to choose the number of clusters.")
            # The mean gives the smallest sum of squared distances and the median the smallest sum of absolute ones, so
            # the last centers can only be better than those the error was computed with. Other pairs have no such rule.
            best = (method, dist) in (("a", "e"), ("m", "b")) and bool(np.all(mask))
            harness.check(not best or error >= sum(parts) - 1e-6 * max(1.0, sum(parts)), "The error that kcluster returns is smaller than the sum of the distances of the "
                          "items to the centers of their clusters", check=f"kcluster error {method}", expected=sum(parts), got=error, priority=harness.MID,
                          why="The error is compared between runs to choose the number of clusters.")
        return
    if routine == "treecluster":
        method = harness.setting("linkage", p.pick("smac"), "m")
        harness.code(f"tree = Cluster.treecluster(data, mask=mask, weight=weight, transpose={transpose}, method={method!r}, dist={dist!r})", "print(tree)")
        w = weight if not transpose else np.ones(rows)
        tree = Cluster.treecluster(values, mask=mask, weight=w, transpose=transpose, method=method, dist=dist)
        harness.check(len(tree) == n - 1, "treecluster returns the wrong number of nodes", check="tree size", expected=n - 1, got=len(tree))
        dists = [tree[i].distance for i in range(len(tree))]
        if method in "sma" and not use_mask:
            harness.check(all(dists[i] <= dists[i + 1] + 1e-9 * (1 + abs(dists[i])) for i in range(len(dists) - 1)),
                          f"Node distances of {method!r} linkage decrease along the tree", check="linkage distances monotone", got=dists, why=WHY)
        k = p.int(1, n)
        ids = tree.cut(k)
        harness.check(len(set(map(int, ids))) == k, "Cutting a tree into k clusters gives a different number of clusters", check="tree cut",
                      expected=k, got=sorted(set(map(int, ids))), why=WHY)
        pairs = Cluster.distancematrix(values, mask=mask, weight=w, transpose=transpose, dist=dist)
        flat = np.array([pairs[j][i] for i in range(n) for j in range(i + 1, n)])
        ordered = np.sort(flat)
        apart = len(flat) < 2 or bool((np.diff(ordered) > 1e-6 * max(1.0, abs(ordered[-1]))).all())  # ties can be joined in any order
        if method in "sma" and apart and np.isfinite(flat).all():
            linkage = scipy.cluster.hierarchy.linkage(flat, {"s": "single", "m": "complete", "a": "average"}[method])
            harness.check(all(close(a, b) for a, b in zip(sorted(dists), sorted(linkage[:, 2]))), f"The node distances of {method!r} linkage differ from SciPy's",
                          check=f"linkage {method} equals SciPy", expected=sorted(linkage[:, 2]), got=sorted(dists), why=WHY)
        order = tree.sort()
        harness.check(sorted(map(int, order)) == list(range(n)), "Tree.sort does not return every item once", check="tree order", expected=n, got=list(map(int, order)), why=WHY)
        top = max(dists)
        tree.scale()
        got = sorted(tree[i].distance for i in range(len(tree)))
        harness.check(top <= 0 or all(close(a, d / top) for a, d in zip(got, sorted(dists))), "Tree.scale does not divide the node distances by the largest one",
                      check="tree scale", expected=[d / top for d in sorted(dists)] if top > 0 else dists, got=got, why=WHY)
        str(tree)
        return
    matrix = Cluster.distancematrix(values, mask=mask, dist=dist, transpose=transpose)
    if routine == "kmedoids":
        k = p.int(1, n)
        harness.code(f"m = Cluster.distancematrix(data, mask=mask, dist={dist!r}, transpose={transpose})", f"print(Cluster.kmedoids(m, nclusters={k}, npass=2))")
        ids, error, nfound = Cluster.kmedoids(matrix, nclusters=k, npass=p.int(1, 3))
        medoids = set(map(int, ids))
        harness.check(all(0 <= m < n for m in medoids) and all(int(ids[m]) == m for m in medoids) and len(medoids) <= k,
                      "kmedoids assigns an item to something that is not a medoid of its own cluster", check="medoids are their own cluster",
                      got=list(map(int, ids)), why=WHY)
        want = sum(float(matrix[max(i, int(m))][min(i, int(m))]) for i, m in enumerate(ids) if i != int(m))
        harness.check(close(error, want), "The error that kmedoids returns is not the sum of the distances of the items to their medoids", check="kmedoids error",
                      expected=want, got=error, why=WHY)
        return
    nx, ny = p.int(1, 3), p.int(1, 3)
    ids, cells = Cluster.somcluster(values, mask=mask, transpose=transpose, nxgrid=nx, nygrid=ny, inittau=0.02, niter=p.int(1, 5), dist=dist)
    harness.check(all(0 <= int(a) < nx and 0 <= int(b) < ny for a, b in ids), "somcluster assigns an item to a cell outside the grid",
                  check="som cells in range", got=np.asarray(ids).tolist())


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(6))
