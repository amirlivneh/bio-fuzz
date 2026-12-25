#!/usr/bin/env python3
"""Fuzz Biopython's clustering library (``Bio.Cluster``, a C extension) against NumPy.

Each input is a small data matrix with optional missing values and weights, and the settings of
one routine. Checks:

1. ``distancematrix``: Euclidean and city-block distances equal the weighted mean of squared or
   absolute differences over the values both rows have.
2. ``pca``: mean + coordinates x components gives the data back.
3. ``kcluster``: every cluster id is in range and ``clustercentroids`` equals the mean (or median)
   of the members of each cluster.
4. ``treecluster``: a tree of n items has n - 1 nodes, cutting it into k gives k clusters, and the
   node distances of single, complete and average linkage never decrease.
5. ``kmedoids``: every item is assigned to a medoid, and each medoid is assigned to itself.

``somcluster`` and ``clusterdistance`` run with every distance function, for crashes.
"""

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio import Cluster

DISTS = "ebcauxsk"
WHY = "Clusters of genes or samples are read as biology; a wrong distance or centroid changes which items group together."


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
        ids, error, nfound = Cluster.kcluster(values, nclusters=k, mask=mask, weight=w, transpose=transpose, npass=p.int(1, 3), method=method, dist=dist)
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
        Cluster.clusterdistance(values, mask=mask, weight=w, index1=[0], index2=[n - 1], method=p.pick("amsxv"), dist=dist, transpose=transpose)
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
        tree.scale(), tree.sort(), str(tree), tree[0].left, tree[:1]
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
        return
    nx, ny = p.int(1, 3), p.int(1, 3)
    ids, cells = Cluster.somcluster(values, mask=mask, transpose=transpose, nxgrid=nx, nygrid=ny, inittau=0.02, niter=p.int(1, 5), dist=dist)
    harness.check(all(0 <= int(a) < nx and 0 <= int(b) < ny for a, b in ids), "somcluster assigns an item to a cell outside the grid",
                  check="som cells in range", got=np.asarray(ids).tolist())


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(6))
