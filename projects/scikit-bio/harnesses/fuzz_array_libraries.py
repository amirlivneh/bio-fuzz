#!/usr/bin/env python3
"""Fuzz the scikit-bio functions that also accept arrays of PyTorch, JAX and Dask: the same result as with NumPy.

The documentation of each function lists the supported libraries. The functions are the log-ratio transforms of
``skbio.stats.composition`` (PyTorch, JAX, Dask), and ``mantel``, ``permanova``, ``center_distance_matrix`` and ``pcoa`` with a
distance matrix (PyTorch, JAX). JAX computes with 32 bits by default, so its results are compared less strictly.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    import skbio.stats.composition  # noqa: F401 - the calls are in the source text below
    import skbio.stats.distance  # noqa: F401
    import skbio.stats.ordination  # noqa: F401

warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np"]
LIBRARIES = {
    "torch": ("import torch", "torch.from_numpy({})", "found.numpy()"),
    "jax": ("import jax.numpy as jnp", "jnp.asarray({})", "np.asarray(found)"),
    "dask": ("import dask.array as da", "da.from_array({}, chunks=2)", "found.compute()"),
}
TRANSFORMS = ["ilr", "closure", "clr", "clr_inv", "rclr", "rclr_inv", "ilr_inv", "alr", "alr_inv"]
DISTANCES = {
    "pcoa": "pcoa(DistanceMatrix(d), number_of_dimensions={dims}).samples.to_numpy()", "pcoa eigenvalues": "pcoa(DistanceMatrix(d)).eigvals.to_numpy()",
    "center_distance_matrix": "center_distance_matrix(d)", "mantel": "np.array(mantel(DistanceMatrix(d), DistanceMatrix(d ** 2), method='{method}', permutations=99, seed=1)[:2], dtype=float)",
    "permanova": "permanova(DistanceMatrix(d), groups, permutations=99, seed=1)[['test statistic', 'p-value']].to_numpy(dtype=float)",
}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    transform = p.bool()
    name = p.pick(TRANSFORMS if transform else list(DISTANCES))
    library = p.pick(list(LIBRARIES) if transform else ["torch", "jax"])
    head, convert, back = LIBRARIES[library]
    seed = p.int(0, 9999)
    lines = [f"random = np.random.default_rng({seed})"]
    fraction = False
    if transform:
        shape = tuple(p.int(3, 7) for _ in range(p.int(1, 3)))
        axis = p.int(-1, len(shape) - 1)
        table = "random.random({}) - 0.5" if name.endswith("_inv") else p.pick(["random.random({}) + 0.05", "random.integers(1, 40, {})"])
        lines += [f"table = {table.format(shape)}"]
        if name == "rclr":
            lines += ["table[random.random(table.shape) < 0.3] = 0  # rclr accepts zeros", f"table[(slice(None),) * {axis % len(shape)} + (0,)] = 1"]
        elif name == "rclr_inv":
            lines += [f"table = table - table.mean(axis={axis}, keepdims=True)"]
        option = f", ref_idx={p.int(0, 2)}" if name.startswith("alr") else ""
        imports = [*IMPORTS, head, f"from skbio.stats.composition import {name}"]
        lines += [f"expected = {name}(table, axis={axis}{option})", f"found = {name}({convert.format('table')}, axis={axis}{option})", f"found = {back}"]
    else:
        n = p.int(6, 20)
        dims = p.pick([3, 2, 0.5, 0.9])
        fraction = name == "pcoa" and isinstance(dims, float)
        call = DISTANCES[name].format(dims=dims, method=p.pick(["pearson", "spearman"]))
        imports = [*IMPORTS, head, "from skbio import DistanceMatrix", "from skbio.stats.distance import mantel, permanova", "from skbio.stats.ordination import center_distance_matrix, pcoa"]
        lines += [
            f"points = random.random(({n}, 4))", "d = np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1))", "d = (d + d.T) / 2", f"groups = [str(i % 3) for i in range({n})]",
            f"expected = {call}", f"d = {convert.format('d')}", f"found = np.asarray({call})",
            *(["expected, found = abs(expected), abs(found)  # the sign of an axis is free"] if name == "pcoa" else []),
        ]
    harness.feature("array libraries", name, library, fraction)
    text = "\n".join([*lines, "print(found, 'expected', expected, sep='\\n')"])
    harness.code(*text.split("\n"), imports=imports)
    space = {}
    why = "The documentation lists the library as supported for this function."
    try:
        exec("\n".join([*imports, text]), space)  # noqa: S102 -- source from the lines above
    except (AttributeError, TypeError) as error:
        if "expected" not in space:
            raise
        check = "dask" if library == "dask" else "pcoa by share of variance" if fraction else name
        harness.check(False, f"{name} fails with an array of {library}", check=f"array libraries: {check}", expected="the result of NumPy", got=f"{type(error).__name__}: {error}", why=why, priority=harness.MID)
        return
    found, expected = np.asarray(space["found"], dtype=float), np.asarray(space["expected"], dtype=float)
    limit = 1e-6
    if library == "jax":
        limit = 0.03 if name in ("mantel", "permanova") else 5e-3  # 32-bit numbers, and ties between permutations
    harness.check(
        found.shape == expected.shape and np.allclose(found, expected, rtol=limit, atol=limit, equal_nan=True), f"{name} gives another result with an array of {library}",
        check=f"array libraries: {name}: values", expected=str(expected.ravel()[:6]), got=str(found.ravel()[:6]), why=why, priority=harness.HIGH,
    )


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(2, per=60))
