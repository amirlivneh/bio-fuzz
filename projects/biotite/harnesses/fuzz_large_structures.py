#!/usr/bin/env python3
"""Fuzz Biotite's measurements on structures with thousands of atoms.

Coordinates are 32-bit numbers, so a long sum of them can lose digits. Large complexes, membranes and virus shells have
3,500 to 200,000 atoms. Each function gets one model and a stack of models. Both must give the value of the formula in
64-bit numbers.
"""

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc

IMPORTS = ["import numpy as np", "import biotite.structure as struc"]
# name: (the call for `models`, the formula for the 64-bit model `m` and the 64-bit reference `r`, the allowed relative error)
CALLS = {
    "rmsd": ("struc.rmsd(reference, models)", "np.sqrt(((m - r) ** 2).sum(axis=-1).mean())", 1e-3),
    "gyration_radius": ("struc.gyration_radius(atoms, masses=np.ones(models.shape[-2]))", "np.sqrt(((m - m.mean(axis=0)) ** 2).sum(axis=-1).mean())", 1e-3),
    "mass_center": ("struc.mass_center(atoms, masses=np.ones(models.shape[-2]))", "m.mean(axis=0)", 1e-3),
    "centroid": ("struc.centroid(models)", "m.mean(axis=0)", 1e-3),
    "rmspd": ("struc.rmspd(reference, models)", "np.sqrt(np.mean((pair_distances(m) - pair_distances(r)) ** 2))", 3e-3),
}
PAIRS = ["def pair_distances(x):", "    square = (x ** 2).sum(axis=1)", "    return np.sqrt(np.maximum(square[:, None] + square[None] - 2 * x @ x.T, 0))"]
WHY = "The value looks normal, so a user cannot see that it is wrong."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name = p.pick([*CALLS, "rmspd"])
    n = p.int(3500, 4000) if name == "rmspd" else p.int(20_000, 200_000)
    seed, size, noise, stack = p.int(0, 999), p.pick([60, 150, 300]), p.pick([0.5, 1.0, 3.0]), p.bool()
    call, formula, tolerance = CALLS[name]
    lines = [
        f"rng = np.random.default_rng({seed})",
        f"reference = (rng.random(({n}, 3)) * {size}).astype(np.float32)",
        f"models = (reference + rng.normal(size=(2, {n}, 3)) * {noise}).astype(np.float32)" + ("" if stack else "[0]"),
        *([f"atoms = struc.{'AtomArrayStack(2, ' if stack else 'AtomArray('}{n})", "atoms.coord = models"] if "atoms" in call else []),
        f"result = np.asarray({call})",
        *(PAIRS if name == "rmspd" else []),
        "r = reference.astype(np.float64)",
        f"expected = np.array([{formula} for m in models.astype(np.float64)])" if stack else f"m = models.astype(np.float64)\nexpected = {formula}",
    ]
    harness.feature("large structures", name, stack, size)
    harness.note("function", name)
    harness.code(*lines, "print(result, expected)", imports=IMPORTS)
    space = {"np": np, "struc": struc}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    result, expected = np.asarray(space["result"], dtype=float), np.asarray(space["expected"])
    harness.check(
        result.shape == expected.shape and np.allclose(result, expected, rtol=tolerance, atol=0), f"{name} is wrong for {'a stack of large models' if stack else 'a large model'}",
        check=f"large structures: {name} of {'a stack' if stack else 'one model'}", expected=expected.tolist(), got=result.tolist(), why=WHY, priority=harness.HIGH,
    )


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(CALLS) + 1, per=3))
