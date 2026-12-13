#!/usr/bin/env python3
"""Fuzz Boltz's lDDT (``lddt_dist``), which drives its pLDDT confidence targets, against a reference.

lDDT compares the distance matrices of a predicted and a true structure: for every pair of atoms
closer than ``cutoff`` in the true structure, it scores the fraction of the thresholds 0.5, 1, 2 and
4 Å that the distance error stays under. Each input builds a true structure, a prediction (identical,
rigidly moved, noisy or with some atoms displaced), a pair mask and the cutoff, and checks:

1. The global and per-atom scores equal a straightforward reference implementation.
2. A prediction identical to the truth, or a rigid motion of it, scores exactly 1.
3. Scores lie in [0, 1], and renumbering the atoms does not change the global score.
4. The Boltz-1 and Boltz-2 versions agree.
"""

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("boltz"):
    import torch
    from boltz.model.loss import confidence as c1
    from boltz.model.loss import confidencev2 as c2


def reference(dp, dt, mask, cutoff):
    score_pairs = (dt < cutoff) & (mask > 0)
    err = np.abs(dt - dp)
    s = sum((err < t).astype(np.float64) for t in (0.5, 1.0, 2.0, 4.0)) / 4
    total = score_pairs.sum()
    glob = (s * score_pairs).sum() / total if total else None
    per = [(s[i] * score_pairs[i]).sum() / score_pairs[i].sum() if score_pairs[i].any() else None
           for i in range(len(dt))]
    return glob, per, total


def dmat(x):
    return np.linalg.norm(x[:, None] - x[None], axis=-1)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    n = p.int(1, 30)
    spread = p.pick([5.0, 15.0, 40.0, 1.0])
    true = np.array(p.floats(3 * n, -spread, spread)).reshape(n, 3)
    kind = p.pick(["identical", "rigid", "noise", "displace"])
    pred = true.copy()
    if kind == "rigid":
        q, _ = np.linalg.qr(np.array(p.floats(9, -1, 1)).reshape(3, 3) + np.eye(3) * 1e-3)
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        pred = true @ q.T + np.array(p.floats(3, -100, 100))
    elif kind == "noise":
        pred = true + p.pick([0.1, 0.7, 1.5, 3.0, 10.0]) * np.array(p.floats(3 * n, -1, 1)).reshape(n, 3)
    elif kind == "displace":
        for _ in range(p.int(1, 3)):
            pred[p.int(0, n - 1)] += np.array(p.floats(3, -8, 8))
    cutoff = p.pick([15.0, 30.0, p.float(0.1, 50.0)])
    mask = 1.0 - np.eye(n)
    if p.bool():
        keep = np.array([p.int(0, 4) > 0 for _ in range(n)], dtype=float)
        mask = mask * keep[:, None] * keep[None]
    dt, dp = dmat(true).astype(np.float32), dmat(pred).astype(np.float32)
    harness.note("setup", dict(atoms=n, prediction=kind, cutoff=cutoff))
    harness.code(
        f"dp = torch.tensor({np.round(dp, 5).tolist()})",
        f"dt = torch.tensor({np.round(dt, 5).tolist()})",
        f"mask = torch.tensor({mask.tolist()})",
        f"print(lddt_dist(dp, dt, mask, cutoff={cutoff}))",
        f"print(lddt_dist(dp, dt, mask, cutoff={cutoff}, per_atom=True))",
        imports=["import torch", "from boltz.model.loss.confidencev2 import lddt_dist"],
    )
    dpt, dtt, mt = (torch.tensor(a, dtype=torch.float32)[None] for a in (dp, dt, mask))
    g2, tot2 = c2.lddt_dist(dpt, dtt, mt, cutoff=cutoff)
    pa2, has2 = c2.lddt_dist(dpt, dtt, mt, cutoff=cutoff, per_atom=True)
    g1, _ = c1.lddt_dist(dpt, dtt, mt, cutoff=cutoff)
    pa1, _ = c1.lddt_dist(dpt, dtt, mt, cutoff=cutoff, per_atom=True)
    glob, per, total = reference(dp.astype(np.float64), dt.astype(np.float64), mask, cutoff)

    harness.check(int(tot2) == total, "lddt_dist counts the wrong number of scored atom pairs",
                  check="scored pair count", expected=total, got=float(tot2))
    if glob is not None:
        harness.check(abs(float(g2) - glob) <= 1e-4, "lddt_dist returns a different lDDT from the definition",
                      check="global lDDT matches reference", expected=glob, got=float(g2),
                      why="lDDT is the target of Boltz's pLDDT confidence head and a reported quality metric.")
        harness.check(-1e-6 <= float(g2) <= 1 + 1e-6, "lddt_dist returns an lDDT outside [0, 1]",
                      check="lDDT in range", got=float(g2))
    for i, want in enumerate(per):
        if want is None:
            harness.check(float(has2[0, i]) == 0, "lddt_dist marks an atom with no neighbours as scored",
                          check="per-atom mask", got=float(has2[0, i]), priority=harness.MID)
        else:
            harness.check(abs(float(pa2[0, i]) - want) <= 1e-4,
                          "lddt_dist returns a wrong per-atom lDDT", check="per-atom lDDT matches reference",
                          expected=want, got=float(pa2[0, i]))
    if kind in ("identical", "rigid") and total:
        harness.check(float(g2) >= 1 - 1e-4, "lddt_dist scores a perfect (rigidly moved) prediction below 1",
                      check="perfect prediction scores 1", expected=1.0, got=float(g2))
    harness.check(abs(float(g1) - float(g2)) <= 1e-6 and torch.allclose(pa1, pa2),
                  "Boltz-1 and Boltz-2 lddt_dist disagree", check="v1 matches v2", priority=harness.MID,
                  expected=float(g1), got=float(g2))
    perm = np.array(p.floats(n, 0, 1)).argsort()
    gp, _ = c2.lddt_dist(dpt[:, perm][:, :, perm], dtt[:, perm][:, :, perm], mt[:, perm][:, :, perm], cutoff=cutoff)
    harness.check(abs(float(gp) - float(g2)) <= 1e-5, "lddt_dist changes when the atoms are renumbered",
                  check="permutation invariance", expected=float(g2), got=float(gp))


if __name__ == "__main__":
    harness.run(test_one_input)
