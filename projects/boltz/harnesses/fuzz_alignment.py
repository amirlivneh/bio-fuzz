#!/usr/bin/env python3
"""Fuzz Boltz's weighted rigid alignment (Kabsch) and the RMSD built on it.

``weighted_rigid_align`` superimposes ground-truth atoms onto predicted atoms; Boltz uses it in the
diffusion loss and to report RMSD. Each input builds a point cloud (random, planar, collinear, tiny,
huge or near-duplicate), a predicted copy that is the cloud under a random rotation (sometimes a
reflection) and translation plus optional noise, per-atom weights, a resolved-atom mask and the
batch size, and checks:

1. The aligned coordinates are a rigid motion of the ground truth: all pairwise distances kept, and
   no reflection.
2. The fit is optimal: its weighted RMSD to the prediction equals the minimum from a float64 NumPy
   weighted Kabsch.
3. When the prediction is an exact rigid motion of the truth, alignment recovers it (RMSD about 0).
4. The v1 (Boltz-1) and v2 (Boltz-2) implementations agree, and a batch gives the same result as
   each item alone.
5. ``weighted_minimum_rmsd_single`` equals the NumPy RMSD with Boltz's per-molecule-type weights.
"""

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("boltz"):
    import torch
    from boltz.data import const
    from boltz.model.loss import diffusion as v1
    from boltz.model.loss import diffusionv2 as v2
    from boltz.model.loss.validation import weighted_minimum_rmsd_single

import contextlib  # noqa: E402
import io  # noqa: E402


def kabsch(true, pred, w):
    """Float64 weighted Kabsch: proper rotation R, translation t minimizing sum w |R true + t - pred|^2."""
    w = w / w.sum()
    ct, cp = (w[:, None] * true).sum(0), (w[:, None] * pred).sum(0)
    h = ((true - ct) * w[:, None]).T @ (pred - cp)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    return (true - ct) @ r.T + cp


def wrmsd(a, b, w):
    return float(np.sqrt((w * ((a - b) ** 2).sum(-1)).sum() / w.sum()))


def rotation(p):
    q = np.array(p.floats(4, -1, 1), dtype=np.float64)
    if np.linalg.norm(q) < 1e-3:
        q = np.array([1.0, 0, 0, 0])
    a, b, c, d = q / np.linalg.norm(q)
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def cloud(p, n):
    scale = p.pick([1.0, 10.0, 100.0, 0.01, 1000.0])
    x = np.array(p.floats(3 * n, -1, 1), dtype=np.float64).reshape(n, 3) * scale
    shape = p.pick(["random", "random", "planar", "collinear", "duplicates"])
    if shape == "planar":
        x[:, 2] = 0
    elif shape == "collinear":
        x = np.outer(x[:, 0], [1.0, 2.0, -0.5])
    elif shape == "duplicates":
        x[n // 2:] = x[: n - n // 2][: n - n // 2] if n > 1 else x
    return x + np.array(p.floats(3, -50, 50)), shape, scale


def run_align(mod, true, pred, w, m):
    with contextlib.redirect_stdout(io.StringIO()):  # Boltz prints warnings for degenerate clouds
        return mod.weighted_rigid_align(true, pred, w, m)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    n = p.int(1, 24)
    batch = p.int(1, 3)
    noise = p.pick([0.0, 0.0, 0.01, 0.5, 3.0])
    reflect = p.int(0, 5) == 0
    trues, preds, ws, ms = [], [], [], []
    shapes = []
    for _ in range(batch):
        x, shape, scale = cloud(p, n)
        r = rotation(p)
        if reflect:
            r = r @ np.diag([1, 1, -1])
        y = x @ r.T + np.array(p.floats(3, -100, 100)) + noise * np.array(p.floats(3 * n, -1, 1)).reshape(n, 3)
        w = np.array(p.floats(n, 0, 10)) if p.bool() else np.ones(n)
        m = np.array([p.int(0, 4) > 0 for _ in range(n)]) if p.bool() else np.ones(n, bool)
        trues.append(x), preds.append(y), ws.append(w), ms.append(m), shapes.append((shape, scale))
    T, P, W, M = (np.stack(a) for a in (trues, preds, ws, ms))
    if (W * M).sum(-1).min() <= 1e-6:
        return  # nothing to align on: undefined
    harness.note("setup", dict(atoms=n, batch=batch, clouds=shapes, noise=noise, reflection=reflect))
    harness.note("weights x mask", np.round(W * M, 3).tolist())
    harness.code(
        f"true = torch.tensor({np.round(T, 6).tolist()}, dtype=torch.float32)",
        f"pred = torch.tensor({np.round(P, 6).tolist()}, dtype=torch.float32)",
        f"w = torch.tensor({np.round(W, 6).tolist()}, dtype=torch.float32)",
        f"mask = torch.tensor({M.astype(int).tolist()}, dtype=torch.float32)",
        "aligned = weighted_rigid_align(true, pred, w, mask)",
        "print(aligned)",
        imports=["import torch", "from boltz.model.loss.diffusionv2 import weighted_rigid_align"],
    )
    # Use the float32-rounded inputs for the references, as Boltz sees them.
    T, P, W = (np.asarray(a, np.float32).astype(np.float64) for a in (T, P, W))
    tt, pt, wt, mt = (torch.tensor(a, dtype=torch.float32) for a in (T, P, W, M.astype(np.float32)))

    out2 = run_align(v2, tt, pt, wt, mt).double().numpy()
    out1 = run_align(v1, tt, pt, wt, mt).double().numpy()
    span = max(np.abs(T).max(), np.abs(P).max(), 1.0)
    tol = 2e-3 * span

    for b in range(batch):
        wm = W[b] * M[b]
        got, x, y = out2[b], T[b], P[b]
        harness.check(np.isfinite(got).all(), "weighted_rigid_align returns NaN or infinite coordinates",
                      check="finite alignment", got=got)
        d_got = np.linalg.norm(got[:, None] - got[None], axis=-1)
        d_true = np.linalg.norm(x[:, None] - x[None], axis=-1)
        harness.check(
            np.abs(d_got - d_true).max() <= tol,
            "weighted_rigid_align distorts the structure: the aligned ground truth is not a rigid motion of the input",
            check="alignment is rigid", expected=d_true, got=d_got,
            why="Alignment must only rotate and translate; a distorted structure gives wrong RMSDs and wrong "
                "diffusion-loss targets.")
        c = got - got.mean(0)
        x0 = x - x.mean(0)
        if np.linalg.matrix_rank(x0, tol=1e-3 * span) == 3:
            r, *_ = np.linalg.lstsq(x0, c, rcond=None)
            harness.check(np.linalg.det(r) > 0, "weighted_rigid_align mirrors the structure (improper rotation)",
                          check="no reflection", got=float(np.linalg.det(r)))
        ref = kabsch(x, y, wm + 0.0)
        best, have = wrmsd(ref, y, wm), wrmsd(got, y, wm)
        harness.check(
            have <= best + tol,
            "weighted_rigid_align returns a superposition that is worse than the optimal one",
            check="alignment is optimal", expected=f"weighted RMSD {best:.6g}", got=f"weighted RMSD {have:.6g}",
            why="The RMSD Boltz reports and the loss it trains on assume the optimal superposition; a worse one "
                "overstates the error of good predictions.")
        if noise == 0 and not reflect:
            harness.check(have <= tol, "weighted_rigid_align fails to recover an exact rotation and translation",
                          check="exact rigid recovery", expected=0.0, got=have)
        harness.check(np.abs(out1[b] - got).max() <= tol,
                      "Boltz-1 and Boltz-2 weighted_rigid_align disagree on the same input", priority=harness.MID,
                      check="v1 matches v2", expected=out1[b], got=got)
        if batch > 1:
            alone = run_align(v2, tt[b:b + 1], pt[b:b + 1], wt[b:b + 1], mt[b:b + 1]).double().numpy()[0]
            harness.check(np.abs(alone - got).max() <= tol,
                          "weighted_rigid_align gives a different result for a structure depending on the rest of the batch",
                          check="batch independence", expected=alone, got=got)

    # weighted_minimum_rmsd_single with per-atom molecule types.
    types = [const.chain_type_ids[k] for k in ("PROTEIN", "DNA", "RNA", "NONPOLYMER")]
    mol = np.array([[p.pick(types) for _ in range(n)] for _ in range(batch)])
    a2t = torch.eye(n).expand(batch, n, n).clone()
    nw, lw = p.pick([5.0, 0.0, 1.0]), p.pick([10.0, 0.0, 2.0])
    with contextlib.redirect_stdout(io.StringIO()):
        rmsd, _, _ = weighted_minimum_rmsd_single(pt, tt, mt, a2t, torch.tensor(mol), nucleotide_weight=nw,
                                                  ligand_weight=lw)
    for b in range(batch):
        aw = 1 + nw * np.isin(mol[b], [const.chain_type_ids["DNA"], const.chain_type_ids["RNA"]]) \
            + lw * (mol[b] == const.chain_type_ids["NONPOLYMER"])
        wm = aw * M[b]
        want = wrmsd(kabsch(T[b], P[b], wm), P[b], wm)
        harness.check(abs(float(rmsd[b]) - want) <= tol,
                      "weighted_minimum_rmsd_single reports an RMSD that differs from the optimal weighted RMSD",
                      check="RMSD matches reference", expected=want, got=float(rmsd[b]))


if __name__ == "__main__":
    harness.run(test_one_input)
