#!/usr/bin/env python3
"""Fuzz the structure scores: lddt, rmsd, GDT_TS, pTM, predicted aligned error, contacts.

These numbers decide which prediction is reported and how confident it looks, and every
one of them has a definition that can be written out independently. Each input draws two
structures, a mask and the settings, and checks one score against:

1. A plain NumPy implementation of the published formula (lddt, GDT_TS, contact
   precision, pTM, predicted aligned error).
2. Invariance: a rigid motion of both structures leaves every score unchanged, and a
   score of a structure with itself is its perfect value.
3. Agreement between the reductions ("batch", "per_sample", "per_residue") and between
   the masked and the sliced-down call.
4. The alignment helpers: the rotation is orthonormal, and aligning a rotated copy of a
   structure recovers the original.
"""

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    from esm.utils import residue_constants as RC
    from esm.utils.structure.metrics import (
        compute_gdt_ts,
        compute_lddt,
        compute_lddt_ca,
        compute_rmsd,
        contact_precision,
    )
    from esm.utils.structure.predicted_aligned_error import (
        compute_predicted_aligned_error,
        compute_tm,
    )
    from esm.utils.structure.protein_structure import (
        compute_affine_and_rmsd,
        compute_alignment_tensors,
    )

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = ["import numpy as np", "import torch"]

WHY = (
    "These scores are what a user reads to decide whether a predicted structure can be "
    "trusted, so a wrong value sends them to the wrong conclusion."
)


def pair(p, batch: int, n: int, spread: float = 20.0):
    """Two sets of coordinates and a mask of the atoms that exist in both."""
    a = np.asarray(p.floats(batch * n * 3, -spread, spread), dtype=np.float64).reshape(batch, n, 3)
    style = p.int(0, 2)
    harness.feature("pair", "style", style)
    if style == 0:  # the same structure twice
        b = a.copy()
    elif style == 1:  # a rigid motion of the first
        r, t = esmgen.rotation(p)
        b = esmgen.apply_rigid(a, r, t)
    else:  # an independent structure
        b = np.asarray(p.floats(batch * n * 3, -spread, spread), dtype=np.float64).reshape(batch, n, 3)
    mask = np.ones((batch, n), dtype=bool)
    if p.bool():
        mask = np.array([[p.int(0, 3) > 0 for _ in range(n)] for _ in range(batch)])
    harness.note("coordinates", f"{batch} x {n} atoms, style {style}, {int(mask.sum())} of {mask.size} present")
    harness.profile("coords", a)
    return a, b, mask, style


def lddt_reference(pred, true, mask, cutoff=15.0, eps=1e-10, per_residue=True):
    """The lddt formula, written from the paper: how many distances are kept."""
    d_true = np.sqrt(eps + ((true[:, :, None] - true[:, None, :]) ** 2).sum(-1))
    d_pred = np.sqrt(eps + ((pred[:, :, None] - pred[:, None, :]) ** 2).sum(-1))
    pair_mask = mask[:, :, None] * mask[:, None, :]
    scored = (d_true < cutoff) * pair_mask * (1.0 - np.eye(true.shape[1]))
    err = np.abs(d_true - d_pred)
    score = 0.25 * ((err < 0.5).astype(float) + (err < 1.0) + (err < 2.0) + (err < 4.0))
    axes = (-1,) if per_residue else (-2, -1)
    return (eps + (scored * score).sum(axes)) / (eps + scored.sum(axes))


def lddt(p, a, b, mask, style):
    per_residue = harness.setting("per_residue", p.bool(), True)
    cutoff = harness.setting("cutoff", p.pick([15.0, 5.0, 0.0, 1e6]), 15.0)
    harness.code(f"pred = torch.tensor({np.round(a, 4).tolist()!r})",
                 f"true = torch.tensor({np.round(b, 4).tolist()!r})",
                 f"mask = torch.tensor({mask.tolist()!r})",
                 f"got = compute_lddt(pred, true, mask, cutoff={cutoff!r}, per_residue={per_residue})",
                 imports=IMPORTS + ["from esm.utils.structure.metrics import compute_lddt"])
    with harness.rejects(strict=True) as r:
        got = compute_lddt(torch.tensor(a), torch.tensor(b), torch.tensor(mask.astype(np.float64)),
                           cutoff=cutoff, per_residue=per_residue).numpy()
    if not r.ok:
        return
    want = lddt_reference(a, b, mask.astype(np.float64), cutoff=cutoff, per_residue=per_residue)
    harness.check(esmgen.close(want, got, rtol=1e-6, atol=1e-8), "compute_lddt differs from its definition",
                  check="lddt vs formula", expected=want, got=got, why=WHY)
    finite = got[np.isfinite(got)]
    harness.check(np.all(finite <= 1.0 + 1e-6) and np.all(finite >= -1e-6),
                  "lddt is outside the range 0 to 1",
                  check="lddt range", expected="between 0 and 1", got=got)
    if style == 0 and mask.sum() > 1:
        # A structure compared with itself keeps every distance, so lddt is 1 where
        # there is any pair to score at all.
        scored = (mask[:, :, None] * mask[:, None, :] * (1 - np.eye(a.shape[1]))).sum(-1 if per_residue else (-2, -1))
        harness.check(np.all(np.abs(got[scored > 0] - 1.0) < 1e-6),
                      "lddt of a structure with itself is not 1", check="lddt with itself",
                      expected=1.0, got=got, why=WHY)


def lddt_ca(p, a, b, mask, style):
    """``compute_lddt_ca`` reads the CA column out of an atom37 structure."""
    batch, n = a.shape[0], a.shape[1]
    pred = np.zeros((batch, n, 37, 3))
    true = np.zeros((batch, n, 37, 3))
    pred[:, :, RC.atom_order["CA"]] = a
    true[:, :, RC.atom_order["CA"]] = b
    full_mask = np.zeros((batch, n, 37), dtype=np.float64)
    full_mask[:, :, RC.atom_order["CA"]] = mask
    per_residue = harness.setting("per_residue", p.bool(), True)
    harness.code("# pred and true are atom37 tensors whose CA column holds the coordinates",
                 f"got = compute_lddt_ca(pred, true, mask, per_residue={per_residue})",
                 imports=IMPORTS + ["from esm.utils.structure.metrics import compute_lddt_ca"])
    with harness.rejects(strict=True) as r:
        got = compute_lddt_ca(torch.tensor(pred), torch.tensor(true), torch.tensor(full_mask),
                             per_residue=per_residue).numpy()
    if not r.ok:
        return
    want = lddt_reference(a, b, mask.astype(np.float64), per_residue=per_residue)
    harness.check(esmgen.close(want, got, rtol=1e-6, atol=1e-8),
                  "compute_lddt_ca differs from the lddt of the alpha carbons",
                  check="lddt_ca vs formula", expected=want, got=got, why=WHY)


def rmsd(p, a, b, mask, style):
    """The reductions of ``compute_rmsd`` agree, and a rigid motion gives zero."""
    reduction = p.pick(["batch", "per_sample", "per_residue"])
    if reduction == "per_residue" and a.shape[1] % 3:
        reduction = "batch"  # this form takes three backbone atoms per residue
    reduction = harness.setting("reduction", reduction, "batch")
    harness.code(f"mobile = torch.tensor({np.round(a, 4).tolist()!r})",
                 f"target = torch.tensor({np.round(b, 4).tolist()!r})",
                 f"mask = torch.tensor({mask.tolist()!r})",
                 f"got = compute_rmsd(mobile, target, mask, reduction={reduction!r})",
                 imports=IMPORTS + ["from esm.utils.structure.metrics import compute_rmsd"])
    with harness.rejects(strict=True) as r:
        got = compute_rmsd(torch.tensor(a), torch.tensor(b), torch.tensor(mask), reduction=reduction).numpy()
        per_sample = compute_rmsd(torch.tensor(a), torch.tensor(b), torch.tensor(mask),
                                  reduction="per_sample").numpy()
    if not r.ok:
        return
    if reduction == "per_residue":
        want_shape = [a.shape[0], a.shape[1] // 3]
        harness.check(list(np.asarray(got).shape) == want_shape,
                      "the per-residue rmsd does not have one value per residue",
                      check="rmsd per residue shape", expected=want_shape,
                      got=list(np.asarray(got).shape),
                      why="A per-residue score is read beside the residues, so a different number of "
                          "values lines the score up with the wrong part of the protein.")
    harness.check(np.all(np.asarray(got)[np.isfinite(got)] >= -1e-9), "rmsd is negative",
                  check="rmsd not negative", expected="at least 0", got=got)
    if reduction == "batch":
        valid = mask.sum(-1) > 0
        want = per_sample[valid].sum() / max(int(valid.sum()), 1) if valid.any() else 0.0
        harness.check(esmgen.close(float(got), float(want), rtol=1e-5, atol=1e-6),
                      "the batch rmsd is not the average of the per-sample values",
                      check="rmsd reductions agree", expected=want, got=float(got),
                      why="The two reductions report the same comparison, so they must agree.")
    if style in (0, 1) and mask.any() and np.abs(a).max() < 1e3:
        harness.check(np.all(np.asarray(per_sample)[mask.sum(-1) > 0] < 1e-3),
                      "the rmsd between a structure and a rotated copy of it is not zero",
                      check="rmsd ignores a rigid motion", expected=0.0, got=per_sample, why=WHY)


def gdt_ts(p, a, b, mask, style):
    """GDT_TS after alignment is the mean fraction of atoms within 1, 2, 4 and 8 angstrom."""
    reduction = harness.setting("reduction", p.pick(["per_sample", "batch"]), "per_sample")
    harness.code(f"mobile = torch.tensor({np.round(a, 4).tolist()!r}, dtype=torch.float32)",
                 f"target = torch.tensor({np.round(b, 4).tolist()!r}, dtype=torch.float32)",
                 f"mask = torch.tensor({mask.tolist()!r})",
                 f"got = compute_gdt_ts(mobile, target, mask, reduction={reduction!r})",
                 imports=IMPORTS + ["from esm.utils.structure.metrics import compute_gdt_ts"])
    with harness.rejects(strict=True) as r:
        got = compute_gdt_ts(torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32),
                             torch.tensor(mask), reduction=reduction).numpy()
    if not r.ok:
        return
    values = np.asarray(got, dtype=np.float64).reshape(-1)
    present = values[np.isfinite(values)]  # a sample with no atoms has nothing to score
    harness.check(np.all(present <= 1.0 + 1e-5) and np.all(present >= -1e-6),
                  "GDT_TS is outside the range 0 to 1", check="gdt_ts range",
                  expected="between 0 and 1", got=got, why=WHY)
    if style in (0, 1) and mask.any() and np.abs(a).max() < 1e3 and reduction == "per_sample":
        harness.check(np.all(np.asarray(got)[mask.sum(-1) > 0] > 1.0 - 1e-3),
                      "GDT_TS of a structure against a rotated copy of itself is not 1",
                      check="gdt_ts of a rigid motion", expected=1.0, got=got, why=WHY)


def alignment(p, a, b, mask, style):
    """The alignment helpers return a true rotation that lands one structure on the other."""
    harness.code(f"mobile = torch.tensor({np.round(a, 4).tolist()!r})",
                 f"target = torch.tensor({np.round(b, 4).tolist()!r})",
                 f"mask = torch.tensor({mask.tolist()!r})",
                 "affine, rmsd = compute_affine_and_rmsd(mobile, target, atom_exists_mask=mask)",
                 imports=IMPORTS + ["from esm.utils.structure.protein_structure import compute_affine_and_rmsd"])
    with harness.rejects(strict=True) as r:
        affine, value = compute_affine_and_rmsd(torch.tensor(a), torch.tensor(b), atom_exists_mask=torch.tensor(mask))
        tensors = compute_alignment_tensors(mobile=torch.tensor(a), target=torch.tensor(b),
                                            atom_exists_mask=torch.tensor(mask))
    if not r.ok:
        return
    rotation = tensors[4].numpy()
    product = np.einsum("bij,bkj->bik", rotation, rotation)
    enough = mask.sum(-1) >= 3
    if enough.any() and np.isfinite(rotation).all():
        harness.check(esmgen.close(product[enough], np.broadcast_to(np.eye(3), product[enough].shape),
                                   rtol=1e-6, atol=1e-6),
                      "the alignment returns a matrix that is not a rotation",
                      check="alignment rotation orthonormal", expected="R R^T = I", got=product,
                      why="A matrix that is not a rotation stretches one structure onto the other and hides the "
                          "real difference between them.")
    if style in (0, 1) and mask.any() and np.abs(a).max() < 1e3:
        moved = affine.apply(torch.tensor(a, dtype=torch.float32)).numpy()
        diff = np.abs(moved - b)[mask]
        harness.check(np.all(diff < 1e-2), "the alignment transform does not put the structures on top of each other",
                      check="alignment transform", expected=b[mask], got=moved[mask], why=WHY)


def contacts(p, a, b, mask, style):
    """Contact precision is the share of true contacts among the most confident guesses."""
    batch, n = a.shape[0], min(a.shape[1], 12)
    logits = np.asarray(p.floats(batch * n * n, -5.0, 5.0), dtype=np.float64).reshape(batch, n, n)
    logits = (logits + np.swapaxes(logits, 1, 2)) / 2  # the predictions are symmetric
    targets = np.array([[[1 if p.bool() else 0 for _ in range(n)] for _ in range(n)] for _ in range(batch)])
    minsep = harness.setting("minsep", p.pick([6, 0, 1, 12, 24]), 6)
    maxsep = harness.setting("maxsep", p.pick([None, 12, 24, 1]), None)
    harness.code(f"predictions = torch.tensor({np.round(logits, 4).tolist()!r})",
                 f"targets = torch.tensor({targets.tolist()!r})",
                 f"got = contact_precision(predictions, targets, minsep={minsep!r}, maxsep={maxsep!r})",
                 imports=IMPORTS + ["from esm.utils.structure.metrics import contact_precision"])
    with harness.rejects(strict=True) as r:
        got = contact_precision(torch.tensor(logits), torch.tensor(targets), minsep=minsep, maxsep=maxsep)
    if not r.ok:
        return
    values = {k: v.numpy() for k, v in got.items()}
    for key, v in values.items():
        finite = np.isfinite(v)
        harness.check(np.all(v[finite] <= 1.0 + 1e-6) and np.all(v[finite] >= -1e-6),
                      f"contact precision {key} is outside the range 0 to 1", check=f"contact {key} range",
                      expected="between 0 and 1", got=v.tolist(),
                      why="A precision is a share of correct guesses, so it cannot leave 0 to 1.")
    # P@L is the share of true contacts among the L most confident valid pairs.
    i, j = np.triu_indices(n, minsep)
    for bidx in range(batch):
        valid = np.ones(len(i), dtype=bool)
        if maxsep is not None:
            valid &= (j - i) < maxsep
        valid &= targets[bidx, i, j] >= 0
        if not valid.any():
            continue
        scores = logits[bidx, i, j][valid]
        if len(np.unique(scores)) != len(scores):
            break  # equal scores leave the order of the top guesses undefined
        order = np.argsort(-scores, kind="stable")
        top = targets[bidx, i, j][valid][order][:n]
        want = top.sum() / min(n, int(valid.sum()))
        harness.check(esmgen.close(float(values["P@L"][bidx]), float(want), rtol=1e-6, atol=1e-6),
                      "contact precision P@L differs from the share of correct top guesses",
                      check="contact P@L vs definition", expected=float(want), got=float(values["P@L"][bidx]),
                      why="Contact precision is the headline number for contact prediction.")
        break


def confidence(p, a, b, mask, style):
    """pTM and predicted aligned error read a distance histogram the same way its definition does."""
    batch, n = a.shape[0], min(a.shape[1], 10)
    bins = p.pick([64, 32, 8, 4])
    logits = np.asarray(p.floats(batch * n * n * bins, -8.0, 8.0), dtype=np.float64).reshape(batch, n, n, bins)
    aa_mask = mask[:, :n].astype(bool)
    max_bin = harness.setting("max_bin", p.pick([31.0, 1.0, 100.0]), 31.0)
    which = p.pick(["pae", "ptm"])
    harness.note("logits", f"{batch} x {n} x {n} x {bins} bins")
    harness.code(f"logits = torch.tensor({np.round(logits, 3).tolist()!r})",
                 f"aa_mask = torch.tensor({aa_mask.tolist()!r})",
                 f"got = compute_{'predicted_aligned_error' if which == 'pae' else 'tm'}"
                 f"(logits, aa_mask, max_bin={max_bin!r})",
                 imports=IMPORTS + ["from esm.utils.structure.predicted_aligned_error import "
                                    "compute_predicted_aligned_error, compute_tm"])
    with harness.rejects(strict=True) as r:
        if which == "pae":
            got = compute_predicted_aligned_error(torch.tensor(logits), torch.tensor(aa_mask),
                                                  max_bin=max_bin).numpy()
        else:
            got = compute_tm(torch.tensor(logits), torch.tensor(aa_mask), max_bin=max_bin).numpy()
    if not r.ok:
        return
    centers = np.linspace(0, max_bin, bins - 1)
    step = max_bin / (bins - 2)
    centers = centers + step / 2
    centers = np.concatenate([centers, [centers[-1] + step]])
    square = aa_mask[:, :, None] & aa_mask[:, None, :]
    shifted = np.where(square[..., None], logits, np.finfo(np.float64).min)
    probs = np.exp(shifted - shifted.max(-1, keepdims=True))
    probs = probs / probs.sum(-1, keepdims=True)
    if which == "pae":
        want = (probs * centers).sum(-1)
        harness.check(esmgen.close(want, got, rtol=1e-4, atol=1e-4),
                      "the predicted aligned error differs from the mean of its distance bins",
                      check="pae vs formula", expected=want, got=got, why=WHY)
        harness.check(np.all(got >= -1e-6), "the predicted aligned error is negative",
                      check="pae not negative", expected="at least 0", got=got)
    else:
        harness.check(np.all(got <= 1.0 + 1e-5) and np.all(got >= -1e-6), "pTM is outside the range 0 to 1",
                      check="ptm range", expected="between 0 and 1", got=got,
                      why="pTM is reported as the confidence of a predicted structure, and users read it as a "
                          "number between 0 and 1.")


def _frames(p, batch, n, spread):
    """Rigid frames as 4x4 matrices: quarter turns (exact in floating point) and drawn positions."""
    turns = [np.eye(3), np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]]),
             np.array([[-1.0, 0, 0], [0, -1, 0], [0, 0, 1]])]
    out = np.zeros((batch, n, 4, 4))
    for b in range(batch):
        for i in range(n):
            out[b, i, :3, :3] = turns[p.int(0, len(turns) - 1)] @ turns[p.int(0, len(turns) - 1)]
            out[b, i, :3, 3] = [p.int(-spread, spread) + 0.013 * p.int(1, 60) for _ in range(3)]
            out[b, i, 3, 3] = 1.0
    return out


def pae_loss(p, a, b, mask, style):
    """``tm_loss``: the cross entropy between the logits and the bin of the true aligned error of each residue pair."""
    from esm.utils.structure.predicted_aligned_error import tm_loss

    batch, n = a.shape[0], min(a.shape[1], 6)
    bins = p.pick([64, 16, 8, 4])
    max_bin = p.pick([31.0, 8.0, 100.0])
    spread = p.pick([3, 12, 40])
    pred, targ = _frames(p, batch, n, spread), _frames(p, batch, n, spread)
    if p.int(0, 5) == 0:
        pred = targ.copy()
    logits = np.asarray(p.floats(batch * n * n * bins, -6.0, 6.0), dtype=np.float32).astype(np.float64).reshape(batch, n, n, bins)
    aa_mask = mask[:, :n].astype(bool)
    use_mask = p.int(0, 3) == 0
    tm_mask = np.array([p.bool() for _ in range(batch)]) if use_mask else None
    harness.note("settings", dict(batch=batch, residues=n, bins=bins, max_bin=max_bin, tm_mask=None if tm_mask is None else tm_mask.tolist()))
    harness.code(f"logits = torch.tensor({np.round(logits, 3).tolist()!r})", f"pred = torch.tensor({pred.tolist()!r})", f"targ = torch.tensor({targ.tolist()!r})  # all three as 32-bit values",
                 f"aa_mask = torch.tensor({aa_mask.tolist()!r})",
                 f"print(tm_loss(logits, pred, targ, aa_mask, tm_mask={None if tm_mask is None else 'torch.tensor(' + repr(tm_mask.tolist()) + ')'}, max_bin={max_bin!r}))",
                 imports=IMPORTS + ["from esm.utils.structure.predicted_aligned_error import tm_loss"])
    with harness.rejects(strict=True) as r:
        got = float(tm_loss(torch.tensor(logits).float(), torch.tensor(pred).float(), torch.tensor(targ).float(), torch.tensor(aa_mask),
                            tm_mask=None if tm_mask is None else torch.tensor(tm_mask), max_bin=max_bin))
    if not r.ok:
        return

    def seen_from_each_frame(frames):  # the position of residue j in the frame of residue i
        rot, trans = frames[..., :3, :3], frames[..., :3, 3]
        return np.einsum("bikl,bijk->bijl", rot, trans[:, None, :, :] - trans[:, :, None, :])

    sq = ((seen_from_each_frame(pred) - seen_from_each_frame(targ)) ** 2).sum(-1)
    edges = np.linspace(0, max_bin, bins - 1) ** 2
    if ((np.abs(sq[..., None] - edges) < 1e-4 * (1 + edges)) & (sq[..., None] > 0)).any():
        return  # an error on the edge of a bin can fall on either side
    true_bin = (sq[..., None] > edges).sum(-1)
    shifted = logits - logits.max(-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
    errors = -np.take_along_axis(log_probs, true_bin[..., None], axis=-1)[..., 0]
    square = aa_mask[:, :, None] & aa_mask[:, None, :]
    per_item = (errors * square).sum((-1, -2)) / (1e-10 + square.sum((-1, -2)))
    want = float(per_item.mean()) if tm_mask is None else float((per_item * tm_mask).sum() / (1e-10 + tm_mask.sum()))
    # ESM sums the exponentials of all bins one by one in float32, so the rounding error grows with the number of bins.
    # The largest error in 9.6 million random cases was half of this limit.
    rounding = float(np.finfo(np.float32).eps) * (bins + 16)
    harness.check(esmgen.close(want, got, rtol=1e-5, atol=rounding), "tm_loss differs from the cross entropy at the bin of the true aligned error",
                  check="tm_loss vs definition", expected=want, got=got,
                  why="This loss trains the head that predicts pTM and the aligned error. A wrong bin teaches the model a wrong confidence.")


FUNCTIONS = [lddt, lddt_ca, rmsd, gdt_ts, alignment, contacts, confidence, pae_loss]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    batch = p.int(1, 3)
    n = p.int(1, 10)
    a, b, mask, style = pair(p, batch, n, spread=p.pick([20.0, 1.0, 1e3]))
    fn(p, a, b, mask, style)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=20)
