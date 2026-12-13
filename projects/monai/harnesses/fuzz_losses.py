#!/usr/bin/env python3
"""Fuzz MONAI's segmentation losses against their documented formulas and against each other.

Each input builds logits and labels (one-hot or class-index labels, 1D to 3D, with empty classes),
and picks a loss and its settings: ``sigmoid``/``softmax``, ``to_onehot_y``, ``include_background``,
``squared_pred``, ``jaccard``, ``batch``, ``reduction``, smoothing terms, Tversky alpha/beta, focal
gamma. Checks:

1. DiceLoss, TverskyLoss (any alpha and beta), FocalLoss (sigmoid and softmax, with and without
   the background channel, scalar alpha) and GeneralizedDiceLoss match NumPy implementations of the
   formulas in their docstrings and papers.
2. TverskyLoss with alpha = beta = 0.5 equals DiceLoss (no smoothing), as the definitions imply.
3. ``reduction="mean"`` and ``"sum"`` equal the mean and sum of ``reduction="none"``.
4. The loss and its gradient are finite, and a perfect prediction scores (close to) zero.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai.losses import DiceLoss, FocalLoss, GeneralizedDiceLoss, TverskyLoss

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def ref_dice_loss(logits, target, *, sigmoid, softmax, include_background, squared_pred, jaccard, batch,
                  smooth_nr, smooth_dr):
    x = logits.astype(np.float64)
    if sigmoid:
        x = 1 / (1 + np.exp(-x))
    if softmax:
        e = np.exp(x - x.max(axis=1, keepdims=True))
        x = e / e.sum(axis=1, keepdims=True)
    g = target.astype(np.float64)
    if not include_background and x.shape[1] > 1:
        x, g = x[:, 1:], g[:, 1:]
    axes = tuple(range(2, x.ndim))
    if batch:
        axes = (0,) + axes
    inter = (x * g).sum(axes)
    if squared_pred:
        go, po = (g ** 2).sum(axes), (x ** 2).sum(axes)
    else:
        go, po = g.sum(axes), x.sum(axes)
    denom = go + po
    if jaccard:
        denom = 2.0 * (denom - inter)
    return 1.0 - (2.0 * inter + smooth_nr) / (denom + smooth_dr)


def _probs(logits, sigmoid, softmax):
    x = logits.astype(np.float64)
    if sigmoid:
        x = 1 / (1 + np.exp(-x))
    if softmax:
        e = np.exp(x - x.max(axis=1, keepdims=True))
        x = e / e.sum(axis=1, keepdims=True)
    return x


def ref_tversky_loss(logits, target, *, sigmoid, softmax, include_background, alpha, beta, batch, smooth_nr,
                     smooth_dr):
    """1 - (TP + s_nr) / (TP + alpha FP + beta FN + s_dr), per (batch, class), as in Salehi et al. 2017."""
    x, g = _probs(logits, sigmoid, softmax), target.astype(np.float64)
    if not include_background and x.shape[1] > 1:
        x, g = x[:, 1:], g[:, 1:]
    axes = tuple(range(2, x.ndim))
    if batch:
        axes = (0,) + axes
    tp, fp, fn = (x * g).sum(axes), (x * (1 - g)).sum(axes), ((1 - x) * g).sum(axes)
    return 1.0 - (tp + smooth_nr) / (tp + alpha * fp + beta * fn + smooth_dr)


def ref_focal_loss(logits, target, *, use_softmax, include_background, gamma, alpha):
    """Element-wise focal loss -alpha_t (1 - p_t)^gamma log(p_t) (Lin et al. 2017).

    With softmax, p is the softmax over *all* classes, as the docstring defines it
    (p_i = exp(s_i) / sum_j exp(s_j)); dropping the background channel only removes its loss term.
    """
    x, t = logits.astype(np.float64), target.astype(np.float64)
    if use_softmax:
        logp = x - x.max(axis=1, keepdims=True)
        logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
        loss = -((1 - np.exp(logp)) ** gamma) * logp * t
        if alpha is not None and include_background:  # scalar alpha is documented as ignored otherwise
            fac = np.array([1 - alpha] + [alpha] * (x.shape[1] - 1)).reshape([1, -1] + [1] * (x.ndim - 2))
            loss = fac * loss
    else:
        logp, log1mp = -np.logaddexp(0, -x), -np.logaddexp(0, x)
        ce = -(t * logp + (1 - t) * log1mp)
        pt = t * np.exp(logp) + (1 - t) * np.exp(log1mp)
        loss = (1 - pt) ** gamma * ce
        if alpha is not None:
            loss = (alpha * t + (1 - alpha) * (1 - t)) * loss
    if not include_background and x.shape[1] > 1:
        loss = loss[:, 1:]
    return loss


def ref_generalized_dice_loss(logits, target, *, sigmoid, softmax, include_background, w_type):
    """Sudre et al. 2017, per batch item, weights 1/|G| or 1/|G|^2 per class.

    A class absent from the ground truth has an infinite weight; it is replaced by the largest finite
    weight, or by 1 when no class is present (the convention of MONAI's compute_generalized_dice), so
    a prediction of foreground where there is none is still penalized.
    """
    x, g = _probs(logits, sigmoid, softmax), target.astype(np.float64)
    if not include_background and x.shape[1] > 1:
        x, g = x[:, 1:], g[:, 1:]
    axes = tuple(range(2, x.ndim))
    tp, gs, ps = (x * g).sum(axes), g.sum(axes), x.sum(axes)
    with np.errstate(divide="ignore"):
        w = {"square": 1 / gs ** 2, "simple": 1 / gs, "uniform": np.ones_like(gs)}[w_type]
    for row in w:
        inf = np.isinf(row)
        if inf.any():
            finite = row[~inf]
            row[inf] = finite.max() if finite.size and finite.max() > 0 else 1.0
    return 1.0 - (2 * (tp * w).sum(1) + 1e-5) / (((gs + ps) * w).sum(1) + 1e-5)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    nd = p.pick([1, 2, 3])
    b = p.int(1, 3)
    c = p.int(1, 4)
    shape = [p.int(1, 6) for _ in range(nd)]
    n = b * c * int(np.prod(shape))
    logits = p.floats(n, -20.0, 20.0).reshape([b, c, *shape]).astype(np.float32)
    labels = np.array([p.int(0, c - 1) for _ in range(b * int(np.prod(shape)))]).reshape([b, 1, *shape])
    onehot = np.eye(c, dtype=np.float32)[labels[:, 0]].transpose(0, nd + 1, *range(1, nd + 1))
    to_onehot_y = p.bool() and c > 1
    act = p.pick(["sigmoid", "softmax", "none"])
    if act == "softmax" and c == 1:
        act = "sigmoid"
    if act == "none":  # probabilities in [0, 1] given directly
        logits = 1 / (1 + np.exp(-logits.astype(np.float64)))
        logits = logits.astype(np.float32)
    kw = dict(include_background=p.bool(), to_onehot_y=to_onehot_y, sigmoid=act == "sigmoid", softmax=act == "softmax")
    which = p.pick(["dice", "tversky", "reduction", "perfect", "generalized", "focal"])
    target = labels.astype(np.float32) if to_onehot_y else onehot

    harness.note("input", f"shape {logits.shape}, " + ("probabilities" if act == "none" else f"logits ({act})"))
    harness.note("target", f"{'class indices' if to_onehot_y else 'one-hot'}, shape {target.shape}")
    harness.code(
        f"input = torch.tensor({logits.tolist()}, requires_grad=True)",
        f"target = torch.tensor({target.tolist()})",
        imports=["import torch"],
    )
    inp = torch.tensor(logits, requires_grad=True)
    tgt = torch.from_numpy(target)

    if which in ("dice", "perfect"):
        extra = dict(squared_pred=p.bool(), jaccard=p.bool(), batch=p.bool(),
                     smooth_nr=p.pick([1e-5, 0.0, 1.0]), smooth_dr=p.pick([1e-5, 1.0]))
        if which == "perfect":  # input is (almost) exactly the one-hot target
            kw.update(sigmoid=False, softmax=False)
            logits = onehot.copy()
            inp = torch.tensor(logits, requires_grad=True)
        call = "DiceLoss(" + ", ".join(f"{k}={v!r}" for k, v in {**kw, **extra}.items()) + ", reduction='none')"
        harness.note("loss", call)
        harness.code(f"print({call}(input, target))", imports=["from monai.losses import DiceLoss"])
        loss = DiceLoss(**kw, **extra, reduction="none")(inp, tgt)
        got = loss.detach().numpy().reshape(-1)
        want = ref_dice_loss(logits, onehot, sigmoid=kw["sigmoid"], softmax=kw["softmax"],
                             include_background=kw["include_background"], **extra).reshape(-1)
        harness.check(got.shape == want.shape and np.allclose(got, want, rtol=1e-4, atol=1e-5),
                      "DiceLoss disagrees with the formula in its documentation", check="dice loss formula",
                      expected=want, got=got,
                      why="The loss defines what the network is trained to do; a wrong loss trains a wrong model "
                          "without any error.")
        if which == "perfect" and extra["smooth_nr"] == extra["smooth_dr"] and not extra["jaccard"]:
            harness.check(np.all(got <= 1e-4), "DiceLoss is not zero for a perfect prediction", check="perfect prediction",
                          expected=0.0, got=got)
        loss.sum().backward()
        harness.check(torch.isfinite(inp.grad).all(), "DiceLoss has a NaN or inf gradient", check="finite gradient",
                      got=inp.grad, why="One non-finite gradient corrupts all weights at the next optimizer step.")
        return

    if which == "tversky":
        extra = dict(batch=p.bool())
        alpha, beta = p.pick([(0.5, 0.5), (0.3, 0.7), (0.7, 0.3), (1.0, 0.0), (0.0, 1.0), (p.float(0, 1), p.float(0, 1))])
        if (alpha, beta) != (0.5, 0.5):
            smooth = p.pick([1e-5, 0.0, 1.0])
            tkw = dict(alpha=alpha, beta=beta, smooth_nr=smooth, smooth_dr=max(smooth, 1e-5))
            call = "TverskyLoss(" + ", ".join(f"{k}={v!r}" for k, v in {**kw, **extra, **tkw}.items()) + ", reduction='none')"
            harness.note("loss", call)
            harness.code(f"print({call}(input, target))", imports=["from monai.losses import TverskyLoss"])
            got = TverskyLoss(**kw, **extra, **tkw, reduction="none")(inp, tgt).detach().numpy().reshape(-1)
            want = ref_tversky_loss(logits, onehot, sigmoid=kw["sigmoid"], softmax=kw["softmax"],
                                    include_background=kw["include_background"], batch=extra["batch"],
                                    **tkw).reshape(-1)
            harness.check(got.shape == want.shape and np.allclose(got, want, rtol=1e-4, atol=1e-5),
                          "TverskyLoss disagrees with the Tversky index formula", check="tversky loss formula",
                          expected=want, got=got,
                          why="alpha weighs false positives and beta false negatives; mixing them up trains a model "
                              "biased the wrong way (e.g. towards missing small lesions).")
            return
        d = DiceLoss(**kw, **extra, smooth_nr=0.0, smooth_dr=1e-12, reduction="none")(inp, tgt).detach().numpy()
        t = TverskyLoss(**kw, **extra, alpha=0.5, beta=0.5, smooth_nr=0.0, smooth_dr=1e-12,
                        reduction="none")(inp, tgt).detach().numpy()
        call = "TverskyLoss(" + ", ".join(f"{k}={v!r}" for k, v in {**kw, **extra}.items()) + ", alpha=0.5, beta=0.5)"
        harness.note("loss", call + " vs DiceLoss with the same settings (no smoothing)")
        harness.code(f"print({call}(input, target), DiceLoss({', '.join(f'{k}={v!r}' for k, v in {**kw, **extra}.items())})(input, target))",
                     imports=["from monai.losses import DiceLoss, TverskyLoss"])
        d, t = d.reshape(-1), t.reshape(-1)  # reduction="none" keeps singleton spatial dims in DiceLoss only
        harness.check(d.shape == t.shape and np.allclose(d, t, rtol=1e-4, atol=1e-5),
                      "TverskyLoss with alpha = beta = 0.5 differs from DiceLoss", check="tversky(0.5, 0.5) == dice",
                      expected=d, got=t, why="Tversky with alpha = beta = 0.5 is the Dice loss by definition.")
        return

    cls = {"reduction": DiceLoss, "generalized": GeneralizedDiceLoss, "focal": FocalLoss}[which]
    if cls is FocalLoss:
        kw = dict(include_background=kw["include_background"], to_onehot_y=to_onehot_y,
                  use_softmax=act == "softmax", gamma=p.pick([0.0, 1.0, 2.0, 5.0]))
        kw["alpha"] = p.pick([None, 0.25, 0.5, 0.75])
    if cls is GeneralizedDiceLoss:
        kw["w_type"] = p.pick(["square", "simple", "uniform"])
    harness.note("loss", f"{cls.__name__}({', '.join(f'{k}={v!r}' for k, v in kw.items())})")
    harness.code(f"loss = {cls.__name__}({', '.join(f'{k}={v!r}' for k, v in kw.items())}, reduction='none')(input, target)",
                 imports=[f"from monai.losses import {cls.__name__}"])
    none = cls(**kw, reduction="none")(inp, tgt)
    mean = cls(**kw, reduction="mean")(inp, tgt)
    total = cls(**kw, reduction="sum")(inp, tgt)
    harness.check(torch.isfinite(none).all(), f"{cls.__name__} returns NaN or inf", check="finite loss", got=none,
                  why="A non-finite loss stops training or silently corrupts the weights.")
    if cls is FocalLoss:
        want = ref_focal_loss(logits, onehot, use_softmax=kw["use_softmax"], include_background=kw["include_background"],
                              gamma=kw["gamma"], alpha=kw["alpha"])
        got = none.detach().double().numpy()
        mode = ("softmax" if kw["use_softmax"] else "sigmoid") + ("" if kw["include_background"] or onehot.shape[1] == 1
                                                                  else ", no background")
        harness.check(got.shape == want.shape and np.allclose(got, want, rtol=1e-3, atol=1e-5),
                      f"FocalLoss ({mode}) disagrees with the focal loss formula", check=f"focal loss formula ({mode})",
                      expected=want, got=got,
                      why="The loss defines what the network learns. A wrong focal loss (e.g. a softmax taken without "
                          "the background class, which makes the loss 0 with zero gradient for two classes) trains "
                          "a wrong model without any error.")
    if cls is GeneralizedDiceLoss:
        want = ref_generalized_dice_loss(logits, onehot, sigmoid=kw["sigmoid"], softmax=kw["softmax"],
                                         include_background=kw["include_background"], w_type=kw["w_type"])
        got = none.detach().double().numpy().reshape(-1)
        empty = onehot[:, (0 if kw["include_background"] or onehot.shape[1] == 1 else 1):].reshape(onehot.shape[0], -1).sum(1) == 0
        harness.check(got.shape == want.shape and np.allclose(got, want, rtol=1e-3, atol=1e-4),
                      "GeneralizedDiceLoss " + ("scores a perfect 0 when the ground truth is empty, whatever the "
                                                "prediction" if (empty & (got < 1e-4) & (want > 1e-3)).any()
                                                else "disagrees with the generalized Dice formula"),
                      check="generalized dice loss formula" + (" (empty ground truth)" if empty.any() else ""),
                      expected=want, got=got,
                      why="Images with no foreground (healthy scans) are common. A loss of 0 with zero gradient there "
                          "means the model is never taught not to predict foreground on them.")
    # FocalLoss's "sum" averages over spatial dims for backward compatibility (see its source), so only
    # its "mean" is compared.
    sum_ok = cls is FocalLoss or torch.allclose(total, none.sum(), rtol=1e-4, atol=1e-5)
    harness.check(torch.allclose(mean, none.mean(), rtol=1e-4, atol=1e-6) and sum_ok,
                  f"{cls.__name__}: reduction='mean'/'sum' differ from the mean/sum of reduction='none'",
                  check="reduction consistency", expected=(float(none.mean()), float(none.sum())),
                  got=(float(mean), float(total)))
    mean.backward()
    harness.check(torch.isfinite(inp.grad).all(), f"{cls.__name__} has a NaN or inf gradient", check="finite gradient",
                  got=inp.grad, why="One non-finite gradient corrupts all weights at the next optimizer step.")


if __name__ == "__main__":
    harness.run(test_one_input)
