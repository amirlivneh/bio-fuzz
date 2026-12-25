#!/usr/bin/env python3
"""Fuzz chemprop's spectral losses, its spectral predictor and its count-enrichment loss.

A spectrum model predicts a whole curve (one value per wavelength) that is compared with the
measured curve after both are scaled to add up to one. The enrichment loss scores a predicted
enrichment ratio against two observed counts (DNA-encoded library screens).

* ``sid`` (spectral information divergence) and ``wasserstein`` against NumPy references of their
  formulas, with masks (missing wavelengths), per-sample weights, task weights and the clamping
  threshold. Both must be zero when the prediction is the target, never negative, and unchanged
  when the prediction is multiplied by a positive constant (the loss rescales it).
* ``SpectralFFN``: every predicted spectrum is positive and adds up to one, ``train_step`` equals
  ``forward``, and a one-layer predictor matches the formula on its own weights.
* ``nlogprob_enrichment``: the three z-statistics (``sqrt``, ``score``, ``wald``) and the loss
  against a reference that uses Python's ``math.erfc``; the loss is zero when the prediction
  explains the counts exactly and grows as the prediction moves away.
"""

import math
import warnings

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import torch

    from chemprop.nn import SpectralFFN
    from chemprop.nn.metrics import SID, LossFunctionRegistry, NLogProbEnrichment, Wasserstein

warnings.filterwarnings("ignore")
IMPORTS = ["import torch", "from chemprop.nn import metrics"]
WHY = ("The loss is what training minimizes and what chemprop reports as model quality. A value that differs from "
       "the formula trains and ranks spectrum models on the wrong number.")


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def value(metric, *args):
    metric.reset()
    metric.update(*args)
    return float(metric.compute())


def spectra(p, b, t, mask):
    """Positive curves; each target adds up to one over the wavelengths that are present."""
    raw = np.array([[p.int(1, 40) for _ in range(t)] for _ in range(b)], dtype=np.float64)
    raw = np.where(mask, raw, 0.0)
    return raw / raw.sum(1, keepdims=True)


def spectral_loss(p) -> None:
    name = p.pick(["sid", "wasserstein", "earthmovers"])
    b, t = p.int(1, 6), p.int(2, 8)
    mask = np.ones((b, t), dtype=bool)
    if harness.setting("missing wavelengths", p.bool(), False):
        for _ in range(p.int(1, t)):
            mask[p.int(0, b - 1), p.int(0, t - 1)] = False
        mask[:, 0] = True
    targets = spectra(p, b, t, mask)
    same = harness.setting("prediction equals target", p.int(0, 5) == 5, False)
    preds = targets.copy() if same else np.array([[p.int(1, 40) / 8 for _ in range(t)] for _ in range(b)])
    if same:
        preds = np.where(mask, preds, 0.5)
    threshold = harness.setting("threshold", p.pick([None, None, 1e-8, 0.5, 2.0]), None)
    weights = np.array([p.pick([1.0, 1.0, 0.5, 2.0]) for _ in range(b)])
    task_weights = np.array([p.pick([1.0, 1.0, 1.0, 0.5, 3.0]) for _ in range(t)])
    scale = p.pick([2.0, 0.25, 10.0])
    harness.note("loss", name)
    harness.note("data", {"preds": preds.tolist(), "targets": targets.round(5).tolist(), "mask": mask.tolist(),
                          "weights": weights.tolist(), "task weights": task_weights.tolist()}, limit=3000)
    harness.code(
        f"preds, targets = torch.tensor({preds.tolist()}), torch.tensor({targets.tolist()})",
        f"mask, weights = torch.tensor({mask.tolist()}), torch.tensor({weights.tolist()})",
        f"loss = metrics.LossFunctionRegistry[{name!r}](task_weights={task_weights.tolist()}, threshold={threshold})",
        "loss.update(preds, targets, mask, weights)",
        "print(loss.compute())",
        imports=IMPORTS)
    cls = LossFunctionRegistry[name]
    check(cls is (SID if name == "sid" else Wasserstein), f"The loss registered as {name!r} is another class",
          "spectral loss registry", name, cls.__name__, priority=harness.LOW)
    tp, tt = torch.tensor(preds, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)
    tm, tw = torch.from_numpy(mask), torch.tensor(weights, dtype=torch.float32)
    metric = cls(task_weights=task_weights.tolist(), threshold=threshold)
    got = value(metric, tp, tt, tm, tw)

    clamped = preds if threshold is None else np.maximum(preds, threshold)
    norm = clamped / (clamped * mask).sum(1, keepdims=True)
    if name == "sid":
        safe_t = np.where(mask, targets, 1.0)
        safe_p = np.where(mask, norm, 1.0)
        per = np.log(safe_p / safe_t) * safe_p + np.log(safe_t / safe_p) * safe_t
    else:
        per = np.abs(np.cumsum(targets, 1) - np.cumsum(norm, 1))
    want = float((per * weights[:, None] * task_weights[None, :] * mask).sum() / mask.sum())
    check(math.isclose(got, want, rel_tol=2e-3, abs_tol=2e-5),
          f"The {'SID' if name == 'sid' else 'Wasserstein'} loss differs from its formula on the same spectra",
          f"{'sid' if name == 'sid' else 'wasserstein'} against the formula", want, got)
    check(got >= -1e-6, "A spectral loss is negative", "spectral loss not negative", ">= 0", got)
    if same and threshold is None and (name == "sid" or mask.all()):
        check(abs(got) < 1e-5, "A spectral loss is not zero when the prediction equals the target",
              "spectral loss zero for a perfect prediction", 0.0, got)
    if threshold is None:
        scaled = value(cls(task_weights=task_weights.tolist()), tp * scale, tt, tm, tw)
        check(math.isclose(scaled, got, rel_tol=2e-3, abs_tol=2e-5),
              "A spectral loss changes when the predicted spectrum is multiplied by a positive constant, although "
              "the loss rescales predictions to add up to one", "spectral loss ignores the prediction's scale",
              got, scaled)


def spectral_predictor(p) -> None:
    d, t, n = p.int(1, 6), p.int(1, 8), p.int(1, 5)
    activation = harness.setting("spectral activation", p.pick(["softplus", "exp", None, "relu"]), "softplus")
    n_layers = harness.setting("hidden layers", p.int(0, 2), 1)
    harness.code(
        f"ffn = SpectralFFN(n_tasks={t}, input_dim={d}, hidden_dim=4, n_layers={n_layers}, spectral_activation={activation!r})",
        f"Z = torch.rand({n}, {d})",
        "print(ffn(Z), ffn(Z).sum(1))",
        imports=["import torch", "from chemprop.nn import SpectralFFN"])
    if activation == "relu":
        with harness.rejects(ValueError):
            SpectralFFN(n_tasks=t, input_dim=d, hidden_dim=4, n_layers=n_layers, spectral_activation=activation)
            check(False, "SpectralFFN accepts a spectral activation it does not document", "unknown activation refused",
                  "ValueError", activation, priority=harness.MID)
        return
    torch.manual_seed(p.int(0, 3))
    ffn = SpectralFFN(n_tasks=t, input_dim=d, hidden_dim=4, n_layers=n_layers, spectral_activation=activation)
    ffn.eval()
    Z = torch.tensor(np.round(p.floats(n * d, -3.0, 3.0), 2).reshape(n, d), dtype=torch.float32)
    harness.note("input", Z.tolist())
    with torch.no_grad():
        out, trained = ffn(Z).numpy().astype(np.float64), ffn.train_step(Z).numpy().astype(np.float64)
    check(out.shape == (n, t), "SpectralFFN does not predict one value per wavelength", "spectral predictor shape",
          (n, t), out.shape)
    check((out > 0).all() and np.allclose(out.sum(1), 1, atol=1e-5),
          "A spectrum predicted by SpectralFFN is not positive or does not add up to one",
          "predicted spectrum is a distribution", "positive values that add up to 1", out)
    check(np.array_equal(out, trained), "SpectralFFN.train_step differs from forward", "spectral train step",
          out, trained, priority=harness.MID)
    if n_layers == 0:
        linear = [m for m in ffn.ffn.modules() if isinstance(m, torch.nn.Linear)][0]
        y = Z.numpy().astype(np.float64) @ linear.weight.detach().numpy().astype(np.float64).T
        y = y + linear.bias.detach().numpy().astype(np.float64)
        y = np.exp(y) if activation == "exp" else np.log1p(np.exp(y))
        want = y / y.sum(1, keepdims=True)
        check(np.allclose(out, want, rtol=1e-4, atol=1e-6),
              "A one-layer SpectralFFN does not return its activation scaled to add up to one",
              "spectral predictor formula", want, out)
    check(isinstance(ffn.criterion, SID), "SpectralFFN's default loss is not SID", "spectral default loss", "SID",
          type(ffn.criterion).__name__, priority=harness.LOW)


def zstat(R, k1, k2, n1, n2, method):
    Rd = R / (n2 / n1)
    if method == "score":
        return (k1 - k2 * Rd) / math.sqrt((k1 + k2) * Rd)
    if method == "wald":
        return (k1 - k2 * Rd) / math.sqrt(k1 + k2 * Rd ** 2)
    return 2 * (math.sqrt(k1 + 3 / 8) - math.sqrt((k2 + 3 / 8) * Rd)) / math.sqrt(1 + Rd)


def enrichment(p) -> None:
    b = p.int(1, 6)
    method = harness.setting("method", p.pick(["sqrt", "score", "wald"]), "sqrt")
    n1, n2 = p.pick([1, 100, 1000, 37]), p.pick([1, 100, 250, 4000])
    zscale = harness.setting("zscale", p.pick([1.0, 1.0, 2.0, 0.5]), 1.0)
    zinterval = harness.setting("zinterval", p.pick([5.0, 5.0, 2.0, 1.0]), 5.0)
    lowest = 0 if p.int(0, 7) == 7 else 1  # zero counts only sometimes: two methods refuse them
    k1 = [p.int(lowest, 60) for _ in range(b)]
    k2 = [p.int(lowest, 60) for _ in range(b)]
    R = [p.pick([0.25, 0.5, 1.0, 2.0, 4.0, 10.0]) * p.pick([1.0, 1.0, n2 / n1]) for _ in range(b)]
    exact = harness.setting("prediction explains the counts", p.int(0, 5) == 5, False)
    if exact:  # the ratio that makes the z-statistic zero
        if method == "sqrt":
            R = [(a + 3 / 8) / (c + 3 / 8) * (n2 / n1) for a, c in zip(k1, k2)]
        else:
            k1, k2 = [max(a, 1) for a in k1], [max(c, 1) for c in k2]
            R = [a / c * (n2 / n1) for a, c in zip(k1, k2)]
    harness.note("data", {"predicted ratio": R, "k1": k1, "k2": k2, "n1": n1, "n2": n2})
    harness.code(
        f"loss = metrics.NLogProbEnrichment(n1={n1}, n2={n2}, method={method!r}, zscale={zscale}, zinterval={zinterval})",
        f"preds = torch.tensor({[[r] for r in R]})",
        f"targets = torch.tensor({[[float(a), float(c)] for a, c in zip(k1, k2)]})",
        "loss.update(preds, targets)",
        "print(loss.compute())",
        imports=IMPORTS)
    metric = NLogProbEnrichment(n1=n1, n2=n2, method=method, zscale=zscale, zinterval=zinterval)
    tp = torch.tensor([[r] for r in R], dtype=torch.float32)
    tt = torch.tensor([[float(a), float(c)] for a, c in zip(k1, k2)], dtype=torch.float32)
    undefined = method != "sqrt" and any(a + c == 0 for a, c in zip(k1, k2))
    if undefined:  # 0 / 0: chemprop documents a ValueError that names the sqrt method
        with harness.rejects(ValueError):
            value(metric, tp, tt)
            check(False, "NLogProbEnrichment returns a loss for a row with no counts although the statistic is 0 / 0",
                  "enrichment refuses empty rows", "ValueError", (k1, k2), priority=harness.MID)
        return
    got = value(metric, tp, tt)
    zs = [zstat(r, a, c, n1, n2, method) for r, a, c in zip(R, k1, k2)]
    got_z = NLogProbEnrichment.get_zstats(tp.squeeze(1), tt[:, 0], tt[:, 1], n1, n2, method).numpy()
    check(np.allclose(got_z, zs, rtol=1e-3, atol=1e-4), f"NLogProbEnrichment's {method} z-statistic differs from its "
          "formula", "enrichment z-statistic", zs, got_z)
    clipped = [min(abs(z / zscale), zinterval) for z in zs]
    want = sum(-math.log(math.erfc(z / math.sqrt(2))) for z in clipped) / b
    check(math.isfinite(got) and got >= -1e-6, "NLogProbEnrichment returns a negative or non-finite loss",
          "enrichment loss not negative", ">= 0", got)
    if max(clipped) <= 3.5:  # beyond that, float32 cannot hold 1 - erf accurately
        check(math.isclose(got, want, rel_tol=5e-3, abs_tol=5e-5),
              "NLogProbEnrichment differs from -log of the two-sided normal tail probability of its z-statistic",
              "enrichment loss against the formula", want, got)
    if exact:
        check(abs(got) < 1e-3, "NLogProbEnrichment is not zero when the predicted ratio explains the counts exactly",
              "enrichment loss zero for a perfect prediction", 0.0, got)
    else:
        # moving every prediction further from the ratio the counts suggest cannot lower the loss
        best = [(a + 3 / 8) / (c + 3 / 8) * (n2 / n1) if method == "sqrt" else (a / c * (n2 / n1) if a and c else None)
                for a, c in zip(k1, k2)]
        if all(v is not None for v in best):
            further = [r * 2 if r >= v else r / 2 for r, v in zip(R, best)]
            moved = value(NLogProbEnrichment(n1=n1, n2=n2, method=method, zscale=zscale, zinterval=zinterval),
                          torch.tensor([[r] for r in further], dtype=torch.float32), tt)
            check(moved >= got - 1e-4 * (1 + abs(got)),
                  "NLogProbEnrichment gets smaller when every predicted ratio moves further from the ratio of the "
                  "observed counts", "enrichment loss grows with the error", f"at least {got:.6g}", moved,
                  priority=harness.MID)


KINDS = {"spectral loss": spectral_loss, "spectral predictor": spectral_predictor, "enrichment": enrichment}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = p.pick(["spectral loss", "spectral loss", "spectral predictor", "enrichment", "enrichment"])
    harness.note("kind", kind)
    KINDS[kind](p)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(5))
