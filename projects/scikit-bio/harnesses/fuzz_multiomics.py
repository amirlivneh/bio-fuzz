#!/usr/bin/env python3
"""Fuzz scikit-bio's models that link tables: MMvec, the Dirichlet-multinomial mixed model and coverage estimates.

Checks:

1. MMvec: the reported loss equals the published log posterior of the returned parameters, and L-BFGS ends where its
   gradient is nearly zero. Ranks, probabilities, predictions and the score follow from the parameters.
2. MMvec: the order of the samples does not matter, and the same seed gives the same model.
3. ``dirmult_lme``: the fast closed-form fit agrees with the maximum of the restricted likelihood (REML), found here by a
   dense search on the same random draws, and with statsmodels where statsmodels reaches that maximum.
4. ``lladser_pe`` and ``lladser_ci`` give the same answer for the same seed.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from skgen import equal, ids, rng
from statsmodels.regression.mixed_linear_model import MixedLM

from biofuzz import harness

with harness.instrumented_imports("skbio"):
    from skbio.diversity.alpha import lladser_ci, lladser_pe
    from skbio.stats.composition import dirmult_lme
    from skbio.stats.ordination import mmvec

WHY = "The microbes and metabolites that belong together are read from these numbers."


def paired_tables(p, gen):
    n, d1, d2 = p.int(6, 15), p.int(3, 6), p.int(3, 7)
    link = gen.normal(size=(d1, d2))
    x = gen.poisson(np.exp(gen.normal(1.5, 1, size=(n, d1)))) + (gen.random((n, d1)) < 0.5)
    x[:, 0] += 1
    x[0] += 1
    share = np.exp(link) / np.exp(link).sum(axis=1, keepdims=True)
    y = np.array([gen.multinomial(p.pick([50, 200]), row) for row in (x / x.sum(axis=1, keepdims=True)) @ share])
    y[0] += 1
    a, b = ids(n), ids(d1, "microbe")
    c = ids(d2, "metabolite")
    harness.code(f"X = pd.DataFrame({x.tolist()!r}, {a!r}, {b!r})", f"Y = pd.DataFrame({y.tolist()!r}, {a!r}, {c!r})", imports=["import numpy as np", "import pandas as pd", "from skbio.stats.ordination import mmvec"])
    return pd.DataFrame(x, a, b), pd.DataFrame(y, a, c)


def posterior(theta, shapes, X, Y, prior):
    """The negative log posterior and its gradient, written from the paper: every count of a microbe draws the sample's
    metabolites from softmax(U V + bias), and all parameters have a normal prior."""
    d1, d2, k = shapes
    u, v = theta[: d1 * (k + 1)].reshape(d1, k + 1), theta[d1 * (k + 1):].reshape(d2 - 1, k + 1)
    logits = np.column_stack([np.zeros(d1), u[:, :k] @ v[:, :k].T + u[:, k:] + v[:, k]])
    top = logits.max(axis=1, keepdims=True)
    logp = logits - top - np.log(np.exp(logits - top).sum(axis=1, keepdims=True))
    counts = X.T @ Y
    mx, sx, my, sy = prior
    loss = -(counts * logp).sum() + ((u - mx) ** 2).sum() / 2 / sx ** 2 + ((v - my) ** 2).sum() / 2 / sy ** 2
    rest = (counts.sum(axis=1, keepdims=True) * np.exp(logp) - counts)[:, 1:]
    du = np.column_stack([rest @ v[:, :k], rest.sum(axis=1)]) + (u - mx) / sx ** 2
    dv = np.column_stack([rest.T @ u[:, :k], rest.sum(axis=0)]) + (v - my) / sy ** 2
    return loss, np.concatenate([du.ravel(), dv.ravel()]), logp


def options_of(p):
    options = {"dimensions": harness.setting("dimensions", p.pick([1, 2, 3]), 3), "seed": p.int(0, 99)}
    for side in "xy":
        options[f"{side}_prior_scale"] = harness.setting(f"{side}_prior_scale", p.pick([1.0, 0.5, 2.0]), 1.0)
        options[f"{side}_prior_mean"] = harness.setting(f"{side}_prior_mean", p.pick([0.0, 0.0, 0.5]), 0.0)
    return options


def microbes(p, gen):
    x, y = paired_tables(p, gen)
    options = options_of(p)
    harness.code(f"model = mmvec(X, Y, **{options!r})", "print(model.ranks)")
    model = mmvec(x, y, **options)
    X, Y = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
    u, v = model.x_embeddings.to_numpy(), model.y_embeddings.to_numpy()
    k = options["dimensions"]
    prior = [options[name] for name in ("x_prior_mean", "x_prior_scale", "y_prior_mean", "y_prior_scale")]
    loss, slope, logp = posterior(np.concatenate([u.ravel(), v[1:].ravel()]), (X.shape[1], Y.shape[1], k), X, Y, prior)
    curve = np.asarray(model.convergence)
    harness.feature("iterations", len(curve) // 50)
    harness.check(bool(np.isclose(curve.min(), loss, rtol=1e-6)), "The loss of the model is not the published log posterior of its parameters", check="mmvec: loss", expected=loss, got=float(curve.min()), why=WHY)
    if len(curve) < 900:
        harness.check(bool(np.abs(slope).max() < 1e-3 * max(1, abs(loss))), "L-BFGS stopped where the log posterior still rises", check="mmvec: optimum", expected=0, got=float(np.abs(slope).max()), why=WHY)
    equal(model.ranks.to_numpy(), logp - logp.mean(axis=1, keepdims=True), "The ranks do not follow from the embeddings", "mmvec: ranks", WHY)
    equal(model.probs.to_numpy(), np.exp(logp), "The probabilities do not follow from the embeddings", "mmvec: probabilities", WHY)
    want = X / X.sum(axis=1, keepdims=True) @ np.exp(logp)
    found = model.predict(x)
    equal(found.to_numpy(), want, "The prediction is not the mix of the microbes' probabilities", "mmvec: predict", WHY)
    harness.check(list(found.index) == list(x.index) and list(found.columns) == list(y.columns), "The prediction has other names than the tables", check="mmvec: names", why=WHY)
    share = Y / Y.sum(axis=1, keepdims=True)
    equal(model.score(x, y), 1 - ((share - want) ** 2).sum() / ((share - share.mean(axis=0)) ** 2).sum(), "The score is not Q squared", "mmvec: score", WHY)


def same_model(p, gen):
    """Other order of the samples (full-batch L-BFGS), or the same call again (Adam draws batches from the seed)"""
    x, y = paired_tables(p, gen)
    options = options_of(p)
    if p.bool():
        options.update(max_iter=5)
        rows = gen.permutation(len(x)).tolist()
        harness.code(f"a = mmvec(X, Y, **{options!r}).ranks", f"b = mmvec(X.iloc[{rows}], Y.iloc[{rows}], **{options!r}).ranks", "print(float((a - b).abs().to_numpy().max()))")
        a, b = mmvec(x, y, **options).ranks, mmvec(x.iloc[rows], y.iloc[rows], **options).ranks
        equal(b.to_numpy(), a.to_numpy(), "Another order of the samples gives another model", "mmvec: order of the samples", WHY, rtol=1e-5, atol=1e-5)
    else:
        options.update(optimizer="adam", max_iter=20, batch_norm=harness.setting("batch_norm", p.pick(["unbiased", "legacy"]), "unbiased"))
        harness.code(f"a = mmvec(X, Y, **{options!r}).ranks", f"b = mmvec(X, Y, **{options!r}).ranks", "print(float((a - b).abs().to_numpy().max()))")
        a, b = mmvec(x, y, **options).ranks, mmvec(x, y, **options).ranks
        equal(b.to_numpy(), a.to_numpy(), "The same seed gives another model", "mmvec: seed", WHY)


def reml(y, x, group):
    """Fit one random intercept per group: the best log-likelihood, the coefficients and their standard errors.

    ``ratio`` is the variance between the groups divided by the variance inside them. The search covers a dense grid with 0,
    which is the best value when the groups do not differ. The iterative optimizers of statsmodels often stop before it.
    """
    member = (group[:, None] == np.unique(group)).astype(float)
    size, free = member.sum(axis=0), len(y) - x.shape[1]

    def likelihood(ratio, beta=None):
        weight = ratio / (1 + size * ratio)
        inner = x.T @ x - (x.T @ member * weight) @ (member.T @ x)
        if beta is None:
            beta = np.linalg.solve(inner, x.T @ y - (x.T @ member * weight) @ (member.T @ y))
        rest = y - x @ beta
        square = rest @ rest - weight @ (member.T @ rest) ** 2
        constant = free * (np.log(free) - np.log(2 * np.pi) - 1)
        return (constant - np.log1p(size * ratio).sum() - np.linalg.slogdet(inner)[1] - free * np.log(square)) / 2, beta

    grid = np.concatenate([[0], np.exp(np.linspace(-14, 10, 100))])
    at = int(np.argmax([likelihood(ratio)[0] for ratio in grid]))
    low, high = grid[max(at - 1, 0)], grid[min(at + 1, len(grid) - 1)]
    ratio = minimize_scalar(lambda r: -likelihood(r)[0], bounds=(low, high), method="bounded", options={"xatol": 1e-9}).x
    if likelihood(0)[0] >= likelihood(ratio)[0]:
        ratio = 0.0
    best, beta = likelihood(ratio)

    # The standard errors come from the second derivatives by the coefficients and the ratio, as in statsmodels.
    point, step = np.append(beta, ratio), np.append(np.full(len(beta), 1e-4), 1e-4 * max(ratio, 0.1))
    moves = np.diag(step)
    value = lambda v: likelihood(v[-1], v[:-1])[0]  # noqa: E731
    second = np.array([[value(point + a + b) - value(point + a - b) - value(point - a + b) + value(point - a - b) for a in moves] for b in moves])
    with np.errstate(invalid="ignore"):
        errors = np.sqrt(np.diag(np.linalg.inv(-second / 4 / np.outer(step, step))))[:-1]
    return best, beta, errors


def mixed_model(p, gen):
    """Repeated samples of the same people: the closed form against statsmodels"""
    people, visits, taxa = p.int(5, 9), p.int(3, 5), p.int(3, 5)
    n = people * visits
    person = np.repeat(np.arange(people), visits)
    treated = (person % 2).tolist() if p.bool() else gen.integers(0, 2, size=n).tolist()
    treated[0], treated[-1] = 0, 1
    day = np.tile(np.arange(visits), people).tolist()
    own = gen.normal(scale=p.pick([0.3, 1.0]), size=(people, taxa))
    x = gen.poisson(np.exp(4 + own[person] + np.outer(treated, gen.normal(scale=0.5, size=taxa)) + gen.normal(scale=0.2, size=(n, taxa))))
    info = pd.DataFrame({"person": [f"p{i}" for i in person], "treated": treated, "day": day}, ids(n))
    table = pd.DataFrame(x, info.index, ids(taxa, "taxon"))
    options = {"formula": harness.setting("formula", p.pick(["treated + day", "day", "treated"]), "day"), "grouping": "person", "draws": 2, "seed": p.int(0, 99)}
    harness.code(f"table = pd.DataFrame({x.tolist()!r}, {ids(n)!r}, {ids(taxa, 'taxon')!r})", f"info = pd.DataFrame({info.to_dict('list')!r}, table.index)", f"fast = dirmult_lme(table, info, **{options!r})", f"slow = dirmult_lme(table, info, fit_method=['bfgs', 'lbfgs', 'cg'], **{options!r})", "print(fast)", "print(slow)", imports=["import pandas as pd", "from skbio.stats.composition import dirmult_lme"])
    fits, fit = [], MixedLM.fit

    def recorded(model, *args, **kw):
        fits.append((model, None))
        fits[-1] = (model, fit(model, *args, **kw))
        return fits[-1][1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fast = dirmult_lme(table, info, **options)
        MixedLM.fit = recorded
        try:
            slow = dirmult_lme(table, info, fit_method=["bfgs", "lbfgs", "cg"], fit_converge=True, **options)
        finally:
            MixedLM.fit = fit
    columns = ("Log2(FC)", "CI(2.5)", "CI(97.5)", "pvalue")
    covariates = len(fast) // taxa
    for taxon in range(taxa):
        rows = slice(taxon * covariates, (taxon + 1) * covariates)
        if (fast["Reps"].iloc[rows] < 2).any():
            continue  # a draw without a usable fit
        mine = [(model, result, *reml(model.endog, model.exog, np.asarray(model.groups))) for model, result in fits[taxon::taxa]]
        beta, error = (np.array([m[k][1:] for m in mine]) for k in (3, 4))
        half = norm.ppf(0.975) * error
        want = [beta.mean(axis=0) / np.log(2), (beta - half).min(axis=0) / np.log(2), (beta + half).max(axis=0) / np.log(2), 2 * norm.sf(np.abs(beta / error)).mean(axis=0)]
        for column, value in zip(columns, want):
            if np.isfinite(value).all():
                equal(fast[column].iloc[rows].to_numpy(dtype=float), value, "The fast fit of dirmult_lme is not the best fit of the random draws", "dirmult_lme: best fit", WHY, rtol=0.02, atol=0.01)
        reached = all(result is not None and result.converged and result.llf > best - 1e-6 for _, result, best, *_ in mine)
        if reached and (slow["Reps"].iloc[rows] == 2).all():
            for column in columns:
                a, b = (part[column].iloc[rows].to_numpy(dtype=float) for part in (fast, slow))
                equal(a, b, "The fast fit and statsmodels disagree about the same random draws", "dirmult_lme: statsmodels", WHY, rtol=0.02, atol=0.01)


def unseen(p, gen):
    counts = np.sort(gen.geometric(p.pick([0.15, 0.3]), size=p.int(20, 40)))[::-1]
    r, seed = p.int(4, 6), p.int(0, 99)
    harness.code(f"counts = {counts.tolist()}", f"first, second = [lladser_pe(counts, r={r}, seed={seed}) for _ in range(2)]", "print(first, second)", imports=["from skbio.diversity.alpha import lladser_ci, lladser_pe"])
    a, b = [float(lladser_ci(counts, r=r, seed=seed)[1]) for _ in range(2)]
    harness.check(a == b, "lladser_ci gives another interval for the same seed", check="lladser_ci: seed", expected=a, got=b, why=WHY)
    a, b = [float(lladser_pe(counts, r=r, seed=seed)) for _ in range(2)]
    harness.check(a == b or a != a, "lladser_pe gives another estimate for the same seed", check="lladser_pe: seed", expected=a, got=b, why="An analysis with a fixed seed cannot be repeated.", priority=harness.LOW)


MODES = [microbes, microbes, same_model, mixed_model, mixed_model, unseen]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    mode(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
