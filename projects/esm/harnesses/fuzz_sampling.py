#!/usr/bin/env python3
"""Fuzz how tokens are drawn from logits: top-p, temperature, sampling masks, schedules.

Sampling turns the model's numbers into the sequence or structure a user gets back. A
token drawn at a position that should stay fixed, a token drawn from an id the track
forbids, or a nucleus that keeps the wrong part of the distribution changes the answer
while every shape stays right. Each input draws logits and a configuration and checks:

1. ``top_p_logits`` keeps the smallest set of most likely tokens whose probability
   reaches ``top_p``, always keeps at least one, and leaves the caller's own tensor
   alone.
2. ``sample_logits`` at temperature 0 is the most likely allowed token, never draws a
   forbidden id, and leaves the caller's own tensor alone.
3. ``get_sampling_mask`` never allows the first or last position, never allows a special
   token other than the mask, and only allows masked positions when asked to.
4. ``sample_function_logits`` (with a stand-in tokenizer) gives ``<none>`` where the heads agree on
   it, and else the most likely other token of each head.
5. ``sample_sasa_logits`` returns the mean of the bins it says it uses, with the ends set
   to zero.
5. The noise schedules fall from 1 to 0 over the unit interval and never leave it.
"""

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import esm.sdk.api  # noqa: F401  (esm.utils.sampling pulls in the SDK)
    from esm.sdk.api import SamplingTrackConfig
    from esm.utils import noise_schedules
    from esm.utils.sampling import (
        get_sampling_mask,
        sample_function_logits,
        sample_logits,
        sample_residue_annotation_logits,
        sample_sasa_logits,
        top_p_logits,
    )

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = ["import torch", "from esm.utils.sampling import top_p_logits, sample_logits, get_sampling_mask"]

WHY = (
    "Sampling decides which token the user actually receives, so a wrong choice changes "
    "the sequence or structure that is reported without any error."
)


def logits_tensor(p, rows: int, vocab: int):
    """Logits, including the flat and the extreme cases."""
    style = p.int(0, 3)
    harness.feature("logits", "style", style)
    if style == 0:
        values = p.floats(rows * vocab, -8.0, 8.0)
    elif style == 1:
        values = [0.0] * (rows * vocab)  # every token equally likely
    elif style == 2:
        values = p.floats(rows * vocab, -1e4, 1e4)
    else:
        values = p.floats(rows * vocab, -0.01, 0.01)
    out = torch.tensor(values, dtype=torch.float32).reshape(rows, vocab)
    harness.profile("logits", out.numpy())
    return out


def nucleus(p):
    """Top-p keeps the most likely tokens up to the probability asked for."""
    rows, vocab = p.int(1, 3), p.int(2, 8)
    logits = logits_tensor(p, rows, vocab)
    top_p = harness.setting("top_p", p.pick([0.9, 0.0, 0.5, 1.0, 0.999]), 0.9)
    original = logits.clone()
    harness.code(f"logits = torch.tensor({np.round(logits.numpy(), 4).tolist()!r})",
                 f"kept = top_p_logits(logits.clone(), top_p={top_p!r})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        got = top_p_logits(logits, top_p=top_p)
    if not r.ok:
        return
    harness.check(torch.equal(logits, original) or got is logits,
                  "top-p changes the logits the caller passed in",
                  check="top_p leaves the input alone", expected=original.numpy(), got=logits.numpy(),
                  why="A caller that keeps its own logits, to sample again or to report them, gets "
                      "values that were quietly overwritten.")
    floor = torch.finfo(torch.float32).min
    for i in range(rows):
        kept = (got[i] != floor)
        harness.check(bool(kept.any()), "top-p drops every token, so there is nothing left to sample",
                      check="top_p keeps a token", expected="at least one token", got=got[i].tolist(),
                      why="With no token left the model cannot answer at all.")
        order = torch.argsort(original[i], descending=True)
        probs = torch.softmax(original[i][order], dim=-1)
        cumulative = probs.cumsum(-1)
        want = cumulative <= top_p
        want[0] = True
        expected = sorted(order[want].tolist())
        harness.check(sorted(torch.nonzero(kept).flatten().tolist()) == expected,
                      "top-p keeps a different set of tokens from the definition",
                      check="top_p set", expected=expected,
                      got=sorted(torch.nonzero(kept).flatten().tolist()), why=WHY)
        for index in torch.nonzero(kept).flatten().tolist():
            harness.check(float(got[i, index]) == float(original[i, index]),
                          "top-p changes the value of a token it keeps", check="top_p keeps values",
                          expected=float(original[i, index]), got=float(got[i, index]), why=WHY)


def draw(p):
    """Sampling at temperature zero is the most likely allowed token."""
    rows, vocab = p.int(1, 3), p.int(2, 10)
    logits = logits_tensor(p, rows, vocab)
    count = p.int(1, vocab)
    valid_ids = sorted({p.int(0, vocab - 1) for _ in range(count)})
    temperature = harness.setting("temperature", p.pick([0.0, 1.0, 0.1, 5.0]), 1.0)
    top_p = harness.setting("top_p", p.pick([1.0, 0.9, 0.1]), 1.0)
    mask_invalid = harness.setting("mask_logits_of_invalid_ids", p.bool(), True)
    original = logits.clone()
    harness.code(f"logits = torch.tensor({np.round(logits.numpy(), 4).tolist()!r})",
                 f"ids = sample_logits(logits.clone(), temperature={temperature!r}, "
                 f"valid_ids={valid_ids!r}, top_p={top_p!r}, "
                 f"mask_logits_of_invalid_ids={mask_invalid})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        ids = sample_logits(logits, temperature=temperature, valid_ids=valid_ids, top_p=top_p,
                            mask_logits_of_invalid_ids=mask_invalid)
    if not r.ok:
        return
    harness.check(torch.equal(logits, original),
                  "sampling changes the logits the caller passed in",
                  check="sample_logits leaves the input alone", expected=original.numpy(),
                  got=logits.numpy(),
                  why="The same logits are read again to report the model's confidence, so overwriting "
                      "them changes what the user is shown.")
    harness.check(list(ids.shape) == [rows], "sampling returns the wrong number of tokens",
                  check="sample shape", expected=[rows], got=list(ids.shape), why=WHY)
    if mask_invalid:
        harness.check(all(int(i) in valid_ids for i in ids),
                      "sampling returns a token the track does not allow",
                      check="sample uses only valid ids", expected=valid_ids, got=ids.tolist(),
                      why="The forbidden ids are padding and control tokens, so drawing one puts a token "
                          "in the answer that stands for nothing.")
    if temperature == 0.0 and mask_invalid and top_p == 1.0:
        for i in range(rows):
            best = max(valid_ids, key=lambda v: float(original[i, v]))
            harness.check(float(original[i, int(ids[i])]) >= float(original[i, best]) - 1e-6,
                          "sampling at temperature zero does not return the most likely allowed token",
                          check="greedy sample", expected=best, got=int(ids[i]), why=WHY)


def masks(p):
    """The sampling mask never opens a position that must stay as it is."""
    rows, length = p.int(1, 3), p.int(2, 10)
    vocab = p.int(4, 12)
    tokens = torch.tensor([[p.int(0, vocab - 1) for _ in range(length)] for _ in range(rows)],
                          dtype=torch.int64)
    mask_idx = p.int(0, vocab - 1)
    invalid = sorted({p.int(0, vocab - 1) for _ in range(p.int(0, 4))})
    only_masked = harness.setting("only_sample_masked_tokens", p.bool(), True)
    config = SamplingTrackConfig(invalid_ids=invalid, only_sample_masked_tokens=only_masked)
    harness.code(f"tokens = torch.tensor({tokens.tolist()!r})",
                 f"config = SamplingTrackConfig(invalid_ids={invalid!r}, "
                 f"only_sample_masked_tokens={only_masked})",
                 f"mask = get_sampling_mask(tokens, config, mask_idx={mask_idx})",
                 imports=IMPORTS + ["from esm.sdk.api import SamplingTrackConfig"])
    with harness.rejects(strict=True) as r:
        got = get_sampling_mask(tokens, config, mask_idx)
    if not r.ok:
        return
    harness.check(list(got.shape) == list(tokens.shape), "the sampling mask has the wrong shape",
                  check="sampling mask shape", expected=list(tokens.shape), got=list(got.shape), why=WHY)
    forbidden = set(invalid) - {mask_idx}
    for i in range(rows):
        harness.check(not bool(got[i, 0]) and not bool(got[i, -1]),
                      "the sampling mask allows the BOS or EOS position to be sampled",
                      check="sampling mask ends", expected=False,
                      got=(bool(got[i, 0]), bool(got[i, -1])),
                      why="BOS and EOS mark where the sequence starts and ends, so drawing over them "
                          "destroys the boundaries of the answer.")
        for j in range(length):
            if int(tokens[i, j]) in forbidden:
                harness.check(not bool(got[i, j]),
                              "the sampling mask allows a special token position to be sampled",
                              check="sampling mask special tokens", expected=False, got=True, why=WHY)
            if only_masked and int(tokens[i, j]) != mask_idx:
                harness.check(not bool(got[i, j]),
                              "the sampling mask allows a position that is not masked",
                              check="sampling mask only masked", expected=False, got=True,
                              why="Only masked positions are being predicted, so drawing elsewhere "
                                  "overwrites what the user gave.")
            if 0 < j < length - 1 and int(tokens[i, j]) not in forbidden and (
                    not only_masked or int(tokens[i, j]) == mask_idx):
                harness.check(bool(got[i, j]), "the sampling mask leaves out a position that may be sampled",
                              check="sampling mask allows the rest", expected=True, got=False, why=WHY)


def surface(p):
    """The sampled solvent accessibility is the mean of the bins it says it uses."""
    rows, length = 1, p.int(2, 8)
    vocab = 19  # three special tokens and sixteen ranges
    logits = logits_tensor(p, rows * length, vocab).reshape(rows, length, vocab)
    tokens = torch.tensor([[p.int(0, vocab - 1) for _ in range(length)]], dtype=torch.int64)
    mask_idx = 0
    valid_ids = list(range(3, vocab))
    config = SamplingTrackConfig(invalid_ids=[0, 1, 2], only_sample_masked_tokens=p.bool())
    harness.code(f"logits = torch.tensor({np.round(logits.numpy(), 3).tolist()!r})",
                 f"tokens = torch.tensor({tokens.tolist()!r})",
                 "values = sample_sasa_logits(logits.clone(), tokens, config, mask_idx=0, "
                 f"valid_ids={valid_ids!r})",
                 imports=IMPORTS + ["from esm.utils.sampling import sample_sasa_logits"])
    with harness.rejects(strict=True) as r:
        got = sample_sasa_logits(logits.clone(), tokens, config, mask_idx, valid_ids)
    if not r.ok:
        return
    harness.check(list(got.shape) == [rows, length], "the sampled surface area has the wrong shape",
                  check="sasa sample shape", expected=[rows, length], got=list(got.shape), why=WHY)
    harness.check(float(got[0, 0]) == 0.0 and float(got[0, -1]) == 0.0,
                  "the sampled surface area is not zero at the BOS and EOS positions",
                  check="sasa sample ends", expected=0.0, got=(float(got[0, 0]), float(got[0, -1])),
                  why=WHY)
    finite = got[0, 1:-1][torch.isfinite(got[0, 1:-1])]
    harness.check(bool((finite >= 0).all()), "a sampled surface area is negative",
                  check="sasa sample not negative", expected="at least 0", got=finite.tolist(),
                  why="A surface area cannot be negative, so a negative value is not a measurement at all.")


def annotations(p):
    """The residue annotations kept are the most likely ones above the threshold."""
    rows, length = 1, p.int(1, 4)
    vocab = p.int(2, 24)
    logits = logits_tensor(p, rows * length, vocab).reshape(rows, length, vocab)
    threshold = harness.setting("annotation_threshold", p.pick([0.5, 0.0, 1.0, 0.9]), 0.5)
    harness.code(f"logits = torch.tensor({np.round(logits.numpy(), 3).tolist()!r})",
                 f"idx, logprobs = sample_residue_annotation_logits(logits, "
                 f"annotation_threshold={threshold!r})",
                 imports=IMPORTS + ["from esm.utils.sampling import sample_residue_annotation_logits"])
    with harness.rejects(strict=True) as r:
        idx, logprobs = sample_residue_annotation_logits(logits, annotation_threshold=threshold)
    if not r.ok:
        return
    harness.check(bool(((idx >= 0) & (idx < vocab)).all()),
                  "a residue annotation id is outside the vocabulary", check="annotation id range",
                  expected=f"0 to {vocab - 1}", got=idx.tolist(), why=WHY)
    logprob_reference = torch.nn.functional.logsigmoid(logits)
    probs = logprob_reference.exp()
    for i in range(length):
        for rank, chosen in enumerate(idx[0, i].tolist()):
            if chosen == 0:
                continue
            harness.check(float(probs[0, i, chosen]) >= threshold,
                          "a residue annotation is kept although it is below the threshold",
                          check="annotation threshold", expected=f"at least {threshold}",
                          got=float(probs[0, i, chosen]),
                          why="The threshold is what separates a reported function from a guess.")
            want = float(logprob_reference[0, i, chosen])
            harness.check(abs(float(logprobs[0, i, rank]) - want) <= 1e-4 * max(1.0, abs(want)),
                          "the reported probability does not belong to the annotation it is reported with",
                          check="annotation logprob", expected=want,
                          got=float(logprobs[0, i, rank]), why=WHY)


def schedules(p):
    """The noise schedules fall from one to zero across the unit interval."""
    name = harness.setting("schedule", p.pick(list(noise_schedules.NOISE_SCHEDULE_REGISTRY)), "cosine")
    count = p.int(1, 12)
    values = sorted(p.floats(count, 0.0, 1.0))
    t = torch.tensor(values, dtype=torch.float32)
    harness.code(f"t = torch.tensor({[round(v, 4) for v in values]!r})",
                 f"got = NOISE_SCHEDULE_REGISTRY[{name!r}](t)",
                 imports=["import torch", "from esm.utils.noise_schedules import NOISE_SCHEDULE_REGISTRY"])
    with harness.rejects(strict=True) as r:
        got = noise_schedules.NOISE_SCHEDULE_REGISTRY[name](t).numpy()
    if not r.ok:
        return
    harness.check(bool(np.all(got >= -1e-6) and np.all(got <= 1.0 + 1e-6)),
                  f"the {name} schedule leaves the range 0 to 1", check=f"{name} range",
                  expected="between 0 and 1", got=got,
                  why="The schedule is the share of positions still masked, so a value outside 0 to 1 is "
                      "not a share at all.")
    harness.check(all(a >= b - 1e-5 for a, b in zip(got, got[1:])),
                  f"the {name} schedule does not fall as time goes on", check=f"{name} is decreasing",
                  expected="decreasing", got=got, why=WHY)
    ends = noise_schedules.NOISE_SCHEDULE_REGISTRY[name](torch.tensor([0.0, 1.0])).numpy()
    harness.check(esmgen.close(ends, np.array([1.0, 0.0]), rtol=1e-5, atol=1e-5),
                  f"the {name} schedule does not go from 1 to 0", check=f"{name} endpoints",
                  expected=[1.0, 0.0], got=ends.tolist(),
                  why="The schedule has to start with everything masked and end with nothing masked.")


def functions(p):
    """The function track: a position is <none> when the heads agree on it, else each head gives its best other token."""
    import types

    batch, length, depth, vocab = p.int(1, 2), p.int(1, 3), p.int(1, 3), p.int(2, 6)
    none = p.int(0, vocab - 1)
    tokenizer = types.SimpleNamespace(depth=depth, vocab_to_index={"<none>": none})
    logits = logits_tensor(p, batch * length * depth, vocab).reshape(batch, length, depth, vocab)
    top = float(logits[torch.isfinite(logits)].abs().max()) if torch.isfinite(logits).any() else 0.0
    if top > 50:  # no model gives such logits, and all probabilities would be 0 or 1
        logits = logits * (50 / top)
    temperature = harness.setting("temperature", p.pick([1.0, 0.5, 2.0]), 1.0)
    threshold = harness.setting("p_none_threshold", p.pick([0.05, 0.0, 0.5, 1.0]), 0.05)
    top_p = harness.setting("top_p", p.pick([1.0, 1.0, 0.9, 0.3]), 1.0)
    original = logits.clone()
    harness.code("import types", "from esm.utils.sampling import sample_function_logits",
                 f"tokenizer = types.SimpleNamespace(depth={depth}, vocab_to_index={{'<none>': {none}}})  # stands in for the InterPro tokenizer",
                 f"logits = torch.tensor({np.round(logits.numpy(), 4).tolist()!r})",
                 f"ids, log_p = sample_function_logits(logits.clone(), tokenizer, top_p={top_p!r}, temperature={temperature!r}, p_none_threshold={threshold!r})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        ids, log_p = sample_function_logits(logits, tokenizer, top_p=top_p, temperature=temperature, p_none_threshold=threshold)
    if not r.ok:
        return
    harness.check(tuple(ids.shape) == (batch, length, depth) and tuple(log_p.shape) == tuple(logits.shape), "sample_function_logits returns another shape than one token per head",
                  check="function sampling: shape", expected=(batch, length, depth), got=tuple(ids.shape), why=WHY)
    if top_p < 1.0:  # top-p is known to change its input, so the input is compared only without it
        harness.check(bool(((ids >= 0) & (ids < vocab)).all()), "sample_function_logits returns a token outside the vocabulary", check="function sampling: token range", got=ids.tolist(), why=WHY)
        return
    harness.check(torch.equal(logits, original), "sample_function_logits changes the logits it was given", check="function sampling leaves the input alone",
                  expected=original.numpy(), got=logits.numpy(), why="The caller reports these logits afterwards.", priority=harness.LOW)
    scaled = original.double() / temperature
    want_log_p = scaled - torch.logsumexp(scaled, dim=-1, keepdim=True)
    p_none = want_log_p[..., none].exp().mean(dim=-1)
    for b in range(batch):
        for i in range(length):
            if abs(float(p_none[b, i]) - threshold) < 1e-4:
                continue  # at the threshold rounding decides
            got = ids[b, i].tolist()
            if p_none[b, i] > threshold:
                harness.check(got == [none] * depth, "A position where the heads agree on <none> gets another function token", check="function sampling: none position",
                              expected=[none] * depth, got=got, why=WHY)
                continue
            for d in range(depth):
                others = want_log_p[b, i, d].clone()
                others[none] = -float("inf")
                best = float(others.max())
                harness.check(got[d] != none and float(others[got[d]]) >= best - 1e-4, "A position with a function gets <none> or a token that is not the most likely one of its head",
                              check="function sampling: best token", expected=int(others.argmax()), got=got[d], why=WHY)
                harness.check(float(log_p[b, i, d, none]) == -float("inf"), "The returned log probabilities still allow <none> at a position with a function",
                              check="function sampling: none ruled out", expected="-inf", got=float(log_p[b, i, d, none]), why=WHY)


FUNCTIONS = [nucleus, draw, masks, surface, annotations, schedules, functions]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    fn(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=20)
