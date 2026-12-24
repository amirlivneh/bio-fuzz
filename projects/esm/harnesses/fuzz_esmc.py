#!/usr/bin/env python3
"""Fuzz the ESM C encoder on random weights: padding, batching, chain packing, heads.

The encoder has to give one sequence one answer. Padding it, putting it in a batch with
others, or packing two chains into one row are ways of running the same model faster, and
none of them may change the numbers that come out. A mask that leaks lets one protein
read another, which changes a prediction while every shape stays right.

Each input builds a small model with random weights, from a drawn configuration, and
checks one property:

1. Padding a sequence does not change the output at its real positions.
2. A sequence in a batch gives the same output as the same sequence alone.
3. Two chains packed into one row with a ``sequence_id`` give the same output as running
   each chain by itself.
4. The padded positions cannot change the answer: replacing the tokens under the mask
   leaves the output alone.
5. ``output_hidden_states`` returns one state per layer plus the output, ending with the
   last hidden state, and the attention weights are a distribution over allowed tokens.
6. Saving the weights and loading them into a new model gives the same output.
7. The ``sdpa`` and ``eager`` attention backends agree.
8. The masked language modelling and classification heads return the shapes they promise,
   and their loss matches a plain cross entropy.

The published weights are not downloaded: the properties here hold for any weights, and a
random model exercises the same code.
"""

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    from esm.models.esmc.config import EsmcConfig
    from esm.models.esmc.model import (
        EsmcForMaskedLM,
        EsmcForSequenceClassification,
        EsmcForTokenClassification,
        EsmcModel,
    )

torch.set_num_threads(1)

IMPORTS = [
    "import torch",
    "from esm.models.esmc.config import EsmcConfig",
    "from esm.models.esmc.model import EsmcModel",
]

PAD = 1

WHY = (
    "These are the numbers every downstream prediction is built from, so an answer that "
    "depends on how the run was batched or padded is not the model's answer at all."
)


def configuration(p):
    """A small ESM C configuration, with the knobs a caller can set."""
    heads = p.pick([2, 1, 4])
    hidden = heads * p.pick([8, 16, 4])
    config = EsmcConfig(
        vocab_size=p.pick([64, 8]),
        hidden_size=hidden,
        num_attention_heads=heads,
        num_hidden_layers=p.pick([1, 2]),
        pad_token_id=PAD,
        attn_implementation=harness.setting("attn_implementation", p.pick(["sdpa", "eager"]), "sdpa"),
    )
    harness.note("config", f"hidden {hidden}, heads {heads}, layers {config.num_hidden_layers}, "
                           f"vocab {config.vocab_size}, {config.attn_implementation}")
    return config


def build(p, config):
    """A model with random weights, drawn from a seed so that a finding replays."""
    seed = p.int(0, 999)
    harness.setting("seed", seed, 0)
    torch.manual_seed(seed)
    model = EsmcModel(config)
    model.eval()
    harness.code(f"torch.manual_seed({seed})",
                 f"config = EsmcConfig(vocab_size={config.vocab_size}, hidden_size={config.hidden_size}, "
                 f"num_attention_heads={config.num_attention_heads}, "
                 f"num_hidden_layers={config.num_hidden_layers}, pad_token_id={PAD}, "
                 f"attn_implementation={config.attn_implementation!r})",
                 "model = EsmcModel(config).eval()", imports=IMPORTS)
    return model


def token_ids(p, config, length: int):
    """Token ids that are never the padding id, so the mask is the caller's to decide.

    A padding id inside the sequence makes the model infer a mask of its own, which is a
    different run, not a different answer to the same run.
    """
    out = []
    for _ in range(length):
        token = p.int(0, config.vocab_size - 2)
        out.append(token if token < PAD else token + 1)
    return out


def run(model, ids, mask=None, sequence_id=None, **kwargs):
    with torch.no_grad():
        return model(input_ids=torch.tensor(ids, dtype=torch.int64),
                     attention_mask=None if mask is None else torch.tensor(mask, dtype=torch.bool),
                     sequence_id=None if sequence_id is None else torch.tensor(sequence_id, dtype=torch.int64),
                     **kwargs)


def allclose(a, b, tol=2e-5):
    a, b = a.detach().numpy().astype(np.float64), b.detach().numpy().astype(np.float64)
    scale = max(1.0, float(np.abs(a).max() if a.size else 1.0))
    return bool(np.allclose(a, b, rtol=tol, atol=tol * scale))


def padding(p, config, model):
    """Padding a sequence does not change the output at its real positions."""
    length = p.int(1, 8)
    extra = p.int(1, 4)
    ids = token_ids(p, config, length)
    harness.code(f"ids = {ids!r}",
                 "short = model(input_ids=torch.tensor([ids])).last_hidden_state",
                 f"padded = model(input_ids=torch.tensor([ids + [{PAD}] * {extra}]), "
                 f"attention_mask=torch.tensor([[True] * {length} + [False] * {extra}])).last_hidden_state",
                 imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        short = run(model, [ids]).last_hidden_state
        padded = run(model, [ids + [PAD] * extra],
                     mask=[[True] * length + [False] * extra]).last_hidden_state
    if not r.ok:
        return
    harness.check(allclose(short[0], padded[0, :length]),
                  "padding a sequence changes the output at its real positions",
                  check="padding invariance", expected=short[0].numpy(), got=padded[0, :length].numpy(),
                  why=WHY)
    with harness.rejects(strict=True) as r2:
        other = [p.int(0, config.vocab_size - 1) for _ in range(extra)]
        changed = run(model, [ids + other],
                      mask=[[True] * length + [False] * extra]).last_hidden_state
    if r2.ok:
        harness.check(allclose(padded[0, :length], changed[0, :length]),
                      "the tokens under the attention mask change the output of the real positions",
                      check="masked tokens are ignored", expected=padded[0, :length].numpy(),
                      got=changed[0, :length].numpy(),
                      why="Masked positions are not part of the protein, so anything written there must "
                          "not reach the answer.")


def batching(p, config, model):
    """A sequence in a batch gives the same output as the same sequence alone."""
    count = p.int(2, 3)
    lengths = [p.int(1, 8) for _ in range(count)]
    rows = [token_ids(p, config, n) for n in lengths]
    width = max(lengths)
    ids = [row + [PAD] * (width - len(row)) for row in rows]
    mask = [[True] * len(row) + [False] * (width - len(row)) for row in rows]
    harness.code(f"ids = {ids!r}", f"mask = {mask!r}",
                 "batched = model(input_ids=torch.tensor(ids), "
                 "attention_mask=torch.tensor(mask)).last_hidden_state", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        batched = run(model, ids, mask=mask).last_hidden_state
        alone = [run(model, [row]).last_hidden_state for row in rows]
    if not r.ok:
        return
    for i, (row, one) in enumerate(zip(rows, alone)):
        harness.check(allclose(one[0], batched[i, : len(row)]),
                      "a sequence in a batch gives a different answer from the same sequence alone",
                      check="batch invariance", expected=one[0].numpy(),
                      got=batched[i, : len(row)].numpy(), why=WHY)


def packing(p, config, model):
    """Two chains packed into one row give the same output as running each alone."""
    first = token_ids(p, config, p.int(1, 5))
    second = token_ids(p, config, p.int(1, 5))
    ids = [first + second]
    sequence_id = [[0] * len(first) + [1] * len(second)]
    harness.code(f"ids = {ids!r}", f"sequence_id = {sequence_id!r}",
                 "packed = model(input_ids=torch.tensor(ids), "
                 "sequence_id=torch.tensor(sequence_id)).last_hidden_state", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        packed = run(model, ids, sequence_id=sequence_id).last_hidden_state
        alone_first = run(model, [first], sequence_id=[[0] * len(first)]).last_hidden_state
        alone_second = run(model, [second], sequence_id=[[0] * len(second)]).last_hidden_state
    if not r.ok:
        return
    harness.check(allclose(alone_first[0], packed[0, : len(first)]),
                  "packing two chains into one row changes the first chain's answer",
                  check="packing invariance", expected=alone_first[0].numpy(),
                  got=packed[0, : len(first)].numpy(),
                  why="Packing is only a way to fill the batch, so a chain must not see the chain beside it.")
    harness.check(allclose(alone_second[0], packed[0, len(first):]),
                  "packing two chains into one row changes the second chain's answer",
                  check="packing invariance second chain", expected=alone_second[0].numpy(),
                  got=packed[0, len(first):].numpy(), why=WHY)


def states(p, config, model):
    """The hidden states and attention weights describe the run they come from."""
    length = p.int(1, 6)
    ids = [token_ids(p, config, length)]
    harness.code(f"ids = {ids!r}",
                 "out = model(input_ids=torch.tensor(ids), output_hidden_states=True, "
                 "output_attentions=True)", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        out = run(model, ids, output_hidden_states=True, output_attentions=True)
    if not r.ok:
        return
    harness.check(out.hidden_states is not None, "the model returns no hidden states when they are asked for",
                  check="hidden states exist", expected="a tensor", got=None, why=WHY)
    if out.hidden_states is not None:
        want = (config.num_hidden_layers + 1, 1, length, config.hidden_size)
        harness.check(tuple(out.hidden_states.shape) == want, "the hidden states have the wrong shape",
                      check="hidden states shape", expected=want, got=tuple(out.hidden_states.shape), why=WHY)
        harness.check(allclose(out.hidden_states[-1], out.last_hidden_state),
                      "the last hidden state is not the last of the hidden states",
                      check="hidden states end", expected=out.last_hidden_state.numpy(),
                      got=out.hidden_states[-1].numpy(),
                      why="The two are described as the same tensor, so a caller reading either must get "
                          "the same numbers.")
    if out.attentions:
        for layer, attention in enumerate(out.attentions):
            harness.check(tuple(attention.shape) == (1, config.num_attention_heads, length, length),
                          "the attention weights have the wrong shape", check="attention shape",
                          expected=(1, config.num_attention_heads, length, length),
                          got=tuple(attention.shape), why=WHY)
            total = attention.sum(-1).detach().numpy()
            harness.check(bool(np.allclose(total, 1.0, atol=1e-4)),
                          f"the attention weights of layer {layer} are not a distribution",
                          check="attention sums to one", expected=1.0, got=total.tolist(),
                          why="Attention weights are shares of where a position looks, so they have to add "
                              "up to one.")
    harness.output("last hidden state", np.round(out.last_hidden_state.numpy().astype(np.float64), 4))


def weights(p, config, model):
    """Saving the weights and loading them into a new model gives the same output."""
    length = p.int(1, 6)
    ids = [token_ids(p, config, length)]
    harness.code(f"ids = {ids!r}", "other = EsmcModel(config).eval()",
                 "other.load_state_dict(model.state_dict())", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        state = model.state_dict()
        torch.manual_seed(p.int(0, 999))  # different random weights before the load
        other = EsmcModel(config)
        other.eval()
        missing, unexpected = other.load_state_dict(state, strict=False)
        before = run(model, ids).last_hidden_state
        after = run(other, ids).last_hidden_state
    if not r.ok:
        return
    harness.check(not list(missing), "loading the saved weights leaves parameters unset",
                  check="state dict is complete", expected="no missing keys", got=list(missing),
                  why="A parameter left at its random value makes the loaded model a different model.")
    harness.check(not list(unexpected), "the saved weights hold keys the model does not know",
                  check="state dict has no extra keys", expected="no unexpected keys",
                  got=list(unexpected), why=WHY)
    harness.check(allclose(before[0], after[0]),
                  "a model loaded from the saved weights gives a different answer",
                  check="state dict round trip", expected=before[0].numpy(), got=after[0].numpy(), why=WHY)


def backends(p, config, model):
    """The attention backends agree with each other."""
    length = p.int(1, 6)
    ids = [token_ids(p, config, length)]
    mask = [[p.int(0, 3) > 0 for _ in range(length)]]
    mask[0][0] = True
    other_config = EsmcConfig(vocab_size=config.vocab_size, hidden_size=config.hidden_size,
                             num_attention_heads=config.num_attention_heads,
                             num_hidden_layers=config.num_hidden_layers, pad_token_id=PAD,
                             attn_implementation="eager" if config.attn_implementation == "sdpa" else "sdpa")
    harness.code(f"ids = {ids!r}", f"mask = {mask!r}",
                 "# the same weights under both attention backends", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        other = EsmcModel(other_config)
        other.eval()
        other.load_state_dict(model.state_dict(), strict=False)
        first = run(model, ids, mask=mask).last_hidden_state
        second = run(other, ids, mask=mask).last_hidden_state
    if not r.ok:
        return
    kept = [i for i, keep in enumerate(mask[0]) if keep]
    harness.check(allclose(first[0][kept], second[0][kept], tol=1e-4),
                  "the two attention backends give different answers for the same weights",
                  check="attention backends agree", expected=first[0][kept].numpy(),
                  got=second[0][kept].numpy(),
                  why="The backends are two ways of computing one formula, so a difference means one of "
                      "them is wrong.")


def heads(p, config, model):
    """The heads return the shapes they promise, and their loss is a plain cross entropy."""
    which = p.pick(["masked_lm", "token", "sequence"])
    harness.feature("head", which)
    length = p.int(1, 6)
    ids = [token_ids(p, config, length)]
    seed = p.int(0, 999)
    torch.manual_seed(seed)
    harness.code(f"torch.manual_seed({seed})", f"ids = {ids!r}",
                 f"head = {('EsmcForMaskedLM' if which == 'masked_lm' else 'EsmcForTokenClassification' if which == 'token' else 'EsmcForSequenceClassification')}(config).eval()",
                 "out = head(input_ids=torch.tensor(ids))", imports=IMPORTS + [
                     "from esm.models.esmc.model import EsmcForMaskedLM, EsmcForTokenClassification, "
                     "EsmcForSequenceClassification"])
    with harness.rejects(strict=True) as r:
        if which == "masked_lm":
            head = EsmcForMaskedLM(config)
            labels = [[p.pick([-100, p.int(0, config.vocab_size - 1)]) for _ in range(length)]]
        elif which == "token":
            head = EsmcForTokenClassification(config)
            labels = [[p.pick([-100, p.int(0, config.num_labels - 1)]) for _ in range(length)]]
        else:
            head = EsmcForSequenceClassification(config)
            labels = [p.int(0, config.num_labels - 1)]
        head.eval()
        with torch.no_grad():
            out = head(input_ids=torch.tensor(ids, dtype=torch.int64),
                       labels=torch.tensor(labels, dtype=torch.int64))
    if not r.ok:
        return
    logits = out.logits
    if which == "masked_lm":
        want = (1, length, config.vocab_size)
    elif which == "token":
        want = (1, length, config.num_labels)
    else:
        want = (1, config.num_labels)
    harness.check(tuple(logits.shape) == want, f"the {which} head returns logits of the wrong shape",
                  check=f"{which} logits shape", expected=want, got=tuple(logits.shape), why=WHY)
    harness.check(bool(torch.isfinite(logits).all()), f"the {which} head returns logits that are not numbers",
                  check=f"{which} logits are finite", expected="finite", got=logits.numpy().tolist(),
                  why="A logit that is not a number cannot be turned into a prediction at all.")
    if out.loss is not None and which != "sequence":
        flat = logits.reshape(-1, logits.shape[-1])
        target = torch.tensor(labels, dtype=torch.int64).reshape(-1)
        if bool((target != -100).any()):
            want_loss = torch.nn.functional.cross_entropy(flat, target, ignore_index=-100)
            harness.check(abs(float(out.loss) - float(want_loss)) < 1e-4,
                          f"the {which} head reports a loss that is not the cross entropy of its logits",
                          check=f"{which} loss", expected=float(want_loss), got=float(out.loss),
                          why="The loss is what training follows, so a wrong value trains the model "
                              "towards the wrong answer.")


FUNCTIONS = [padding, batching, packing, states, weights, backends, heads]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    config = configuration(p)
    model = build(p, config)
    fn(p, config, model)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, time_limit=30)
