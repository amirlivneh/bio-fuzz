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
9. ``save_pretrained`` then ``from_pretrained`` gives the same model, and converting the
   weights to the published layout and back changes nothing.
10. The features of an attached sparse autoencoder are the top-k activations of the layer
    it is attached to, computed here with plain array operations, one row per real token,
    and a saved and loaded autoencoder gives the same features.
11. The deprecated ``ESMC`` wrapper returns the logits and embeddings of the model it
    wraps, its ``encode`` and ``decode`` return the sequence, and ``ith_hidden_layer``
    returns the layer that was asked for.

The published weights are not downloaded: the properties here hold for any weights, and a
random model exercises the same code.
"""

import tempfile

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import esm.sdk.api  # noqa: F401 - first, to avoid the import cycle with esm.utils.decoding
    from esm.models.esmc.checkpoint_layout import native_to_published, published_to_native
    from esm.models.esmc.compatibility import ESMC
    from esm.models.esmc.config import EsmcConfig
    from esm.models.esmc.sae import EsmcSaeConfig, EsmcSaeLayer, EsmcSaeModel, EsmcSaeParams
    from esm.sdk.api import ESMProtein, LogitsConfig
    from esm.models.esmc.model import (
        EsmcForMaskedLM,
        EsmcForSequenceClassification,
        EsmcForTokenClassification,
        EsmcModel,
    )

import esmgen  # noqa: E402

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


def pretrained(p, config, model):
    """``save_pretrained`` then ``from_pretrained`` gives the same model, in the published layout."""
    length = p.int(1, 6)
    ids = [token_ids(p, config, length)]
    harness.code(f"ids = {ids!r}", "model.save_pretrained('saved')",
                 "loaded = EsmcModel.from_pretrained('saved', device='cpu')",
                 "first = model(input_ids=torch.tensor(ids)).last_hidden_state",
                 "second = loaded(input_ids=torch.tensor(ids)).last_hidden_state", imports=IMPORTS)
    state = {k: v for k, v in model.state_dict().items() if v is not None}
    with harness.rejects(strict=True) as r:
        published = native_to_published(state)
        native = published_to_native(published)
    if not r.ok:
        return
    harness.check(sorted(native) == sorted(state), "the published layout loses or adds a parameter",
                  check="checkpoint layout keys", expected=sorted(state), got=sorted(native), why=WHY)
    for key in state:
        if key in native:
            harness.check(native[key].shape == state[key].shape and torch.equal(native[key], state[key]),
                          "converting the weights to the published layout and back changes them",
                          check="checkpoint layout round trip", expected=key, got=key,
                          why="The published layout is how the weights are stored, so a change here "
                              "changes every model that is saved and loaded.")
    with tempfile.TemporaryDirectory() as folder:
        with harness.rejects(strict=True) as r:
            model.save_pretrained(folder)
            loaded = EsmcModel.from_pretrained(folder, device="cpu")
            first = run(model, ids).last_hidden_state
            second = run(loaded, ids).last_hidden_state
        if not r.ok:
            return
    harness.check(loaded.config.to_dict() == model.config.to_dict(),
                  "saving and loading the model changes its configuration", check="pretrained config",
                  expected=model.config.to_dict(), got=loaded.config.to_dict(), why=WHY)
    harness.check(allclose(first, second), "a model saved and loaded with from_pretrained gives a different answer",
                  check="pretrained round trip", expected=first.numpy(), got=second.numpy(), why=WHY)


def sae(p, config, model):
    """The sparse autoencoder features are the top-k of the layer they are attached to."""
    length = p.int(1, 6)
    extra = p.int(0, 2)
    # The model refuses a mask token here: the autoencoders were trained without masks.
    ids = [t if t != config.mask_token_id else 0 for t in token_ids(p, config, length)]
    layer = p.int(0, config.num_hidden_layers)
    residual = harness.setting("use_residual_update_instead_of_states", p.bool(), False)
    codebook = p.pick([8, 16, 4])
    k = harness.setting("k", p.int(1, codebook), 1)
    seed = p.int(0, 999)
    params = EsmcSaeParams(d_model=config.hidden_size, codebook_dim=codebook, k=k, layer=layer,
                           use_residual_update_instead_of_states=residual)
    harness.note("sae", f"layer {layer}, codebook {codebook}, k {k}, residual {residual}, {extra} padded")
    harness.code(f"torch.manual_seed({seed})",
                 f"layer = EsmcSaeLayer(EsmcSaeParams(d_model={config.hidden_size}, codebook_dim={codebook}, "
                 f"k={k}, layer={layer}, use_residual_update_instead_of_states={residual}))",
                 "torch.nn.init.normal_(layer.W_enc); torch.nn.init.normal_(layer.W_dec)",
                 "model.add_sae_models([layer])", f"ids = {ids!r}",
                 f"out = model(input_ids=torch.tensor([ids + [{PAD}] * {extra}]), "
                 f"attention_mask=torch.tensor([[True] * {length} + [False] * {extra}]), "
                 "output_hidden_states=True)",
                 imports=IMPORTS + ["from esm.models.esmc.sae import EsmcSaeLayer, EsmcSaeParams"])
    torch.manual_seed(seed)
    with harness.rejects(strict=True) as r:
        unit = EsmcSaeLayer(params)
        torch.nn.init.normal_(unit.W_enc)
        torch.nn.init.normal_(unit.W_dec)
        torch.nn.init.normal_(unit.b_dec, std=0.1)
        model.add_sae_models([unit])
        out = run(model, [ids + [PAD] * extra], mask=[[True] * length + [False] * extra],
                  output_hidden_states=True)
        plain = run(model, [ids + [PAD] * extra], mask=[[True] * length + [False] * extra],
                    output_hidden_states=True, compute_sae=False)
    if not r.ok:
        return
    harness.check(plain.sae_outputs is None, "compute_sae=False still returns features",
                  check="sae can be switched off", expected=None, got=type(plain.sae_outputs).__name__, why=WHY)
    harness.check(allclose(out.last_hidden_state, plain.last_hidden_state),
                  "attaching a sparse autoencoder changes the output of the encoder",
                  check="sae leaves the encoder alone", expected=plain.last_hidden_state.numpy(),
                  got=out.last_hidden_state.numpy(), why=WHY)
    features = (out.sae_outputs or {}).get(f"layer{layer}")
    harness.check(features is not None, "the features of the attached autoencoder are not returned",
                  check="sae output key", expected=f"layer{layer}", got=sorted(out.sae_outputs or {}), why=WHY)
    features = features.to_dense()
    harness.check(tuple(features.shape) == (length, codebook),
                  "the features do not have one row per real token", check="sae feature rows",
                  expected=(length, codebook), got=tuple(features.shape), why=WHY)
    # The same features from the hidden states, with plain array operations.
    states = out.hidden_states[layer][0, :length].double()
    if residual and layer > 0:
        states = states - out.hidden_states[layer - 1][0, :length].double()
    if not torch.isfinite(states).all():
        return
    centred = states - states.mean(dim=-1, keepdim=True)
    normal = centred / (centred.std(dim=-1, keepdim=True) + 1e-5)
    pre = torch.relu((normal - unit.b_dec.detach().double()) @ unit.W_enc.detach().double())
    cut = torch.sort(pre, dim=-1, descending=True).values[:, k - 1:k]
    want = torch.where(pre >= cut, pre, torch.zeros_like(pre))
    # A value level with the cut may fall on either side of it.
    level = (pre - cut).abs() <= 1e-4 * (1 + cut.abs())
    got = features.double()
    agree = torch.isclose(got, want, rtol=1e-3, atol=1e-3) | level
    harness.check(bool(agree.all()), "the features are not the top-k activations of the layer they are attached to",
                  check="sae features", expected=want.numpy(), got=got.numpy(),
                  why="The features are read as what the model has learned about each residue, so "
                      "features from another layer or with other values explain a different model.")
    harness.check(bool(((got != 0).sum(dim=-1) <= k).all()), "more than k features are active for a token",
                  check="sae sparsity", expected=f"at most {k}", got=(got != 0).sum(dim=-1).numpy(), why=WHY)
    with tempfile.TemporaryDirectory() as folder:
        with harness.rejects(strict=True) as r:
            box = EsmcSaeModel(EsmcSaeConfig(d_model=config.hidden_size, codebook_dim=codebook, k=k,
                                             available_layers=[layer],
                                             use_residual_update_instead_of_states=residual))
            box.layers[str(layer)] = unit
            box.save_pretrained(folder)
            loaded = EsmcSaeModel.from_pretrained(folder)
            x = states.float()
            first = box(x, layer=layer).feature_magnitudes.detach()
            second = loaded(x).feature_magnitudes.detach()
        if not r.ok:
            return
    harness.check(loaded.loaded_layers() == [layer] and torch.equal(first, second),
                  "a saved and loaded sparse autoencoder gives different features", check="sae round trip",
                  expected=first.numpy(), got=second.numpy(), why=WHY)


def legacy(p, config, model):
    """The deprecated ``ESMC`` wrapper gives the answers of the model it wraps."""
    import warnings

    sequence = "".join(p.pick("ACDEFGHIKLMNPQRSTVWY") for _ in range(p.int(1, 8)))
    if p.int(0, 3) == 3 and len(sequence) > 2:
        cut = p.int(1, len(sequence) - 1)
        sequence = sequence[:cut] + "|" + sequence[cut:]
    seed = p.int(0, 999)
    full = EsmcConfig(hidden_size=config.hidden_size, num_attention_heads=config.num_attention_heads,
                      num_hidden_layers=config.num_hidden_layers,
                      attn_implementation=config.attn_implementation)
    harness.note("sequence", sequence)
    harness.code(f"torch.manual_seed({seed})",
                 f"head = EsmcForMaskedLM(EsmcConfig(hidden_size={config.hidden_size}, "
                 f"num_attention_heads={config.num_attention_heads}, "
                 f"num_hidden_layers={config.num_hidden_layers}, "
                 f"attn_implementation={config.attn_implementation!r})).eval()",
                 "client = ESMC(model=head)", f"protein = ESMProtein(sequence={sequence!r})",
                 "tokens = client.encode(protein)", "out = client.logits(tokens, LogitsConfig(sequence=True))",
                 imports=IMPORTS + ["from esm.models.esmc.compatibility import ESMC",
                                    "from esm.models.esmc.model import EsmcForMaskedLM",
                                    "from esm.sdk.api import ESMProtein, LogitsConfig"])
    flags = dict(sequence=p.bool(), return_embeddings=p.bool(), return_hidden_states=p.bool(),
                 ith_hidden_layer=harness.setting("ith_hidden_layer", p.pick([-1, 0, 1]), -1))
    torch.manual_seed(seed)
    with harness.rejects(strict=True) as r, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        head = EsmcForMaskedLM(full).eval()
        client = ESMC(model=head)
        tokens = client.encode(ESMProtein(sequence=sequence))
        back = client.decode(tokens)
        out = client.logits(tokens, LogitsConfig(**flags))
        with torch.no_grad():
            direct = head(input_ids=tokens.sequence[None], output_hidden_states=True)
            wrapped = client(sequence_tokens=tokens.sequence[None])
    if not r.ok:
        return
    harness.check(back.sequence == sequence, "the wrapper's encode then decode changes the sequence",
                  check="legacy sequence round trip", expected=sequence, got=back.sequence, why=WHY)
    harness.check(len(tokens.sequence) == len(sequence) + 2,
                  "the wrapper's encode does not give one token per residue plus the two ends",
                  check="legacy token count", expected=len(sequence) + 2, got=len(tokens.sequence), why=WHY)
    harness.check(allclose(wrapped.sequence_logits, direct.logits)
                  and allclose(wrapped.embeddings, direct.last_hidden_state),
                  "the wrapper returns different logits or embeddings from the model it wraps",
                  check="legacy forward", expected=direct.logits.numpy(), got=wrapped.sequence_logits.numpy(),
                  why=WHY)
    harness.check((out.logits.sequence is not None) == flags["sequence"]
                  and (out.embeddings is not None) == flags["return_embeddings"]
                  and (out.hidden_states is not None) == flags["return_hidden_states"],
                  "the wrapper's logits ignores a flag of LogitsConfig", check="legacy logits flags",
                  expected=flags, got=dict(sequence=out.logits.sequence is not None,
                                           return_embeddings=out.embeddings is not None,
                                           return_hidden_states=out.hidden_states is not None), why=WHY)
    if out.hidden_states is not None and wrapped.hidden_states is not None:
        every = wrapped.hidden_states
        want = every if flags["ith_hidden_layer"] == -1 else every[flags["ith_hidden_layer"]:flags["ith_hidden_layer"] + 1]
        harness.check(out.hidden_states.shape == want.shape and allclose(out.hidden_states, want),
                      "ith_hidden_layer returns another layer from the one asked for",
                      check="legacy hidden layer", expected=want.numpy(), got=out.hidden_states.numpy(), why=WHY)


def masks(p, config, model):
    """Chain ids together with a mask equal chain ids with the padding marked; a tuple holds the same outputs"""
    sizes = [p.int(1, 4) for _ in range(p.int(1, 3))]
    extra, n = p.int(1, 3), sum(sizes)
    ids = token_ids(p, config, n)
    chain = [i for i, size in enumerate(sizes) for _ in range(size)]
    harness.note("chains", sizes)
    harness.note("padding", extra)
    other = token_ids(p, config, extra)
    marked = run(model, [ids + other], sequence_id=[chain + [-1] * extra], output_hidden_states=True)
    both = run(model, [ids + other], mask=[[True] * n + [False] * extra], sequence_id=[chain + [len(sizes) - 1] * extra], output_hidden_states=True)
    harness.check(allclose(marked.last_hidden_state[0, :n], both.last_hidden_state[0, :n]), "A mask together with chain ids gives another output than chain ids that mark the padding", check="masks: chain ids and mask",
                  expected=marked.last_hidden_state[0, :n].numpy(), got=both.last_hidden_state[0, :n].numpy(), why=WHY)
    plain = run(model, [ids], sequence_id=[chain]).last_hidden_state
    harness.check(allclose(plain[0], both.last_hidden_state[0, :n]), "Padding reaches the residues of the last chain", check="masks: padding of the last chain", expected=plain[0].numpy(), got=both.last_hidden_state[0, :n].numpy(), why=WHY)
    parts = run(model, [ids], sequence_id=[chain], output_hidden_states=True, return_dict=False)
    whole = run(model, [ids], sequence_id=[chain], output_hidden_states=True)
    harness.check(isinstance(parts, tuple) and len(parts) == 2 and torch.equal(parts[0], whole.last_hidden_state) and torch.equal(parts[1], whole.hidden_states), "The outputs as a tuple differ from the named outputs", check="masks: outputs as a tuple",
                  expected="last_hidden_state, hidden_states", got=[tuple(x.shape) for x in parts], why=WHY)


FUNCTIONS = [padding, batching, packing, states, weights, backends, heads, pretrained, sae, legacy, masks]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    config = configuration(p)
    model = build(p, config)
    fn(p, config, model)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=30)
