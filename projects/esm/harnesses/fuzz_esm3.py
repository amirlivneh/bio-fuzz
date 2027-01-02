#!/usr/bin/env python3
"""Fuzz ESM3 on random weights: batching, rigid motions, prompts, sampling, decoding.

ESM3 reads a protein as several tracks at once (sequence, structure, secondary structure,
surface area, function) and fills in the parts that are masked. A user gives a prompt and
trusts two things: the parts that were given come back unchanged, and the answer depends
on the protein and not on where it sits in space or which other proteins share its batch.

Each input builds a small ESM3 with a small structure encoder, structure decoder and
function decoder, all with random weights, and checks one property:

1. A protein in a batch gives the same logits as the same protein alone.
2. Rotating and translating the structure does not change the logits, and it does not
   change the structure tokens the encoder assigns.
3. ``encode`` then ``decode`` returns the sequence, the secondary structure and the binned
   surface area that went in.
4. ``generate`` keeps every position the prompt gave, fills every masked position, and
   keeps the length, for the sequence, secondary structure and surface area tracks.
5. ``forward_and_sample`` changes masked positions only, never returns a token the caller
   excluded, and returns the top-k table that was asked for.
6. ``logits`` returns the tracks that were asked for, one row per position.
7. The structure decoder returns one residue per token, with pLDDT and pTM between 0
   and 1.
8. ``ESMProtein`` built from a chain gives the chain back, also through PDB text.
9. Function annotations become one row of tokens per position, the same tokens every
   time, and they decode to annotations that lie inside the protein.

The published weights are not downloaded: the properties hold for any weights. The
tokenizers read their small vocabulary files from the public model repository.
"""

import contextlib
import math
import io
from pathlib import Path

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import esm.sdk.api  # noqa: F401 - first, to avoid the import cycle with esm.utils.decoding
    import esm.utils.constants.esm3 as C
    from esm.models.esm3 import ESM3
    from esm.models.function_decoder import FunctionTokenDecoder, FunctionTokenDecoderConfig
    from esm.models.vqvae import StructureTokenDecoder, StructureTokenEncoder
    from esm.sdk.api import (
        ESMProtein,
        ESMProteinTensor,
        GenerationConfig,
        LogitsConfig,
        SamplingConfig,
        SamplingTrackConfig,
    )
    from esm.tokenization import get_esm3_model_tokenizers
    from esm.utils.types import FunctionAnnotation

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = [
    "import numpy as np",
    "import torch",
    "from esm.models.esm3 import ESM3",
    "from esm.models.function_decoder import FunctionTokenDecoder, FunctionTokenDecoderConfig",
    "from esm.models.vqvae import StructureTokenDecoder, StructureTokenEncoder",
    "from esm.sdk.api import ESMProtein, ESMProteinTensor, GenerationConfig, LogitsConfig, "
    "SamplingConfig, SamplingTrackConfig",
    "from esm.tokenization import get_esm3_model_tokenizers",
]

# The files of the public repository that the tokenizers read. The weights are left out.
DATA_REPO = "biohub/esm3-sm-open-v1"
DATA_REVISION = "8a058b3477b2e03f5871cad06a8ead1c66077441"
DATA_FILES = ["data/*.json", "data/*.npz", "data/*.csv", "data/*.npy", "data/*.txt", "data/*.pkl",
              "data/*.list"]

WHY = (
    "A user gives ESM3 part of a protein and reads the rest from its answer. If the answer "
    "changes with the batch or the pose, or the given part comes back changed, the design "
    "that follows is built on a different protein."
)

SS8 = "GHITEBSC"

_ROOT = None
_TOKENIZERS = None
_FUNCTION_DECODER = None


def data_root(_model: str = "esm3") -> Path:
    """The folder with the tokenizer files, downloaded once without the weights.

    ESM's own ``data_root`` downloads the whole repository, several gigabytes of weights
    that a random model never loads.
    """
    global _ROOT
    if _ROOT is None:
        from huggingface_hub import snapshot_download

        _ROOT = Path(snapshot_download(DATA_REPO, revision=DATA_REVISION, allow_patterns=DATA_FILES))
    return _ROOT


C.data_root = data_root


def tokenizers():
    global _TOKENIZERS
    if _TOKENIZERS is None:
        _TOKENIZERS = get_esm3_model_tokenizers()
    return _TOKENIZERS


def function_decoder(_device=None):
    """One small function decoder for the whole run: its vocabulary takes a while to read."""
    global _FUNCTION_DECODER
    if _FUNCTION_DECODER is None:
        torch.manual_seed(0)
        _FUNCTION_DECODER = FunctionTokenDecoder(
            FunctionTokenDecoderConfig(d_model=16, n_heads=2, n_layers=1)).eval()
    return _FUNCTION_DECODER


def build(p):
    """A small ESM3 with random weights, drawn from a seed so that a finding replays."""
    seed = harness.setting("weight seed", p.int(0, 99), 0)
    heads = p.pick([2, 1, 4])
    width = heads * p.pick([8, 16])
    v_heads = p.pick([4, 2, 8])
    layers = p.pick([2, 1, 3])
    torch.manual_seed(seed)
    encoder = StructureTokenEncoder(d_model=16, n_heads=1, v_heads=2, n_layers=1, d_out=8, n_codes=4096).eval()
    decoder = StructureTokenDecoder(d_model=16, n_heads=2, n_layers=1).eval()
    model = ESM3(d_model=width, n_heads=heads, v_heads=v_heads, n_layers=layers,
                 structure_encoder_fn=lambda device: encoder,
                 structure_decoder_fn=lambda device: decoder,
                 function_decoder_fn=function_decoder, tokenizers=tokenizers()).eval()
    harness.note("model", f"width {width}, heads {heads}, geometric heads {v_heads}, layers {layers}")
    harness.code(
        f"torch.manual_seed({seed})",
        "encoder = StructureTokenEncoder(d_model=16, n_heads=1, v_heads=2, n_layers=1, d_out=8, n_codes=4096).eval()",
        "decoder = StructureTokenDecoder(d_model=16, n_heads=2, n_layers=1).eval()",
        "functions = FunctionTokenDecoder(FunctionTokenDecoderConfig(d_model=16, n_heads=2, n_layers=1)).eval()",
        f"model = ESM3(d_model={width}, n_heads={heads}, v_heads={v_heads}, n_layers={layers}, "
        "structure_encoder_fn=lambda device: encoder, structure_decoder_fn=lambda device: decoder, "
        "function_decoder_fn=lambda device: functions, tokenizers=get_esm3_model_tokenizers()).eval()",
        imports=IMPORTS)
    return model


def backbone(p, length: int):
    """``[length, 3, 3]`` backbone coordinates on a rough chain, with some residues missing.

    Residues sit a few angstrom apart, as in a real chain: the structure code builds a
    frame from N, CA and C, and three atoms on one point have no frame.
    """
    coords = np.zeros((length, 3, 3), dtype=np.float32)
    position = np.zeros(3)
    for i in range(length):
        position = position + np.asarray(p.floats(3, -3.0, 3.0)) + np.array([3.8, 0.0, 0.0])
        coords[i, 1] = position
        coords[i, 0] = position + np.array([-1.2, 0.8, 0.1]) + 0.2 * np.asarray(p.floats(3, -1.0, 1.0))
        coords[i, 2] = position + np.array([1.1, 0.9, -0.2]) + 0.2 * np.asarray(p.floats(3, -1.0, 1.0))
    missing = p.int(0, 3) == 3
    harness.feature("backbone", "missing", missing)
    if missing:
        for i in range(length):
            if p.int(0, 3) == 3:
                coords[i] = np.nan
    return coords


def track_tokens(p, length: int):
    """Token tensors for the tracks of one protein of ``length`` residues, with BOS and EOS."""
    t = tokenizers()
    sequence = [t.sequence.cls_token_id] + [p.int(4, 23) if p.int(0, 4) else t.sequence.mask_token_id
                                            for _ in range(length)] + [t.sequence.eos_token_id]
    out = {"sequence_tokens": torch.tensor([sequence])}
    if p.bool():
        structure = [C.STRUCTURE_BOS_TOKEN] + [p.int(0, 4095) if p.int(0, 4) else C.STRUCTURE_MASK_TOKEN
                                               for _ in range(length)] + [C.STRUCTURE_EOS_TOKEN]
        out["structure_tokens"] = torch.tensor([structure])
    if p.bool():
        out["ss8_tokens"] = torch.tensor([[0] + [p.int(3, 10) for _ in range(length)] + [0]])
    if p.bool():
        out["sasa_tokens"] = torch.tensor([[0] + [p.int(3, 18) for _ in range(length)] + [0]])
    if p.bool():
        coords = np.full((length + 2, 3, 3), np.nan, dtype=np.float32)
        coords[1:-1] = backbone(p, length)
        out["structure_coords"] = torch.tensor(coords)[None]
    harness.feature("tracks", tuple(sorted(out)))
    return out


def close(a, b, tol: float = 2e-4) -> bool:
    a = a.detach().float().numpy().astype(np.float64)
    b = b.detach().float().numpy().astype(np.float64)
    if a.shape != b.shape:
        return False
    scale = max(1.0, float(np.abs(a[np.isfinite(a)]).max()) if np.isfinite(a).any() else 1.0)
    return bool(np.allclose(a, b, rtol=tol, atol=tol * scale, equal_nan=True))


LOGITS = ["sequence_logits", "structure_logits", "secondary_structure_logits", "sasa_logits",
          "function_logits", "residue_logits", "embeddings"]


def text_of(tracks: dict) -> list[str]:
    return [f"{name} = torch.tensor({np.round(value.numpy(), 4).tolist()!r})".replace("nan", "float('nan')")
            for name, value in tracks.items()]


def batching(p, model):
    """A protein in a batch gives the same logits as the same protein alone."""
    length = p.int(1, 8)
    first = track_tokens(p, length)
    second = track_tokens(p, length)
    keys = sorted(set(first) & set(second))
    first = {k: first[k] for k in keys}
    second = {k: second[k] for k in keys}
    batch = {k: torch.cat([first[k], second[k]], dim=0) for k in keys}
    harness.note("batch", f"two proteins of {length} residues, tracks {keys}")
    harness.code(*text_of(first), "alone = model(" + ", ".join(f"{k}={k}" for k in keys) + ")",
                 "# batch: the same tensors with a second protein of the same length stacked below",
                 "together = model(**batch)")
    with harness.rejects(strict=True) as r, torch.no_grad():
        alone = model(**first)
        together = model(**batch)
    if not r.ok:
        return
    for name in LOGITS:
        a, b = getattr(alone, name), getattr(together, name)
        if not torch.isfinite(a).all():
            return
        harness.check(close(a[0], b[0]), f"a protein in a batch gives different {name} from the protein alone",
                      check=f"batch invariance {name}", expected=a[0].numpy(), got=b[0].numpy(), why=WHY)


def rigid(p, model):
    """A rigid motion of the structure changes neither the logits nor the structure tokens."""
    length = p.int(2, 10)
    coords = backbone(p, length)
    r, t = esmgen.rotation(p)
    moved = esmgen.apply_rigid(coords, r, t)
    t_ = tokenizers()
    sequence = torch.tensor([[t_.sequence.cls_token_id] + [p.int(4, 23) for _ in range(length)]
                             + [t_.sequence.eos_token_id]])

    def padded(x):
        full = np.full((length + 2, 3, 3), np.nan, dtype=np.float32)
        full[1:-1] = x
        return torch.tensor(full)[None]

    harness.note("structure", f"{length} residues, {int(np.isnan(coords[:, 1, 0]).sum())} missing")
    harness.code(f"sequence_tokens = torch.tensor({sequence.tolist()!r})",
                 f"coords = torch.tensor({np.round(coords, 4).tolist()!r})".replace("nan", "float('nan')"),
                 f"rotation = torch.tensor({np.round(r, 6).tolist()!r}, dtype=torch.float32)",
                 f"translation = torch.tensor({np.round(t, 4).tolist()!r}, dtype=torch.float32)",
                 "moved = coords @ rotation.T + translation",
                 "pad = lambda x: torch.nn.functional.pad(x, (0, 0, 0, 0, 1, 1), value=float('nan'))[None]",
                 "first = model(sequence_tokens=sequence_tokens, structure_coords=pad(coords))",
                 "second = model(sequence_tokens=sequence_tokens, structure_coords=pad(moved))",
                 "tokens = encoder.encode(coords[None])[1], encoder.encode(moved[None])[1]")
    if p.bool():
        with harness.rejects(strict=True) as rj, torch.no_grad():
            first = model(sequence_tokens=sequence, structure_coords=padded(coords))
            second = model(sequence_tokens=sequence, structure_coords=padded(moved))
        if not rj.ok:
            return
        for name in LOGITS:
            a, b = getattr(first, name), getattr(second, name)
            if not torch.isfinite(a).all():
                return
            harness.check(close(a, b, tol=2e-3), f"moving the structure rigidly changes the {name}",
                          check=f"rigid motion {name}", expected=a.numpy(), got=b.numpy(), why=WHY)
        return
    # Every residue is a neighbour of every other one below 16 residues, so the choice of
    # neighbours cannot change with rounding.
    encoder = model.get_structure_encoder()
    with harness.rejects(strict=True) as rj, torch.no_grad():
        z_first, first = encoder.encode(torch.tensor(coords)[None])
        z_second, second = encoder.encode(torch.tensor(moved)[None])
    if not rj.ok:
        return
    present = torch.tensor(np.isfinite(coords).all(axis=(1, 2)))
    harness.check(torch.equal(first[0][present], second[0][present]),
                  "moving the structure rigidly changes its structure tokens",
                  check="rigid motion structure tokens", expected=first[0].numpy(), got=second[0].numpy(),
                  why=WHY)


def protein(p, length: int, masked: bool = False):
    """An :class:`ESMProtein` with some tracks set, and the line that rebuilds it."""
    mask = (lambda: p.int(0, 2) == 2) if masked else (lambda: False)
    sequence = "".join("_" if mask() else p.pick(esmgen.AMINO_ACIDS) for _ in range(length))
    kwargs = {"sequence": sequence}
    if p.bool():
        kwargs["secondary_structure"] = "".join("_" if mask() else p.pick(SS8) for _ in range(length))
    if p.bool():
        kwargs["sasa"] = [None if mask() else round(p.float(0.0, 300.0), 2) for _ in range(length)]
    harness.note("protein", kwargs)
    harness.code(f"protein = ESMProtein(**{kwargs!r})")
    return ESMProtein(**kwargs), kwargs


def round_trip(p, model):
    """``encode`` then ``decode`` returns what went in."""
    length = p.int(1, 10)
    item, kwargs = protein(p, length)
    harness.code("back = model.decode(model.encode(protein))")
    with harness.rejects(strict=True) as r, torch.no_grad():
        tokens = model.encode(item)
        back = model.decode(tokens)
        again = model.encode(back)
    if not r.ok:
        return
    harness.check(back.sequence == kwargs["sequence"], "encode then decode changes the sequence",
                  check="sequence round trip", expected=kwargs["sequence"], got=back.sequence, why=WHY)
    if "secondary_structure" in kwargs:
        harness.check(back.secondary_structure == kwargs["secondary_structure"],
                      "encode then decode changes the secondary structure", check="secondary structure round trip",
                      expected=kwargs["secondary_structure"], got=back.secondary_structure, why=WHY)
    if "sasa" in kwargs:
        # The surface area is stored as a bin, so the value moves but the bin must not.
        harness.check(again.sasa is not None and torch.equal(tokens.sasa, again.sasa),
                      "encode then decode moves a surface area to another bin", check="sasa round trip",
                      expected=tokens.sasa.numpy(), got=None if again.sasa is None else again.sasa.numpy(),
                      why=WHY)
    harness.check(len(back) == length, "encode then decode changes the length", check="length round trip",
                  expected=length, got=len(back), why=WHY)


def generation(p, model):
    """``generate`` keeps what the prompt gave and fills what it masked."""
    length = p.int(2, 10)
    item, kwargs = protein(p, length, masked=True)
    track = p.pick(["sequence", "secondary_structure", "sasa"])
    if track not in kwargs:
        kwargs[track] = {"sequence": "_" * length, "secondary_structure": "_" * length,
                         "sasa": [None] * length}[track]
        item = ESMProtein(**kwargs)
        harness.code(f"protein = ESMProtein(**{kwargs!r})")
    prompt = kwargs[track]
    masks = sum(1 for x in prompt if x in ("_", None))
    if masks == 0:
        return
    placed = p.int(0, 2) == 0
    harness.feature("generate", "prompt has coordinates", placed)
    if placed:
        # With coordinates in the prompt, generate also reports how far the decoded structure is from them.
        atoms = np.full((length, 37, 3), np.nan, dtype=np.float32)
        atoms[:, :3] = backbone(p, length)
        item = ESMProtein(**kwargs, coordinates=torch.tensor(atoms))
        harness.code(f"atoms = np.full(({length}, 37, 3), np.nan, dtype=np.float32)",
                     f"atoms[:, :3] = np.array({atoms[:, :3].tolist()!r}, dtype=np.float32)",
                     f"protein = ESMProtein(**{kwargs!r}, coordinates=torch.tensor(atoms))")
    config = GenerationConfig(
        track=track,
        num_steps=harness.setting("num_steps", min(masks, p.pick([1, 2, 4, 8])), 1),
        schedule=harness.setting("schedule", p.pick(["cosine", "linear"]), "cosine"),
        strategy=harness.setting("strategy", p.pick(["random", "entropy"]), "random"),
        temperature=harness.setting("temperature", p.pick([1.0, 0.5, 0.0, 2.0]), 1.0),
        temperature_annealing=harness.setting("temperature_annealing", p.bool(), True),
        top_p=harness.setting("top_p", p.pick([1.0, 0.5, 0.1]), 1.0),
    )
    seed = p.int(0, 99)
    harness.note("generate", f"{track}, {masks} of {length} positions masked, {config.num_steps} steps")
    harness.code(f"torch.manual_seed({seed})",
                 f"config = GenerationConfig(track={track!r}, num_steps={config.num_steps}, "
                 f"schedule={config.schedule!r}, strategy={config.strategy!r}, temperature={config.temperature}, "
                 f"temperature_annealing={config.temperature_annealing}, top_p={config.top_p})",
                 "out = model.generate(protein, config)")
    torch.manual_seed(seed)
    with harness.rejects(strict=True) as r, torch.no_grad():
        out = model.generate(item, config)
    if not r.ok:
        return
    harness.check(isinstance(out, ESMProtein), "generate returns an error for a valid prompt",
                  check="generate succeeds", expected="ESMProtein", got=repr(out)[:300], why=WHY)
    if placed and isinstance(out, ESMProtein):
        known = int(np.isfinite(atoms[:, :3]).all(axis=(1, 2)).sum())
        value = None if out.crmsd is None else float(out.crmsd)
        harness.note("crmsd", f"{value} over {known} residues with coordinates")
        if known >= 3:
            harness.check(value is not None and math.isfinite(value) and value >= 0,
                          "generate reports no usable distance to the prompt structure",
                          check="generate crmsd", expected="a finite number, 0 or more", got=value, why=WHY)
    got = getattr(out, track)
    harness.check(got is not None and len(got) == length, f"generate changes the length of the {track} track",
                  check="generate keeps the length", expected=length, got=None if got is None else len(got),
                  why=WHY)
    if track == "sasa":
        return
    kept = all(a == b for a, b in zip(prompt, got) if a != "_")
    harness.check(kept, f"generate changes a {track} position that the prompt gave",
                  check=f"generate keeps the prompt {track}", expected=prompt, got=got, why=WHY)
    harness.check("_" not in got, f"generate leaves a {track} position masked",
                  check=f"generate fills every mask {track}", expected="no '_' left", got=got, why=WHY)
    other = "secondary_structure" if track == "sequence" else "sequence"
    if other in kwargs and "_" not in kwargs[other]:
        harness.check(getattr(out, other) == kwargs[other],
                      f"generating the {track} track changes the {other} track",
                      check=f"generate leaves {other} alone", expected=kwargs[other], got=getattr(out, other),
                      why=WHY)


def sampling(p, model):
    """``forward_and_sample`` changes masked positions only and honours ``invalid_ids``."""
    length = p.int(1, 10)
    item, kwargs = protein(p, length, masked=True)
    t = tokenizers()
    banned = sorted({p.int(4, 23) for _ in range(p.int(0, 12))})
    only_masked = harness.setting("only_sample_masked_tokens", p.bool(), True)
    topk = harness.setting("topk_logprobs", p.pick([0, 1, 3]), 0)
    temperature = harness.setting("temperature", p.pick([1.0, 0.0, 0.5]), 1.0)
    track = SamplingTrackConfig(temperature=temperature, top_p=harness.setting("top_p", p.pick([1.0, 0.5]), 1.0),
                                only_sample_masked_tokens=only_masked, invalid_ids=banned, topk_logprobs=topk)
    config = SamplingConfig(sequence=track,
                            return_per_residue_embeddings=p.bool(), return_mean_embedding=p.bool())
    seed = p.int(0, 99)
    harness.code(f"torch.manual_seed({seed})", "tokens = model.encode(protein)",
                 f"config = SamplingConfig(sequence=SamplingTrackConfig(temperature={temperature}, "
                 f"top_p={track.top_p}, only_sample_masked_tokens={only_masked}, invalid_ids={banned!r}, "
                 f"topk_logprobs={topk}), return_per_residue_embeddings={config.return_per_residue_embeddings}, "
                 f"return_mean_embedding={config.return_mean_embedding})",
                 "out = model.forward_and_sample(tokens, config)")
    torch.manual_seed(seed)
    with harness.rejects(strict=True) as r, torch.no_grad():
        tokens = model.encode(item)
        before = tokens.sequence.clone()
        out = model.forward_and_sample(tokens, config)
    if not r.ok:
        return
    after = out.protein_tensor.sequence
    harness.check(torch.equal(tokens.sequence, before), "forward_and_sample changes the tokens of the caller",
                  check="sampling leaves the input alone", expected=before.numpy(), got=tokens.sequence.numpy(),
                  why=WHY)
    harness.check(after.shape == before.shape, "forward_and_sample changes the length",
                  check="sampling keeps the length", expected=tuple(before.shape), got=tuple(after.shape), why=WHY)
    masked = before == t.sequence.mask_token_id
    if only_masked:
        harness.check(torch.equal(after[~masked], before[~masked]),
                      "forward_and_sample changes a position that was not masked",
                      check="sampling keeps unmasked positions", expected=before.numpy(), got=after.numpy(),
                      why=WHY)
    sampled = after[masked]
    hit = sorted(set(sampled.tolist()) & set(banned))
    harness.check(not hit, "forward_and_sample returns a token listed in invalid_ids",
                  check="sampling honours invalid_ids", expected=f"none of {banned}", got=hit, why=WHY)
    if topk:
        table = out.topk_logprob.sequence if out.topk_logprob is not None else None
        harness.check(table is not None and table.shape[-1] == topk,
                      "forward_and_sample does not return the top-k table that was asked for",
                      check="sampling top-k shape", expected=topk,
                      got=None if table is None else tuple(table.shape), why=WHY)
        if table is not None and torch.isfinite(table).all():
            harness.check(bool((table[..., :-1] >= table[..., 1:] - 1e-6).all()) and float(table.max()) <= 1e-5,
                          "the top-k log probabilities are not sorted or are above zero",
                          check="sampling top-k order", expected="descending, at most 0", got=table.numpy(),
                          why=WHY)
    embedding = out.per_residue_embedding
    harness.check((embedding is not None) == config.return_per_residue_embeddings,
                  "forward_and_sample ignores return_per_residue_embeddings",
                  check="sampling embeddings flag", expected=config.return_per_residue_embeddings,
                  got=embedding is not None, why=WHY)
    harness.check((out.mean_embedding is not None) == config.return_mean_embedding,
                  "forward_and_sample ignores return_mean_embedding", check="sampling mean embedding flag",
                  expected=config.return_mean_embedding, got=out.mean_embedding is not None, why=WHY)


def logits(p, model):
    """``logits`` returns the tracks that were asked for, one row per position."""
    length = p.int(1, 10)
    item, _kwargs = protein(p, length, masked=True)
    flags = {name: p.bool() for name in ("sequence", "structure", "secondary_structure", "sasa", "function",
                                         "residue_annotations", "return_embeddings")}
    harness.code(f"out = model.logits(model.encode(protein), LogitsConfig(**{flags!r}))")
    with harness.rejects(strict=True) as r, torch.no_grad():
        tokens = model.encode(item)
        out = model.logits(tokens, LogitsConfig(**flags))
    if not r.ok:
        return
    for name in ("sequence", "structure", "secondary_structure", "sasa", "function"):
        value = getattr(out.logits, name)
        harness.check((value is not None) == flags[name], f"logits ignores the {name} flag",
                      check=f"logits flag {name}", expected=flags[name], got=value is not None, why=WHY)
        if value is not None:
            harness.check(value.shape[-2 if name != "function" else 1] == length + 2 or value.shape[1] == length + 2,
                          f"the {name} logits do not have one row per position",
                          check=f"logits rows {name}", expected=length + 2, got=tuple(value.shape), why=WHY)
    harness.check((out.embeddings is not None) == flags["return_embeddings"], "logits ignores return_embeddings",
                  check="logits embeddings flag", expected=flags["return_embeddings"],
                  got=out.embeddings is not None, why=WHY)
    harness.check((out.residue_annotation_logits is not None) == flags["residue_annotations"],
                  "logits ignores the residue_annotations flag", check="logits flag residue_annotations",
                  expected=flags["residue_annotations"], got=out.residue_annotation_logits is not None, why=WHY)


def structure_decoding(p, model):
    """The structure decoder returns one residue per token and scores inside their ranges."""
    length = p.int(1, 10)
    structure = [C.STRUCTURE_BOS_TOKEN] + [p.int(0, 4095) for _ in range(length)] + [C.STRUCTURE_EOS_TOKEN]
    sequence = "".join(p.pick(esmgen.AMINO_ACIDS) for _ in range(length))
    t = tokenizers()
    tokens = ESMProteinTensor(sequence=torch.tensor(t.sequence.encode(sequence)),
                              structure=torch.tensor(structure))
    harness.code(f"tokens = ESMProteinTensor(sequence=torch.tensor(model.tokenizers.sequence.encode({sequence!r})), "
                 f"structure=torch.tensor({structure!r}))",
                 "out = model.decode(tokens)")
    with harness.rejects(strict=True) as r, torch.no_grad():
        out = model.decode(tokens)
        encoded = model.encode(out)
    if not r.ok:
        return
    harness.check(out.sequence == sequence, "decode changes the sequence", check="decode sequence",
                  expected=sequence, got=out.sequence, why=WHY)
    coords = out.coordinates
    harness.check(coords is not None and tuple(coords.shape) == (length, 37, 3),
                  "decode does not return one residue of 37 atoms per structure token",
                  check="decoded coordinates shape", expected=(length, 37, 3),
                  got=None if coords is None else tuple(coords.shape), why=WHY)
    if out.plddt is not None and torch.isfinite(out.plddt).all():
        harness.check(len(out.plddt) == length and float(out.plddt.min()) >= 0.0
                      and float(out.plddt.max()) <= 1.0 + 1e-5,
                      "the decoded pLDDT is not one value between 0 and 1 per residue", check="decoded plddt",
                      expected=f"{length} values in [0, 1]", got=out.plddt.numpy(), why=WHY)
    if out.ptm is not None and torch.isfinite(out.ptm).all():
        harness.check(-1e-6 <= float(out.ptm) <= 1.0 + 1e-5, "the decoded pTM is outside 0 to 1",
                      check="decoded ptm", expected="0 <= pTM <= 1", got=float(out.ptm), why=WHY)
    harness.check(encoded.structure is not None and len(encoded.structure) == length + 2,
                  "encoding the decoded structure gives a different number of tokens",
                  check="structure re-encode length", expected=length + 2,
                  got=None if encoded.structure is None else len(encoded.structure), why=WHY)


def conversions(p, model):
    """``ESMProtein`` built from a chain gives the chain back, also through PDB text."""
    chain, lines = esmgen.chain(p, 1, 8)
    harness.code(*lines, "protein = ESMProtein.from_protein_chain(chain)", "back = protein.to_protein_chain()",
                 imports=esmgen.IMPORTS)
    with harness.rejects(strict=True) as r:
        item = ESMProtein.from_protein_chain(chain)
        back = item.to_protein_chain()
        copy = item.copy()
    if not r.ok:
        return
    harness.check(item.sequence == chain.sequence and len(item) == len(chain),
                  "ESMProtein.from_protein_chain changes the sequence", check="protein from chain sequence",
                  expected=chain.sequence, got=item.sequence, why=WHY)
    harness.check(back.sequence == chain.sequence and esmgen.close(back.atom37_positions, chain.atom37_positions),
                  "ESMProtein.to_protein_chain changes the coordinates", check="protein to chain coordinates",
                  expected=chain.atom37_positions, got=back.atom37_positions, why=WHY)
    harness.check(copy.sequence == item.sequence and copy.coordinates is not item.coordinates
                  and torch.equal(torch.nan_to_num(copy.coordinates), torch.nan_to_num(item.coordinates)),
                  "ESMProtein.copy does not return an independent equal copy", check="protein copy", why=WHY)
    if not np.isfinite(chain.atom37_positions).any() or np.abs(np.nan_to_num(chain.atom37_positions)).max() > 9e3:
        return  # PDB columns hold four digits before the point
    with harness.rejects(strict=True) as r:
        text = item.to_pdb_string()
        again = ESMProtein.from_pdb(io.StringIO(text))
    if not r.ok:
        return
    resolved = np.isfinite(chain.atom37_positions).all(-1).any(-1)
    expected = "".join(aa for aa, keep in zip(chain.sequence, resolved) if keep)
    harness.check(again.sequence == expected, "writing and reading PDB text changes the sequence",
                  check="protein pdb round trip", expected=expected, got=again.sequence, why=WHY)


def annotations(p, model):
    """Function annotations become one row of tokens per position and decode inside the protein."""
    length = p.int(2, 12)
    sequence = "".join(p.pick(esmgen.AMINO_ACIDS) for _ in range(length))
    t = tokenizers()
    labels = t.function.interpro_labels
    words = t.function.keyword_vocabulary
    items = []
    for _ in range(p.int(1, 3)):
        start = p.int(1, length)
        end = p.int(start, length)
        label = labels[p.int(0, len(labels) - 1)] if p.bool() else words[p.int(0, len(words) - 1)]
        items.append(FunctionAnnotation(label=label, start=start, end=end))
    harness.note("annotations", [(a.label, a.start, a.end) for a in items])
    harness.code(f"protein = ESMProtein(sequence={sequence!r}, function_annotations=["
                 + ", ".join(f"FunctionAnnotation({a.label!r}, {a.start}, {a.end})" for a in items) + "])",
                 "tokens = model.encode(protein)", "back = model.decode(tokens)",
                 imports=["from esm.utils.types import FunctionAnnotation"])
    item = ESMProtein(sequence=sequence, function_annotations=items)
    with harness.rejects(strict=True) as r, torch.no_grad():
        tokens = model.encode(item)
        again = model.encode(item)
        back = model.decode(tokens)
    if not r.ok:
        return
    harness.check(tokens.function is not None and tuple(tokens.function.shape) == (length + 2, 8),
                  "the function tokens do not have one row of 8 tokens per position",
                  check="function token shape", expected=(length + 2, 8),
                  got=None if tokens.function is None else tuple(tokens.function.shape), why=WHY)
    harness.check(torch.equal(tokens.function, again.function)
                  and torch.equal(tokens.residue_annotations, again.residue_annotations),
                  "encoding the same annotations twice gives different tokens", check="function tokens repeat",
                  why=WHY)
    low, high = int(tokens.function.min()), int(tokens.function.max())
    harness.check(0 <= low and high < len(t.function.vocab), "a function token is outside the vocabulary",
                  check="function token range", expected=f"0 to {len(t.function.vocab) - 1}", got=(low, high),
                  why=WHY)
    outside = [(a.label, a.start, a.end) for a in back.function_annotations or []
               if not 1 <= a.start <= a.end <= length][:5]
    harness.check(not outside, "a decoded function annotation lies outside the protein",
                  check="decoded annotation range", expected=f"1 <= start <= end <= {length}", got=outside,
                  why=WHY)
    harness.check(back.sequence == sequence, "decoding with function annotations changes the sequence",
                  check="annotation decode sequence", expected=sequence, got=back.sequence, why=WHY)


def residue_sites(p, model):
    """Residue annotations (InterPro sites) become one token per position with the labels of that position."""
    t = tokenizers().residue_annotations
    known = sorted(t._description2label)
    length = p.int(1, 10)
    sequence = "".join(p.pick(esmgen.AMINO_ACIDS) for _ in range(length))
    want = [set() for _ in range(length)]
    sample = {"interpro_site_descriptions": [], "interpro_site_starts": [], "interpro_site_ends": [], "interpro_site_residues": []}
    mismatch = False
    for _ in range(p.int(0, 4)):
        start = p.int(1, length)
        end = p.int(start, length)
        description = known[p.int(0, len(known) - 1)] if p.int(0, 4) else "a site that no table lists"
        residues = sequence[start - 1:end]
        flaw = p.pick(["", "", "", "", "range", "text", "count", "residue"])
        harness.feature("site", flaw, description in t._description2label)
        first, last = start, end
        if flaw == "range":
            first, last = p.pick([(0, end), (start, length + 1), (end + 1, start)])
        elif flaw == "text":
            first = p.pick(["", "x", None])
        elif flaw == "count":
            residues = residues + "A"
        elif flaw == "residue":
            other = "W" if residues[0] != "W" else "Y"
            residues = other + residues[1:]
            mismatch = True
        if not flaw:
            label = t._description2label[description] if description in t._description2label else None
            token_id = t.vocab_to_index["<unk>"] if label is None else len(t.special_tokens) + 1 + t._labels.index(label)
            for i in range(start - 1, end):
                want[i].add(token_id)
        sample["interpro_site_descriptions"].append(description)
        sample["interpro_site_starts"].append(str(first) if p.bool() and first is not None else first)
        sample["interpro_site_ends"].append(last)
        sample["interpro_site_residues"].append(residues)
    whole = p.pick(["", "", "", "none", "missing field", "ragged"])
    if whole == "none":
        sample = None
    elif whole == "missing field":
        sample[p.pick(sorted(sample))] = None
    elif whole == "ragged":
        sample["interpro_site_ends"] = sample["interpro_site_ends"] + [1]
    strict = p.bool()
    harness.note("sites", sample)
    harness.code("from esm.tokenization.residue_tokenizer import ResidueAnnotationsTokenizer",
                 "tokenizer = ResidueAnnotationsTokenizer()",
                 f"tokens = tokenizer.tokenize({sample!r}, {sequence!r}, fail_on_mismatch={strict})",
                 "print(tokens)", "print(tokenizer.encode(tokens))")
    why = ("A site annotation tells ESM3 which residues are, for example, an active site. A label on another "
           "residue, or a label that is lost, prompts the model with another protein function.")
    out = io.StringIO()
    with harness.rejects(ValueError) as r, contextlib.redirect_stdout(out):
        tokens = t.tokenize(sample, sequence, fail_on_mismatch=strict)
    # a site whose residues differ from the sequence drops the whole sample, but only when the tokenizer reaches it
    if whole:
        harness.check(r.ok and tokens == ["<pad>"] * length, "a sample without complete site fields is not read as not annotated",
                      check="sites: incomplete sample", expected=["<pad>"] * length, got=tokens if r.ok else repr(r.error), why=why)
        return
    if mismatch:
        harness.check((not r.ok) if strict else tokens == ["<pad>"] * length,
                      "a site whose residues differ from the sequence is not refused", check="sites: residue mismatch",
                      expected="ValueError" if strict else ["<pad>"] * length, got=tokens if r.ok else repr(r.error),
                      why="The residues of a site are the check that the annotation belongs to this sequence.")
        return
    harness.check(r.ok, "tokenize refuses sites that match the sequence", check="sites: accepted", expected="tokens", got=repr(r.error), why=why)
    if not r.ok:
        return
    got = [set() if token == "<none>" else {int(x) for x in token[4:-1].split(",")} if token.startswith("<ra:") else token for token in tokens]
    harness.check(got == want, "a residue gets other site labels than the sites that cover it", check="sites: labels per residue",
                  expected=[sorted(x) for x in want], got=[sorted(x) if isinstance(x, set) else x for x in got], why=why)
    encoded = t.encode(tokens)
    pad = t.vocab_to_index["<pad>"]
    none = t.vocab_to_index["<none>"]
    rows = [set(row) - {pad} for row in encoded.tolist()]
    harness.check(tuple(encoded.shape) == (length + 2, t.max_annotations) and rows[0] == set() and rows[-1] == set()
                  and rows[1:-1] == [x or {none} for x in want],
                  "the encoded site tokens are not the labels of each residue between two padding rows", check="sites: encoded rows",
                  expected=[sorted(x or {none}) for x in want], got=[sorted(x) for x in rows], why=why)
    if any(t.vocab_to_index["<unk>"] in x for x in want):
        return  # a site without a label is stored as the special token <unk>
    harness.check(t.get_special_tokens_mask(encoded).tolist() == [True] + [False] * length + [True],
                  "the special token mask of the site tokens marks a residue or misses a padding row", check="sites: special mask",
                  expected=[True] + [False] * length + [True], got=t.get_special_tokens_mask(encoded).tolist(), why=why)


def tracks(p, model):
    """Sampling of every track at once keeps what was given, and returns values of each track's own kind"""
    length = p.int(2, 8)
    item, kwargs = protein(p, length, masked=True)
    chosen = [t for t in ("sequence", "structure", "secondary_structure", "sasa", "function") if p.int(0, 2)] or ["sasa"]
    for track in ("secondary_structure", "sasa"):
        if track in chosen and track not in kwargs:
            kwargs[track] = "_" * length if track == "secondary_structure" else [None] * length
    item = ESMProtein(**kwargs)
    settings = dict(temperature=p.pick([1.0, 0.0, 0.7]), only_sample_masked_tokens=p.bool())
    seed = p.int(0, 99)
    harness.note("sampled tracks", {"tracks": chosen, **settings, "seed": seed})
    harness.code(f"protein = ESMProtein(**{kwargs!r})", f"torch.manual_seed({seed})", "tokens = model.encode(protein)",
                 f"config = SamplingConfig(**{{t: SamplingTrackConfig(**{settings!r}) for t in {chosen!r}}})", "out = model.forward_and_sample(tokens, config)")
    t = tokenizers()
    with harness.rejects(strict=True) as r, torch.no_grad():
        tokens = model.encode(item)
        if tokens.structure is None and "structure" in chosen:
            tokens.structure = torch.full((length + 2,), t.structure.mask_token_id)
            tokens.structure[0], tokens.structure[-1] = t.structure.bos_token_id, t.structure.eos_token_id
        before = {k: None if getattr(tokens, k) is None else getattr(tokens, k).clone() for k in ("sequence", "structure", "secondary_structure", "sasa", "function", "residue_annotations")}
        torch.manual_seed(seed)
        out = model.forward_and_sample(tokens, SamplingConfig(**{k: SamplingTrackConfig(**settings) for k in chosen}))
    if not r.ok:
        return
    new = out.protein_tensor
    for name, old in before.items():
        value = getattr(tokens, name)
        harness.check((value is None) == (old is None) and (old is None or torch.equal(value, old)), "forward_and_sample changes the tokens of the caller", check=f"tracks: input {name}", expected=old, got=value, why=WHY)
        if name not in chosen and name != "residue_annotations":
            value = getattr(new, name)  # a track that was not given comes back filled with its default tokens
            harness.check(old is None or (value is not None and torch.equal(value, old)), "forward_and_sample changes a track that it was not asked to sample", check=f"tracks: kept {name}", expected=old, got=value, why=WHY)
    for name in ("sequence", "structure", "secondary_structure"):
        if name in chosen and settings["only_sample_masked_tokens"] and before[name] is not None:
            known = before[name] != getattr(t, name).mask_token_id
            harness.check(torch.equal(getattr(new, name)[known], before[name][known]), "forward_and_sample changes a position that was not masked", check=f"tracks: unmasked {name}", expected=before[name].numpy(), got=getattr(new, name).numpy(), why=WHY)
    if "sasa" in chosen:
        value = new.sasa
        inside = value[1:-1]
        harness.check(value.shape == (length + 2,) and bool(((inside >= 0) | torch.isinf(inside)).all()), "A sampled surface area is negative or not a number", check="tracks: surface areas", expected="zero or more", got=value.numpy(), why=WHY)
    if "function" in chosen:
        harness.check(new.function.shape[0] == length + 2 and new.residue_annotations.shape[0] == length + 2, "The sampled annotations have another length than the protein", check="tracks: annotations", expected=length + 2, got=(tuple(new.function.shape), tuple(new.residue_annotations.shape)), why=WHY)


FUNCTIONS = [batching, rigid, round_trip, generation, sampling, logits, structure_decoding, conversions,
             annotations, residue_sites, tracks]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    model = build(p)
    fn(p, model)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=60)
