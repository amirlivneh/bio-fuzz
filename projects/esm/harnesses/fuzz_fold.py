#!/usr/bin/env python3
"""Fuzz a whole ESMFold2 fold on random weights: seeds, chunking, padding, decoding.

A fold runs an atom encoder, a language model, the pair trunk, a diffusion sampler and a
confidence head in one call. Each of them has switches that trade memory for speed, and
none of the switches may change the structure that comes out. A fold that depends on the
chunk size, on the padding of a batch or on what ran before it returns a different
protein for the same question, and nothing in the output says so.

Each input builds a small model with random weights from a drawn configuration (release
or experimental, with or without the MSA encoder, the language model encoder and the
confidence head), draws a complex of protein, RNA, DNA and ligand chains, and checks one
property:

1. The same seed gives the same structure and scores, and a fold leaves the random
   generators of the caller where they were.
2. ``set_chunk_size`` does not change the fold.
3. ``set_memory_mode("big")`` and ``set_kernel_backend("fused")`` do not change the fold.
4. A complex folded in a batch with a larger one, behind masked tokens and atoms, gives
   the distogram it gives alone (experimental model).
5. The decoded result has one atom per real atom, the chains that were asked for, one
   result per diffusion sample, scores inside their ranges, and ``include_embeddings``
   returns the pooled pair state without changing the structure.
6. Saving the weights and the configuration and loading them with ``from_pretrained``
   gives the same fold.
7. ``prepare_protein_features`` promises the features of ``ESMFold2InputBuilder`` for
   one protein chain; the two are compared, and ``infer_protein_as_pdb`` writes one atom
   line per real atom with the residues of the sequence.

8. Language model states computed ahead of the fold, and residue types given as one-hot
   rows, give the same fold as the plain input, and the ``seed`` argument of the
   experimental model fixes the sampled structure.

The published weights are not downloaded: every property here holds for any weights.
"""

import os
import tempfile

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import foldgen  # noqa: E402 - imports esm in an order that avoids its import cycle
    from esm.models.esmfold2.config import EsmFold2Config
    from esm.models.esmfold2.layers import NUM_RES_TYPES, compute_lm_hidden_states, maybe_apply_msa_column_masking, maybe_subsample_msa
    from esm.models.esmfold2.processor import ESMFold2InputBuilder
    from esm.models.esmfold2.protein_utils import prepare_protein_features
    from esm.utils.msa.msa import MSA
    from esm.utils.structure.input_builder import (
        DNAInput,
        LigandInput,
        ProteinInput,
        RNAInput,
        StructurePredictionInput,
    )

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = foldgen.IMPORTS + [
    "from esm.utils.msa.msa import MSA",
    "from esm.utils.structure.input_builder import ProteinInput, RNAInput, DNAInput, LigandInput, "
    "StructurePredictionInput",
]

SMILES = ["C", "CCO", "c1ccccc1", "N"]

WHY = (
    "The fold is the answer a user reads. If it changes with a memory setting, the padding "
    "of a batch or an earlier call, two runs of one question give two different proteins."
)

# Outputs compared between two runs that must agree.
COMPARED = ["sample_atom_coords", "plddt", "pae", "pde", "ptm", "iptm", "distogram_logits"]

_BUILDER = None


def builder():
    global _BUILDER
    if _BUILDER is None:
        _BUILDER = ESMFold2InputBuilder()
    return _BUILDER


def chains(p):
    """A small complex and the lines that rebuild it."""
    items, lines = [], []
    names = iter("ABCD")
    for index in range(p.int(1, 3)):
        kind = p.pick(["protein", "protein", "rna", "dna", "ligand"])
        harness.feature("chain", kind)
        chain_id = next(names)
        if kind == "protein":
            sequence = esmgen.sequence(p, p.pick([3, 3, 2, 4, 5]))
            msa = None
            if p.bool():
                rows = [sequence] + ["".join(p.pick(esmgen.AMINO_ACIDS + "-") for _ in sequence)
                                     for _ in range(p.int(1, 2))]
                msa = MSA.from_sequences(rows)
                lines.append(f"msa_{index} = MSA.from_sequences({rows!r})")
            items.append(ProteinInput(id=chain_id, sequence=sequence, msa=msa))
            lines.append(f"chain_{index} = ProteinInput(id={chain_id!r}, sequence={sequence!r}, "
                         f"msa={f'msa_{index}' if msa is not None else None})")
        elif kind in ("rna", "dna"):
            alphabet = "ACGU" if kind == "rna" else "ACGT"
            sequence = "".join(p.pick(alphabet) for _ in range(p.pick([2, 1, 3, 4])))
            cls = RNAInput if kind == "rna" else DNAInput
            items.append(cls(id=chain_id, sequence=sequence))
            lines.append(f"chain_{index} = {cls.__name__}(id={chain_id!r}, sequence={sequence!r})")
        else:
            smiles = p.pick(SMILES)
            items.append(LigandInput(id=chain_id, smiles=smiles))
            lines.append(f"chain_{index} = LigandInput(id={chain_id!r}, smiles={smiles!r})")
    lines.append(f"prediction_input = StructurePredictionInput(sequences=["
                 f"{', '.join(f'chain_{i}' for i in range(len(items)))}])")
    harness.note("chains", [(type(i).__name__, i.id, getattr(i, "sequence", getattr(i, "smiles", "")))
                            for i in items])
    return StructurePredictionInput(sequences=items), lines


def options(p) -> dict:
    """The inference settings of one fold."""
    return dict(
        num_loops=harness.setting("num_loops", p.pick([1, 0, 2]), 1),
        num_sampling_steps=harness.setting("num_sampling_steps", p.pick([2, 1, 3]), 2),
        noise_scale=harness.setting("noise_scale", p.pick([None, 0.0, 1.0]), None),
        step_scale=harness.setting("step_scale", p.pick([None, 1.0, 1.5]), None),
        lm_mask_pct=harness.setting("lm_mask_pct", p.pick([None, 0.0]), None),
        msa_column_mask_rate=0.0,
    )


def forward(model, features, noise: int, **kwargs):
    """One forward pass from a fixed seed, so two calls draw the same noise."""
    torch.manual_seed(noise)
    tensors = {k: v for k, v in features.items() if isinstance(v, torch.Tensor)}
    with torch.no_grad():
        return model(**tensors, **{k: v for k, v in kwargs.items() if v is not None})


def call_text(kwargs: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in kwargs.items() if v is not None)


def close(a, b, tol: float = 2e-3) -> bool:
    a = a.detach().float().numpy().astype(np.float64)
    b = b.detach().float().numpy().astype(np.float64)
    if a.shape != b.shape:
        return False
    scale = max(1.0, float(np.abs(a[np.isfinite(a)]).max()) if np.isfinite(a).any() else 1.0)
    return bool(np.allclose(a, b, rtol=tol, atol=tol * scale, equal_nan=True))


def same_outputs(base, other, summary: str, check: str, features, rows=None):
    """Every compared output of ``other`` equals the one of ``base``.

    The coordinates of the empty atom slots at the end are left out. The sampler turns the whole
    array to fit the real atoms, and two atoms leave the turn around their own axis open, so
    rounding decides where the empty slots go.
    """
    real = features["atom_attention_mask"][0].bool()
    for key in COMPARED:
        first, second = base.get(key), other.get(key)
        if not isinstance(first, torch.Tensor) or not isinstance(second, torch.Tensor):
            harness.check((first is None) == (second is None), f"{summary}: {key} is returned by one run only",
                          check=f"{check} keys", expected=type(first).__name__, got=type(second).__name__,
                          why=WHY)
            continue
        if key == "sample_atom_coords" and first.shape == second.shape:
            first, second = first[..., real, :], second[..., real, :]
        if rows is not None:
            first, second = rows(key, first), rows(key, second)
        if not torch.isfinite(first).all():
            # Random weights can overflow; what an overflow turns into is not a fold.
            harness.feature("fold", "overflow")
            return
        harness.check(close(first, second), f"{summary}: {key} differs", check=f"{check} {key}",
                      expected=first.float().numpy(), got=second.float().numpy(), why=WHY)


def prepared(p, model):
    prediction, lines = chains(p)
    seed = p.int(0, 9)
    kwargs = options(p)
    harness.code(*lines, f"features, chain_infos = builder.prepare_input(prediction_input, seed={seed})",
                 imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        features, infos = builder().prepare_input(prediction, seed=seed)
    if not r.ok:
        return None
    return prediction, features, infos, seed, kwargs


def repeat(p, model):
    """The same seed gives the same fold, and the caller's generators are left alone."""
    drawn = prepared(p, model)
    if drawn is None:
        return
    prediction, _features, _infos, seed, kwargs = drawn
    kwargs = {k: v for k, v in kwargs.items() if k != "lm_mask_pct" and v is not None}
    dropout = harness.setting("lm_dropout", p.pick([0.3, 0.0, None]), 0.3)
    harness.code(f"first = builder.fold(model, prediction_input, seed={seed}, lm_dropout={dropout!r}, "
                 f"{call_text(kwargs)})",
                 f"second = builder.fold(model, prediction_input, seed={seed}, lm_dropout={dropout!r}, "
                 f"{call_text(kwargs)})")
    torch.manual_seed(1234)
    np.random.seed(1234)
    state = torch.random.get_rng_state().clone()
    numpy_state = np.random.get_state()[1].copy()
    with harness.rejects(strict=True) as r:
        first = builder().fold(model, prediction, seed=seed, lm_dropout=dropout, **kwargs)
        second = builder().fold(model, prediction, seed=seed, lm_dropout=dropout, **kwargs)
    if not r.ok:
        return
    harness.check(torch.equal(state, torch.random.get_rng_state())
                  and np.array_equal(numpy_state, np.random.get_state()[1]),
                  "a seeded fold moves the random generators of the caller",
                  check="fold restores the generators", why=WHY)
    a, b = first.complex.atom_positions, second.complex.atom_positions
    if not np.isfinite(a).all():
        return
    harness.check(np.array_equal(a, b), "two folds with the same seed give different coordinates",
                  check="fold is repeatable", expected=a, got=b, why=WHY)
    for name in ("plddt", "pae"):
        x, y = getattr(first, name), getattr(second, name)
        if x is not None and torch.isfinite(x).all():
            harness.check(y is not None and torch.equal(x, y),
                          f"two folds with the same seed give a different {name}",
                          check=f"fold is repeatable {name}", expected=x.numpy(),
                          got=None if y is None else y.numpy(), why=WHY)


def switch(p, model, name: str, value, text: str):
    drawn = prepared(p, model)
    if drawn is None:
        return
    _prediction, features, _infos, _seed, kwargs = drawn
    noise = p.int(0, 99)
    harness.code("def run():",
                 f"    torch.manual_seed({noise})",
                 "    with torch.no_grad():",
                 f"        return model(**features, {call_text(kwargs)})",
                 f"model.{name}(None)" if name != "set_memory_mode" else "model.set_memory_mode(None)",
                 "base = run()",
                 f"model.{text}",
                 "other = run()")
    with harness.rejects(strict=True) as r:
        getattr(model, name)(None)
        base = forward(model, features, noise, **kwargs)
        getattr(model, name)(value)
        other = forward(model, features, noise, **kwargs)
    if not r.ok:
        return
    same_outputs(base, other, f"{text} changes the fold", check=name, features=features)


def chunking(p, model):
    """``set_chunk_size`` does not change the fold."""
    size = harness.setting("chunk_size", p.pick([1, 2, 3, 4, 64]), 64)
    switch(p, model, "set_chunk_size", size, f"set_chunk_size({size})")


def modes(p, model):
    """The memory mode and the kernel backend do not change the fold."""
    if p.bool() and hasattr(model, "set_memory_mode"):  # the release model only
        switch(p, model, "set_memory_mode", "big", 'set_memory_mode("big")')
    else:
        switch(p, model, "set_kernel_backend", "fused", 'set_kernel_backend("fused")')


# Features with one entry per token on their last axis, per atom, and the square ones.
PER_TOKEN = ["token_index", "residue_index", "asym_id", "entity_id", "sym_id", "mol_type", "res_type",
             "token_attention_mask", "pocket_feature", "distogram_atom_idx", "deletion_mean", "input_ids",
             "msa", "deletion_value", "has_deletion", "msa_attention_mask"]
PER_ATOM = ["ref_element", "ref_charge", "ref_space_uid", "atom_attention_mask", "atom_to_token"]
PER_ROW = ["msa", "deletion_value", "has_deletion", "msa_attention_mask"]


def grow(value, axis: int, size: int, fill=0):
    """``value`` with ``axis`` padded at its end to ``size``."""
    extra = size - value.shape[axis]
    if extra <= 0:
        return value
    shape = list(value.shape)
    shape[axis] = extra
    return torch.cat([value, value.new_full(shape, fill)], dim=axis)


def padded(features, tokens: int, atoms: int, rows: int, pad_id: int):
    """``features`` padded with masked tokens, atoms and alignment rows, as a batch needs."""
    out = {}
    for key, value in features.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key in PER_ROW:
            value = grow(value, 1, rows)
        if key in PER_TOKEN:
            value = grow(value, value.dim() - 1, tokens, pad_id if key == "input_ids" else 0)
        elif key in PER_ATOM:
            value = grow(value, 1, atoms)
        elif key in ("ref_pos", "ref_atom_name_chars", "frames_idx"):
            value = grow(value, 1, atoms if key != "frames_idx" else tokens)
        elif key in ("token_bonds", "disto_cond", "disto_cond_mask"):
            value = grow(grow(value, 1, tokens), 2, tokens)
        elif key in ("gt_coords",):
            value = grow(value, 2, atoms)
        elif key == "is_resolved":
            value = grow(value, 1, atoms)
        out[key] = value
    return out


def batching(p, model):
    """A complex folded in a batch with a larger one gives the fold it gives alone.

    The smaller complex ends in masked tokens and masked atoms, which is what
    ``token_attention_mask`` and ``atom_attention_mask`` are for. The distogram is
    compared, because it comes from the trunk alone: the sampler draws noise for the whole
    batch, so the coordinates differ by design. The release model also starts its pair
    state from random numbers drawn for the whole batch, so only the experimental model
    is checked.
    """
    if not isinstance(model, foldgen.EsmFold2ExperimentalModel):
        return
    first = prepared(p, model)
    second = prepared(p, model)
    if first is None or second is None:
        return
    kwargs = first[4]
    small, large = sorted([first[1], second[1]], key=lambda f: f["token_attention_mask"].shape[1])
    tokens = small["token_attention_mask"].shape[1]
    all_tokens = large["token_attention_mask"].shape[1]
    atoms = max(small["atom_attention_mask"].shape[1], large["atom_attention_mask"].shape[1])
    rows = max(small["msa"].shape[1], large["msa"].shape[1])
    noise = p.int(0, 99)
    alone = padded(small, tokens, atoms, small["msa"].shape[1], pad_id=1)
    pair = [padded(small, all_tokens, atoms, rows, pad_id=1), padded(large, all_tokens, atoms, rows, pad_id=1)]
    batch = {key: torch.cat([pair[0][key], pair[1][key]], dim=0) for key in pair[0]}
    harness.note("batch", f"{tokens} tokens alone, in a batch with {all_tokens} tokens, {atoms} atom slots")
    harness.code("# features: the first complex. batch: both complexes, padded to one size with masked",
                 "# tokens, atoms and alignment rows, and stacked on the first axis.",
                 "def run(features):",
                 f"    torch.manual_seed({noise})",
                 "    with torch.no_grad():",
                 f"        return model(**features, {call_text(kwargs)})",
                 "alone, together = run(features), run(batch)")
    with harness.rejects(strict=True) as r:
        base = forward(model, alone, noise, **kwargs)
        other = forward(model, batch, noise, **kwargs)
    if not r.ok:
        return
    one, two = base["distogram_logits"][0], other["distogram_logits"][0, :tokens, :tokens]
    if not torch.isfinite(one).all():
        return
    harness.check(close(one, two), "folding a complex in a batch with a larger one changes its distogram",
                  check="batch invariance distogram", expected=one.float().numpy(),
                  got=two.float().numpy(), why=WHY)


def decoding(p, model):
    """The decoded result matches the input: atoms, chains, samples, score ranges."""
    drawn = prepared(p, model)
    if drawn is None:
        return
    prediction, features, infos, seed, kwargs = drawn
    kwargs = {k: v for k, v in kwargs.items() if k != "lm_mask_pct" and v is not None}
    samples = harness.setting("num_diffusion_samples", p.pick([1, 2, 3]), 1)
    embeddings = harness.setting("include_embeddings", p.bool(), False)
    harness.code(f"result = builder.fold(model, prediction_input, seed={seed}, lm_dropout=0.0, "
                 f"num_diffusion_samples={samples}, include_embeddings={embeddings}, {call_text(kwargs)})")
    with harness.rejects(strict=True) as r:
        result = builder().fold(model, prediction, seed=seed, lm_dropout=0.0, num_diffusion_samples=samples,
                                include_embeddings=embeddings, **kwargs)
        plain = builder().fold(model, prediction, seed=seed, lm_dropout=0.0, num_diffusion_samples=samples,
                               **kwargs)
    if not r.ok:
        return
    results = result if isinstance(result, list) else [result]
    plains = plain if isinstance(plain, list) else [plain]
    harness.check(len(results) == samples and isinstance(result, list) == (samples > 1),
                  "the fold returns a different number of results from the samples asked for",
                  check="fold sample count", expected=samples, got=len(results), why=WHY)
    atoms = int(features["atom_attention_mask"].sum())
    tokens = int(features["token_attention_mask"].sum())
    asked = [item.id for item in prediction.sequences]
    for one, other in zip(results, plains):
        positions = one.complex.atom_positions
        harness.check(len(positions) == atoms, "the decoded complex has a different number of atoms from the input",
                      check="decoded atom count", expected=atoms, got=len(positions), why=WHY)
        got = list(dict.fromkeys(one.complex.chain_id_per_token.tolist())) \
            if hasattr(one.complex, "chain_id_per_token") else None
        if got is not None:
            harness.check(got == asked, "the decoded complex has different chains from the input",
                          check="decoded chains", expected=asked, got=got, why=WHY)
        if not np.isfinite(positions).all():
            continue
        if embeddings:
            harness.check(np.array_equal(positions, other.complex.atom_positions),
                          "include_embeddings changes the coordinates", check="embeddings leave the fold alone",
                          expected=other.complex.atom_positions, got=positions, why=WHY)
            pooled = one.output_embedding_pair_pooled
            harness.check(pooled is not None and pooled.shape[0] == tokens,
                          "include_embeddings does not return one pooled pair state per token",
                          check="pooled embedding shape", expected=tokens,
                          got=None if pooled is None else tuple(pooled.shape), why=WHY)
        else:
            harness.check(one.output_embedding_pair_pooled is None,
                          "the pooled pair state is returned without include_embeddings",
                          check="embeddings only on request", why=WHY)
        if one.plddt is not None and torch.isfinite(one.plddt).all():
            low, high = float(one.plddt.min()), float(one.plddt.max())
            harness.check(0.0 <= low and high <= 1.0 + 1e-5, "pLDDT is outside 0 to 1",
                          check="plddt range", expected="0 <= pLDDT <= 1", got=(low, high), why=WHY)
        for name in ("ptm", "iptm"):
            value = getattr(one, name)
            if value is not None and np.isfinite(value):
                harness.check(-1e-6 <= value <= 1.0 + 1e-5, f"{name} is outside 0 to 1", check=f"{name} range",
                              expected="0 <= score <= 1", got=value, why=WHY)
        if one.pae is not None and torch.isfinite(one.pae).all():
            harness.check(tuple(one.pae.shape) == (tokens, tokens) and float(one.pae.min()) >= 0.0,
                          "the predicted aligned error is not a non-negative token by token table",
                          check="pae shape", expected=(tokens, tokens), got=tuple(one.pae.shape), why=WHY)


def reload(p, model):
    """Saving the model and loading it with ``from_pretrained`` gives the same fold."""
    from safetensors.torch import save_file

    drawn = prepared(p, model)
    if drawn is None:
        return
    _prediction, features, _infos, _seed, kwargs = drawn
    noise = p.int(0, 99)
    harness.code("model.config.save_pretrained('saved')",
                 "save_file(model.state_dict(), 'saved/model.safetensors')",
                 f"loaded = type(model).from_pretrained('saved')",
                 "# both models are run from the same seed and compared",
                 imports=["from safetensors.torch import save_file"])
    with tempfile.TemporaryDirectory() as folder:
        with harness.rejects(strict=True) as r:
            model.config.save_pretrained(folder)
            config = EsmFold2Config.from_pretrained(folder)
            save_file({k: v.contiguous() for k, v in model.state_dict().items()},
                      os.path.join(folder, "model.safetensors"))
            loaded = type(model).from_pretrained(folder, esmc_precision="fp32")
        if not r.ok:
            return
    before, after = model.config.to_dict(), config.to_dict()
    harness.check(before == after, "saving and loading the configuration changes it",
                  check="config round trip",
                  expected={k: v for k, v in before.items() if after.get(k) != v},
                  got={k: v for k, v in after.items() if before.get(k) != v}, why=WHY)
    with harness.rejects(strict=True) as r:
        base = forward(model, features, noise, **kwargs)
    if not r.ok:
        return
    # The original model folded this input, so a refusal by the loaded copy is a wrong result too.
    try:
        other = forward(loaded, features, noise, **kwargs)
    except RuntimeError as error:
        harness.check(False, "a saved and loaded model cannot fold an input that the original folds",
                      check="model round trip runs", got=f"{type(error).__name__}: {error}", why=WHY)
        return
    same_outputs(base, other, "a saved and loaded model folds differently", check="model round trip", features=features)


def protein(p, model):
    """The single-protein shortcut builds the features of the general input builder."""
    sequence = esmgen.sequence(p, p.pick([4, 1, 2, 3, 5, 6]))
    harness.note("sequence", sequence)
    harness.code(f"sequence = {sequence!r}",
                 "quick = prepare_protein_features(sequence)",
                 "full, _ = builder.prepare_input(StructurePredictionInput("
                 "sequences=[ProteinInput(id='A', sequence=sequence)]))",
                 imports=IMPORTS + ["from esm.models.esmfold2.protein_utils import prepare_protein_features"])
    with harness.rejects(strict=True) as r:
        quick = prepare_protein_features(sequence)
        full, _infos = builder().prepare_input(
            StructurePredictionInput(sequences=[ProteinInput(id="A", sequence=sequence)]), seed=0)
    if not r.ok:
        return
    for key in ("token_index", "residue_index", "asym_id", "entity_id", "sym_id", "mol_type", "res_type",
                "input_ids", "token_attention_mask", "atom_attention_mask", "atom_to_token", "ref_element",
                "ref_atom_name_chars", "ref_charge", "distogram_atom_idx", "token_bonds"):
        if key not in quick or key not in full:
            continue
        a, b = quick[key], full[key]
        harness.check(a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b),
                      f"prepare_protein_features and the input builder disagree on {key}",
                      check=f"protein features {key}", expected=b.numpy(), got=a.numpy(), why=WHY)
    kwargs = dict(num_loops=1, num_sampling_steps=2)
    harness.code("pdb = model.infer_protein_as_pdb(sequence, num_loops=1, num_sampling_steps=2)")
    with harness.rejects(strict=True) as r:
        torch.manual_seed(0)
        output = model.infer_protein(sequence, **kwargs)
        text = model.output_to_pdb(output)
    if not r.ok or not torch.isfinite(output["sample_atom_coords"]).all():
        return
    atoms = [line for line in text.splitlines() if line.startswith(("ATOM", "HETATM"))]
    expected = int(quick["atom_attention_mask"].sum())
    harness.check(len(atoms) == expected, "the PDB text has a different number of atoms from the input",
                  check="pdb atom count", expected=expected, got=len(atoms), why=WHY)
    residues = len({line[22:27] for line in atoms})
    harness.check(residues == len(sequence), "the PDB text has a different number of residues from the sequence",
                  check="pdb residue count", expected=len(sequence), got=residues, why=WHY)


def shortcuts(p, model):
    """Other ways to give the same input give the same fold."""
    drawn = prepared(p, model)
    if drawn is None:
        return
    _prediction, features, _infos, _seed, kwargs = drawn
    kwargs = dict(kwargs, lm_mask_pct=0.0)
    noise = p.int(0, 99)
    which = p.pick(["lm_hidden_states", "one_hot", "seed"])
    harness.feature("shortcut", which)
    harness.code("def run(**changed):", f"    torch.manual_seed({noise})", "    with torch.no_grad():",
                 f"        return model(**{{**features, **changed}}, {call_text(kwargs)})", "base = run()")
    if which == "lm_hidden_states":
        # The language model states computed ahead of the fold, as a caller that folds
        # one sequence many times does.
        harness.code("states = compute_lm_hidden_states(model.esmc, features['input_ids'], features['asym_id'], "
                     "features['residue_index'], features['mol_type'], features['token_attention_mask'])",
                     "other = run(lm_hidden_states=states)",
                     imports=["from esm.models.esmfold2.layers import compute_lm_hidden_states"])
        with harness.rejects(strict=True) as r:
            base = forward(model, features, noise, **kwargs)
            with torch.no_grad():
                states = compute_lm_hidden_states(model.esmc, features["input_ids"], features["asym_id"],
                                                  features["residue_index"], features["mol_type"],
                                                  features["token_attention_mask"])
            other = forward(model, dict(features, lm_hidden_states=states), noise, **kwargs)
        if not r.ok:
            return
        same_outputs(base, other, "language model states computed ahead of the fold change it",
                     check="precomputed lm states", features=features)
    elif which == "one_hot":
        harness.code("one_hot = torch.nn.functional.one_hot(features['res_type'], NUM_RES_TYPES).float()",
                     "other = run(res_type=one_hot)",
                     imports=["from esm.models.esmfold2.layers import NUM_RES_TYPES"])
        one_hot = torch.nn.functional.one_hot(features["res_type"].long(), NUM_RES_TYPES).float()
        with harness.rejects(strict=True) as r:
            base = forward(model, features, noise, **kwargs)
            other = forward(model, dict(features, res_type=one_hot), noise, **kwargs)
        if not r.ok:
            return
        same_outputs(base, other, "residue types given as one-hot rows change the fold", check="one-hot residue types",
                     features=features)
    else:
        if not isinstance(model, foldgen.EsmFold2ExperimentalModel):
            return
        seed = p.int(0, 99)
        harness.code(f"first = run(seed={seed})", "torch.manual_seed(7)", f"second = model(**features, seed={seed}, "
                     f"{call_text(kwargs)})")
        with harness.rejects(strict=True) as r:
            first = forward(model, features, noise, seed=seed, **kwargs)
            second = forward(model, features, noise + 1, seed=seed, **kwargs)
        if not r.ok:
            return
        for key in ("sample_atom_coords",):
            a, b = first[key], second[key]
            if torch.isfinite(a).all():
                harness.check(torch.equal(a, b), "the seed argument does not fix the sampled structure",
                              check="seed argument", expected=a.numpy(), got=b.numpy(), why=WHY)


def msa_training(p, model):
    """The two alignment steps of training: a random subset of rows, and masked columns. Both keep the query row."""
    batch, depth, length = p.int(1, 2), p.int(1, 8), p.int(1, 5)
    msa = torch.arange(batch * depth * length).reshape(batch, depth, length)
    mask = torch.ones(batch, depth, length, dtype=torch.bool)
    deleted = msa.float() / 10
    max_depth = p.pick([1, 2, 3, 2, None, 8])
    enabled = p.int(0, 3) != 0
    without = p.bool()
    torch.manual_seed(p.int(0, 50))
    harness.code("from esm.models.esmfold2.layers import maybe_subsample_msa, maybe_apply_msa_column_masking",
                 f"msa = torch.arange({batch * depth * length}).reshape({batch}, {depth}, {length})",
                 f"print(maybe_subsample_msa(msa, None, None, None, max_depth={max_depth}, enabled={enabled})[0])")
    with harness.rejects(strict=True) as r:
        out = maybe_subsample_msa(msa, None if without else mask, None if without else deleted > 1, None if without else deleted, max_depth=max_depth, enabled=enabled)
    if not r.ok:
        return
    why = "The first row of an alignment is the sequence that is folded. A step that drops or reorders it trains the model on another protein."
    if not enabled or max_depth is None or depth <= max(1, max_depth):
        harness.check(out[0] is msa, "maybe_subsample_msa changes an alignment that is small enough, or while it is switched off", check="msa subsample: untouched", why=why)
    else:
        kept = out[0][0, :, 0] // length  # the row number of each kept row
        rows = kept.tolist()
        harness.check(out[0].shape == (batch, max_depth, length) and rows[0] == 0 and rows == sorted(set(rows)) and all(0 <= x < depth for x in rows),
                      "maybe_subsample_msa does not keep the query row and max_depth different rows in their order", check="msa subsample: rows", expected=f"{max_depth} rows, first is 0",
                      got=rows, why=why)
        harness.check(torch.equal(out[0], msa[:, kept]), "maybe_subsample_msa does not take whole rows of the alignment", check="msa subsample: whole rows", why=why)
        if not without:
            harness.check(torch.equal(out[1], mask[:, kept]) and torch.equal(out[2], (deleted > 1)[:, kept]) and torch.equal(out[3], deleted[:, kept]),
                          "maybe_subsample_msa takes other rows of the mask or the deletion values than of the alignment", check="msa subsample: same rows everywhere", why=why)
        else:
            harness.check(out[1] is None and out[2] is None and out[3] is None, "maybe_subsample_msa invents a mask or deletion values", check="msa subsample: missing parts stay missing", why=why)
    rate = p.pick([0.0, 0.3, 1.0, -1.0, 0.7])
    with harness.rejects(strict=True) as r:
        masked = maybe_apply_msa_column_masking(mask, rate)
        nothing = maybe_apply_msa_column_masking(None, rate)
    if not r.ok:
        return
    harness.check(nothing is None, "maybe_apply_msa_column_masking invents a mask", check="msa column mask: no mask", why=why)
    if rate <= 0 or depth <= 1:
        harness.check(masked is mask, "maybe_apply_msa_column_masking changes the mask although nothing should be masked", check="msa column mask: untouched", why=why)
        return
    harness.check(bool(masked[:, 0].all()), "maybe_apply_msa_column_masking masks a position of the query row", check="msa column mask: query kept", why=why)
    below = masked[:, 1:]
    harness.check(bool((below == below[:, :1]).all()), "maybe_apply_msa_column_masking masks a column in some rows only", check="msa column mask: whole columns", got=below.int().tolist(), why=why)
    if rate >= 1.0:
        harness.check(not bool(below.any()), "maybe_apply_msa_column_masking with rate 1 leaves a column of the other rows visible", check="msa column mask: rate 1", why=why)
    harness.check(bool(mask.all()), "maybe_apply_msa_column_masking changes the mask it was given", check="msa column mask: input unchanged", why=why)


FUNCTIONS = [repeat, chunking, modes, batching, decoding, reload, protein, shortcuts, msa_training]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    kwargs = foldgen.settings(p)
    with harness.rejects(strict=True) as r:
        model = foldgen.build(p, kwargs)
    if not r.ok:
        return
    fn(p, model)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=60)
