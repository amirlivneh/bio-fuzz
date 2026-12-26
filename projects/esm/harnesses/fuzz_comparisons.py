#!/usr/bin/env python3
"""Fuzz comparisons of chosen residues and the sequence file helpers of ESM that no other target calls.

1. ``chosen``: ``lddt_ca``, ``rmsd`` and ``align`` of two chains with chosen residues equal the scores of the
   chains cut to these residues, also when the reference structure has unresolved residues.
2. ``residues``: the RMSD per residue combines to the RMSD of the whole structure.
3. ``precision``: ``contact_precision`` with a length for each sequence, or with a fixed length, vs a plain count.
4. ``files``: FASTA files written, appended to, counted and read back keep every sequence.
5. ``subset``: ``MSA.from_a3m(max_sequences=...)`` keeps the first sequences, and ``greedy_select_indices``
   takes the sequence that is farthest from (or closest to) the ones it has.
6. ``frame``: coordinates in the normalization frame of a protein do not depend on where the protein is.
7. ``surface``: a surface token decodes to a value that encodes to the same token.
"""

import io
import os
import shutil
import tempfile
import warnings
from dataclasses import replace

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    from esm.tokenization.sasa_tokenizer import SASADiscretizingTokenizer
    from esm.utils.msa.filter_sequences import greedy_select_indices
    from esm.utils.msa.msa import MSA
    from esm.utils.parsing import append_fasta_sequence, count_fasta_sequences, read_sequences, write_sequences
    from esm.utils.structure.metrics import contact_precision
    from esm.utils.structure.normalize_coordinates import apply_frame_to_coords, get_protein_normalization_frame
    from esm.utils.structure.protein_chain import ProteinChain
    from esm.utils.structure.protein_structure import compute_rmsd_no_alignment

import esmgen  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
TMP = tempfile.mkdtemp(prefix="biofuzz-comparisons-")
WHY = "These scores tell a user how good a predicted structure is."


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def backbone(gen, n):
    """N, CA and C of a random chain with steps of protein size."""
    steps = gen.normal(size=(n, 1, 3))
    centers = np.cumsum(3.8 * steps / np.linalg.norm(steps, axis=-1, keepdims=True), axis=0)
    return np.round(centers + np.array([[-1.2, 0.8, 0.0], [0.0, 0.0, 0.0], [1.4, 0.5, 0.2]]) + gen.normal(size=(n, 3, 3)) * 0.1, 2).astype(np.float32)


CHAINS = """native = ProteinChain.from_backbone_atom_coordinates(np.array({native}, dtype=np.float32), sequence="{sequence}")
model = ProteinChain.from_backbone_atom_coordinates(np.array({model}, dtype=np.float32), sequence="{part}")
positions, mask = native.atom37_positions.copy(), native.atom37_mask.copy()
positions[{lost}], mask[{lost}] = np.nan, False  # these residues are not resolved
native = dataclasses.replace(native, atom37_positions=positions, atom37_mask=mask)"""


def mode_chosen(p, gen):
    n = p.int(8, 20)
    first = p.int(0, 4)  # the model covers the native chain from this residue on
    full = backbone(gen, n)
    guess = np.round(full[first:] + gen.normal(size=full[first:].shape) * p.pick([0.5, 1.0]), 2).astype(np.float32)
    lost = sorted({p.int(0, n - 1) for _ in range(p.int(0, 2))})
    sequence = "".join(gen.choice(list("ACDEFGHIKLMNPQRSTVWY"), n))
    native = ProteinChain.from_backbone_atom_coordinates(full, sequence=sequence)
    model = ProteinChain.from_backbone_atom_coordinates(guess, sequence=sequence[first:])
    positions, mask = native.atom37_positions.copy(), native.atom37_mask.copy()
    positions[lost], mask[lost] = np.nan, False
    native = replace(native, atom37_positions=positions, atom37_mask=mask)
    mine, theirs = np.arange(n - first), np.arange(first, n)
    harness.code(CHAINS.format(native=full.tolist(), model=guess.tolist(), sequence=sequence, part=sequence[first:], lost=lost),
                 f"found = model.lddt_ca(native, mobile_inds=np.arange({n - first}), target_inds=np.arange({first}, {n})).tolist()", "print(found)",
                 imports=["import dataclasses", "import numpy as np", "from esm.utils.structure.protein_chain import ProteinChain"])
    cut = native[theirs]
    want = np.asarray(model.lddt_ca(cut))
    found = np.asarray(model.lddt_ca(native, mobile_inds=mine, target_inds=theirs))
    harness.check(esmgen.close(want, found), "lddt_ca of chosen residues uses the unresolved residues of other positions", check="lddt_ca: chosen residues", expected=want.tolist(), got=found.tolist(), why=WHY)
    want, found = float(model.rmsd(cut)), float(model.rmsd(native, mobile_inds=mine, target_inds=theirs))
    harness.check(esmgen.close(want, found, 1e-3, 1e-3), "rmsd of chosen residues differs from the rmsd of the chains cut to them", check="rmsd: chosen residues", expected=want, got=found, why=WHY)
    moved = model.align(native, mobile_inds=mine, target_inds=theirs)
    seen = [i for i in range(n - first) if i + first not in lost]
    apart = moved.atom37_positions[seen][:, :3] - native.atom37_positions[[i + first for i in seen]][:, :3]
    harness.check(esmgen.close(want, float(np.sqrt((apart**2).sum(-1).mean())), 1e-3, 1e-2), "align puts the chain at another distance than its rmsd", check="align: chosen residues", expected=want, got=float(np.sqrt((apart**2).sum(-1).mean())), why=WHY)


def mode_residues(p, gen):
    n = p.int(1, 8)
    a = np.round(gen.normal(size=(1, 3 * n, 3)) * 5, 2).astype(np.float32)
    b = np.round(a + gen.normal(size=a.shape) * p.pick([0.5, 2.0]), 2).astype(np.float32)
    harness.code(f"a = torch.tensor({a.tolist()})", f"b = torch.tensor({b.tolist()})  # N, CA and C of {n} residues", f"found = compute_rmsd_no_alignment(a, b, torch.tensor([[{3 * n}]]), reduction='per_residue')[0].tolist()", "print(found)",
                 imports=["import torch", "from esm.utils.structure.protein_structure import compute_rmsd_no_alignment"])
    found = compute_rmsd_no_alignment(torch.tensor(a), torch.tensor(b), torch.tensor([[3 * n]]), reduction="per_residue")[0].numpy()
    want = np.sqrt(((a - b) ** 2).sum(-1).reshape(n, 3).mean(-1))
    harness.check(esmgen.close(want, found, 1e-3, 1e-3), "The rmsd per residue is too small by the square root of 3", check="rmsd: per residue", expected=want.tolist(), got=found.tolist(), why=WHY)


def mode_precision(p, gen):
    n, batch = p.int(6, 14), p.int(1, 3)
    scores = np.stack([gen.permutation(n * n).reshape(n, n) for _ in range(batch)]).astype(np.float32)
    contacts = (gen.random((batch, n, n)) < 0.3).astype(np.int64)
    apart = p.int(1, 3)
    lengths = [p.int(5, n) for _ in range(batch)] if p.bool() else None
    fixed = p.pick([None, p.int(5, 20)])
    harness.note("scores", scores.tolist())
    harness.note("contacts", contacts.tolist())
    harness.note("call", f"contact_precision(scores, contacts, src_lengths={lengths}, minsep={apart}, override_length={fixed})")
    found = contact_precision(torch.tensor(scores), torch.tensor(contacts), src_lengths=None if lengths is None else torch.tensor(lengths), minsep=apart, override_length=fixed)
    for k in range(batch):
        size = n if lengths is None else lengths[k]
        pairs = sorted(((scores[k, i, j], contacts[k, i, j]) for i in range(size) for j in range(i + apart, size)), reverse=True)
        for name, share in (("P@L", 1.0), ("P@L5", 0.2)):
            top = max(1, int(np.float32(share) * np.float32(fixed or size) + 1e-4))
            chosen = [c for _, c in pairs[:top]]
            want, got = float(np.mean(chosen)), float(found[name][k])
            harness.check(abs(want - got) < 1e-5, f"{name} differs from the share of true contacts among the best pairs", check="contact precision: lengths", expected=want, got=got, why=WHY)


def mode_files(p, gen):
    count = p.int(1, 6)
    entries = [(f"protein {i} of {count}", "".join(gen.choice(list("ACDEFGHIKLMNPQRSTVWY"), p.int(1, 90)))) for i in range(count)]
    first = p.int(1, count)
    path = os.path.join(TMP, "proteins.fasta")
    harness.code(f"entries = {entries}", f"write_sequences(entries[:{first}], 'proteins.fasta')", f"for header, sequence in entries[{first}:]:", "    append_fasta_sequence(header, sequence, 'proteins.fasta')", "print(count_fasta_sequences('proteins.fasta'), list(read_sequences('proteins.fasta')))",
                 imports=["from esm.utils.parsing import append_fasta_sequence, count_fasta_sequences, read_sequences, write_sequences"])
    write_sequences(entries[:first], path)
    for header, sequence in entries[first:]:
        append_fasta_sequence(header, sequence, path)
    found = [tuple(x) for x in read_sequences(path)]
    harness.check(found == entries, "Sequences written to a FASTA file read back changed", check="fasta: read back", expected=entries, got=found, why="A changed sequence gives another structure.")
    harness.check(count_fasta_sequences(path) == count, "count_fasta_sequences gives another number", check="fasta: count", expected=count, got=count_fasta_sequences(path), why=WHY)


def mode_subset(p, gen):
    depth, width = p.int(3, 10), p.int(4, 12)
    rows = ["".join(gen.choice(list("ACDE-"), width, p=[0.3, 0.3, 0.2, 0.1, 0.1])) for _ in range(depth)]
    most = p.int(1, depth)
    text = "".join(f">s{i}\n{r}\n" for i, r in enumerate(rows))
    harness.note("rows", rows)
    found = [e.sequence for e in MSA.from_a3m(io.StringIO(text), max_sequences=most).entries]
    harness.check(found == rows[:most], "MSA.from_a3m keeps other sequences than the first ones", check="msa: max_sequences", expected=rows[:most], got=found, why=WHY)
    array = np.array([list(r.encode()) for r in rows], dtype=np.uint8)
    mode = p.pick(["max", "min"])
    chosen = greedy_select_indices(array, most, mode)
    apart = (array[:, None] != array[None]).mean(-1)
    want = [0]
    while len(want) < most:
        rest = [i for i in range(depth) if i not in want]
        mean = np.round(apart[want][:, rest].mean(0), 9)
        want.append(rest[int(mean.argmax() if mode == "max" else mean.argmin())])
    if most < depth:
        ties = any((np.diff(np.sort(np.round(apart[want[:k]][:, [i for i in range(depth) if i not in want[:k]]].mean(0), 9))) == 0).any() for k in range(1, most))
        if ties:
            raise harness.Skipped("two sequences at the same distance")
        harness.check([int(i) for i in chosen] == sorted(want), "greedy_select_indices takes other sequences", check="msa: greedy selection", expected=sorted(want), got=[int(i) for i in chosen], why=WHY)


def mode_frame(p, gen):
    n = p.int(2, 10)
    chain = ProteinChain.from_backbone_atom_coordinates(backbone(gen, n), sequence="A" * n)
    coordinates = torch.tensor(chain.atom37_positions, dtype=torch.float32)
    rotation, shift = esmgen.rotation(p)
    moved = coordinates.clone()
    moved[:, :3] = torch.tensor(esmgen.apply_rigid(coordinates[:, :3].numpy().astype(np.float64), rotation, shift), dtype=torch.float32)
    average = coordinates[:, :3].mean(0).numpy()
    if np.linalg.norm(np.cross(average[0] - average[1], average[2] - average[1])) < 0.3:
        raise harness.Skipped("the average atoms are on one line")
    found = [apply_frame_to_coords(c, get_protein_normalization_frame(c))[:, :3].numpy() for c in (coordinates, moved)]
    harness.note("coordinates", coordinates[:, :3].tolist())
    harness.check(esmgen.close(found[0], found[1], 1e-2, 2e-2), "The normalized coordinates depend on where the protein is", check="normalization frame: motion", expected=found[0].tolist(), got=found[1].tolist(), why="The structure encoder must see the same protein in every place.")


def mode_surface(p, gen):
    tokenizer = SASADiscretizingTokenizer()
    values = np.round(gen.uniform(0, 250, p.int(1, 10)), 2).tolist()
    harness.code("tokenizer = SASADiscretizingTokenizer()", f"tokens = tokenizer.encode({values}, add_special_tokens=False)", "print(tokens, tokenizer.decode_float(tokens))", imports=["from esm.tokenization.sasa_tokenizer import SASADiscretizingTokenizer"])
    tokens = tokenizer.encode(values, add_special_tokens=False)
    decoded = tokenizer.decode_float(tokens)
    again = tokenizer.encode(decoded, add_special_tokens=False)
    harness.check(again.tolist() == tokens.tolist(), "A decoded surface value encodes to another token", check="surface tokens: round trip", expected=tokens.tolist(), got=again.tolist(), why=WHY)
    order = np.argsort(values, kind="stable")
    harness.check((np.diff(np.asarray(decoded)[order]) >= 0).all(), "A larger surface decodes to a smaller value", check="surface tokens: order", expected="the order of the values", got=decoded, why=WHY)


MODES = ["chosen", "chosen", "residues", "precision", "files", "subset", "frame", "surface"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
    shutil.rmtree(TMP, ignore_errors=True)
