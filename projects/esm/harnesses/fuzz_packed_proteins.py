#!/usr/bin/env python3
"""Fuzz ESM3 on several proteins packed into one row: each protein must get the answer that it gets alone.

``sequence_id`` tells the model which positions belong to which protein. Each input makes two proteins with backbone
coordinates and a small model with random weights, and compares the packed result of the first protein with its own result:

1. ``tokens``: the logits from the amino acids alone, without coordinates.
2. ``structures``: the logits from amino acids and coordinates.
3. ``structures and chains``: the same with a different ``chain_id`` for each protein.
4. ``structure tokens``: the tokens of ``StructureTokenEncoder``.
"""

import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import esm.sdk.api  # noqa: F401 - first, to avoid the import cycle with esm.utils.decoding

import fuzz_esm3  # noqa: E402 - the small ESM3 and the tokenizer files

MODES = ["structures", "tokens", "structures and chains", "structure tokens"]


def run(lines, space):
    harness.code(*lines)
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    return space


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    first, second = p.int(2, 40), p.int(2, 40)
    harness.feature("packed", mode, first // 8, second // 8)
    model = fuzz_esm3.build(p)
    lines = [
        f"n = {first}  # residues of the first protein, the second one has {second}", f"torch.manual_seed({p.int(0, 9999)})", f"total = n + {second}",
        "alpha_carbons = torch.cumsum(2.2 * torch.randn(total, 3), 0)", "coords = (alpha_carbons[:, None] + torch.randn(total, 3, 3))[None]  # N, CA, C",
        "sequence = torch.randint(4, 24, (1, total))", "protein = (torch.arange(total) >= n).long()[None]  # 0 for the first protein, 1 for the second",
    ]
    if mode == "structure tokens":
        lines += [
            "index = torch.cat([torch.arange(n), torch.arange(total - n)])[None]", "with torch.no_grad():",
            "    packed = encoder.encode(coords, sequence_id=protein, residue_index=index)[0][0, :n]", "    alone = encoder.encode(coords[:, :n], residue_index=index[:, :n])[0][0]",
        ]
    else:
        given = "" if mode == "tokens" else ", structure_coords=coords"
        chains = ", chain_id=protein" if mode == "structures and chains" else ""
        lines += [
            "with torch.no_grad():", f"    packed = model(sequence_tokens=sequence{given}, sequence_id=protein{chains}).sequence_logits[0, :n]",
            f"    alone = model(sequence_tokens=sequence[:, :n]{given and given + '[:, :n]'}).sequence_logits[0]",
        ]
    lines += ["difference = (packed - alone).abs().max().item()", "print('largest difference:', difference)"]
    space = run(lines, {"torch": torch, "model": model, "encoder": model.get_structure_encoder()})
    limit = 1e-2 * max(1.0, space["alone"].abs().max().item())
    harness.check(
        space["difference"] < limit, "ESM3 lets a protein read the structure of another protein that is packed into the same row", check="packed proteins: " + ("structures" if mode == "structure tokens" else mode),  # one bug, two ways to see it
        expected="the result of the protein alone", got=f"a difference of {space['difference']:.3g}",
        why="GeometricReasoningOriginalImpl turns the comparison of the sequence ids into 1.0 and 0.0 and adds it to the attention weights, so another protein is not masked. Its comment says that "
        "the bias masks attention across packed sequences, and the plain attention of the same block does so. The predictions for a protein then depend on its neighbors in the row.", priority=harness.MID,
    )


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12), time_limit=60)
