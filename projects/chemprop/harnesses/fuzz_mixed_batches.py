#!/usr/bin/env python3
"""Fuzz batches in which only some molecules have a value: the other molecules of a batch must not change what one molecule gets.

Checks:

1. ``constraints``: the sum of the atom values of a molecule is fixed when the molecule has a constraint, and stays free when
   its constraint is NaN, as ``MolAtomBondDatapoint`` documents.
2. ``bounds``: a target such as ``> 5`` keeps its bound when other molecules of the batch have exact targets and no mask.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import chemprop.data  # noqa: F401 - the calls are in the source text below
    import chemprop.nn  # noqa: F401

warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np", "import torch", "from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader", "from chemprop.nn import ConstrainerFFN"]
MODES = ["constraints", "bounds"]


def run(lines):
    harness.code(*lines, imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
    return space


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    n = p.int(2, 6)
    given = [p.bool() for _ in range(n)]
    harness.feature("mixed batch", mode, given[0], all(given), any(given))
    if mode == "constraints":
        atoms = [p.int(1, 5) for _ in range(n)]
        sums = [float(p.int(-2, 2)) if g else float("nan") for g in given]
        space = run([
            f"torch.manual_seed({p.int(0, 9999)})", f"molecule = torch.repeat_interleave(torch.arange({n}), torch.tensor({atoms}))  # of each atom",
            "fingerprints, free = torch.randn(len(molecule), 4), torch.randn(len(molecule), 1)", f"constraints = torch.tensor({[[s] for s in sums]!r}".replace("nan", "float('nan')") + ")",
            "fixed = ConstrainerFFN(n_constraints=1, fp_dim=4, hidden_dim=8)(fingerprints, free, molecule, constraints)",
            f"total = lambda x: torch.stack([x[molecule == k].sum(dim=0) for k in range({n})])", "expected = torch.where(constraints.isnan(), total(free), constraints)",
            "got = total(fixed)", "print(got.flatten().tolist(), 'expected', expected.flatten().tolist())",
        ])
        harness.check(
            bool((space["got"] - space["expected"]).abs().max() < 1e-3), "ConstrainerFFN applies the constraints of a batch as the first molecule has them", check="mixed batch: constraints",
            expected=space["expected"].flatten().tolist(), got=space["got"].flatten().tolist(),
            why="Only the first molecule decides which properties have a constraint. When it has none, the constraints of all others are ignored. When it has one, a molecule without a constraint gets NaN "
            "for all its atoms, and one such batch makes the training loss NaN.", priority=harness.MID,
        )
        return
    space = run([
        f"bound = {given}  # the target is a lower bound", "data = [MoleculeDatapoint.from_smi('C' * (k + 1), np.array([5.0]), gt_mask=np.array([True]) if b else None) for k, b in enumerate(bound)]",
        f"loader = build_dataloader(MoleculeDataset(data), batch_size={n}, shuffle=False)", "try:", "    mask = next(iter(loader)).gt_mask",
        "    got = [False] * len(bound) if mask is None else mask.flatten().tolist()", "except (TypeError, ValueError) as error:  # a refusal is fine", "    got = None", "    print('refused:', error)",
        "print(got, 'expected', bound)",
    ])
    harness.check(
        space["got"] is None or space["got"] == given, "A batch loses the bounds of its targets when the first molecule has an exact target", check="mixed batch: bounds", expected=given, got=space["got"],
        why="collate_batch looks for a mask only in the first molecule. The loss then treats '> 5' as exactly 5, without an error, in the batches that start with an exact target.", priority=harness.MID,
    )


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
