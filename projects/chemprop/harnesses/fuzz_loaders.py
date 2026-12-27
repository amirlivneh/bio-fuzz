#!/usr/bin/env python3
"""Fuzz ``build_dataloader`` with many sizes: which molecules reach the model in one epoch.

1. Without options, each molecule comes once. A last batch with one molecule may be left out, as documented.
2. ``class_balance=True`` gives as many positive as negative molecules, and uses all molecules of the smaller class.
3. ``drop_last`` decides about the last batch, and the same ``seed`` gives the same order.
4. Every batch holds the graph, target and weight of the same molecule.
5. ``class_balance=True`` with several tasks and missing labels: half of the molecules have a positive label.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader

warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np", "from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader"]
WHY = "The model silently trains on fewer molecules, or on none."


def missing_labels(p):
    size, tasks, share, seed = p.int(40, 200), p.int(2, 12), p.pick([0.1, 0.2, 0.4]), p.int(0, 9999)
    lines = [
        f"rng = np.random.default_rng({seed})", f"labels = (rng.random(({size}, {tasks})) < {round(0.5 / tasks, 3)}).astype(float)",
        f"labels[rng.random(labels.shape) < {share}] = np.nan  # not measured", "data = [MoleculeDatapoint.from_smi('CC', row) for row in labels]",
        "loader = build_dataloader(MoleculeDataset(data), batch_size=1, class_balance=True, shuffle=True, seed=0, drop_last=False)",
        "positive = [bool((batch.Y == 1).any()) for batch in loader]", "print(sum(positive), 'of', len(positive), 'molecules have a positive label')",
        "possible = 2 * min((labels == 1).any(axis=1).sum(), (~(labels == 1).any(axis=1)).sum())",
    ]
    harness.feature("missing labels", tasks, share)
    harness.code(*lines, imports=IMPORTS)
    space = {"np": np, "MoleculeDatapoint": MoleculeDatapoint, "MoleculeDataset": MoleculeDataset, "build_dataloader": build_dataloader}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    positive, possible = space["positive"], int(space["possible"])
    harness.check(
        len(positive) == possible and 2 * sum(positive) == len(positive), "class_balance=True counts a missing label as a positive label", check="loader: balance with missing labels",
        expected=dict(molecules=possible, positive=possible // 2), got=dict(molecules=len(positive), positive=sum(positive)),
        why="ClassBalanceSampler uses Y.any(1), and NaN counts as true. Data sets with several tasks, such as Tox21, have many missing labels. Then training uses only a few molecules, "
        "and most of its 'positive' molecules have no positive label.", priority=harness.HIGH,
    )


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    batch = p.pick([1, 2, 3, 8, 16, 32, 64])
    size = max(4, p.pick([batch * p.int(1, 4) + p.int(0, 2), p.int(4, 150)]))
    positive = p.int(1, size - 1)
    balance, shuffle, seed, drop = p.bool(), p.bool(), p.int(0, 99), p.pick([None, None, None, True, False])
    lines = [
        f"size, positive, batch_size = {size}, {positive}, {batch}",
        "data = [MoleculeDatapoint.from_smi('C' * (i % 7 + 1), np.array([float(i < positive)]), weight=1.0 + i) for i in range(size)]",
        f"loader = build_dataloader(MoleculeDataset(data), batch_size=batch_size, class_balance={balance}, shuffle={shuffle}, seed={seed}, drop_last={drop})",
        "batches = list(loader)", "rows = [round(w) - 1 for batch in batches for w in batch.w.flatten().tolist()]  # the weight names the molecule",
    ]
    harness.feature("loader", balance, shuffle, drop, size % batch == 1, size > batch)
    harness.code(*lines, "print(len(rows), 'molecules in one epoch')", imports=IMPORTS)
    space = {"np": np, "MoleculeDatapoint": MoleculeDatapoint, "MoleculeDataset": MoleculeDataset, "build_dataloader": build_dataloader}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    rows, batches = space["rows"], space["batches"]
    small = min(positive, size - positive)
    total = 2 * small if balance else size
    left = total % batch
    lost = left if drop or (drop is None and left == 1) else 0
    name = "class balance" if balance else "all molecules"
    # the last batch of one molecule may stay or go: both follow the documentation
    allowed = {total - lost, total} if drop is None and left == 1 else {total - lost}
    harness.code(f"allowed = {sorted(allowed)}  # molecules in one epoch")
    harness.check(len(rows) in allowed, "build_dataloader leaves out molecules" + (" with class_balance=True" if balance else ""), check=f"loader: {name}", expected=sorted(allowed), got=len(rows), why=WHY, priority=harness.HIGH)
    harness.check(len(set(rows)) == len(rows), "a molecule comes twice in one epoch", check="loader: no molecule twice", expected=len(rows), got=len(set(rows)), why=WHY)
    if balance and len(rows) == total:
        ones = sum(i < positive for i in rows)
        harness.check(ones == small, "class_balance=True gives more molecules of one class", check="loader: equal classes", expected=small, got=ones, why=WHY)
    if not balance and not shuffle:
        harness.check(rows == list(range(len(rows))), "the loader changes the order although shuffle=False", check="loader: order", expected=list(range(5)), got=rows[:5], why=WHY)
    again = [round(w) - 1 for b in build_dataloader(MoleculeDataset(space["data"]), batch_size=batch, class_balance=balance, shuffle=shuffle, seed=seed, drop_last=drop) for w in b.w.flatten().tolist()]
    harness.check(again == rows, "the same seed gives another order", check="loader: seed", expected=rows[:8], got=again[:8], why="A seed makes a training run repeatable.")
    for b in batches:
        atoms = np.bincount(b.bmg.batch.numpy(), minlength=len(b.Y))
        ids = [round(w) - 1 for w in b.w.flatten().tolist()]
        want = [i % 7 + 1 for i in ids]
        harness.check(atoms.tolist() == want and b.Y[:, 0].tolist() == [float(i < positive) for i in ids], "a batch holds the graph or target of another molecule", check="loader: rows belong together", expected=want, got=atoms.tolist(), why=WHY)
    if p.int(0, 3) == 3:
        missing_labels(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(7, per=16))
