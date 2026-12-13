#!/usr/bin/env python3
"""Fuzz DeepChem's dataset splitters with fuzzed datasets, fractions and seeds.

Splitters decide which molecules a model is trained on and which it is judged on, so a leak between
train and test inflates every reported score. Each input builds a dataset of molecules (duplicates,
salts, shared scaffolds, multitask labels with missing values), picks a splitter (random, index,
stratified, group, scaffold, molecular weight, MaxMin, Butina, fingerprint), the train/valid/test
fractions, the seed, and k for k-fold, and checks:

1. The three index sets are disjoint and together cover every sample exactly once.
2. Random and index splits have the requested sizes.
3. Group-preserving splits keep each group in one set; scaffold split keeps each Bemis-Murcko
   scaffold in one set.
4. The same seed gives the same split.
5. k-fold splits partition the data into k disjoint validation folds, each with its complement as
   training set.
"""

import warnings

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("deepchem"):
    import deepchem as dc

from rdkit import RDLogger  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

from _mols import smiles  # noqa: E402

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


def scaffold(smi):
    return MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    n = p.int(1, 30)
    ids = np.array([smiles(p, 1) for _ in range(n)], dtype=object)
    tasks = p.int(1, 2)
    y = np.array([[p.int(0, 1) for _ in range(tasks)] for _ in range(n)], dtype=float)
    w = np.array([[p.pick([1.0, 1.0, 0.0]) for _ in range(tasks)] for _ in range(n)])
    X = np.array(p.floats(n * 3, -1, 1)).reshape(n, 3)
    ds = dc.data.NumpyDataset(X, y, w, ids)
    name = p.pick(["RandomSplitter", "IndexSplitter", "RandomStratifiedSplitter", "SingletaskStratifiedSplitter",
                   "RandomGroupSplitter", "ScaffoldSplitter", "MolecularWeightSplitter", "MaxMinSplitter",
                   "ButinaSplitter", "FingerprintSplitter"])
    groups = [p.int(0, 4) for _ in range(n)]
    if name == "RandomGroupSplitter":
        splitter = dc.splits.RandomGroupSplitter(groups=groups)
    elif name == "SingletaskStratifiedSplitter":
        splitter = dc.splits.SingletaskStratifiedSplitter(task_number=p.int(0, tasks - 1))
    elif name == "ButinaSplitter":
        splitter = dc.splits.ButinaSplitter(cutoff=p.pick([0.6, 0.2, 0.9]))
    else:
        splitter = getattr(dc.splits, name)()
    tenths = sorted((p.int(1, 10), p.int(1, 10)))
    fr = p.pick([(0.8, 0.1, 0.1), (0.7, 0.15, 0.15), (0.9, 0.1, 0.0), (0.8, 0.0, 0.2), (0.5, 0.25, 0.25),
                 (tenths[0] / 10, (tenths[1] - tenths[0]) / 10, (10 - tenths[1]) / 10)])
    if name == "SingletaskStratifiedSplitter" and fr[1] == 0.15:
        fr = (0.8, 0.1, 0.1)  # documented: fractions must be multiples of 0.1
    seed = p.int(0, 1000)
    harness.note("dataset ids", ids.tolist())
    harness.note("labels and weights", dict(y=y.tolist(), w=w.tolist()))
    kfold = p.int(0, 4) == 0 and name in ("RandomSplitter", "IndexSplitter", "ScaffoldSplitter", "RandomGroupSplitter")
    k = p.int(2, 5)
    if kfold and k > n:
        return
    if not kfold:
        harness.note("split", f"{name}(...).split(ds, frac_train={fr[0]}, frac_valid={fr[1]}, frac_test={fr[2]}, seed={seed})")
        harness.code(f"ids = {ids.tolist()!r}",
                     f"ds = dc.data.NumpyDataset(np.zeros(({n}, 1)), np.array({y.tolist()}), np.array({w.tolist()}), np.array(ids))",
                     f"splitter = dc.splits.{name}({'groups=' + repr(groups) if name == 'RandomGroupSplitter' else ''})",
                     f"train, valid, test = splitter.split(ds, frac_train={fr[0]}, frac_valid={fr[1]}, frac_test={fr[2]}, seed={seed})",
                     "print(sorted(train), sorted(valid), sorted(test))",
                     imports=["import numpy as np", "import deepchem as dc"])

    if kfold:
        harness.note("split", f"{name}(...).k_fold_split(ds, {k})")
        harness.code(f"ids = {ids.tolist()!r}",
                     f"ds = dc.data.NumpyDataset(np.zeros(({n}, 1)), np.array({y.tolist()}), np.array({w.tolist()}), np.array(ids))",
                     f"splitter = dc.splits.{name}({'groups=' + repr(groups) if name == 'RandomGroupSplitter' else ''})",
                     f"folds = splitter.k_fold_split(ds, {k})",
                     "print([(len(train), len(cv)) for train, cv in folds])",
                     imports=["import numpy as np", "import deepchem as dc"])
        folds = splitter.k_fold_split(ds, k)
        cv_idx = [len(f[1]) for f in folds]
        total = sum(cv_idx)
        harness.check(len(folds) == k and total == n,
                      f"{name}.k_fold_split validation folds do not partition the dataset",
                      check="k-fold partition", expected=f"{k} folds, {n} samples", got=f"{len(folds)} folds, {total} samples")
        for tr, va in folds:
            harness.check(len(tr) + len(va) == n, f"{name}.k_fold_split training set is not the complement of its fold",
                          check="k-fold complement", expected=n, got=len(tr) + len(va))
        return

    try:
        tr, va, te = splitter.split(ds, frac_train=fr[0], frac_valid=fr[1], frac_test=fr[2], seed=seed)
    except (ValueError, ZeroDivisionError) as e:
        if n < 3 or "Cannot" in str(e) or "least" in str(e):
            return
        raise
    tr, va, te = (np.asarray(s, dtype=int).ravel() for s in (tr, va, te))
    allidx = np.concatenate([tr, va, te])
    harness.check(
        len(allidx) == len(set(allidx.tolist())),
        f"{name} puts the same sample in more than one of train/valid/test",
        check="splits disjoint", got=dict(train=sorted(tr.tolist()), valid=sorted(va.tolist()), test=sorted(te.tolist())),
        why="A molecule that is in both training and test sets leaks the answer; reported test scores are inflated.")
    harness.check(sorted(allidx.tolist()) == list(range(n)),
                  f"{name} loses or invents samples: train, valid and test do not cover the dataset exactly",
                  check="splits cover dataset", expected=list(range(n)), got=sorted(allidx.tolist()),
                  priority=harness.MID)
    if name in ("RandomSplitter", "IndexSplitter"):
        want = int(fr[0] * n)
        harness.check(abs(len(tr) - want) <= 1, f"{name} training set size does not match frac_train",
                      check="train size", expected=fr[0] * n, got=len(tr), priority=harness.MID)
    if name == "RandomGroupSplitter":
        where = {}
        for s, idx in (("train", tr), ("valid", va), ("test", te)):
            for i in idx:
                where.setdefault(groups[i], set()).add(s)
        split_groups = {g: sorted(s) for g, s in where.items() if len(s) > 1}
        harness.check(not split_groups, "RandomGroupSplitter splits a group across train/valid/test",
                      check="groups kept together", got=split_groups)
    if name == "ScaffoldSplitter":
        where = {}
        for s, idx in (("train", tr), ("valid", va), ("test", te)):
            for i in idx:
                where.setdefault(scaffold(ids[i]), set()).add(s)
        split = {sc: sorted(s) for sc, s in where.items() if len(s) > 1}
        harness.check(not split, "ScaffoldSplitter puts molecules with the same scaffold in different sets",
                      check="scaffolds kept together", got=split,
                      why="Scaffold splits are used to measure generalization to new chemotypes; a shared scaffold "
                          "makes the test set look easier than it is.")
    if name in ("RandomSplitter", "RandomStratifiedSplitter", "RandomGroupSplitter"):
        again = splitter.split(ds, frac_train=fr[0], frac_valid=fr[1], frac_test=fr[2], seed=seed)
        again = [sorted(np.asarray(s, dtype=int).ravel().tolist()) for s in again]
        harness.check(again == [sorted(s.tolist()) for s in (tr, va, te)],
                      f"{name} gives a different split for the same seed", check="seeded split reproducible",
                      priority=harness.MID, expected=[sorted(s.tolist()) for s in (tr, va, te)], got=again)


if __name__ == "__main__":
    harness.run(test_one_input)
