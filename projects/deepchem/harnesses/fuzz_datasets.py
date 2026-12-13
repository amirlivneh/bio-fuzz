#!/usr/bin/env python3
"""Fuzz DeepChem's on-disk dataset with random sequences of operations.

``DiskDataset`` stores a dataset as shards on disk and is what every large DeepChem workflow reads
from. A random sequence of reshard, select, merge, copy and the four shuffles is applied, and after
every step the dataset is compared with a plain in-memory model of what it should hold:

* no sample is lost, duplicated or invented;
* every row keeps its own features, label, weight and id (rows never get mixed up);
* operations that promise to keep the order keep it;
* ``X``, ``y``, ``w``, ``ids``, ``itersamples``, ``iterbatches`` and ``len`` all agree.

Each sample carries its number in its features and its label, so a mixed-up row is visible.
"""

import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("deepchem"):
    import deepchem as dc

warnings.filterwarnings("ignore")
WHY = ("Models train on whatever the dataset hands out. A sample that is lost or duplicated, or a label attached "
       "to another sample's features, silently corrupts training and every score computed afterwards.")


def _make(start, n, shard_size, data_dir):
    idx = np.arange(start, start + n)
    X = np.stack([idx, idx * 2 + 1], axis=1).astype(np.float64)
    y = (idx * 10).astype(np.float64).reshape(-1, 1)
    w = (idx % 3 + 1).astype(np.float64).reshape(-1, 1)
    ds = dc.data.DiskDataset.from_numpy(X, y, w, np.array([f"s{i}" for i in idx]), data_dir=data_dir)
    if shard_size:
        ds.reshard(shard_size)
    return ds, [int(i) for i in idx]


def _check(ds, model, ordered, step):
    ids = [str(i) for i in ds.ids]
    got = [int(i[1:]) for i in ids]
    what = f"after {step}"
    harness.check(len(ds) == len(model), f"DiskDataset has {len(ds)} samples {what}, expected {len(model)}",
                  check="dataset length", expected=len(model), got=len(ds), why=WHY)
    harness.check(sorted(got) == sorted(model), f"DiskDataset lost, duplicated or invented samples {what}",
                  check="dataset samples", expected=sorted(model), got=sorted(got), why=WHY)
    if ordered:
        harness.check(got == model, f"DiskDataset changed the order of its samples {what}", check="dataset order",
                      expected=model, got=got, why=WHY)
    X, y, w = np.asarray(ds.X), np.asarray(ds.y), np.asarray(ds.w)
    if len(model) == 0:
        return
    n = np.array(got, dtype=np.float64)
    harness.check(X.shape == (len(got), 2) and np.array_equal(X[:, 0], n) and np.array_equal(X[:, 1], n * 2 + 1),
                  f"DiskDataset rows carry another sample's features {what}", check="dataset features stay with ids",
                  expected=np.stack([n, n * 2 + 1], axis=1), got=X, why=WHY)
    harness.check(np.array_equal(y.reshape(-1), n * 10), f"DiskDataset rows carry another sample's label {what}",
                  check="dataset labels stay with ids", expected=n * 10, got=y.reshape(-1), why=WHY)
    harness.check(np.array_equal(w.reshape(-1), n % 3 + 1), f"DiskDataset rows carry another sample's weight {what}",
                  check="dataset weights stay with ids", expected=n % 3 + 1, got=w.reshape(-1), why=WHY)
    samples = [str(tuple(s)[3]) for s in ds.itersamples()]
    harness.check(samples == ids, f"itersamples and .ids disagree {what}", check="itersamples vs ids", expected=ids,
                  got=samples, why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    work = tempfile.mkdtemp(prefix="fuzz_dc_datasets_")
    try:
        n = p.int(1, 12)
        shard = p.pick([0, 1, 2, 3, 5])
        ds, model = _make(0, n, shard, tempfile.mkdtemp(dir=work))
        steps = [f"from_numpy({n} samples)" + (f", reshard({shard})" if shard else "")]
        lines = [f"idx = np.arange({n})",
                 "ds = dc.data.DiskDataset.from_numpy(np.stack([idx, idx * 2 + 1], 1).astype(float), (idx * 10.0).reshape(-1, 1), "
                 "(idx % 3 + 1.0).reshape(-1, 1), np.array([f's{i}' for i in idx]))"] + ([f"ds.reshard({shard})"] if shard else [])
        _check(ds, model, True, steps[-1])
        next_id = n
        for _ in range(p.int(1, 6)):
            op = p.pick(["reshard", "select", "merge", "copy", "complete_shuffle", "sparse_shuffle",
                         "shuffle_each_shard", "shuffle_shards", "iterbatches"])
            ordered = True
            # described before it runs, so a crash inside the operation is reported with its history
            harness._CTX.notes[:] = []
            harness.note("steps so far", steps)
            harness.note("next operation", op)
            harness._CTX.code[:] = []
            harness.code(*lines, f"ds.{op}()" if op in ("sparse_shuffle", "shuffle_each_shard", "shuffle_shards") else f"# then: {op}", imports=["import tempfile", "import numpy as np", "import deepchem as dc"])
            if op == "reshard":
                k = p.int(1, 6)
                ds.reshard(k)
                step, line = f"reshard({k})", f"ds.reshard({k})"
            elif op == "select":
                keep = sorted({p.int(0, len(model) - 1) for _ in range(p.int(1, max(1, len(model))))}) if model else []
                if not keep:
                    continue
                ds = ds.select(keep, select_dir=tempfile.mkdtemp(dir=work))
                model = [model[i] for i in keep]
                step, line = f"select({keep})", f"ds = ds.select({keep})"
            elif op == "merge":
                m = p.int(1, 5)
                other, extra = _make(next_id, m, p.pick([0, 2]), tempfile.mkdtemp(dir=work))
                next_id += m
                ds = dc.data.DiskDataset.merge([ds, other], merge_dir=tempfile.mkdtemp(dir=work))
                model = model + extra
                step = f"merge with {m} new samples"
                line = (f"j = np.arange({extra[0]}, {extra[0] + m}); other = dc.data.DiskDataset.from_numpy(np.stack([j, j * 2 + 1], 1).astype(float), "
                        "(j * 10.0).reshape(-1, 1), (j % 3 + 1.0).reshape(-1, 1), np.array([f's{i}' for i in j])); "
                        "ds = dc.data.DiskDataset.merge([ds, other])")
            elif op == "copy":
                ds = ds.copy(tempfile.mkdtemp(dir=work) + "/copy")
                step, line = "copy", "ds = ds.copy(tempfile.mkdtemp() + '/copy')"
            elif op == "complete_shuffle":
                ds = ds.complete_shuffle(data_dir=tempfile.mkdtemp(dir=work))
                ordered, step, line = False, "complete_shuffle", "ds = ds.complete_shuffle()"
            elif op == "iterbatches":
                bs = p.int(1, 5)
                got = [str(i) for b in ds.iterbatches(batch_size=bs, deterministic=True) for i in b[3]]
                harness.note("steps", steps + [f"iterbatches(batch_size={bs}, deterministic=True)"])
                harness._CTX.code[:] = lines + [f"print([i for b in ds.iterbatches(batch_size={bs}, deterministic=True) for i in b[3]])"]
                harness.check(got == [f"s{i}" for i in model],
                              f"iterbatches(batch_size={bs}, deterministic=True) does not yield every sample once, in order",
                              check="iterbatches", expected=[f"s{i}" for i in model], got=got, why=WHY)
                continue
            else:
                getattr(ds, op)()
                ordered, step, line = False, op, f"ds.{op}()"
            steps.append(step)
            lines.append(line)
            harness._CTX.notes[:] = []
            harness.note("steps", steps)
            harness._CTX.code[:] = lines + ["print(ds.ids, ds.X, ds.y.ravel())"]
            if not ordered:
                model = [int(str(i)[1:]) for i in ds.ids] if sorted(int(str(i)[1:]) for i in ds.ids) == sorted(model) else model
            _check(ds, model, True if ordered else False, " then ".join(steps[-3:]))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    harness.run(test_one_input)
