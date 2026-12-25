#!/usr/bin/env python3
"""Fuzz MONAI's data utilities: every dataset, split and batch must hold exactly the data it was given.

These classes sit between the files and the network in every training run. A cache that returns
another item, a split that loses or repeats a case, or a batch whose metadata belongs to another
image trains or evaluates a model on wrong data with no error.

1. ``cache``: one list of items and one transform chain read through ``Dataset``, ``CacheDataset``,
   ``PersistentDataset``, ``CacheNTransDataset``, ``ZipDataset``, ``ArrayDataset``, ``NPZDictItemDataset``,
   ``DatasetFunc`` and the data loaders: each returns what applying the transforms directly returns,
   for single items, negative indices, slices and repeated reads.
2. ``partition``: ``partition_dataset``, ``partition_dataset_classes``, ``select_cross_validation_folds``,
   ``resample_datalist`` and the distributed samplers: no item is lost or repeated unless the settings
   ask for it, sizes follow the ratios, and each class is spread evenly.
3. ``collate``: ``list_data_collate``, ``pad_list_data_collate`` and ``decollate_batch`` round trip with
   metadata; an item taken from a batched ``MetaTensor`` carries its own metadata.
4. ``grid``: ``PatchIter``, ``PatchIterd``, ``GridPatchDataset``, ``PatchDataset``, ``IterableDataset`` and
   ``ShuffleBuffer``: the patches cover the image with its values at the reported coordinates, and a
   shuffle returns every item once.
5. ``lists``: Decathlon data lists (paths, properties, missing files, cross-validation folds) and CSV
   datasets (rows, column groups, types, row selection, the iterable variant).
6. ``summary``: ``create_test_image_2d/3d``, ``ImageDataset`` on NIfTI files and ``DatasetSummary``
   (target spacing, intensity statistics and percentiles) against NumPy.
7. ``slides``: ``PatchWSIDataset``, ``SlidingPatchWSIDataset`` and ``MaskedPatchWSIDataset`` on a TIFF slide:
   each patch holds the pixels of its location.
"""

import csv
import json
import logging
import math
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import nibabel as nib
import numpy as np
import tifffile

with harness.instrumented_imports("monai"):
    import torch

    from monai.data import (
        ArrayDataset,
        CacheDataset,
        CacheNTransDataset,
        CSVDataset,
        CSVIterableDataset,
        DataLoader,
        Dataset,
        DatasetFunc,
        DatasetSummary,
        DistributedSampler,
        DistributedWeightedRandomSampler,
        GridPatchDataset,
        ImageDataset,
        IterableDataset,
        MaskedPatchWSIDataset,
        MetaTensor,
        NPZDictItemDataset,
        PatchDataset,
        PatchIter,
        PatchIterd,
        PatchWSIDataset,
        PersistentDataset,
        ShuffleBuffer,
        SlidingPatchWSIDataset,
        ThreadBuffer,
        ThreadDataLoader,
        ZipDataset,
        check_missing_files,
        create_cross_validation_datalist,
        create_test_image_2d,
        create_test_image_3d,
        decollate_batch,
        json_hashing,
        list_data_collate,
        load_decathlon_datalist,
        load_decathlon_properties,
        pad_list_data_collate,
        partition_dataset,
        partition_dataset_classes,
        pickle_hashing,
        resample_datalist,
        select_cross_validation_folds,
        sorted_dict,
    )
    from monai.transforms import Compose, Flip, Flipd, Lambdad, RandFlip, RandFlipd, ScaleIntensityd, ToTensord

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["cache", "partition", "collate", "grid", "lists", "summary", "slides"]
WORK = tempfile.mkdtemp(prefix="fuzz_data_utils_")
WHY = "Training and evaluation read their data through this code. Wrong data here trains or scores a model on other data than the user provided, with no error."


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def arr(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def same(a, b):
    """Deep equality of nested items with arrays."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, (np.ndarray, torch.Tensor)) or isinstance(b, (np.ndarray, torch.Tensor)):
        x, y = arr(a), arr(b)
        return x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind == "f" and y.dtype.kind == "f")
    return a == b


def double(x):
    return x * 2


def plus_one(x):
    return x + 1


# --------------------------------------------------------------------------- cache


def chain(p):
    """A transform chain: fixed steps, then perhaps a step that counts as random (it ends what a cache may store)."""
    steps, names = [], []
    for _ in range(p.int(0, 3)):
        kind = p.int(0, 4)
        if kind == 0:
            steps.append(Lambdad("image", double))
            names.append("double")
        elif kind == 1:
            steps.append(ScaleIntensityd("image", minv=0.0, maxv=1.0))
            names.append("scale")
        elif kind == 2:
            axis = p.int(0, 1)
            steps.append(Flipd("image", spatial_axis=axis))
            names.append(f"flip{axis}")
        elif kind == 3:
            steps.append(ToTensord("image"))
            names.append("tensor")
        else:
            steps.append(Lambdad("image", plus_one))
            names.append("plus_one")
    if p.int(0, 2) == 0:
        steps.append(RandFlipd("image", prob=1.0, spatial_axis=0))  # random by type, fixed in effect
        names.append("rand flip (always)")
        if p.bool():
            steps.append(Lambdad("image", plus_one))
            names.append("plus_one")
    return steps, names


def mode_cache(p, seed, work):
    rng = np.random.default_rng(seed)
    n = p.int(1, 7)
    shape = (p.int(1, 2), p.int(1, 5), p.int(1, 5))
    data = [{"image": rng.integers(-9, 10, shape).astype(np.float32), "id": i} for i in range(n)]
    if p.int(0, 3) == 0 and n > 1:
        data[-1] = {"image": data[0]["image"].copy(), "id": 0}  # two equal items: a cache keyed by content must still serve both
    steps, names = chain(p)
    transform = Compose(steps)
    want = [transform({"image": d["image"].copy(), "id": d["id"]}) for d in data]
    kind = p.pick(["cache", "persistent", "n_trans", "zip", "array", "npz", "func", "loader", "thread loader"])
    harness.note("dataset", dict(kind=kind, items=n, shape=shape, transforms=names, seed=seed))
    harness.feature("dataset", kind, len(names))
    fresh = [{"image": d["image"].copy(), "id": d["id"]} for d in data]

    def compare(ds, tag, repeat=True):
        check(len(ds) == n, f"{tag} reports another length than its data", f"{tag}: length", n, len(ds))
        order = list(range(n)) + ([p.int(0, n - 1), -1] if repeat else [])
        for i in order:
            got = ds[i]
            check(same(got, want[i]), f"{tag} returns another item than applying the transforms to the data gives", f"{tag}: item", want[i], got)
        lo, hi = sorted([p.int(0, n), p.int(0, n)])
        sub = ds[lo:hi]
        check(len(sub) == hi - lo and all(same(sub[k], want[lo + k]) for k in range(hi - lo)), f"A slice of {tag} holds other items than the same range of the data",
              f"{tag}: slice", f"items {lo}..{hi}", len(sub))

    if kind == "cache":
        kw = dict(cache_num=p.pick([0, 1, 3, 10**9]), cache_rate=p.pick([1.0, 0.5, 0.0]), copy_cache=p.bool(), as_contiguous=p.bool(), hash_as_key=p.bool(),
                  runtime_cache=p.pick([False, True, "threads"]), num_workers=p.pick([1, 2, None]), progress=False)
        harness.note("settings", kw)
        with harness.rejects(strict=True) as r:
            ds = CacheDataset(fresh, transform, **kw)
        if not r.ok:
            return
        compare(ds, "CacheDataset")
        if kw["copy_cache"]:
            compare(ds, "CacheDataset (second pass)")
        if p.bool():  # new data replaces the cache
            ds.set_data(fresh[::-1])
            got = ds[0]
            check(same(got, want[-1]), "CacheDataset returns an item of its old data after set_data", "CacheDataset: set_data", want[-1], got)
    elif kind in ("persistent", "n_trans"):
        cache_dir = p.pick([os.path.join(work, "cache"), None])
        kw = dict(hash_func=p.pick([pickle_hashing, json_hashing]) if kind == "persistent" else pickle_hashing, pickle_protocol=p.pick([2, 4, 5]), reset_ops_id=p.bool())
        if p.bool():
            kw["hash_transform"] = json_hashing
        if kind == "persistent":
            kw["track_meta"] = p.bool()
            cls, extra = PersistentDataset, {}
        else:
            cls, extra = CacheNTransDataset, {"cache_n_trans": p.int(0, len(steps))}
        harness.note("settings", {k: getattr(v, "__name__", v) for k, v in {**kw, **extra}.items()})
        if kw["hash_func"] is json_hashing:
            fresh = [{"image": d["image"].tolist(), "id": d["id"]} for d in data]
            want = [transform({"image": np.asarray(d["image"], dtype=np.float32), "id": d["id"]}) for d in fresh]
            fresh_arrays = Compose([Lambdad("image", np.float32)] + steps)
            transform_used = Compose([Lambdad("image", as_float32)] + steps)
            del fresh_arrays
        else:
            transform_used = transform
        with harness.rejects(strict=True) as r:
            ds = cls(fresh, transform_used, cache_dir=cache_dir, **extra, **kw)
        if not r.ok:
            return
        compare(ds, cls.__name__)
        ds2 = cls(fresh, transform_used, cache_dir=cache_dir, **extra, **kw)  # a second dataset reads what the first one stored
        compare(ds2, cls.__name__ + " (from the stored cache)", repeat=False)
    elif kind == "zip":
        other = [float(i) * 1.5 for i in range(n + p.int(0, 2))]
        ds = ZipDataset([Dataset(fresh, transform), other])
        check(len(ds) == n, "ZipDataset is not as long as its shortest dataset", "ZipDataset: length", n, len(ds))
        for i in range(n):
            got = ds[i]
            check(len(got) == 2 and same(got[0], want[i]) and got[1] == other[i], "ZipDataset does not pair the items with the same index", "ZipDataset: item",
                  (want[i], other[i]), got)
    elif kind == "array":
        images = [d["image"] for d in data]
        labels = [int(i % 3) for i in range(n)]
        flips = p.int(0, 2)
        axis = p.int(0, 1)
        img_t = Flip(0) if flips == 0 else RandFlip(prob=0.5, spatial_axis=axis) if flips == 1 else None
        seg_t = Flip(0) if flips == 0 else RandFlip(prob=0.5, spatial_axis=axis) if flips == 1 else None
        ds = ArrayDataset(images, img_t, images, seg_t, labels if p.bool() else None)
        if flips == 1:
            ds.set_random_state(seed)
        for i in range(n):
            got = ds[i]
            check(same(got[0], got[1]), "ArrayDataset applies different random transforms to an image and its segmentation", "ArrayDataset: image and segmentation in step",
                  arr(got[0]), arr(got[1]), why="An image that is flipped while its segmentation is not gives the network wrong labels for every voxel.")
            if flips != 1:
                expect = np.flip(images[i], 1) if flips == 0 else images[i]
                check(same(got[0], expect), "ArrayDataset returns another image than the transform of its input", "ArrayDataset: image", expect, arr(got[0]))
            if len(got) == 3:
                check(got[2] == labels[i], "ArrayDataset returns the label of another item", "ArrayDataset: label", labels[i], got[2])
    elif kind == "npz":
        path = os.path.join(work, "data.npz")
        np.savez(path, img=np.stack([d["image"] for d in data]), ids=np.arange(n), unused=np.zeros(n), scalar=np.float32(3.5))
        with harness.rejects(strict=True) as r:
            ds = NPZDictItemDataset(path, {"img": "image", "ids": "id"}, transform, other_keys=("scalar",) if p.bool() else ())
        if not r.ok:
            return
        check(len(ds) == n, "NPZDictItemDataset reports another length than the arrays in the file", "NPZDictItemDataset: length", n, len(ds))
        for i in range(n):
            got = ds[i]
            check(same(got["image"], want[i]["image"]) and int(got["id"]) == i, "NPZDictItemDataset returns another row than the file holds", "NPZDictItemDataset: item",
                  want[i]["image"], got["image"])
    elif kind == "func":
        k = p.int(1, 3)
        ds = DatasetFunc(fresh, func=take_every, step=k)
        check(len(ds) == len(fresh[::k]) and all(same(ds[i], fresh[::k][i]) for i in range(len(ds))), "DatasetFunc does not hold the output of its function",
              "DatasetFunc: items", len(fresh[::k]), len(ds))
        ds.reset(fresh, func=take_every, step=1)
        check(len(ds) == n, "DatasetFunc.reset keeps the old data", "DatasetFunc: reset", n, len(ds))
    else:
        batch = p.int(1, 3)
        ds = Dataset(fresh, transform)
        if kind == "loader":
            loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
            repeats = 1
        else:
            repeats = p.int(1, 2)
            loader = ThreadDataLoader(ds, buffer_size=p.int(1, 3), repeats=repeats, batch_size=batch, shuffle=False, num_workers=0, use_thread_workers=p.bool())
        got = [b for b in loader]
        want_batches = [want[i : i + batch] for i in range(0, n, batch) for _ in range(repeats)]
        check(len(got) == len(want_batches), "The data loader yields another number of batches than the data has", f"{kind}: batches", len(want_batches), len(got))
        for g, w in zip(got, want_batches):
            stacked = np.stack([arr(x["image"]) for x in w])
            check(same(g["image"], stacked) and [int(x) for x in g["id"]] == [x["id"] for x in w], "A batch does not hold its items in order", f"{kind}: batch content",
                  stacked, arr(g["image"]))
        buffered = list(ThreadBuffer(iter(range(n)), buffer_size=p.int(1, 4)))
        check(buffered == list(range(n)), "ThreadBuffer changes or loses items", "ThreadBuffer: items", list(range(n)), buffered)


def as_float32(x):
    return np.asarray(x, dtype=np.float32)


def take_every(data, step=1):
    return data[::step]


# --------------------------------------------------------------------------- partition


def mode_partition(p, seed, work):
    n = p.int(1, 30)
    data = list(range(100, 100 + n))
    kind = p.pick(["even", "ratios", "classes", "folds", "resample", "sampler", "weighted sampler", "hash"])
    harness.note("kind", kind)
    harness.feature("partition", kind)
    shuffle = p.bool()
    if kind == "even":
        k = p.int(1, 6)
        drop_last, even = p.bool(), p.bool()
        harness.note("settings", dict(items=n, num_partitions=k, shuffle=shuffle, seed=seed, drop_last=drop_last, even_divisible=even))
        with harness.rejects(strict=True) as r:
            parts = partition_dataset(data, num_partitions=k, shuffle=shuffle, seed=seed, drop_last=drop_last, even_divisible=even)
        if not r.ok:
            check(n < k or (drop_last and not even), "partition_dataset refuses a split that is possible", "partition: refused", "partitions", str(r.error))
            return
        flat = [x for part in parts for x in part]
        sizes = [len(part) for part in parts]
        check(len(parts) == k, "partition_dataset returns another number of partitions than asked", "partition: count", k, len(parts))
        check(set(flat) <= set(data), "partition_dataset returns items that are not in the data", "partition: invented items", data, flat)
        if not even:
            check(sorted(flat) == data and max(sizes) - min(sizes) <= 1, "partition_dataset loses or repeats items, or splits them unevenly", "partition: every item once",
                  data, parts)
        elif drop_last:
            check(len(set(flat)) == len(flat) and len(set(sizes)) == 1 and sizes[0] == n // k, "partition_dataset with drop_last does not give equal partitions "
                  "without repeats", "partition: drop_last", f"{k} partitions of {n // k} distinct items", parts)
        else:
            check(set(flat) == set(data) and len(set(sizes)) == 1 and sizes[0] == math.ceil(n / k), "partition_dataset with even_divisible does not cover the data "
                  "with equal partitions", "partition: even_divisible", f"{k} partitions of {math.ceil(n / k)} items", parts)
        again = partition_dataset(data, num_partitions=k, shuffle=shuffle, seed=seed, drop_last=drop_last, even_divisible=even)
        check(again == parts, "partition_dataset gives another split for the same seed", "partition: same seed", parts, again,
              why="Distributed training calls this in every process with one seed. Different splits there train on some cases twice and on others never.")
    elif kind == "ratios":
        ratios = [p.pick([1, 2, 3, 0.5, 7, 0.1]) for _ in range(p.int(1, 5))]
        harness.note("settings", dict(items=n, ratios=ratios, shuffle=shuffle, seed=seed))
        parts = partition_dataset(data, ratios=ratios, shuffle=shuffle, seed=seed)
        flat = [x for part in parts for x in part]
        exact = [r / sum(ratios) * n for r in ratios]
        check(sorted(flat) == data, "partition_dataset with ratios loses or repeats items", "partition: ratios keep every item", data, parts)
        check(all(abs(len(part) - e) < 1 + 1e-9 for part, e in zip(parts, exact)), "partition_dataset gives a partition that is more than one item away from its ratio",
              "partition: ratio sizes", exact, [len(part) for part in parts])
    elif kind == "classes":
        classes = [p.int(0, 3) for _ in range(n)]
        k = p.int(1, 4)
        harness.note("settings", dict(items=n, classes=classes, num_partitions=k, shuffle=shuffle, seed=seed))
        with harness.rejects(strict=True) as r:
            parts = partition_dataset_classes(data, classes, num_partitions=k, shuffle=shuffle, seed=seed)
        if not r.ok:
            return
        flat = [x for part in parts for x in part]
        check(sorted(flat) == data, "partition_dataset_classes loses or repeats items", "partition: classes keep every item", data, parts)
        label = dict(zip(data, classes))
        for c in set(classes):
            counts = [sum(1 for x in part if label[x] == c) for part in parts]
            check(max(counts) - min(counts) <= 1, "partition_dataset_classes does not spread a class evenly over the partitions", "partition: class balance",
                  f"class {c}: counts within 1", counts)
    elif kind == "folds":
        k = p.int(1, 5)
        parts = [[(f, i) for i in range(p.int(0, 3))] for f in range(k)]
        folds = [p.int(0, k - 1) for _ in range(p.int(1, 3))]
        got = select_cross_validation_folds(parts, folds if p.bool() or len(folds) > 1 else folds[0])
        want = [x for f in folds for x in parts[f]]
        check(got == want, "select_cross_validation_folds does not return the items of the chosen folds", "partition: folds", want, got)
    elif kind == "resample":
        factor = p.pick([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.75])
        random_pick = p.bool()
        got = resample_datalist(data, factor=factor, random_pick=random_pick, seed=seed)
        whole, part = int(factor), factor - int(factor)
        harness.note("settings", dict(items=n, factor=factor, random_pick=random_pick))
        check(set(got) <= set(data) and all(got.count(x) >= whole for x in data) and abs(len(got) - n * factor) <= 1, "resample_datalist does not repeat every item "
              "by the whole part of the factor plus a share of the data", "partition: resample", f"about {n * factor} items, each at least {whole} times", got)
        del part
    elif kind == "sampler":
        replicas = p.int(1, 4)
        even = p.bool()
        seen, sizes = [], []
        for rank in range(replicas):
            with harness.rejects(strict=True) as r:
                s = DistributedSampler(data, even_divisible=even, num_replicas=replicas, rank=rank, shuffle=shuffle)
                idx = list(s)
            if not r.ok:
                return
            check(len(idx) == len(s), "DistributedSampler yields another number of indices than its length", "sampler: length", len(s), len(idx))
            seen += idx
            sizes.append(len(idx))
        harness.note("settings", dict(items=n, replicas=replicas, even_divisible=even, shuffle=shuffle))
        check(set(seen) == set(range(n)), "The DistributedSamplers of all ranks together do not cover the dataset", "sampler: coverage", n, sorted(set(seen)))
        if even:
            check(len(set(sizes)) == 1, "DistributedSampler with even_divisible gives ranks of different sizes", "sampler: even sizes", "equal", sizes)
        else:
            check(len(seen) == n, "DistributedSampler without even_divisible repeats items", "sampler: no repeats", n, len(seen))
    elif kind == "weighted sampler":
        replicas = p.int(1, 3)
        weights = [p.pick([0.0, 1.0, 5.0] if replicas == 1 else [0.5, 1.0, 5.0]) for _ in range(n)]  # a rank with only zero weights has nothing to draw
        if not any(weights):
            weights[0] = 1.0
        per_rank = p.pick([None, 1, 4])
        for rank in range(replicas):
            gen = torch.Generator().manual_seed(seed)
            even = p.bool()
            with harness.rejects(strict=True) as r:
                s = DistributedWeightedRandomSampler(data, weights, num_samples_per_rank=per_rank, generator=gen, even_divisible=even, num_replicas=replicas, rank=rank)
                mine = list(DistributedSampler(data, even_divisible=even, num_replicas=replicas, rank=rank, shuffle=True))
                idx = [int(i) for i in s]
            if not r.ok:
                return
            allowed = {i for i in mine if weights[i] > 0}
            harness.note("settings", dict(items=n, replicas=replicas, weights=weights, per_rank=per_rank))
            if allowed:
                check(set(idx) <= allowed, "DistributedWeightedRandomSampler draws an item of another rank or an item with weight zero", "sampler: weighted draws",
                      sorted(allowed), idx)
                if per_rank:
                    check(len(idx) == per_rank, "DistributedWeightedRandomSampler draws another number of samples than num_samples_per_rank", "sampler: weighted count",
                          per_rank, len(idx))
    else:
        keys = ["b", "a", "c", "image"][: p.int(1, 4)]
        item = {k: p.int(0, 5) for k in keys}
        mixed = dict(reversed(list(item.items())))
        check(pickle_hashing(item) == pickle_hashing(mixed) and json_hashing(item) == json_hashing(mixed), "The cache key of an item depends on the order of its keys",
              "hash: key order", "equal hashes", "different hashes", why="A persistent cache computes an item again, or misses it, when a dictionary is built in another order.")
        other = dict(item)
        other[keys[0]] += 1
        check(pickle_hashing(item) != pickle_hashing(other) and json_hashing(item) != json_hashing(other), "Two different items get the same cache key", "hash: distinct",
              "different hashes", "equal hashes", why="A persistent cache returns the stored data of another item.")
        check(list(sorted_dict(item)) == sorted(item) or sorted_dict(item) == sorted(item.items()), "sorted_dict does not sort by key", "hash: sorted_dict", sorted(item),
              sorted_dict(item))


# --------------------------------------------------------------------------- collate


def mode_collate(p, seed, work):
    rng = np.random.default_rng(seed)
    n = p.int(1, 5)
    dims = p.int(1, 3)
    kind = p.pick(["round trip", "pad", "batched index", "nested"])
    harness.note("kind", kind)
    harness.feature("collate", kind, dims)
    shape = [p.int(1, 4) for _ in range(dims)]
    items = []
    for i in range(n):
        s = [p.int(1, 5) for _ in range(dims)] if kind == "pad" else shape
        affine = np.diag([i + 1.0] * dims + [1.0]) if dims < 4 else np.eye(4)
        img = MetaTensor(torch.as_tensor(rng.integers(-9, 10, [2] + s).astype(np.float32)), affine=torch.as_tensor(affine), meta={"name": f"case{i}", "index": i})
        items.append({"image": img, "label": i % 3, "path": f"/data/{i}.nii"})
    if kind == "round trip":
        batch = list_data_collate([dict(d) for d in items])
        check(same(batch["image"], np.stack([arr(d["image"]) for d in items])), "list_data_collate does not stack the images in order", "collate: stack",
              None, arr(batch["image"]).shape)
        check([int(x) for x in batch["label"]] == [d["label"] for d in items] and list(batch["path"]) == [d["path"] for d in items],
              "list_data_collate does not keep labels and paths in order", "collate: other keys", [d["label"] for d in items], batch["label"])
        back = decollate_batch(batch, detach=p.bool())
        check(len(back) == n, "decollate_batch returns another number of items than the batch holds", "decollate: count", n, len(back))
        for i, (b, d) in enumerate(zip(back, items)):
            check(same(b["image"], d["image"]) and int(b["label"]) == d["label"] and b["path"] == d["path"], "decollate_batch does not give back the items of the batch",
                  "decollate: item", arr(d["image"]), arr(b["image"]))
            check(isinstance(b["image"], MetaTensor) and same(b["image"].affine, d["image"].affine) and b["image"].meta.get("name") == f"case{i}",
                  "An item taken out of a batch carries the metadata of another item", "decollate: metadata", f"case{i}", getattr(b["image"], "meta", None),
                  why="The affine and the file name of another image follow this image into resampling and into the saved prediction.")
    elif kind == "pad":
        method = p.pick(["symmetric", "end"])
        with harness.rejects(strict=True) as r:
            batch = pad_list_data_collate([dict(d) for d in items], method=method, mode="constant")
        if not r.ok:
            return
        biggest = [max(d["image"].shape[1 + a] for d in items) for a in range(dims)]
        got = arr(batch["image"])
        harness.note("shapes", [list(d["image"].shape) for d in items])
        check(list(got.shape) == [n, 2] + biggest, "pad_list_data_collate does not pad to the largest item", "collate: padded shape", [n, 2] + biggest, list(got.shape))
        for i, d in enumerate(items):
            s = d["image"].shape[1:]
            start = [(b - x) // 2 if method == "symmetric" else 0 for b, x in zip(biggest, s)]
            region = got[i][(slice(None),) + tuple(slice(a, a + x) for a, x in zip(start, s))]
            check(np.array_equal(region, arr(d["image"])) and np.isclose(np.abs(got[i]).sum(), np.abs(arr(d["image"])).sum()),
                  "pad_list_data_collate changes the values of an item or pads with other values than zero", "collate: padded content", arr(d["image"]), region)
    elif kind == "batched index":
        batch = list_data_collate([dict(d) for d in items])["image"]
        how = p.int(0, 4)
        if how == 0:
            i = p.int(-n, n - 1)
            got, want_idx = batch[i], [i % n]
        elif how == 1:
            lo, hi = sorted([p.int(0, n), p.int(0, n)])
            got, want_idx = batch[lo:hi], list(range(lo, hi))
        elif how == 2:
            idx = [p.int(0, n - 1) for _ in range(p.int(1, 3))]
            got, want_idx = batch[idx], idx
        elif how == 3:
            got, want_idx = batch[..., 0], list(range(n))
        else:
            got, want_idx = list(batch), None
        harness.note("index", dict(how=how, wanted=want_idx))
        if how == 4:
            for i, g in enumerate(got):
                check(same(g.affine, items[i]["image"].affine) and not g.is_batch, "Iterating a batched MetaTensor gives an item with the affine of another item",
                      "collate: iterate batch", arr(items[i]["image"].affine), arr(g.affine))
        elif how == 0:
            check(same(got.affine, items[want_idx[0]]["image"].affine) and same(got, items[want_idx[0]]["image"]),
                  "Indexing a batched MetaTensor gives the affine of another item", "collate: index batch", arr(items[want_idx[0]]["image"].affine), arr(got.affine))
        elif want_idx:
            want = np.stack([arr(items[i]["image"].affine) for i in want_idx])
            check(same(got.affine, want), "Several items taken from a batched MetaTensor " + ("with a list of indices" if how == 2 else "with a slice") +
                  " carry the affines of other items", "collate: list index batch" if how == 2 else "collate: slice batch", want, arr(got.affine),
                  why="The affine and the file name of another image follow these images into resampling and into the saved predictions.")
    else:
        nested = [{"pair": (arr(d["image"]), [d["label"], float(i)]), "inner": {"x": torch.as_tensor([i, i + 1])}, "path": d["path"]} for i, d in enumerate(items)]
        batch = list_data_collate(nested)
        check(same(batch["pair"][0], np.stack([x["pair"][0] for x in nested])) and same(batch["inner"]["x"], np.stack([arr(x["inner"]["x"]) for x in nested])),
              "list_data_collate does not stack nested items in order", "collate: nested", None, None)
        back = decollate_batch(batch)
        check(len(back) == n and all(same(b["pair"][0], x["pair"][0]) and same(b["inner"]["x"], x["inner"]["x"]) and b["path"] == x["path"] for b, x in zip(back, nested)),
              "decollate_batch does not give back nested items", "decollate: nested", None, None)


# --------------------------------------------------------------------------- grid


def mode_grid(p, seed, work):
    rng = np.random.default_rng(seed)
    kind = p.pick(["patch iter", "grid dataset", "patch dataset", "iterable", "shuffle buffer"])
    harness.note("kind", kind)
    harness.feature("grid", kind)
    dims = p.int(2, 3)
    shape = [p.int(1, 7) for _ in range(dims)]
    image = rng.integers(1, 50, [p.int(1, 2)] + shape).astype(np.float32)
    patch = [p.int(1, 5) for _ in range(dims)]
    if kind in ("patch iter", "grid dataset"):
        start = [p.int(0, s - 1) for s in shape] if p.int(0, 3) == 0 else []
        mode = p.pick(["wrap", "constant", "reflect", None])
        harness.note("settings", dict(shape=list(image.shape), patch_size=patch, start_pos=start, mode=mode))
        as_dict = p.bool()
        with harness.rejects(strict=True) as r:
            pos = [0] + start if start else []  # start_pos counts the channel dimension, patch_size does not
            it = PatchIterd("image", patch, pos, mode) if as_dict else PatchIter(patch, pos, mode)
            if kind == "patch iter":
                out = list(it({"image": image}) if as_dict else it(image))
            else:
                data = [{"image": image}, {"image": image + 100}] if as_dict else [image, image + 100]
                kw = dict(cache=True, cache_num=p.pick([0, 1, 5]), progress=False) if p.bool() else {}
                ds = GridPatchDataset(data, it, with_coordinates=True, **kw)
                out = list(ds)
                again = list(ds)
        if not r.ok:
            return
        first = start or [0] * dims
        size = [min(q, s) for q, s in zip(patch, shape)]  # a patch larger than the image is cut to the image
        fit = math.ceil if mode is not None else math.floor  # without padding, a patch that does not fit is left out
        expected = int(np.prod([fit((s - f) / q) for s, f, q in zip(shape, first, size)])) * (2 if kind == "grid dataset" else 1)
        check(len(out) == expected, "The patch iterator yields another number of patches than fit the image", "grid: patch count", expected, len(out))
        covered = np.zeros([2 if kind == "grid dataset" else 1] + shape, dtype=int)
        per_image = expected // covered.shape[0]
        for k, (pt, coords) in enumerate(out):
            pt = arr(pt["image"] if as_dict else pt)
            coords = np.asarray(coords)
            src = image + 100 * (k // per_image)
            check(list(pt.shape[1:]) == size, "A patch has another size than patch_size", "grid: patch size", size, list(pt.shape))
            inside = [slice(int(max(c[0], 0)), int(min(c[1], s))) for c, s in zip(coords[1:], shape)]
            local = [slice(sl.start - int(c[0]), sl.stop - int(c[0])) for sl, c in zip(inside, coords[1:])]
            check(np.array_equal(pt[(slice(None), *local)], src[(slice(None), *inside)]), "A patch does not hold the image values at its reported coordinates",
                  "grid: patch content", src[(slice(None), *inside)], pt[(slice(None), *local)])
            covered[(k // per_image, *inside)] += 1
        region = covered[(slice(None), *[slice(f, None) for f in first])]
        check((region == 1).all() if mode is not None else region.max() <= 1, "The patches do not cover every voxel after the start position exactly once", "grid: coverage", "each voxel once",
              f"min {region.min()}, max {region.max()}")
        if kind == "grid dataset":
            check(len(again) == len(out) and all(same(a[0], b[0]) for a, b in zip(again, out)), "A second pass over GridPatchDataset gives other patches",
                  "grid: second pass", len(out), len(again))
    elif kind == "patch dataset":
        k = p.int(1, 3)
        data = [image + i for i in range(p.int(1, 4))]
        scale = p.int(1, 2)
        ds = PatchDataset(data, patch_func=lambda x: [x[..., j : j + 1] for j in range(k)], samples_per_image=k, transform=double if scale == 2 else None)
        check(len(ds) == len(data) * k, "PatchDataset reports another length than images times samples", "patch dataset: length", len(data) * k, len(ds))
        got = list(ds)
        check(len(got) == len(ds), "PatchDataset yields another number of patches than its length", "patch dataset: count", len(ds), len(got))
        for i, g in enumerate(got):
            want = data[i // k][..., i % k : i % k + 1] * scale
            check(same(g, want), "PatchDataset returns the patch of another image or another sample", "patch dataset: item", want, arr(g))
    elif kind == "iterable":
        data = [float(i) for i in range(p.int(0, 9))]
        got = list(IterableDataset(iter(data) if p.bool() else data, transform=double if p.bool() else None))
        check(got in (data, [x * 2 for x in data]) and len(got) == len(data), "IterableDataset changes or loses items", "iterable: items", data, got)
    else:
        data = list(range(p.int(1, 20)))
        size, epochs = p.pick([1, 2, 5, 512]), p.int(1, 2)
        got = list(ShuffleBuffer(data, buffer_size=size, seed=seed, epochs=epochs))
        again = list(ShuffleBuffer(data, buffer_size=size, seed=seed, epochs=epochs))
        harness.note("settings", dict(items=len(data), buffer_size=size, epochs=epochs, seed=seed))
        check(sorted(got) == sorted(data * epochs), "ShuffleBuffer loses or repeats items", "shuffle buffer: every item once per epoch", sorted(data * epochs), sorted(got))
        check(got == again, "ShuffleBuffer gives another order for the same seed", "shuffle buffer: same seed", got, again)
        if size == 1:
            check(got == data * epochs, "ShuffleBuffer with a buffer of one item changes the order", "shuffle buffer: buffer of one", data * epochs, got)


# --------------------------------------------------------------------------- lists


def mode_lists(p, seed, work):
    kind = p.pick(["decathlon", "properties", "missing", "cross validation", "csv", "csv iterable"])
    harness.note("kind", kind)
    harness.feature("lists", kind)
    n = p.int(1, 6)
    if kind in ("decathlon", "missing", "cross validation"):
        root = os.path.join(work, "set")
        os.makedirs(os.path.join(root, "imagesTr"))
        os.makedirs(os.path.join(root, "extra"))
        items, exists = [], {}
        for i in range(n):
            img = f"imagesTr/case{i}.nii.gz" if p.int(0, 4) else [f"imagesTr/case{i}_a.nii.gz", f"imagesTr/case{i}_b.nii.gz"]
            item = {"image": img, "label": f"./labelsTr/case{i}.nii.gz"}
            if p.bool():
                item["mask"] = f"extra/mask{i}.txt"
                exists[item["mask"]] = p.bool()
                if exists[item["mask"]]:
                    open(os.path.join(root, item["mask"]), "w").write("x")
            if p.bool():
                item["fold"] = p.int(0, 3)
            if p.int(0, 3) == 0:
                item["note"] = "imagesTr"  # a plain value that happens to be the name of a folder
            items.append(item)
        content = {"name": "Fuzz", "numTraining": n, "training": items, "test": [f"imagesTs/t{i}.nii.gz" for i in range(2)], "labels": {"0": "background", "1": "organ"}}
        path = os.path.join(root, "dataset.json")
        json.dump(content, open(path, "w"))
        harness.note("data list", content, limit=900)
    if kind == "decathlon":
        base = p.pick([None, os.path.join(work, "elsewhere")])
        seg = p.bool()
        key = p.pick(["training", "training", "test", "absent"])
        with harness.rejects(ValueError) as r:
            got = load_decathlon_datalist(path, is_segmentation=seg, data_list_key=key, base_dir=base)
        check(r.ok == (key != "absent"), "load_decathlon_datalist is wrong about whether the list key exists", "decathlon: key", key != "absent", r.ok)
        if not r.ok:
            return
        b = base or root

        def full(x):
            return [full(e) for e in x] if isinstance(x, list) else os.path.normpath(os.path.join(b, x))

        if key == "test":
            want = [{"image": full(x)} for x in content["test"]]
        else:
            want = []
            for item in items:
                w = {}
                for k, v in item.items():
                    if k == "image" or (seg and k == "label"):
                        w[k] = full(v)
                    elif isinstance(v, str) and os.path.exists(os.path.join(b, v)):
                        w[k] = full(v)
                    else:
                        w[k] = v
                want.append(w)
        harness.note("settings", dict(is_segmentation=seg, key=key, base_dir=bool(base)))
        check(got == want, "load_decathlon_datalist returns other paths than the data list and its folder give", "decathlon: paths", want, got)
    elif kind == "properties":
        content = {"name": "Fuzz", "modality": {"0": "CT"}, "labels": {"0": "background"}, "numTraining": n}
        path = os.path.join(work, "props.json")
        json.dump(content, open(path, "w"))
        keys = [p.pick(["name", "modality", "labels", "numTraining", "absent"]) for _ in range(p.int(1, 3))]
        with harness.rejects(KeyError) as r:
            got = load_decathlon_properties(path, keys if p.bool() or len(keys) > 1 else keys[0])
        check(r.ok == ("absent" not in keys), "load_decathlon_properties is wrong about a missing property", "decathlon: property present", "absent" not in keys, r.ok)
        if r.ok:
            check(got == {k: content[k] for k in keys}, "load_decathlon_properties returns other values than the file holds", "decathlon: properties",
                  {k: content[k] for k in keys}, got)
    elif kind == "missing":
        listed = [{"image": f"case{i}.nii", "label": f"lab{i}.nii", **({"opt": f"opt{i}.nii"} if p.bool() else {})} for i in range(n)]
        present = set()
        for item in listed:
            for v in item.values():
                if p.int(0, 2):
                    open(os.path.join(root, v), "w").write("x")
                    present.add(v)
        keys = ["image", "label", "opt"][: p.int(1, 3)]
        allow = p.bool()
        with harness.rejects(ValueError) as r:
            got = check_missing_files([dict(i) for i in listed], keys, root_dir=root, allow_missing_keys=allow)
        lacks_key = any(k not in item for item in listed for k in keys)
        check(r.ok == (allow or not lacks_key), "check_missing_files is wrong about an item that lacks a key", "missing files: key", allow or not lacks_key, r.ok)
        if r.ok:
            want = sorted(os.path.join(root, item[k]) for item in listed for k in keys if k in item and item[k] not in present)
            harness.note("files", dict(listed=listed, present=sorted(present), keys=keys))
            check(sorted(str(x) for x in got) == want, "check_missing_files does not list exactly the files that are missing", "missing files: list", want,
                  sorted(str(x) for x in got))
    elif kind == "cross validation":
        nfolds = p.int(1, 5)
        train = sorted({p.int(0, nfolds - 1) for _ in range(p.int(1, 3))})
        val = sorted({p.int(0, nfolds - 1) for _ in range(p.int(1, 2))})
        flat = [{"image": f"c{i}.nii", "label": f"l{i}.nii"} for i in range(n)]
        out = os.path.join(work, "cv.json") if p.bool() else None
        harness.note("settings", dict(items=n, nfolds=nfolds, train_folds=train, val_folds=val, shuffle=True, seed=seed))
        with harness.rejects(strict=True) as r:
            got = create_cross_validation_datalist([dict(i) for i in flat], nfolds, train if len(train) > 1 else train[0], val, filename=out, shuffle=p.bool(), seed=seed)
        if not r.ok:
            return
        key = lambda d: d["image"]  # noqa: E731
        tr, va = got["training"], got["validation"]
        check(all(d in flat for d in tr + va), "create_cross_validation_datalist returns items that are not in the data list", "cross validation: items", None, None)
        if not set(train) & set(val):
            check(not {key(d) for d in tr} & {key(d) for d in va}, "A case is in the training folds and in the validation folds", "cross validation: leak",
                  "no shared case", sorted({key(d) for d in tr} & {key(d) for d in va}), why="A model validated on cases it was trained on reports a score it does not have.")
        if sorted(set(train) | set(val)) == list(range(nfolds)) and not set(train) & set(val):
            check(sorted(map(key, tr + va)) == sorted(map(key, flat)), "The folds together do not hold every case once", "cross validation: every case", n, len(tr) + len(va))
        if out:
            check(json.load(open(out)) == got, "The cross-validation file holds another split than the function returns", "cross validation: file", None, None)
    else:
        rows = [{"subject": f"s{i}", "image": f"img{i}.nii", "ehr_0": float(p.int(0, 9)), "ehr_1": float(p.int(0, 9)), "label": p.int(0, 2)} for i in range(n)]
        path = os.path.join(work, "table.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        cols = [c for c in rows[0] if p.int(0, 3)] or ["subject"]
        use_cols = p.bool()
        kw = {}
        if use_cols:
            kw["col_names"] = cols
        active = cols if use_cols else list(rows[0])
        group = [c for c in ("ehr_0", "ehr_1") if c in active]
        if len(group) == 2 and p.bool():
            kw["col_groups"] = {"ehr": group}
        if "label" in active and p.bool():
            kw["col_types"] = {"label": {"type": float}}
        harness.note("settings", dict(rows=rows, **kw), limit=800)

        def expect(row):
            out = {c: row[c] for c in active}
            if "col_types" in kw:
                out["label"] = float(out["label"])
            if "col_groups" in kw:
                out["ehr"] = [row["ehr_0"], row["ehr_1"]]
            return out

        def equal(g, w):
            return set(g) == set(w) and all(np.allclose(np.asarray(g[k], dtype=float), np.asarray(w[k], dtype=float)) if k.startswith(("ehr", "label")) else g[k] == w[k]
                                            for k in w)

        if kind == "csv":
            idx = sorted({p.int(0, n - 1) for _ in range(p.int(1, 3))}) if p.bool() else None
            with harness.rejects(strict=True) as r:
                ds = CSVDataset(path, row_indices=idx, **kw)
            if not r.ok:
                return
            want = [expect(rows[i]) for i in (idx if idx is not None else range(n))]
            check(len(ds) == len(want) and all(equal(ds[i], want[i]) for i in range(len(want))), "CSVDataset returns other rows than the file holds", "csv: rows", want,
                  [ds[i] for i in range(len(ds))])
        else:
            shuffle = p.bool()
            with harness.rejects(strict=True) as r:
                ds = CSVIterableDataset(path, chunksize=p.int(1, 4), buffer_size=p.pick([None, 2]), shuffle=shuffle, seed=seed, **kw)
                got = list(ds)
                ds.close()
            if not r.ok:
                return
            want = [expect(row) for row in rows]
            if shuffle:
                got, want = sorted(got, key=lambda d: d["subject"] if "subject" in d else str(d)), sorted(want, key=lambda d: d["subject"] if "subject" in d else str(d))
            if "subject" in active or not shuffle:
                check(len(got) == len(want) and all(equal(g, w) for g, w in zip(got, want)), "CSVIterableDataset yields other rows than the file holds", "csv iterable: rows",
                      want, got)


# --------------------------------------------------------------------------- summary


def mode_summary(p, seed, work):
    kind = p.pick(["synthetic", "image dataset", "spacing", "statistics", "percentiles"])
    harness.note("kind", kind)
    harness.feature("summary", kind)
    rng = np.random.default_rng(seed)
    if kind == "synthetic":
        dims = p.int(2, 3)
        size = [p.int(12, 40) for _ in range(dims)]
        rad_min = p.int(1, 4)
        rad_max = p.int(rad_min + 1, 6)
        kw = dict(num_objs=p.int(1, 6), rad_max=rad_max, rad_min=rad_min, noise_max=p.pick([0.0, 0.0, 0.3]), num_seg_classes=p.int(1, 5), channel_dim=p.pick([None, 0, -1]))
        make = create_test_image_2d if dims == 2 else create_test_image_3d
        harness.note("settings", dict(size=size, **kw))
        with harness.rejects(strict=True) as r:
            image, label = make(*size, random_state=np.random.RandomState(seed), **kw)
            image2, label2 = make(*size, random_state=np.random.RandomState(seed), **kw)
        if not r.ok:
            return
        want_shape = size if kw["channel_dim"] is None else ([1] + size if kw["channel_dim"] == 0 else size + [1])
        check(list(image.shape) == want_shape and list(label.shape) == want_shape, "The test image does not have the requested shape", "synthetic: shape", want_shape,
              list(image.shape))
        check(np.array_equal(image, image2) and np.array_equal(label, label2), "The same random state gives another test image", "synthetic: same seed", None, None)
        check(label.min() >= 0 and label.max() <= kw["num_seg_classes"] and np.array_equal(label, np.round(label)) and label.max() >= 1,
              "The test labels are not whole class numbers up to num_seg_classes", "synthetic: label values", f"0..{kw['num_seg_classes']}", np.unique(label))
        if kw["noise_max"] == 0:
            check(np.array_equal(image > 0, label > 0), "The test image is bright where the label is background, or dark inside an object", "synthetic: image matches label",
                  int((label > 0).sum()), int((image > 0).sum()))
    elif kind == "image dataset":
        n = p.int(1, 4)
        shape = [p.int(2, 5) for _ in range(3)]
        imgs, segs, labels, ipaths, spaths = [], [], [], [], []
        for i in range(n):
            a = rng.integers(0, 90, shape).astype(np.float32)
            s = (a > 40).astype(np.float32)
            ip, sp = os.path.join(work, f"i{i}.nii.gz"), os.path.join(work, f"s{i}.nii.gz")
            nib.save(nib.Nifti1Image(a, np.eye(4)), ip)
            nib.save(nib.Nifti1Image(s, np.eye(4)), sp)
            imgs.append(a), segs.append(s), labels.append(float(i)), ipaths.append(ip), spaths.append(sp)
        use_seg, use_label, image_only = p.bool(), p.bool(), p.bool()
        tr = double if p.bool() else None
        harness.note("settings", dict(items=n, shape=shape, seg=use_seg, labels=use_label, image_only=image_only, transform=bool(tr)))
        ds = ImageDataset(ipaths, spaths if use_seg else None, labels if use_label else None, transform=tr, seg_transform=tr if use_seg else None, image_only=image_only)
        check(len(ds) == n, "ImageDataset reports another length than its files", "image dataset: length", n, len(ds))
        for i in range(n):
            got = ds[i]
            got = list(got) if isinstance(got, (tuple, list)) else [got]
            scale = 2 if tr else 1
            check(same(arr(got[0]), imgs[i] * scale), "ImageDataset returns other voxels than the image file holds", "image dataset: image", imgs[i] * scale, arr(got[0]))
            k = 1
            if use_seg:
                check(same(arr(got[k]), segs[i] * scale), "ImageDataset returns the segmentation of another image", "image dataset: segmentation", segs[i] * scale, arr(got[k]))
                k += 1
            if use_label:
                check(float(got[k]) == labels[i], "ImageDataset returns the label of another image", "image dataset: label", labels[i], got[k])
    else:
        n = p.int(1, 6)
        cases, spacings = [], []
        for i in range(n):
            shape = [p.int(1, 4) for _ in range(3)]
            image = rng.integers(-20, 60, [1] + shape).astype(np.float32)
            label = (rng.random([1] + shape) < p.pick([0.0, 0.5, 1.0])).astype(np.float32) * p.pick([1, 2])
            spacing = [p.pick([0.5, 1.0, 1.5, 3.0, 6.0]) for _ in range(3)]
            spacings.append(spacing)
            cases.append({"image": image, "label": label, "image_meta_dict": {"affine": np.diag(spacing + [1.0]), "pixdim": np.asarray(spacing)}})
        harness.note("cases", dict(shapes=[list(c["image"].shape) for c in cases], spacings=spacings, seed=seed))
        summary = DatasetSummary(Dataset(cases), image_key="image", label_key="label", meta_key="image_meta_dict", num_workers=0)
        if kind == "spacing":
            threshold, pct = p.pick([3, 2, 10]), p.pick([10.0, 50.0, 0.0])
            key = p.pick(["affine", "pixdim"])
            got = summary.get_target_spacing(spacing_key=key, anisotropic_threshold=threshold, percentile=pct)
            sp = np.asarray(spacings)
            want = np.median(sp, axis=0)
            if want.max() / want.min() >= threshold:
                want[np.argmax(want)] = np.percentile(sp[:, np.argmax(want)], pct)
            check(np.allclose(got, want), "The target spacing differs from the median spacing of the dataset", "summary: target spacing", want.tolist(), list(got),
                  why="Every image of the dataset is resampled to this spacing before training.")
        else:
            threshold = p.pick([0, 0, 1, -1])
            fg = np.concatenate([c["image"][c["label"] > threshold] for c in cases]).astype(np.float64)
            if kind == "statistics":
                with harness.rejects(ValueError) as r:
                    summary.calculate_statistics(foreground_threshold=threshold)
                check(r.ok == (fg.size > 0), "calculate_statistics is wrong about a dataset without foreground", "summary: no foreground", fg.size > 0, r.ok)
                if r.ok:
                    want = dict(mean=fg.mean(), std=fg.std(), max=fg.max(), min=fg.min())
                    got = dict(mean=summary.data_mean, std=summary.data_std, max=summary.data_max, min=summary.data_min)
                    check(all(np.isclose(got[k], want[k], rtol=1e-3, atol=1e-2) for k in want), "The intensity statistics differ from the foreground voxels of the dataset",
                          "summary: statistics", {k: float(v) for k, v in want.items()}, got, why="These numbers set the intensity normalisation of the whole training run.")
            else:
                lo, hi = p.pick([0.5, 5.0, 0.0]), p.pick([99.5, 95.0, 100.0])
                with harness.rejects(ValueError, strict=True) as r:
                    summary.calculate_percentiles(foreground_threshold=threshold, sampling_flag=False, min_percentile=lo, max_percentile=hi)
                if r.ok and fg.size:
                    want = dict(min=np.percentile(fg, lo), max=np.percentile(fg, hi), median=np.percentile(fg, 50))
                    got = dict(min=summary.data_min_percentile, max=summary.data_max_percentile, median=summary.data_median)
                    check(all(np.isclose(got[k], want[k], rtol=1e-3, atol=1e-2) for k in want), "The intensity percentiles differ from the foreground voxels of the dataset",
                          "summary: percentiles", {k: float(v) for k, v in want.items()}, got, why="These percentiles set the intensity clipping of the whole training run.")


# --------------------------------------------------------------------------- slides


def mode_slides(p, seed, work):
    rng = np.random.default_rng(seed)
    kind = p.pick(["patches", "sliding", "masked"])
    harness.note("kind", kind)
    harness.feature("slides", kind)
    h, w = p.int(16, 40), p.int(16, 40)
    base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    if kind == "masked":
        base[:] = 245  # a white slide with one stained block
        top, left = p.int(0, h - 8), p.int(0, w - 8)
        base[top : top + 8, left : left + 8] = (150, 40, 120)
    path = os.path.join(work, "slide.tif")
    tifffile.imwrite(path, base, photometric="rgb", tile=(16, 16))
    size = (p.int(1, 8), p.int(1, 8))
    center = p.bool()
    if kind == "patches":
        n = p.int(1, 4)
        data = []
        for i in range(n):
            if center:
                loc = [p.int(size[0] // 2, h - size[0] + size[0] // 2), p.int(size[1] // 2, w - size[1] + size[1] // 2)]
            else:
                loc = [p.int(0, h - size[0]), p.int(0, w - size[1])]
            data.append({"image": path, "location": loc, "label": i % 2})
        harness.note("settings", dict(slide=[h, w], patch_size=size, center_location=center, locations=[d["location"] for d in data]))
        with harness.rejects(strict=True) as r:
            ds = PatchWSIDataset(data, patch_size=size, patch_level=0, center_location=center, include_label=True, reader="tifffile")
            out = [ds[i] for i in range(len(ds))]
        if not r.ok:
            return
        for d, got in zip(data, out):
            y, x = d["location"]
            if center:
                y, x = y - size[0] // 2, x - size[1] // 2
            want = base[y : y + size[0], x : x + size[1]].transpose(2, 0, 1)
            check(same(got["image"], want), "PatchWSIDataset returns other pixels than the slide holds at the patch location", "slides: patch pixels", want, arr(got["image"]),
                  why="A tumour classifier is trained on patches whose labels belong to another place of the slide.")
            check(int(np.asarray(got["label"]).ravel()[0]) == d["label"], "PatchWSIDataset returns the label of another patch", "slides: patch label", d["label"], got["label"])
    elif kind == "sliding":
        overlap = p.pick([0.0, 0.0, 0.5, 0.25])
        offset = (p.int(0, 3), p.int(0, 3)) if p.bool() else (0, 0)
        harness.note("settings", dict(slide=[h, w], patch_size=size, overlap=overlap, offset=offset))
        with harness.rejects(strict=True) as r:
            ds = SlidingPatchWSIDataset([{"image": path}], patch_size=size, patch_level=0, overlap=overlap, offset=offset, reader="tifffile")
            out = [ds[i] for i in range(min(len(ds), 40))]
        if not r.ok:
            return
        seen = set()
        for i, got in enumerate(out):
            y, x = (int(v) for v in ds.data[i]["location"])
            seen.add((y, x))
            want = base[y : y + size[0], x : x + size[1]].transpose(2, 0, 1)
            check(0 <= y <= h - size[0] and 0 <= x <= w - size[1] and same(got["image"], want), "SlidingPatchWSIDataset returns other pixels than the slide holds at "
                  "the patch location", "slides: sliding pixels", want, arr(got["image"]))
        check(len(seen) == len(out), "SlidingPatchWSIDataset lists the same patch location twice", "slides: sliding locations", len(out), len(seen))
        if overlap == 0.0:
            fit = ((h - offset[0]) // size[0]) * ((w - offset[1]) // size[1])
            check(len(ds) == fit, "SlidingPatchWSIDataset has another number of patches than fit the slide", "slides: sliding count", fit, len(ds))
    else:
        harness.note("settings", dict(slide=[h, w], patch_size=size, block=[top, left]))
        with harness.rejects(strict=True) as r:
            ds = MaskedPatchWSIDataset([{"image": path}], patch_size=size, patch_level=0, mask_level=0, reader="tifffile")
            out = [ds[i] for i in range(min(len(ds), 30))]
        if not r.ok:
            return
        check(len(ds) == 64, "MaskedPatchWSIDataset does not make one patch for each stained pixel", "slides: masked count", 64, len(ds))
        for i, got in enumerate(out):
            my, mx = (int(v) for v in ds.data[i]["mask_location"])
            check(top <= my < top + 8 and left <= mx < left + 8, "MaskedPatchWSIDataset places a patch on the background", "slides: masked location",
                  f"inside the block at {top},{left}", (my, mx))
            y, x = (int(v) for v in ds.data[i]["location"])
            if 0 <= y <= h - size[0] and 0 <= x <= w - size[1]:
                want = base[y : y + size[0], x : x + size[1]].transpose(2, 0, 1)
                check(same(got["image"], want), "MaskedPatchWSIDataset returns other pixels than the slide holds at the patch location", "slides: masked pixels", want,
                      arr(got["image"]))


RUN = {name: globals()["mode_" + name] for name in MODES}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    seed = p.int(0, 20)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    work = tempfile.mkdtemp(dir=WORK)
    try:
        RUN[mode](p, seed, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(64) + bytes([i]))  # values are read from the end, so the last byte picks the mode
        for k in range(14):
            out.append(bytes([(3 * i + 17 * j + 37 * k + j * k) % 256 for j in range(160)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
