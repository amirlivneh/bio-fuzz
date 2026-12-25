#!/usr/bin/env python3
"""Fuzz MONAI's download helpers, public dataset classes and ITK bridge with local files only.

Every download reads a ``file://`` address inside the work folder. No request leaves the machine.

1. ``download``: ``download_url`` copies exactly the source bytes, checks the hash before it keeps the
   file, and refuses a wrong hash; ``check_hash`` against ``hashlib``.
2. ``extract``: ``extractall`` and ``download_and_extract`` unpack zip, tar and tar.gz archives to the
   same files, skip a folder that already holds files, and refuse a wrong hash or an unknown type.
3. ``mednist``: ``MedNISTDataset`` on a local folder: the training, validation and test sections are
   disjoint, cover every image, have the documented sizes and carry the label of the class folder.
4. ``decathlon``: ``DecathlonDataset`` and ``CrossValidation`` on a local task folder: sections and
   folds are disjoint and complete, loaded volumes equal the files, properties equal ``dataset.json``.
5. ``deepgrow``: ``create_dataset`` writes one mask for each label region, with the voxels of that
   label, in 2-D and 3-D.
6. ``itk``: a ``MetaTensor`` survives the round trip through an ITK image with its values and affine;
   ``monai_to_itk_affine`` and ``itk_to_monai_affine`` undo each other; ``monai_to_itk_ddf``.
7. ``tcia``: ``TciaDataset`` on a local collection folder lists every series once, and its
   sections and cross validation folds are disjoint and complete.
8. ``nnunet``: ``analyze_data``, ``create_new_data_copy`` and ``create_new_dataset_json`` on small
   NIfTI files: one output file per image channel with the same voxels and affine, labels kept, one
   new name per case, and a data set description that matches the arguments.
9. ``nnunet_runner``: ``nnUNetV2Runner`` with stand-ins for the nnunetv2 package (nothing is trained):
   the folders and settings it prepares, the training command for each form of ``gpu_id``, and the
   commands that ``train_parallel_cmd`` spreads over the devices.
"""

import hashlib
import json
import logging
import os
import shutil
import sys
import tarfile
import tempfile
import types
import warnings
import zipfile

from biofuzz import harness
import nibabel as nib
import numpy as np
from PIL import Image

with harness.instrumented_imports("monai"):
    import torch

    from monai.apps import CrossValidation, DecathlonDataset, MedNISTDataset, check_hash, download_and_extract, download_url, extractall
    import monai.apps.utils as apps_utils
    from monai.apps.deepgrow.dataset import create_dataset
    from monai.apps.nnunet.utils import analyze_data, create_new_data_copy, create_new_dataset_json
    from monai.apps.nnunet import nnUNetV2Runner
    from monai.apps.utils import create_temp_dir, get_filename_from_url
    from monai.data import MetaTensor
    from monai.data.itk_torch_bridge import (
        get_itk_image_center,
        itk_image_to_metatensor,
        itk_to_monai_affine,
        metatensor_to_itk_image,
        monai_to_itk_affine,
        monai_to_itk_ddf,
    )
    from monai.transforms import LoadImaged

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["download", "extract", "mednist", "decathlon", "deepgrow", "itk"]
WORK = tempfile.mkdtemp(prefix="fuzz_apps_")
WHY = "Tutorials and training scripts fetch their data through these helpers. A wrong result here trains or tests a model on other data than intended."
HASHES = ["md5", "sha1", "sha256", "sha512"]


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


class FakeResponse:
    def __init__(self, headers):
        self.headers = headers
        self.text = ""


class FakeRequests:
    """Stands in for the ``requests`` module, so that a file name lookup never opens a connection."""

    def __init__(self, name=None):
        self.name = name

    def head(self, url, allow_redirects=True):
        return FakeResponse({"Content-Disposition": f'attachment; filename="{self.name}"'} if self.name else {})

    def get(self, url):
        return FakeResponse({})


def digest(path, kind):
    h = hashlib.new(kind)
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def read(path):
    with open(path, "rb") as f:
        return f.read()


def mode_download(p, seed, work):
    payload = p.bytes(p.int(0, 60)) or b""
    src = os.path.join(work, "source.bin")
    with open(src, "wb") as f:
        f.write(payload)
    kind = p.pick(HASHES)
    right = digest(src, kind)
    case = p.pick(["right", "right", "wrong", "none", "upper", "unknown type", "missing source", "existing", "existing wrong"])
    nested = p.bool()
    dest = os.path.join(work, "a", "b", "copy.bin") if nested else os.path.join(work, "copy.bin")
    harness.note("settings", dict(case=case, hash_type=kind, size=len(payload), nested_folder=nested))
    harness.feature("download", case, kind)
    url = "file://" + src
    kw = dict(hash_val=right, hash_type=kind)
    if case == "wrong":
        kw["hash_val"] = right[:-1] + ("0" if right[-1] != "0" else "1")
    elif case == "none":
        kw = dict(hash_val=None, hash_type=None)
    elif case == "upper":
        kw["hash_type"] = kind.upper()
    elif case == "unknown type":
        kw["hash_type"] = "crc32"
    elif case == "missing source":
        url = "file://" + os.path.join(work, "absent.bin")
    elif case.startswith("existing"):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(payload if case == "existing" else payload + b"x")
    with harness.rejects(strict=True) as r:
        download_url(url, filepath=dest, progress=p.bool(), **kw)
    if case in ("wrong", "unknown type", "missing source", "existing wrong"):
        check(not r.ok, "download_url accepts a file with a wrong hash, an unknown hash type or a missing source", "download: refused", "an error", case,
              why="A corrupted or replaced download is used as if it were the published file.")
        if case in ("wrong", "missing source"):
            check(not os.path.exists(dest), "download_url leaves a file behind after a failed check", "download: nothing kept", "no file", dest)
        return
    check(r.ok, "download_url refuses a file with the right hash", "download: accepted", "a file", str(r.error)[:300])
    check(os.path.isfile(dest) and read(dest) == payload, "download_url writes other bytes than the source holds", "download: bytes", payload, read(dest) if os.path.isfile(dest) else None)
    for k in HASHES:
        want = digest(src, k)
        check(check_hash(dest, want, k) is True and check_hash(dest, want[::-1] + "0", k) is False, "check_hash accepts a wrong value or refuses the right one",
              "download: check_hash", dict(right=True, wrong=False), k)
    check(check_hash(dest, None) is True and check_hash(os.path.join(work, "absent.bin"), right, kind) is False, "check_hash without a value is not True, or a "
          "missing file passes", "download: check_hash edge cases", (True, False), None)
    tmp = create_temp_dir(os.path.join(work, "made", "temp"))
    check(os.path.isdir(tmp), "create_temp_dir does not create the folder", "download: temp dir", "a folder", tmp)


def build_tree(p):
    """A small file tree under one base folder: relative path -> bytes."""
    tree = {}
    for i in range(p.int(1, 4)):
        sub = p.pick(["", "sub", "sub/deep"])
        name = f"file{i}.{p.pick(['txt', 'bin', 'json'])}"
        tree[os.path.join(sub, name) if sub else name] = bytes([65 + i]) * p.int(0, 20)
    return tree


def write_archive(path, kind, base, tree):
    if kind == "zip":
        with zipfile.ZipFile(path, "w") as z:
            for rel, content in tree.items():
                z.writestr(f"{base}/{rel}", content)
    else:
        staging = tempfile.mkdtemp(dir=os.path.dirname(path))
        for rel, content in tree.items():
            full = os.path.join(staging, base, rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "wb") as f:
                f.write(content)
        with tarfile.open(path, "w:gz" if kind == "tar.gz" else "w") as t:
            t.add(os.path.join(staging, base), arcname=base)
        shutil.rmtree(staging)


def tree_matches(root, base, tree):
    return all(os.path.isfile(os.path.join(root, base, rel)) and read(os.path.join(root, base, rel)) == content for rel, content in tree.items())


def mode_extract(p, seed, work):
    kind = p.pick(["zip", "tar", "tar.gz"])
    base = "archive"
    tree = build_tree(p)
    odd_name = p.int(0, 4) == 0
    arch = os.path.join(work, "archive.data" if odd_name else f"archive.{kind}")
    write_archive(arch, kind, base, tree)
    hkind = p.pick(HASHES)
    right = digest(arch, hkind)
    case = p.pick(["plain", "plain", "hash", "wrong hash", "unknown type", "download", "download named", "download mismatch"])
    out = os.path.join(work, "out")
    file_type = kind if odd_name or p.bool() else ""
    harness.note("settings", dict(archive=os.path.basename(arch), kind=kind, files=sorted(tree), case=case, file_type=file_type, hash_type=hkind))
    harness.feature("extract", kind, case, odd_name)
    if case in ("plain", "hash", "wrong hash", "unknown type"):
        kw = {}
        if case == "hash":
            kw = dict(hash_val=right, hash_type=hkind)
        elif case == "wrong hash":
            kw = dict(hash_val=right[::-1] + "0", hash_type=hkind)
        elif case == "unknown type":
            other = os.path.join(work, "archive.rar")
            shutil.copy(arch, other)
            arch, file_type = other, ""
        with harness.rejects(strict=True) as r:
            extractall(arch, output_dir=out, file_type=file_type, **kw)
        if case in ("wrong hash", "unknown type"):
            check(not r.ok and not os.path.exists(os.path.join(out, base)), "extractall unpacks an archive with a wrong hash or an unknown type", "extract: refused",
                  "an error", case)
            return
        check(r.ok, "extractall refuses a valid archive", "extract: accepted", sorted(tree), str(r.error)[:300])
        check(tree_matches(out, base, tree), "extractall does not write the files of the archive with their content", "extract: files", sorted(tree),
              sorted(os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs))
        first = os.path.join(out, base, sorted(tree)[0])
        with open(first, "wb") as f:
            f.write(b"edited")
        with harness.rejects(strict=True) as r:
            extractall(arch, output_dir=out, file_type=file_type)
        check(r.ok and read(first) == b"edited", "extractall overwrites a folder that already holds files", "extract: existing folder kept", b"edited", read(first))
        return
    ext = "." + kind
    served = f"archive{ext}"
    if odd_name:
        shutil.move(arch, os.path.join(work, served))
        arch = os.path.join(work, served)
    url = "file://" + arch
    old = apps_utils.requests
    apps_utils.requests = FakeRequests(served if p.bool() else None)
    try:
        if case == "download":
            dest = p.pick(["", os.path.join(work, "cache", "saved" + ext), os.path.join(work, "cache", "saved")])
        elif case == "download named":
            dest = os.path.join(work, "cache", "named" + ext)
        else:
            dest = os.path.join(work, "cache", "saved" + (".zip" if kind != "zip" else ".tar"))
        with harness.rejects(strict=True) as r:
            name = get_filename_from_url(url)
            download_and_extract(url, filepath=dest, output_dir=out, hash_val=right if p.bool() else None, hash_type=hkind, progress=False)
    finally:
        apps_utils.requests = old
    if case == "download mismatch":
        check(not r.ok, "download_and_extract accepts a file name whose extension differs from the address", "extract: extension mismatch", "an error", dest)
        return
    check(r.ok, "download_and_extract refuses a valid archive", "extract: download accepted", sorted(tree), str(r.error)[:300])
    check(name == served, "get_filename_from_url returns another name than the address or the server gives", "extract: file name", served, name)
    check(tree_matches(out, base, tree), "download_and_extract does not write the files of the archive with their content", "extract: download files", sorted(tree),
          sorted(os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs))


def mode_mednist(p, seed, work):
    root = os.path.join(work, "root")
    classes = ["AbdomenCT", "BreastMRI", "CXR", "Hand"][: p.int(1, 4)]
    files = {}
    staging = os.path.join(work, "staging") if p.bool() else root
    for ci, cls in enumerate(classes):
        os.makedirs(os.path.join(staging, "MedNIST", cls))
        for k in range(p.int(1, 6)):
            arr = np.full((4, 4), (ci * 40 + k * 7) % 256, dtype=np.uint8)
            arr[0, 0] = p.int(0, 255)
            rel = os.path.join(cls, f"{k:03d}.png")
            Image.fromarray(arr).save(os.path.join(staging, "MedNIST", rel))
            files[rel] = (ci, arr)
    os.makedirs(root, exist_ok=True)
    download = staging != root
    kw = dict(seed=seed, val_frac=p.pick([0.0, 0.1, 0.2, 0.34]), test_frac=p.pick([0.0, 0.1, 0.2, 0.34]), cache_rate=p.pick([0.0, 1.0]), progress=False, num_workers=1)
    harness.note("settings", dict(classes=classes, images=len(files), download=download, **kw))
    harness.feature("mednist", len(classes), download)

    class Local(MedNISTDataset):
        pass

    old = apps_utils.requests
    if download:
        tar = os.path.join(work, "served", "MedNIST.tar.gz")
        os.makedirs(os.path.dirname(tar))
        with tarfile.open(tar, "w:gz") as t:
            t.add(os.path.join(staging, "MedNIST"), arcname="MedNIST")
        Local.resource = "file://" + tar
        Local.md5 = digest(tar, "md5")
        apps_utils.requests = FakeRequests(None)
    try:
        with harness.rejects(strict=True) as r:
            parts = {}
            for i, section in enumerate(["training", "validation", "test"]):
                ds = Local(root_dir=root, section=section, download=download and i == 0, **kw)
                parts[section] = (ds, [ds[j] for j in range(len(ds))])
            num = parts["training"][0].get_num_classes()
    finally:
        apps_utils.requests = old
    if not r.ok:
        return
    n = len(files)
    want = {"test": int(n * kw["test_frac"]), "validation": int(n * kw["val_frac"])}
    want["training"] = n - want["test"] - want["validation"]
    got = {s: len(items) for s, (_, items) in parts.items()}
    check(got == want, "The MedNIST sections do not have the sizes that val_frac and test_frac define", "mednist: section sizes", want, got)
    seen = []
    for section, (ds, items) in parts.items():
        for rec, item in zip(ds.data, items):
            rel = os.path.relpath(rec["image"], os.path.join(root, "MedNIST"))
            seen.append(rel)
            cls_index, arr = files[rel]
            check(item["label"] == cls_index and item["class_name"] == classes[cls_index], "A MedNIST item carries the label of another class folder", "mednist: label",
                  (cls_index, classes[cls_index]), (item["label"], item["class_name"]), why="The classifier trains on wrong labels.")
            check(np.array_equal(np.asarray(item["image"]).T if np.asarray(item["image"]).shape == arr.T.shape else np.asarray(item["image"]), arr) or
                  np.array_equal(np.asarray(item["image"]), arr.T), "A MedNIST item holds other pixels than its file", "mednist: pixels", arr.tolist(),
                  np.asarray(item["image"]).tolist())
    check(sorted(seen) == sorted(files), "The MedNIST sections overlap, or miss an image", "mednist: sections partition", sorted(files), sorted(seen),
          why="Test images leak into training, so the reported accuracy is too high.")
    check(num == len(classes), "get_num_classes differs from the number of class folders", "mednist: classes", len(classes), num)
    with harness.rejects(strict=True) as r:
        Local(root_dir=root, section="holdout", download=False, **kw)
    check(not r.ok, "MedNISTDataset accepts an unknown section", "mednist: unknown section", "an error", "holdout")


def write_task(folder, p, n_train, n_test):
    os.makedirs(os.path.join(folder, "imagesTr"))
    os.makedirs(os.path.join(folder, "labelsTr"))
    os.makedirs(os.path.join(folder, "imagesTs"))
    vols = {}
    training, test = [], []
    for i in range(n_train + n_test):
        shape = (p.int(2, 4), p.int(2, 4), p.int(2, 4))
        img = (np.arange(int(np.prod(shape))).reshape(shape) + 10 * i).astype(np.float32)
        name = f"case_{i:03d}.nii.gz"
        if i < n_train:
            lab = (img % 3).astype(np.uint8)
            nib.save(nib.Nifti1Image(img, np.eye(4)), os.path.join(folder, "imagesTr", name))
            nib.save(nib.Nifti1Image(lab, np.eye(4)), os.path.join(folder, "labelsTr", name))
            training.append({"image": f"./imagesTr/{name}", "label": f"./labelsTr/{name}"})
            vols[name] = (img, lab)
        else:
            nib.save(nib.Nifti1Image(img, np.eye(4)), os.path.join(folder, "imagesTs", name))
            test.append(f"./imagesTs/{name}")
            vols[name] = (img, None)
    props = {"name": "Hippocampus", "description": "fuzz", "reference": "none", "licence": "CC0", "tensorImageSize": "3D", "modality": {"0": "MRI"},
             "labels": {"0": "background", "1": "Anterior", "2": "Posterior"}, "numTraining": n_train, "numTest": n_test, "training": training, "test": test}
    with open(os.path.join(folder, "dataset.json"), "w") as f:
        json.dump(props, f)
    return vols, props


def mode_decathlon(p, seed, work):
    task = "Task04_Hippocampus"
    root = os.path.join(work, "root")
    download = p.bool()
    staging = os.path.join(work, "staging") if download else root
    # An empty test list is rare, because it stops the class before the other checks.
    n_train, n_test = p.int(1, 7), p.int(1, 2) if p.int(0, 9) else 0
    vols, props = write_task(os.path.join(staging, task), p, n_train, n_test)
    os.makedirs(root, exist_ok=True)
    val_frac = p.pick([0.0, 0.2, 0.34, 0.5])
    kw = dict(seed=seed, val_frac=val_frac, cache_rate=p.pick([0.0, 1.0]), progress=False, num_workers=1)
    harness.note("settings", dict(training=n_train, test=n_test, download=download, **kw))
    harness.feature("decathlon", download, n_train)

    class Local(DecathlonDataset):
        pass

    old = apps_utils.requests
    if download:
        tar = os.path.join(work, "served", task + ".tar")
        os.makedirs(os.path.dirname(tar))
        with tarfile.open(tar, "w") as t:
            t.add(os.path.join(staging, task), arcname=task)
        Local.resource = {task: "file://" + tar}
        Local.md5 = {task: digest(tar, "md5")}
        apps_utils.requests = FakeRequests(None)
    try:
        with harness.rejects(strict=True) as r:
            parts = {}
            for i, section in enumerate(["training", "validation", "test"]):
                ds = Local(root_dir=root, task=task, section=section, download=download and i == 0, **kw)
                parts[section] = (ds, [ds[j] for j in range(len(ds))])
    finally:
        apps_utils.requests = old
    if not r.ok:
        return
    val_len = int(n_train * val_frac)
    got = {s: len(items) for s, (_, items) in parts.items()}
    want = {"training": n_train - val_len, "validation": val_len, "test": n_test}
    check(got == want, "The Decathlon sections do not have the sizes that val_frac and dataset.json define", "decathlon: section sizes", want, got)
    tr_idx, va_idx = parts["training"][0].get_indices().tolist(), parts["validation"][0].get_indices().tolist()
    check(sorted(tr_idx + va_idx) == list(range(n_train)), "The training and validation sections overlap, or miss a case", "decathlon: sections partition",
          list(range(n_train)), sorted(tr_idx + va_idx), why="Validation cases leak into training, so the reported Dice is too high.")
    for section, (ds, items) in parts.items():
        for rec, item in zip(ds.data, items):
            name = os.path.basename(rec["image"])
            img, lab = vols[name]
            check(np.array_equal(np.asarray(item["image"]), img), "A Decathlon item holds another volume than its file", "decathlon: image", img.shape,
                  np.asarray(item["image"]).shape)
            if section != "test":
                check(os.path.basename(rec["label"]) == name and np.array_equal(np.asarray(item["label"]), lab), "A Decathlon item holds the label of another case",
                      "decathlon: label", name, os.path.basename(rec["label"]), why="The network trains on masks that belong to other scans.")
    ds = parts["training"][0]
    keys = ["name", "numTraining", "labels"]
    check(ds.get_properties(keys) == {k: props[k] for k in keys} and ds.get_properties()["modality"] == props["modality"], "get_properties differs from dataset.json",
          "decathlon: properties", {k: props[k] for k in keys}, ds.get_properties(keys))
    nfolds = p.int(2, 4)
    if n_train >= nfolds:
        with harness.rejects(strict=True) as r:
            cv = CrossValidation(dataset_cls=Local, nfolds=nfolds, seed=seed, root_dir=root, task=task, section="training", download=False, cache_rate=0.0, progress=False)
            held = [[os.path.basename(d["image"]) for d in cv.get_dataset(folds=k).data] for k in range(nfolds)]
            hold = p.int(0, nfolds - 1)
            rest = [os.path.basename(d["image"]) for d in cv.get_dataset(folds=[k for k in range(nfolds) if k != hold]).data]
        if r.ok:
            flat = sorted(n for fold in held for n in fold)
            names = sorted(k for k, v in vols.items() if v[1] is not None)
            check(flat == names, "The cross validation folds overlap, or miss a case", "decathlon: folds partition", names, flat,
                  why="A case is validated in two folds or in none, so the cross validation score is wrong.")
            check(sorted(rest + held[hold]) == names and not set(rest) & set(held[hold]), "The training folds overlap with the held-out fold", "decathlon: folds disjoint",
                  names, sorted(rest + held[hold]))
    with harness.rejects(strict=True) as r:
        Local(root_dir=root, task="Task99_Unknown", section="training", download=False)
    check(not r.ok, "DecathlonDataset accepts an unknown task", "decathlon: unknown task", "an error", "Task99_Unknown")


def mode_deepgrow(p, seed, work):
    n = p.int(1, 3)
    dimension = p.pick([2, 3])
    with_label = p.int(0, 5) > 0
    relative = p.bool()
    use_base = p.bool()
    limit = p.pick([0, 0, 1, 2])
    src = os.path.join(work, "src")
    os.makedirs(src)
    datalist, vols = [], []
    for i in range(n):
        shape = (p.int(2, 4), p.int(2, 4), p.int(2, 4))
        img = (np.arange(int(np.prod(shape))).reshape(shape) + 100 * i).astype(np.float32)
        lab = np.asarray([p.pick([0, 0, 1, 2, 5]) for _ in range(int(np.prod(shape)))], dtype=np.uint8).reshape(shape)
        nib.save(nib.Nifti1Image(img, np.eye(4)), os.path.join(src, f"img{i}.nii.gz"))
        nib.save(nib.Nifti1Image(lab, np.eye(4)), os.path.join(src, f"lab{i}.nii.gz"))
        item = {"image": f"img{i}.nii.gz" if use_base else os.path.join(src, f"img{i}.nii.gz")}
        if with_label:
            item["label"] = f"lab{i}.nii.gz" if use_base else os.path.join(src, f"lab{i}.nii.gz")
        datalist.append(item)
        vols.append((img, lab))
    out = os.path.join(work, "out")
    harness.note("settings", dict(volumes=[list(v[0].shape) for v in vols], labels=[v[1].tolist() for v in vols] if with_label else None, dimension=dimension,
                                  relative_path=relative, limit=limit, base_dir=use_base))
    harness.feature("deepgrow", dimension, with_label, relative)
    with harness.rejects(strict=True) as r:
        new = create_dataset(datalist, output_dir=out, dimension=dimension, pixdim=(1.0, 1.0, 1.0), base_dir=src if use_base else None, limit=limit, relative_path=relative)
    if not r.ok:
        return
    used = vols[:limit] if limit else vols
    want = []
    for vi, (img, lab) in enumerate(used):
        if dimension == 3:
            want += [(vi, None, int(v)) for v in np.unique(lab) if v != 0] if with_label else [(vi, None, None)]
        else:
            for sid in range(img.shape[-1]):
                if not with_label:
                    want.append((vi, sid, None))
                else:
                    want += [(vi, sid, int(v)) for v in np.unique(lab[..., sid]) if v != 0]
    check(len(new) == len(want), "create_dataset does not write one entry for each label region", "deepgrow: entries", len(want), len(new),
          why="Interactive segmentation trains on a list that misses organs, or holds some twice.")
    for entry, (vi, sid, region) in zip(new, want):
        img, lab = used[vi]
        path = entry["image"] if os.path.isabs(entry["image"]) else os.path.join(out, entry["image"])
        if not os.path.isfile(path):
            check(False, "create_dataset returns an image path that does not exist", "deepgrow: image path", "an existing file", entry["image"])
            continue
        saved = np.load(path)
        ref = np.moveaxis(img, -1, 0)
        ref = ref if sid is None else ref[sid]
        check(np.allclose(saved, ref, atol=1e-4), "create_dataset saves other image values than the volume holds", "deepgrow: image", ref.shape, saved.shape)
        if region is not None:
            lpath = entry["label"] if os.path.isabs(entry["label"]) else os.path.join(out, entry["label"])
            mask = np.load(lpath)
            lref = np.moveaxis(lab, -1, 0)
            lref = lref if sid is None else lref[sid]
            check(entry["region"] == region and np.array_equal(mask, (lref == region).astype(np.float32)), "create_dataset saves a mask that is not the region of its label",
                  "deepgrow: mask", (lref == region).astype(int).tolist(), mask.tolist())
        if relative:
            check(not os.path.isabs(entry["image"]), "With relative_path=True create_dataset returns absolute paths", "deepgrow: relative paths", "a path below the output folder",
                  entry["image"], why="A dataset list that should move with its folder still points at the machine that made it.")


def mode_itk(p, seed, work):
    import itk

    nd = p.pick([2, 3])
    shape = [p.int(2, 5) for _ in range(nd)]
    kind = p.pick(["tensor", "affine", "ddf"])
    harness.feature("itk", kind, nd)
    spacing = [p.pick([1.0, 0.5, 2.0, 1.5]) for _ in range(nd)]
    origin = [float(p.int(-5, 5)) for _ in range(nd)]
    flip = [p.pick([1.0, 1.0, -1.0]) for _ in range(nd)]
    affine = np.eye(nd + 1)
    affine[:nd, :nd] = np.diag(np.asarray(spacing) * np.asarray(flip))
    affine[:nd, nd] = origin
    data = p.floats(int(np.prod(shape)), -5.0, 5.0).astype(np.float32).reshape(1, *shape)
    harness.note("settings", dict(shape=shape, spacing=spacing, origin=origin, direction=flip, kind=kind))
    with harness.rejects(strict=True) as r:
        mt = MetaTensor(torch.as_tensor(data), affine=torch.as_tensor(affine))
        image = metatensor_to_itk_image(mt, channel_dim=0, dtype=np.float32)
        back = itk_image_to_metatensor(image, dtype=torch.float32)
    if not r.ok:
        return
    if kind == "tensor":
        check(list(back.shape) == [1, *shape] and torch.equal(back.as_tensor(), torch.as_tensor(data)), "A MetaTensor changes its values on the round trip through an ITK image",
              "itk: values", data.tolist(), back.tolist(), why="Registration with ITK runs on another image than MONAI loaded.")
        # The MetaTensor is in RAS space, and the bridge returns the ITK (LPS) affine: the first two axes change sign.
        lps = np.diag([-1.0, -1.0] + [1.0] * (nd - 1)) @ affine
        check(np.allclose(np.asarray(back.affine), lps, atol=1e-5), "A MetaTensor changes its affine on the round trip through an ITK image", "itk: affine", lps.tolist(),
              np.asarray(back.affine).tolist(), why="The image moves in world space, so it no longer lines up with its mask.")
        check(np.allclose(np.asarray(image.GetSpacing()), spacing[::1], atol=1e-6) or np.allclose(sorted(np.asarray(image.GetSpacing())), sorted(spacing), atol=1e-6),
              "The ITK image has another voxel spacing than the affine defines", "itk: spacing", spacing, list(image.GetSpacing()))
    elif kind == "affine":
        m = np.eye(nd + 1)
        if p.bool():
            ang = p.pick([0.0, 0.3, -0.7])
            m[0, 0], m[0, 1], m[1, 0], m[1, 1] = np.cos(ang), -np.sin(ang), np.sin(ang), np.cos(ang)
        m[:nd, :nd] *= p.pick([1.0, 1.2, 0.8])
        m[:nd, nd] = [p.pick([0.0, 1.0, -2.5]) for _ in range(nd)]
        center = [float(p.int(0, s - 1)) for s in shape] if p.bool() else None
        harness.note("affine_matrix", m.tolist())
        with harness.rejects(strict=True) as r:
            if center is None and p.bool():
                center = list(get_itk_image_center(image))
            matrix, translation = monai_to_itk_affine(image, torch.as_tensor(m), center_of_rotation=center)
            again = itk_to_monai_affine(image, matrix, translation, center_of_rotation=center)
            ident_m, ident_t = monai_to_itk_affine(image, torch.eye(nd + 1, dtype=torch.float64))
            ref = itk_to_monai_affine(image, matrix, translation, center_of_rotation=center, reference_image=image) if p.bool() else None
        if not r.ok:
            return
        check(np.allclose(np.asarray(again), m, atol=1e-4), "monai_to_itk_affine followed by itk_to_monai_affine does not give back the matrix", "itk: affine round trip",
              m.tolist(), np.asarray(again).tolist(), why="A transform found by ITK registration is applied wrongly by MONAI.")
        check(np.allclose(np.asarray(ident_m), np.eye(nd), atol=1e-6) and np.allclose(np.asarray(ident_t), 0, atol=1e-6), "The identity matrix does not convert to the ITK "
              "identity transform", "itk: identity", np.eye(nd).tolist(), (np.asarray(ident_m).tolist(), np.asarray(ident_t).tolist()))
        if ref is not None:
            check(np.allclose(np.asarray(ref), m, atol=1e-4), "With the image itself as reference image the converted matrix changes", "itk: same reference image", m.tolist(),
                  np.asarray(ref).tolist())
    else:
        ddf = p.floats(nd * int(np.prod(shape)), -2.0, 2.0).astype(np.float32).reshape(nd, *shape)
        with harness.rejects(strict=True) as r:
            field = monai_to_itk_ddf(image, ddf.copy())
            zero = monai_to_itk_ddf(image, np.zeros_like(ddf))
        if not r.ok:
            return
        arr = itk.GetArrayFromImage(field)
        check(list(arr.shape) == [*shape, nd] and not itk.GetArrayFromImage(zero).any(), "The ITK displacement field has another size than the image, or a zero field "
              "is not zero", "itk: displacement size", [*shape, nd], list(arr.shape))
        direction = np.asarray(image.GetDirection())
        want = np.einsum("ij,...j->...i", direction, np.moveaxis(ddf, 0, -1)[..., ::-1] * np.asarray(image.GetSpacing()))
        check(np.allclose(arr, want, atol=1e-4), "The ITK displacement field is not the MONAI field in world units and ITK axis order", "itk: displacement values",
              want.tolist(), arr.tolist(), why="A deformation found in MONAI moves the image somewhere else in ITK.")
        check(np.allclose(np.asarray(field.GetSpacing()), np.asarray(image.GetSpacing())) and np.allclose(np.asarray(field.GetOrigin()), np.asarray(image.GetOrigin())),
              "The ITK displacement field does not carry the spacing and origin of the image", "itk: displacement geometry", list(image.GetSpacing()), list(field.GetSpacing()))


def mode_tcia(p, seed, work):
    """TciaDataset on a local collection folder: every series is listed once and the sections do not overlap."""
    from monai.apps import TciaDataset

    collection = p.pick(["C4KC-KiTS", "NSCLC-Radiomics"])
    seg_type = p.pick(["SEG", "RTSTRUCT"])
    root = os.path.join(work, "root")
    base = os.path.join(root, collection)
    os.makedirs(os.path.join(base, "raw", "1.2.3"))  # the download cache: not a patient
    want = []
    for patient in range(p.int(0, 5)):
        for series in range(p.int(1, 3)):
            folder = os.path.join(base, f"patient-{patient}", str(300 + series))
            os.makedirs(os.path.join(folder, seg_type.lower()))
            entry = {seg_type.lower(): os.path.join(folder, seg_type.lower())}
            if p.int(0, 4):
                os.makedirs(os.path.join(folder, "image"))
                entry["image"] = os.path.join(folder, "image")
            want.append(entry)
    val_frac = p.pick([0.2, 0.0, 0.5, 0.34])
    kw = dict(seg_type=seg_type, seed=seed, val_frac=val_frac, transform=lambda item: item, cache_rate=p.pick([0.0, 1.0]), progress=False, num_workers=1)
    harness.note("settings", dict(collection=collection, series=len(want), seg_type=seg_type, val_frac=val_frac, seed=seed))
    harness.feature("tcia", len(want), seg_type)
    harness.code(f"# {len(want)} series folders under root/{collection}/<patient>/<series>/{{image,{seg_type.lower()}}}",
                 *[f"{section} = TciaDataset('root', {collection!r}, {section!r}, seg_type={seg_type!r}, seed={seed}, val_frac={val_frac}, transform=lambda item: item)"
                   for section in ("training", "validation", "test")], "print(len(training), len(validation), len(test))", imports=["from monai.apps import TciaDataset"])
    key = lambda entry: sorted(entry.items())  # noqa: E731
    with harness.rejects(strict=True) as r:
        parts = {}
        for section in ("training", "validation", "test"):
            ds = TciaDataset(root_dir=root, collection=collection, section=section, **kw)
            parts[section] = (ds, [ds[i] for i in range(len(ds))])
    if not r.ok:
        return
    why = "A series that is in training and in validation, or in neither, makes the reported score of a segmentation model wrong."
    test_items = sorted((dict(item) for item in parts["test"][1]), key=key)
    check(test_items == sorted(want, key=key), "The test section does not list every series folder once, or lists the download cache", "tcia: test section lists every series",
          sorted(want, key=key), test_items, why=why)
    val_len = int(len(want) * val_frac)
    got = {section: len(items) for section, (_, items) in parts.items()}
    check(got == {"training": len(want) - val_len, "validation": val_len, "test": len(want)}, "The TCIA sections do not have the sizes that val_frac defines", "tcia: section sizes",
          {"training": len(want) - val_len, "validation": val_len, "test": len(want)}, got, why=why)
    split = sorted([dict(item) for item in parts["training"][1]] + [dict(item) for item in parts["validation"][1]], key=key)
    check(split == sorted(want, key=key), "The training and validation sections overlap, or miss a series", "tcia: sections partition", sorted(want, key=key), split, why=why)
    indices = parts["training"][0].get_indices().tolist() + parts["validation"][0].get_indices().tolist()
    check(sorted(indices) == list(range(len(want))), "get_indices of the two sections overlap, or miss a series", "tcia: indices partition", list(range(len(want))), sorted(indices), why=why)
    again = TciaDataset(root_dir=root, collection=collection, section="training", **kw)
    check(again.get_indices().tolist() == parts["training"][0].get_indices().tolist(), "The same seed gives another training section", "tcia: a seed repeats the split",
          parts["training"][0].get_indices().tolist(), again.get_indices().tolist(), why=why)
    nfolds = p.int(2, 4)
    if len(want) >= nfolds:
        cv = CrossValidation(dataset_cls=TciaDataset, nfolds=nfolds, seed=seed, root_dir=root, collection=collection, section="training", **{k: v for k, v in kw.items() if k != "seed"})
        folds = [[dict(item) for item in cv.get_dataset(folds=k).data] for k in range(nfolds)]
        flat = sorted((item for fold in folds for item in fold), key=key)
        check(flat == sorted(want, key=key), "The cross validation folds of a TCIA collection overlap, or miss a series", "tcia: folds partition", sorted(want, key=key), flat, why=why)
    refusal = p.pick(["no collection folder", "root is a file"])
    with harness.rejects(ValueError, RuntimeError, strict=True) as r:
        if refusal == "root is a file":
            path = os.path.join(work, "file.txt")
            open(path, "w").close()
            TciaDataset(root_dir=path, collection=collection, section="test", **kw)
        else:
            TciaDataset(root_dir=root, collection="Missing-Collection", section="test", **kw)
    check(not r.ok, f"TciaDataset accepts a wrong location ({refusal})", "tcia: wrong location is refused", "an error", refusal)


def mode_nnunet(p, seed, work):
    """The helpers that copy a MONAI data list into the folder layout of nnU-Net: one file per image channel, labels as whole numbers, and a new data set description."""
    rng = np.random.default_rng(seed)
    channels = p.int(1, 3)
    shape = tuple(p.int(2, 5) for _ in range(3))
    n_train, n_test = p.int(1, 3), p.int(0, 2)
    test_key = p.pick(["testing", "validation"])
    plain_test = p.bool()  # test cases as plain file names instead of dictionaries
    affine = np.diag([p.pick([1.0, 2.0, 0.5]), p.pick([1.0, 1.5]), p.pick([1.0, 3.0]), 1.0])
    affine[:3, 3] = [p.int(-5, 5), 0.0, p.int(-5, 5)]
    data_dir, out_dir = os.path.join(work, "raw"), os.path.join(work, "nnunet")
    for folder in (data_dir, *(os.path.join(out_dir, name) for name in ("imagesTr", "imagesTs", "labelsTr", "labelsTs"))):
        os.makedirs(folder)
    images, labels, datalist = {}, {}, {"training": [], test_key: []}
    top = 0
    for i in range(n_train + n_test):
        key = "training" if i < n_train else test_key
        array = np.round(rng.normal(size=(*shape, channels) if channels > 1 else shape), 3).astype(np.float32)
        nib.save(nib.Nifti1Image(array, affine), os.path.join(data_dir, f"img{i}.nii.gz"))
        images[i] = array
        entry = {"image": f"img{i}.nii.gz"}
        if key == "training" or p.bool():
            label = rng.integers(0, p.int(1, 4), size=shape).astype(np.uint8)
            nib.save(nib.Nifti1Image(label, affine), os.path.join(data_dir, f"seg{i}.nii.gz"))
            labels[i] = label
            entry["label"] = f"seg{i}.nii.gz"
            if key == "training":
                top = max(top, int(label.max()))
        datalist[key].append(entry["image"] if key != "training" and plain_test and "label" not in entry else entry)
    harness.note("case", dict(channels=channels, shape=shape, training=n_train, test=n_test, test_key=test_key))
    harness.code(f"# {n_train + n_test} NIfTI images of shape {shape} with {channels} channel(s) in raw/, and a data list with the keys 'training' and {test_key!r}",
                 "channels, classes = analyze_data(datalist, 'raw')", f"create_new_data_copy({test_key!r}, datalist, 'raw', channels, 'nnunet')")
    got = analyze_data(datalist, data_dir)
    check(tuple(got) == (channels, top), "analyze_data reports another number of channels or classes than the files hold", "nnunet: analyze_data", (channels, top), tuple(got))
    create_new_data_copy(test_key, datalist, data_dir, channels, out_dir)
    with open(os.path.join(out_dir, "datalist.json")) as f:
        new_list = json.load(f)
    names = [e["new_name"] for key in ("training", test_key) for e in new_list[key]]
    check(names == [f"case_{i}" for i in range(n_train + n_test)] and [len(new_list["training"]), len(new_list[test_key])] == [n_train, n_test],
          "create_new_data_copy does not give every case one new name in order", "nnunet: new names", [f"case_{i}" for i in range(n_train + n_test)], names)
    for i in range(n_train + n_test):
        folder, label_folder = ("imagesTr", "labelsTr") if i < n_train else ("imagesTs", "labelsTs")
        for c in range(channels):
            path = os.path.join(out_dir, folder, f"case_{i}_{c:04d}.nii.gz")
            check(os.path.exists(path), "create_new_data_copy does not write one file per channel", "nnunet: channel files", path, sorted(os.listdir(os.path.join(out_dir, folder))))
            copy = nib.load(path)
            want = images[i][..., c] if channels > 1 else images[i]
            check(np.allclose(np.asarray(copy.dataobj), want, atol=1e-6) and np.allclose(copy.affine, affine), "create_new_data_copy writes other voxels or another affine than the image has",
                  "nnunet: image copy", want.flatten()[:6].tolist(), np.asarray(copy.dataobj).flatten()[:6].tolist())
        label_path = os.path.join(out_dir, label_folder, f"case_{i}.nii.gz")
        check(os.path.exists(label_path) == (i in labels), "create_new_data_copy writes a label for a case without one, or drops a label", "nnunet: label files", i in labels, os.path.exists(label_path))
        if i in labels:
            copy = nib.load(label_path)
            check(np.array_equal(np.asarray(copy.dataobj), labels[i]) and np.allclose(copy.affine, affine), "create_new_data_copy writes another label volume", "nnunet: label copy")
    modality = p.pick(["CT", ["T1", "T2", "FLAIR"]])
    use_channels = 1 if isinstance(modality, str) else channels
    target = os.path.join(out_dir, "dataset.json")
    harness.code(f"create_new_dataset_json({modality!r}, {top}, {use_channels}, {n_train}, 'nnunet/dataset.json')")
    create_new_dataset_json(modality, top, use_channels, n_train, target)
    with open(target) as f:
        described = json.load(f)
    names = [modality] if isinstance(modality, str) else modality
    want = {"channel_names": {str(c): names[c] for c in range(use_channels)}, "labels": {"background": 0, **{f"class{k + 1}": k + 1 for k in range(top)}}, "numTraining": n_train,
            "file_ending": ".nii.gz"}
    check(described == want, "create_new_dataset_json writes another description than its arguments give", "nnunet: dataset.json", want, described)


def mode_nnunet_runner(p, seed, work):
    """``nnUNetV2Runner`` prepares folders and builds the commands that train nnU-Net. Nothing is run here."""
    why = "The runner starts long trainings with these commands. A wrong device or fold wastes days of computing, or trains the wrong model."
    unpacked = []
    stand_ins = {
        "nnunetv2": dict(__version__="2.5"),
        "nnunetv2.configuration": dict(default_num_processes=3),
        "nnunetv2.utilities": {},
        "nnunetv2.utilities.dataset_name_id_conversion": dict(maybe_convert_to_dataset_name=lambda number: f"Dataset{number:03d}_Demo"),
        "nnunetv2.training": {},
        "nnunetv2.training.dataloading": {},
        "nnunetv2.training.dataloading.utils": dict(unpack_dataset=lambda **kw: unpacked.append(kw)),
    }
    kept_modules = {name: sys.modules.get(name) for name in stand_ins}
    kept_env = dict(os.environ)
    for name, attrs in stand_ins.items():
        module = types.ModuleType(name)
        module.__file__, module.__path__ = "stand-in", []
        module.__dict__.update(attrs)
        sys.modules[name] = module
    try:
        number = p.int(1, 999)
        named = p.int(0, 4) == 0
        dataset = f"Dataset{number:03d}" if named else p.pick([number, str(number)])
        work_dir = os.path.join(work, "run")
        config = {"modality": "CT", "datalist": "datalist.json", "dataroot": "data", "dataset_name_or_id": dataset}
        own_folders = p.bool()
        if own_folders:
            config.update(nnunet_raw=os.path.join(work, "raw"), nnunet_preprocessed=os.path.join(work, "pre"), nnunet_results=os.path.join(work, "out"))
        folders = [config.get(key, os.path.join(".", work_dir, default)) for key, default in
                   (("nnunet_raw", "nnUNet_raw_data_base"), ("nnunet_preprocessed", "nnUNet_preprocessed"), ("nnunet_results", "nnUNet_trained_models"))]
        trainer = p.pick(["nnUNetTrainer", "nnUNetTrainer_5epochs"])
        npz = p.bool()
        as_file = p.pick([None, "json", "yaml"])
        given = dict(config)
        if as_file:
            given = os.path.join(work, f"input.{as_file}")
            with open(given, "w") as f:
                json.dump(config, f) if as_file == "json" else f.write("".join(f"{k}: {json.dumps(v)}\n" for k, v in config.items()))
        harness.note("settings", dict(config={k: v for k, v in config.items() if "nnunet" not in k}, own_folders=own_folders, config_as=as_file or "dict",
                                      trainer_class_name=trainer, export_validation_probabilities=npz))
        harness.code(f"runner = nnUNetV2Runner(input_config={ {k: v for k, v in config.items() if 'nnunet' not in k}!r}, trainer_class_name={trainer!r}, work_dir='run', "
                     f"export_validation_probabilities={npz})", imports=["from monai.apps.nnunet import nnUNetV2Runner"])
        runner = nnUNetV2Runner(given, trainer_class_name=trainer, work_dir=work_dir, export_validation_probabilities=npz)
        name = None if named else f"Dataset{number:03d}_Demo"
        check(all(os.path.isdir(folder) for folder in folders) and [os.environ.get(k) for k in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")] == folders,
              "nnUNetV2Runner does not make its three folders or does not name them in the environment", "nnunet runner: folders", folders,
              [os.environ.get(k) for k in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")], why)
        check((runner.dataset_name_or_id, runner.dataset_name, runner.default_num_processes) == (str(dataset), name, 3),
              "nnUNetV2Runner holds another data set or process count than it was given", "nnunet runner: data set",
              (str(dataset), name, 3), (runner.dataset_name_or_id, runner.dataset_name, runner.default_num_processes), why)

        def command(config_name, fold, device, options):
            many = isinstance(device, (tuple, list)) and len(device) > 1
            text = ",".join(str(x) for x in device) if many else str(device[0] if isinstance(device, (tuple, list)) else device)
            want = ["nnUNetv2_train", str(dataset), config_name, str(fold), "-tr", trainer, "-num_gpus", str(len(device) if many else 1)] + (["--npz"] if npz else [])
            for key, value in options.items():
                dash = "-" if key in ("p", "pretrained_weights") else "--"
                want += ([f"{dash}{key}"] if value is True else []) if isinstance(value, bool) else [f"{dash}{key}", str(value)]
            return want, kept_env.get("CUDA_VISIBLE_DEVICES") if "CUDA_VISIBLE_DEVICES" in kept_env and text == "0" else text

        options = {}
        if p.bool():
            options["c"] = p.bool()
        if p.bool():
            options["p"] = p.pick(["nnUNetPlans", "nnUNetResEncUNetMPlans"])
        if p.bool():
            options["val"] = p.bool()
        device = p.pick([0, 1, "0", "2", (0,), (1, 2), [0, 3], ()])
        fold = p.int(0, 4)
        config_name = p.pick(["2d", "3d_fullres", "3d_lowres", "3d_cascade_fullres"])
        harness.code(f"cmd, env = runner.train_single_model_command({config_name!r}, {fold}, {device!r}, {options!r})")
        with harness.rejects(ValueError, strict=True) as r:
            cmd, env = runner.train_single_model_command(config_name, fold, device, dict(options))
        check(r.ok == (device != ()), "train_single_model_command does not refuse exactly the empty device list", "nnunet runner: empty devices", device != (), r.ok, why)
        if r.ok:
            want, want_device = command(config_name, fold, device, options)
            check(cmd == want and env.get("CUDA_VISIBLE_DEVICES") == want_device, "train_single_model_command builds another command or selects another device than documented",
                  "nnunet runner: single command", (want, want_device), (cmd, env.get("CUDA_VISIBLE_DEVICES")), why)
        # Training in parallel: five folds per configuration, dealt to the devices in turn, in two stages.
        if name is not None and p.bool():
            packed = os.path.join(folders[1], name, "nnUNetPlans_3d_fullres")
            os.makedirs(packed)
            open(os.path.join(packed, "case_0.npz"), "w").close()
        devices = p.pick([(0,), (0, 1), [2, 5, 7], 0, 1])
        chosen = tuple(c for c in ("3d_fullres", "2d", "3d_lowres", "3d_cascade_fullres") if p.bool()) or ("2d",)
        harness.code(f"stages = runner.train_parallel_cmd(configs={chosen!r}, gpu_id_for_all={devices!r}, **{options!r})")
        try:
            stages = runner.train_parallel_cmd(configs=chosen, gpu_id_for_all=devices, **options)
        except ValueError:
            check(name is None, "train_parallel_cmd refuses a data set that the runner knows", "nnunet runner: parallel refusal", "commands", "ValueError", why)
            return
        except TypeError as exc:
            if not isinstance(devices, int):
                raise
            harness.check(False, "train_parallel_cmd fails for one device given as an integer, which it documents", check="nnunet runner: one device as a number",
                          expected="the commands for that device", got=f"{type(exc).__name__}: {exc}", why=why, priority=harness.MID)
            return
        check(name is not None, "train_parallel_cmd builds commands although the data set has no name yet", "nnunet runner: parallel needs a name", "ValueError", "commands", why)
        device_list = list(devices) if isinstance(devices, (tuple, list)) else [devices]
        want_stages = []
        for stage in (["3d_fullres", "2d", "3d_lowres"], ["3d_cascade_fullres"]):
            dealt, index = {d: [] for d in device_list}, 0
            for config_name in stage:
                if config_name in chosen:
                    for fold in range(5):
                        d = device_list[index % len(device_list)]
                        dealt[d].append(command(config_name, fold, d, options))
                        index += 1
            want_stages.append(dealt)
        got_stages = [{d: [(c, e.get("CUDA_VISIBLE_DEVICES")) for c, e in jobs] for d, jobs in stage.items()} for stage in stages]
        check(got_stages == want_stages, "train_parallel_cmd does not deal five folds of each chosen configuration to the devices in turn",
              "nnunet runner: parallel commands", [{d: len(v) for d, v in s.items()} for s in want_stages], [{d: len(v) for d, v in s.items()} for s in got_stages], why)
        want_unpacked = [root for root, _, files in os.walk(os.path.join(folders[1], name)) if any(x.endswith(".npz") for x in files)]
        check([u["folder"] for u in unpacked] == want_unpacked and all(u["num_processes"] == 3 for u in unpacked),
              "train_parallel_cmd does not unpack exactly the preprocessed folders that hold packed cases", "nnunet runner: unpacking", want_unpacked,
              [u.get("folder") for u in unpacked], why)
    finally:
        for name_, old in kept_modules.items():
            sys.modules.pop(name_, None) if old is None else sys.modules.__setitem__(name_, old)
        os.environ.clear()
        os.environ.update(kept_env)


MODES.append("tcia")
MODES.append("nnunet")
MODES.append("nnunet_runner")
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
            out.append(bytes([(5 * i + 19 * j + 41 * k + j * k) % 256 for j in range(200)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
