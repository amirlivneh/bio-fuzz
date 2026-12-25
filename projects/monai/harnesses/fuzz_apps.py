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
10. ``nnunet_bundle``: the bundle helpers with stand-ins for nnunetv2: ``convert_nnunet_to_monai_bundle``
    and ``convert_monai_bundle_to_nnunet`` move exactly the trained weights (last epoch, best key
    metric) and files, ``get_network_from_nnunet_plans``, ``get_nnunet_trainer`` and the predictor
    wrapper pass on the settings of the plans, the fold and the voxel spacing of the image.
11. ``nnunet_steps``: the steps of ``nnUNetV2Runner`` with stand-ins for nnunetv2 and for the training
    program: data set conversion, planning, started trainings, model comparison and prediction get
    the data set, folds, devices and folders that the caller gave.
12. ``auto_runner``: the Auto3DSeg ``AutoRunner`` up to its first step (nothing is analysed or trained):
    the folds it reads or assigns in a copy of the data list, the saved input, the step switches, the
    device settings from the environment, the documented refusals and the setters.
"""

import contextlib
import hashlib
import io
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
                # The test cases have no label, and the default transform asks for one (checked at the end), so the test section loads images only.
                extra = dict(transform=LoadImaged("image")) if section == "test" else {}
                ds = Local(root_dir=root, task=task, section=section, download=download and i == 0, **extra, **kw)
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
    if n_test and p.int(0, 7) == 0:  # a known finding, so only some inputs ask for it
        with harness.rejects(RuntimeError, strict=True) as r:
            Local(root_dir=root, task=task, section="test", download=False, **kw)[0]
        check(r.ok, "DecathlonDataset(section='test') with its default transform cannot load a test case", "decathlon: test section with the default transform",
              "the image of the first test case", "RuntimeError: the key `label` is missing",
              why=WHY + " The default transform loads the keys image and label, and a test case of the Decathlon has no label.")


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


def _stand_in_modules(stand_ins):
    """Put stand-in modules into ``sys.modules`` (parents included) and return what was there before."""
    names = set()
    for name in stand_ins:
        parts = name.split(".")
        names.update(".".join(parts[:k]) for k in range(1, len(parts) + 1))
    kept = {name: sys.modules.get(name) for name in names}
    for name in sorted(names):
        module = types.ModuleType(name)
        module.__file__, module.__path__, module.__version__ = "stand-in", ["stand-in"], "2.5"
        module.__dict__.update(stand_ins.get(name, {}))
        sys.modules[name] = module
    return kept


def _same_weights(a, b):
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def mode_nnunet_bundle(p, seed, work):
    """Checkpoints move between the nnU-Net layout and the MONAI bundle layout. Stand-ins replace nnunetv2."""
    why = ("These functions carry trained nnU-Net weights into a MONAI bundle and back. A wrong epoch, fold or weight tensor gives a model that "
           "predicts with other weights than the ones that were trained.")
    from monai.apps.nnunet import nnunet_bundle as nb

    gen = torch.Generator().manual_seed(seed)
    calls = {}

    class Plans:
        def __init__(self, plans):
            self.plans = plans

        def get_configuration(self, name):
            return types.SimpleNamespace(name=name, **self.plans["configurations"][name])

        def get_label_manager(self, dataset_json):
            return types.SimpleNamespace(num_segmentation_heads=len(dataset_json["labels"]))

    class Trainer:
        @staticmethod
        def build_network_architecture(class_name, init_kwargs, req_import, n_in, n_out, enable_deep_supervision=True):
            calls["build"] = (class_name, dict(init_kwargs), list(req_import), n_in, n_out, enable_deep_supervision)
            return torch.nn.Conv3d(n_in, n_out, 1)

    class PlansTrainer:
        @staticmethod
        def build_network_architecture(plans_manager, configuration_manager, n_in, n_out, enable_deep_supervision=True):
            calls["build"] = (configuration_manager.network_arch_class_name, dict(configuration_manager.network_arch_init_kwargs),
                              list(configuration_manager.network_arch_init_kwargs_req_import), n_in, n_out, enable_deep_supervision)
            return torch.nn.Conv3d(n_in, n_out, 1)

    class Predictor:
        def __init__(self, **kw):
            calls["predictor"] = kw

        def predict_from_list_of_npy_arrays(self, images, segs, properties, **kw):
            calls["predict"] = (np.array(images), segs, properties, kw)
            return [np.full(images.shape[1:], 2, dtype=np.int64)]

    def from_plans(class_name, init_kwargs, req_import, n_in, n_out, allow_init=False, deep_supervision=False):
        calls["plans_net"] = (class_name, dict(init_kwargs), list(req_import), n_in, n_out, allow_init, deep_supervision)
        return torch.nn.Conv3d(n_in, n_out, 1)

    def trainer_from_args(dataset, configuration, fold, trainer_name, plans, device=None):
        calls["trainer"] = (dataset, configuration, fold, trainer_name, plans, device)
        network = types.SimpleNamespace(_orig_mod=torch.nn.Conv3d(2, 3, 1))
        return types.SimpleNamespace(network=network, disable_checkpointing=False, on_train_start=lambda: calls.__setitem__("started", True))

    def load_json(path):
        with open(path) as f:
            return json.load(f)

    trainers = {"nnUNetTrainer": Trainer, "nnUNetTrainer_5epochs": PlansTrainer}
    stand_ins = {
        "batchgenerators.utilities.file_and_folder_operations": dict(join=os.path.join, load_json=load_json),
        "odict": dict(odict=dict),
        "nnunetv2.run.run_training": dict(get_trainer_from_args=trainer_from_args, maybe_load_checkpoint=lambda t, c, v: calls.__setitem__("resume", (c, v))),
        "nnunetv2.utilities.plans_handling.plans_handler": dict(PlansManager=Plans),
        "nnunetv2.utilities.find_class_by_name": dict(recursive_find_python_class=lambda folder, name, module: trainers.get(name)),
        "nnunetv2.utilities.label_handling.label_handling": dict(determine_num_input_channels=lambda pm, cm, dj: len(dj["channel_names"])),
        "nnunetv2.utilities.get_network_from_plans": dict(get_network_from_plans=from_plans),
        "nnunetv2.utilities.dataset_name_id_conversion": dict(maybe_convert_to_dataset_name=lambda number: f"Dataset{int(number):03d}_Demo"),
        "nnunetv2.inference.predict_from_raw_data": dict(nnUNetPredictor=Predictor),
        "nnunetv2.training.logging.nnunet_logger": dict(nnUNetLogger=lambda: types.SimpleNamespace(get_checkpoint=lambda: {"mean_fg_dice": [0.5]})),
    }
    kept_modules = _stand_in_modules(stand_ins)
    kept_env = dict(os.environ)
    kept_helpers = nb.join, nb.load_json
    nb.join, nb.load_json = os.path.join, load_json
    try:
        part = p.pick(["to_bundle", "to_nnunet", "plans", "trainer", "wrapper"])
        harness.feature("nnunet bundle", part)
        number, fold = p.int(1, 999), p.int(0, 4)
        n_in, n_out = p.int(1, 3), p.int(2, 4)
        trainer = p.pick(["nnUNetTrainer", "nnUNetTrainer_5epochs"])
        plans_name = p.pick(["nnUNetPlans", "nnUNetResEncUNetMPlans"])
        configuration = p.pick(["3d_fullres", "2d", "3d_lowres"])
        config = {"dataset_name_or_id": p.pick([number, str(number)])}
        named = dict(trainer=p.bool(), plans=p.bool(), configuration=p.bool())
        if named["trainer"]:
            config["nnunet_trainer"] = trainer
        if named["plans"]:
            config["nnunet_plans"] = plans_name
        used_trainer = trainer if named["trainer"] else "nnUNetTrainer"
        used_plans = plans_name if named["plans"] else "nnUNetPlans"
        results, pre, bundle = (os.path.join(work, x) for x in ("results", "pre", "bundle"))
        os.environ.update(nnUNet_results=results, nnUNet_preprocessed=pre)
        dataset = f"Dataset{number:03d}_Demo"
        arch = {"network_arch_class_name": "torch.nn.Conv3d", "network_arch_init_kwargs": {"norm_op": "torch.nn.InstanceNorm3d", "kernel_size": 1},
                "network_arch_init_kwargs_req_import": ["norm_op"]}
        plans = {"plans_name": used_plans, "configurations": {c: dict(arch) for c in ("3d_fullres", "2d", "3d_lowres")}}
        dataset_json = {"channel_names": {str(c): f"m{c}" for c in range(n_in)}, "labels": {"background": 0, **{f"c{k}": k for k in range(1, n_out)}}}

        def weights():
            return {"weight": torch.randn(n_out, n_in, 1, 1, 1, generator=gen), "bias": torch.randn(n_out, generator=gen)}

        def write_json(path, value):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(value, f)

        harness.note("settings", dict(part=part, config=config, fold=fold, channels=n_in, classes=n_out))
        if part == "to_bundle":
            if named["configuration"]:
                config["nnunet_configuration"] = configuration
            used_configuration = configuration if named["configuration"] else "3d_fullres"
            folder = os.path.join(results, dataset, f"{used_trainer}__{used_plans}__{used_configuration}")
            os.makedirs(os.path.join(folder, f"fold_{fold}"))
            final, best = weights(), weights()
            init_args = {"configuration": used_configuration, "fold": fold}
            for name, w in (("final", final), ("best", best)):
                torch.save({"network_weights": w, "init_args": init_args, "trainer_name": used_trainer, "inference_allowed_mirroring_axes": (0, 1, 2),
                            "optimizer_state": {"lr": 0.01}, "current_epoch": 7}, os.path.join(folder, f"fold_{fold}", f"checkpoint_{name}.pth"))
            write_json(os.path.join(folder, "plans.json"), plans)
            write_json(os.path.join(folder, "dataset.json"), dataset_json)
            os.makedirs(os.path.join(bundle, "models"))
            own_plans = p.bool()
            if own_plans:
                write_json(os.path.join(bundle, "models", "plans.json"), {"kept": True})
            harness.code(f"convert_nnunet_to_monai_bundle({config!r}, 'bundle', fold={fold})", imports=["from monai.apps.nnunet.nnunet_bundle import convert_nnunet_to_monai_bundle"])
            nb.convert_nnunet_to_monai_bundle(config, bundle, fold)
            shared = torch.load(os.path.join(bundle, "models", "nnunet_checkpoint.pth"), weights_only=True)
            want = {"inference_allowed_mirroring_axes": (0, 1, 2), "init_args": init_args, "trainer_name": used_trainer}
            check({k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in shared.items()} == want,
                  "convert_nnunet_to_monai_bundle writes other shared settings than the final nnU-Net checkpoint holds", "nnunet bundle: shared checkpoint", want, shared, why)
            for name, w in (("model.pt", final), ("best_model.pt", best)):
                got = torch.load(os.path.join(bundle, "models", f"fold_{fold}", name), weights_only=True)
                check(list(got) == ["network_weights"] and _same_weights(got["network_weights"], w),
                      f"convert_nnunet_to_monai_bundle writes other weights to {name} than the nnU-Net checkpoint holds", "nnunet bundle: weights to bundle",
                      {k: v.flatten()[:3].tolist() for k, v in w.items()}, {k: v.flatten()[:3].tolist() for k, v in got.get("network_weights", {}).items()}, why)
            check(load_json(os.path.join(bundle, "models", "plans.json")) == ({"kept": True} if own_plans else plans),
                  "convert_nnunet_to_monai_bundle does not keep the bundle's own plans.json, or copies another file", "nnunet bundle: plans file",
                  "kept" if own_plans else "copied", load_json(os.path.join(bundle, "models", "plans.json")), why)
            check(load_json(os.path.join(bundle, "models", "dataset.json")) == dataset_json, "convert_nnunet_to_monai_bundle copies another dataset.json",
                  "nnunet bundle: dataset file", dataset_json, load_json(os.path.join(bundle, "models", "dataset.json")), why)
        elif part == "to_nnunet":
            models = os.path.join(bundle, "models")
            os.makedirs(os.path.join(models, f"fold_{fold}"))
            epochs = sorted({p.int(1, 1200) for _ in range(p.int(1, 4))})
            metrics = sorted({p.int(0, 9999) for _ in range(p.int(1, 4))})
            by_epoch = {e: weights() for e in epochs}
            by_metric = {m: weights() for m in metrics}
            for e, w in by_epoch.items():
                torch.save({"network_weights": w, "optimizer_state": {"epoch": e}}, os.path.join(models, f"fold_{fold}", f"checkpoint_epoch={e}.pt"))
            for m, w in by_metric.items():
                torch.save({"network_weights": w, "optimizer_state": {"metric": m}}, os.path.join(models, f"fold_{fold}", f"checkpoint_key_metric={m / 10000:.4f}.pt"))
            torch.save({"init_args": {"configuration": "3d_fullres"}, "trainer_name": used_trainer, "inference_allowed_mirroring_axes": (0, 1)},
                       os.path.join(models, "nnunet_checkpoint.pth"))
            write_json(os.path.join(models, "plans.json"), plans)
            write_json(os.path.join(models, "dataset.json"), dataset_json)
            write_json(os.path.join(pre, dataset, "dataset_fingerprint.json"), {"spacings": [[1, 1, 1]]})
            harness.note("checkpoints", dict(epochs=epochs, key_metrics=[m / 10000 for m in metrics]))
            harness.code(f"convert_monai_bundle_to_nnunet({config!r}, 'bundle', fold={fold})", imports=["from monai.apps.nnunet.nnunet_bundle import convert_monai_bundle_to_nnunet"])
            nb.convert_monai_bundle_to_nnunet(config, bundle, fold)
            folder = os.path.join(results, dataset, f"{used_trainer}__{used_plans}__3d_fullres")
            final = torch.load(os.path.join(folder, f"fold_{fold}", "checkpoint_final.pth"), weights_only=True)
            best = torch.load(os.path.join(folder, f"fold_{fold}", "checkpoint_best.pth"), weights_only=True)
            check(_same_weights(final["network_weights"], by_epoch[epochs[-1]]) and final["optimizer_state"] == {"epoch": epochs[-1]} and final["current_epoch"] == epochs[-1],
                  "convert_monai_bundle_to_nnunet does not write the checkpoint of the last epoch as checkpoint_final", "nnunet bundle: last epoch", epochs[-1],
                  dict(optimizer_state=final["optimizer_state"], current_epoch=final["current_epoch"]), why)
            check(_same_weights(best["network_weights"], by_metric[metrics[-1]]) and best["optimizer_state"] == {"metric": metrics[-1]},
                  "convert_monai_bundle_to_nnunet does not write the checkpoint with the best key metric as checkpoint_best", "nnunet bundle: best metric",
                  metrics[-1] / 10000, best["optimizer_state"], why)
            check(final["trainer_name"] == used_trainer and final["logging"] == {"mean_fg_dice": [0.5]} and final["_best_ema"] == 0 and final["grad_scaler_state"] is None,
                  "convert_monai_bundle_to_nnunet writes other training state than documented", "nnunet bundle: training state", used_trainer,
                  {k: final.get(k) for k in ("trainer_name", "logging", "_best_ema", "grad_scaler_state")}, why)
            have = sorted(f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)))
            check(have == ["dataset.json", "dataset_fingerprint.json", "nnunet_checkpoint.pth", "plans.json"], "convert_monai_bundle_to_nnunet does not copy the four model files",
                  "nnunet bundle: files to nnunet", ["dataset.json", "dataset_fingerprint.json", "nnunet_checkpoint.pth", "plans.json"], have, why)
            # the way back gives the bundle the same weights again
            back = os.path.join(work, "back")
            os.makedirs(os.path.join(back, "models"))
            nb.convert_nnunet_to_monai_bundle(config, back, fold)
            got = torch.load(os.path.join(back, "models", f"fold_{fold}", "model.pt"), weights_only=True)["network_weights"]
            check(_same_weights(got, by_epoch[epochs[-1]]), "a bundle converted to nnU-Net and back holds other weights", "nnunet bundle: round trip",
                  {k: v.flatten()[:3].tolist() for k, v in by_epoch[epochs[-1]].items()}, {k: v.flatten()[:3].tolist() for k, v in got.items()}, why)
        elif part == "plans":
            plans_file, dataset_file = os.path.join(work, "plans.json"), os.path.join(work, "dataset.json")
            write_json(plans_file, plans)
            write_json(dataset_file, dataset_json)
            with_weights, key = p.bool(), p.pick(["model", "network_weights"])
            saved = weights()
            ckpt = None
            if with_weights:
                ckpt = os.path.join(work, "model.pt")
                torch.save({key: saved}, ckpt)
            harness.code(f"get_network_from_nnunet_plans('plans.json', 'dataset.json', {configuration!r}, model_ckpt={'model.pt' if ckpt else None!r}, model_key_in_ckpt={key!r})",
                         imports=["from monai.apps.nnunet.nnunet_bundle import get_network_from_nnunet_plans"])
            network = nb.get_network_from_nnunet_plans(plans_file, dataset_file, configuration, model_ckpt=ckpt, model_key_in_ckpt=key)
            want = ("torch.nn.Conv3d", arch["network_arch_init_kwargs"], ["norm_op"], n_in, n_out, True, True)
            check(calls.get("plans_net") == want, "get_network_from_nnunet_plans builds the network with other settings than the plans and the data set give",
                  "nnunet bundle: network from plans", want, calls.get("plans_net"), why)
            if with_weights:
                check(_same_weights(dict(network.state_dict()), saved), "get_network_from_nnunet_plans does not load the weights of the given checkpoint",
                      "nnunet bundle: plans weights", "the saved weights", "other weights", why)
        elif part == "trainer":
            fold_form = p.pick([fold, str(fold), "all", "x"])
            resume, validate, no_ckpt, pretrained = p.int(0, 3) == 0, p.int(0, 3) == 0, p.bool(), p.bool()
            saved = {"weight": torch.randn(3, 2, 1, 1, 1, generator=gen), "bias": torch.randn(3, generator=gen)}
            ckpt = None
            if pretrained:
                ckpt = os.path.join(work, "pre.pt")
                torch.save({p.pick(["network_weights", "other"]): saved}, ckpt)
            holds = bool(ckpt) and "network_weights" in torch.load(ckpt, weights_only=True)
            harness.note("trainer settings", dict(fold=fold_form, continue_training=resume, only_run_validation=validate, disable_checkpointing=no_ckpt, pretrained=holds))
            harness.code(f"get_nnunet_trainer({config['dataset_name_or_id']!r}, {configuration!r}, {fold_form!r}, trainer_class_name={trainer!r}, plans_identifier={plans_name!r}, "
                         f"continue_training={resume}, only_run_validation={validate}, disable_checkpointing={no_ckpt}, device='cpu')",
                         imports=["from monai.apps.nnunet.nnunet_bundle import get_nnunet_trainer"])
            refused = fold_form == "x" or (resume and validate)
            with harness.rejects(ValueError, AssertionError, strict=False), contextlib.redirect_stdout(io.StringIO()):
                made = nb.get_nnunet_trainer(config["dataset_name_or_id"], configuration, fold_form, trainer_class_name=trainer, plans_identifier=plans_name, continue_training=resume,
                                             only_run_validation=validate, disable_checkpointing=no_ckpt, device="cpu", pretrained_model=ckpt)
                check(not refused, "get_nnunet_trainer accepts a fold that is no number, or both resume flags at once", "nnunet bundle: trainer refusals", "an error", "a trainer", why)
                want = (str(config["dataset_name_or_id"]), configuration, "all" if fold_form == "all" else fold, trainer, plans_name, torch.device("cpu"))
                check(calls.get("trainer") == want, "get_nnunet_trainer asks nnU-Net for another trainer than its arguments name", "nnunet bundle: trainer arguments", want, calls.get("trainer"), why)
                check(calls.get("resume") == (resume, validate) and calls.get("started") and made.disable_checkpointing == no_ckpt,
                      "get_nnunet_trainer does not pass the resume flags on, does not start the trainer, or loses disable_checkpointing", "nnunet bundle: trainer state",
                      dict(resume=(resume, validate), started=True, disable_checkpointing=no_ckpt),
                      dict(resume=calls.get("resume"), started=calls.get("started"), disable_checkpointing=made.disable_checkpointing), why)
                loaded = _same_weights(dict(made.network._orig_mod.state_dict()), saved)
                check(loaded == holds, "get_nnunet_trainer does not load exactly a pretrained file that holds network_weights", "nnunet bundle: pretrained weights", holds, loaded, why)
                return
            check(refused, "get_nnunet_trainer refuses valid arguments", "nnunet bundle: trainer accepts", "a trainer", "an error", why)
        else:
            models = os.path.join(bundle, "models")
            os.makedirs(os.path.join(models, f"fold_{fold}"))
            write_json(os.path.join(models, "plans.json"), plans)
            write_json(os.path.join(models, "dataset.json"), dataset_json)
            mirror = p.pick([None, (0,), (0, 1, 2)])
            shared = {"init_args": {"configuration": configuration}, "trainer_name": trainer}
            if mirror is not None:
                shared["inference_allowed_mirroring_axes"] = mirror
            torch.save(shared, os.path.join(models, "nnunet_checkpoint.pth"))
            layout = p.pick(["nested", "plain", "none"])
            saved = weights()
            if layout != "none":
                torch.save({"network_weights": saved} if layout == "nested" else saved, os.path.join(models, f"fold_{fold}", "model.pt"))
            harness.note("wrapper settings", dict(configuration=configuration, trainer=trainer, mirroring=mirror, model_file=layout))
            harness.code(f"wrapper = get_nnunet_monai_predictor('bundle/models/fold_{fold}')", imports=["from monai.apps.nnunet.nnunet_bundle import get_nnunet_monai_predictor"])
            wrapper = nb.get_nnunet_monai_predictor(os.path.join(models, f"fold_{fold}"))
            pr = wrapper.predictor
            want = ("torch.nn.Conv3d", arch["network_arch_init_kwargs"], ["norm_op"], n_in, n_out, False)
            check(calls.get("build") == want, "ModelnnUNetWrapper builds the network with other settings than the plans give, or with deep supervision", "nnunet bundle: wrapper network",
                  want, calls.get("build"), why)
            got_mirror = None if pr.allowed_mirroring_axes is None else tuple(pr.allowed_mirroring_axes)
            check(got_mirror == mirror and pr.trainer_name == trainer and pr.configuration_manager.name == configuration and pr.dataset_json == dataset_json
                  and pr.label_manager.num_segmentation_heads == n_out, "ModelnnUNetWrapper gives the predictor other settings than the bundle files hold", "nnunet bundle: wrapper settings",
                  dict(mirroring=mirror, trainer=trainer, configuration=configuration), dict(mirroring=got_mirror, trainer=pr.trainer_name, configuration=pr.configuration_manager.name), why)
            want_n = 0 if layout == "none" else 1
            check(len(pr.list_of_parameters) == want_n and (want_n == 0 or _same_weights(pr.list_of_parameters[0], saved)),
                  "ModelnnUNetWrapper does not hand the weights of model.pt to the predictor", "nnunet bundle: wrapper weights", want_n, len(pr.list_of_parameters), why)
            check(calls["predictor"].get("use_mirroring") is False and calls["predictor"].get("tile_step_size") == 0.5, "get_nnunet_monai_predictor builds the predictor with other options",
                  "nnunet bundle: predictor options", dict(use_mirroring=False, tile_step_size=0.5), calls["predictor"], why)
            size = [p.int(2, 5) for _ in range(3)]
            image = torch.randn(1, n_in, *size, generator=gen)
            form = p.pick(["pixdim", "affine", "bare", "tensor"])
            steps = [p.int(1, 40) / 8 * p.pick([1, -1]) for _ in range(3)]
            if form == "tensor":
                with harness.rejects(TypeError):
                    wrapper(image)
                return
            x = MetaTensor(image)
            if form == "pixdim":
                x.meta = {"pixdim": torch.tensor([[1.0] + [abs(s) for s in steps] + [0.0] * 4])}
                x.meta.pop("affine", None)
            elif form == "affine":
                x.meta = {"affine": torch.diag(torch.tensor(steps + [1.0], dtype=torch.float64))}
            else:
                x.meta = {}
            harness.note("input", dict(spacing_from=form, steps=steps, size=size))
            out = wrapper(x)
            want_spacing = [1.0, 1.0, 1.0] if form == "bare" else [abs(s) for s in steps]
            images, segs, properties, options = calls["predict"]
            check(np.allclose(properties["spacing"], want_spacing) and len(properties["spacing"]) == 3, "ModelnnUNetWrapper gives the predictor another voxel spacing than the image holds",
                  "nnunet bundle: spacing", want_spacing, properties["spacing"], why)
            check(np.array_equal(images, image[0].numpy()) and segs is None and options.get("save_probabilities") is False,
                  "ModelnnUNetWrapper gives the predictor other voxels than the first image of the batch", "nnunet bundle: predictor input", list(image[0].shape), list(images.shape), why)
            check(isinstance(out, MetaTensor) and tuple(out.shape) == (1, 1, *size) and bool((out == 2).all()),
                  "ModelnnUNetWrapper does not return the prediction with a batch and a channel axis", "nnunet bundle: output", [1, 1, *size], list(out.shape), why)
    finally:
        nb.join, nb.load_json = kept_helpers
        for name_, old in kept_modules.items():
            sys.modules.pop(name_, None) if old is None else sys.modules.__setitem__(name_, old)
        os.environ.clear()
        os.environ.update(kept_env)


def mode_nnunet_steps(p, seed, work):
    """The steps of ``nnUNetV2Runner`` with stand-ins for nnunetv2 and for the training program. Nothing is trained."""
    why = "The runner drives a whole nnU-Net study. A step that passes on another data set, fold, device or folder trains or predicts something else than was asked for."
    from monai.apps.nnunet import nnunetv2_runner as runner_module

    calls = []

    def record(name):
        return lambda *args, **kwargs: calls.append((name, args, kwargs))

    class Predictor:
        def __init__(self, **kw):
            calls.append(("predictor", (), kw))

        def initialize_from_trained_model_folder(self, **kw):
            calls.append(("initialize", (), kw))

        def predict_from_files(self, **kw):
            calls.append(("predict", (), kw))

    def models_dict(trainers, configs, plans):
        return [{"plans": pl, "configuration": c, "trainer": t} for c in configs for t in trainers for pl in plans]

    stand_ins = {
        "nnunetv2.configuration": dict(default_num_processes=3),
        "nnunetv2.utilities.dataset_name_id_conversion": dict(maybe_convert_to_dataset_name=lambda number: f"Dataset{int(number):03d}_Demo"),
        "nnunetv2.utilities.file_path_utilities": dict(get_output_folder=lambda number, trainer, plans, config: f"models/{number}/{trainer}__{plans}__{config}"),
        "nnunetv2.training.dataloading.utils": dict(unpack_dataset=record("unpack")),
        "nnunetv2.experiment_planning.plan_and_preprocess_api": dict(extract_fingerprints=record("fingerprints"), plan_experiments=record("plan"), preprocess=record("preprocess")),
        "nnunetv2.dataset_conversion.convert_MSD_dataset": dict(convert_msd_dataset=record("msd")),
        "nnunetv2.evaluation.find_best_configuration": dict(dumb_trainer_config_plans_to_trained_models_dict=models_dict, find_best_configuration=record("best")),
        "nnunetv2.inference.predict_from_raw_data": dict(nnUNetPredictor=Predictor),
        "nnunetv2.ensembling.ensemble": dict(ensemble_folders=record("ensemble")),
        "nnunetv2.postprocessing.remove_connected_components": dict(apply_postprocessing_to_folder=record("postprocess")),
    }
    kept_modules = _stand_in_modules(stand_ins)
    kept_env = dict(os.environ)
    kept_join = runner_module.join
    runner_module.join = os.path.join
    try:
        part = p.pick(["convert", "plan", "train", "best", "predict", "run"])
        harness.feature("nnunet step", part)
        number = p.int(1, 999)
        trainer, npz = p.pick(["nnUNetTrainer", "nnUNetTrainer_5epochs"]), p.bool()
        raw, pre, results = (os.path.join(work, x) for x in ("raw", "pre", "out"))
        data_dir = os.path.join(work, "study")
        os.makedirs(data_dir)
        config = {"modality": p.pick(["CT", "MRI"]), "datalist": os.path.join(work, "datalist.json"), "dataroot": data_dir + (os.sep if p.bool() else ""),
                  "dataset_name_or_id": p.pick([number, str(number)]), "nnunet_raw": raw, "nnunet_preprocessed": pre, "nnunet_results": results}
        runner = nnUNetV2Runner(dict(config), trainer_class_name=trainer, work_dir=os.path.join(work, "run"), export_validation_probabilities=npz)
        name = f"Dataset{number:03d}_Demo"
        harness.note("settings", dict(step=part, dataset_name_or_id=config["dataset_name_or_id"], trainer_class_name=trainer, export_validation_probabilities=npz))
        harness.code(f"runner = nnUNetV2Runner(config, trainer_class_name={trainer!r}, export_validation_probabilities={npz})", imports=["from monai.apps.nnunet import nnUNetV2Runner"])
        if part == "convert":
            rng = np.random.default_rng(seed)
            n_train, n_test = p.int(1, 3), p.int(0, 2)
            test_key = p.pick(["test", "testing"])
            layout = p.pick(["full", "full", "no_training", "taken"])
            shape = tuple(p.int(2, 4) for _ in range(3))
            datalist = {"training": [], test_key: []} if n_test else {"training": []}
            test_labels = n_test > 0 and p.bool()
            for i in range(n_train + n_test):
                nib.save(nib.Nifti1Image(rng.normal(size=shape).astype(np.float32), np.eye(4)), os.path.join(data_dir, f"img{i}.nii.gz"))
                entry = {"image": f"img{i}.nii.gz"}
                if i < n_train or test_labels:
                    nib.save(nib.Nifti1Image(rng.integers(0, 3, size=shape).astype(np.uint8), np.eye(4)), os.path.join(data_dir, f"seg{i}.nii.gz"))
                    entry["label"] = f"seg{i}.nii.gz"
                datalist["training" if i < n_train else test_key].append(entry)
            if layout == "no_training":
                datalist = {"validation": datalist["training"]}
            with open(config["datalist"], "w") as f:
                json.dump(datalist, f)
            if layout == "taken":
                os.makedirs(os.path.join(raw, f"Dataset{number % 1000:03d}_Other"))
            harness.note("data", dict(training=n_train, test=n_test, test_key=test_key, test_labels=test_labels, layout=layout))
            harness.code("runner.convert_dataset()")
            runner.convert_dataset()
            target = os.path.join(raw, f"Dataset{number % 1000:03d}_study")
            listing = {d: sorted(os.listdir(os.path.join(target, d))) for d in sorted(os.listdir(target)) if os.path.isdir(os.path.join(target, d))} if os.path.isdir(target) else None
            if layout == "taken":
                check(listing is None, "convert_dataset writes a second data set under an id that the raw folder already holds", "nnunet steps: id taken", None, listing, why)
                return
            if layout == "no_training":
                check(not listing, "convert_dataset copies data from a data list without the `training` key", "nnunet steps: no training key", {}, listing, why)
                return
            want = {"imagesTr": n_train, "labelsTr": n_train}
            if n_test:
                want["imagesTs"] = n_test
                if test_labels:
                    want["labelsTs"] = n_test
            got = {k: len(v) for k, v in (listing or {}).items()}
            if not n_test and got != want:
                harness.check(False, "convert_dataset stops after the first case when the data list has no test cases, and only logs a warning", check="nnunet steps: no test cases",
                              expected=want, got=got, priority=harness.MID,
                              why=why + " `create_new_data_copy` keeps the new data list under the key None, and the JSON export with sorted keys fails after the first case. "
                                        "`convert_dataset` catches the error, so the data set description promises more training cases than the folder holds.")
            check(got == want, "convert_dataset does not copy every case of the data list into the nnU-Net folders", "nnunet steps: converted files", want, got, why)
            with open(os.path.join(target, "dataset.json")) as f:
                described = json.load(f)
            check(described["numTraining"] == n_train and described["channel_names"] == {"0": config["modality"]}, "convert_dataset describes another data set than it copied",
                  "nnunet steps: description", dict(numTraining=n_train, channel_names={"0": config["modality"]}), described, why)
            check(runner.dataset_name == name, "convert_dataset does not set the name of the data set", "nnunet steps: name", name, runner.dataset_name, why)
            msd_proc = p.pick([-1, 2])
            runner.convert_msd_dataset("Task05", overwrite_id="77", n_proc=msd_proc)
            check(calls[-1] == ("msd", ("Task05", "77", None if msd_proc < 0 else 3), {}), "convert_msd_dataset passes other arguments on than it was given",
                  "nnunet steps: msd conversion", ("Task05", "77", None if msd_proc < 0 else 3), calls[-1][1], why)
        elif part == "plan":
            no_pp, verify, clean, verbose = p.bool(), p.bool(), p.bool(), p.bool()
            npfp, memory = p.pick([8, 2, -1]), p.pick([8, 4.5])
            plans, spacing = p.pick(["nnUNetPlans", "myPlans"]), p.pick([None, [1.0, 1.0, 2.5]])
            configs, n_proc = p.pick([("2d", "3d_fullres", "3d_lowres"), ("2d",)]), p.pick([(8, 8, 8), (1,)])
            harness.code(f"runner.plan_and_process(npfp={npfp}, verify_dataset_integrity={verify}, no_pp={no_pp}, clean={clean}, gpu_memory_target={memory}, "
                         f"overwrite_target_spacing={spacing}, overwrite_plans_name={plans!r}, c={configs}, n_proc={n_proc}, verbose={verbose})")
            runner.plan_and_process(npfp=npfp, verify_dataset_integrity=verify, no_pp=no_pp, clean=clean, gpu_memory_target=memory, overwrite_target_spacing=spacing,
                                    overwrite_plans_name=plans, c=configs, n_proc=n_proc, verbose=verbose)
            want = [("fingerprints", ([number], "DatasetFingerprintExtractor", 3 if npfp < 0 else npfp, verify, clean, verbose), {}),
                    ("plan", ([number], "ExperimentPlanner", memory, "DefaultPreprocessor", spacing, plans), {})]
            if not no_pp:
                want.append(("preprocess", ([number], plans), dict(configurations=configs, num_processes=n_proc, verbose=verbose)))
            check(calls == want, "plan_and_process passes other arguments to the nnU-Net planning functions than it was given, or runs other steps", "nnunet steps: planning", want, calls, why)
        elif part == "train":
            bin_dir, log = os.path.join(work, "bin"), os.path.join(work, "train.log")
            os.makedirs(bin_dir)
            gpus = p.int(1, 3)
            programs = {"nnUNetv2_train": "import json, os, sys\nwith open(os.environ['FUZZ_TRAIN_LOG'], 'a') as f:\n"
                                          "    f.write(json.dumps([sys.argv[1:], os.environ.get('CUDA_VISIBLE_DEVICES')]) + '\\n')\n",
                        "nvidia-smi": f"print('\\n'.join('GPU %d: stand-in' % i for i in range({gpus})))\n"}
            for program, body in programs.items():
                with open(os.path.join(bin_dir, program), "w") as f:
                    f.write(f"#!{sys.executable} -S\n{body}")
                os.chmod(os.path.join(bin_dir, program), 0o755)
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
            os.environ["FUZZ_TRAIN_LOG"] = log
            if p.bool():
                os.environ["CUDA_VISIBLE_DEVICES"] = "5"
            else:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            runner.num_folds = p.int(1, 2)
            configs = p.pick(["2d", ("3d_fullres",), ("2d", "3d_lowres")])
            devices = p.pick([0, 1, (2,), None, (0, 1), [1, 3]])
            options = {}
            if p.bool():
                options["c"] = p.bool()
            for old in ("num_gpus", "tr", "npz"):
                if p.int(0, 5) == 0:
                    options[old] = p.int(1, 2)
            validate = p.int(0, 3) == 0
            harness.note("training", dict(folds=runner.num_folds, configs=configs, gpu_id_for_all=devices, options=options, listed_gpus=gpus, validate=validate,
                                          CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES")))
            harness.code(f"runner.num_folds = {runner.num_folds}", f"runner.validate(configs={configs!r}, **{options!r})" if validate else
                         f"runner.train(configs={configs!r}, gpu_id_for_all={devices!r}, **{options!r})")
            config_list = [configs] if isinstance(configs, str) else list(configs)
            passed = {k: v for k, v in options.items() if k not in ("num_gpus", "tr", "npz")}
            if validate:
                runner.validate(configs=tuple(config_list), **options)
                used = 0
                want = [runner.train_single_model_command(c, fold, used, {"val": True, **passed}) for c in config_list for fold in range(runner.num_folds)]
            else:
                used = tuple(range(gpus)) if devices is None else (devices,) if isinstance(devices, int) else devices
                if len(used) > 1:
                    want = [job for stage in runner.train_parallel_cmd(configs=tuple(config_list), gpu_id_for_all=used, **options) for jobs in stage.values() for job in jobs]
                else:
                    want = [runner.train_single_model_command(c, fold, used, dict(passed)) for c in config_list for fold in range(runner.num_folds)]
                runner.train(configs=configs, gpu_id_for_all=devices, **options)
            want = sorted((cmd[1:], env.get("CUDA_VISIBLE_DEVICES")) for cmd, env in want)
            got = []
            if os.path.exists(log):
                with open(log) as f:
                    got = sorted((args, device) for args, device in map(json.loads, f))
            check(got == want, "the runner starts other training commands, or on other devices, than its command builders give for the same arguments", "nnunet steps: started trainings",
                  want, got, why)
        elif part == "best":
            plans = p.pick(["nnUNetPlans", ("nnUNetPlans", "myPlans")])
            configs = p.pick([("2d", "3d_fullres", "3d_lowres", "3d_cascade_fullres"), "2d", ("2d", "3d_fullres")])
            trainers = p.pick([None, "nnUNetTrainer", ("a", "b")])
            ensembling, procs, overwrite, strict = p.bool(), p.pick([-1, 2]), p.bool(), p.bool()
            folds = p.pick([(0, 1, 2, 3, 4), (0,), [1, 3]])
            harness.code(f"runner.find_best_configuration(plans={plans!r}, configs={configs!r}, trainers={trainers!r}, allow_ensembling={ensembling}, num_processes={procs}, "
                         f"overwrite={overwrite}, folds={folds!r}, strict={strict})")
            runner.find_best_configuration(plans=plans, configs=configs, trainers=trainers, allow_ensembling=ensembling, num_processes=procs, overwrite=overwrite, folds=folds, strict=strict)
            as_tuple = lambda v: (v,) if isinstance(v, str) else tuple(v)  # noqa: E731
            models = models_dict(as_tuple(trainer if trainers is None else trainers), as_tuple(configs), as_tuple(plans))
            want = ("best", (number, models), dict(allow_ensembling=ensembling, num_processes=3 if procs < 0 else procs, overwrite=overwrite, folds=folds, strict=strict))
            check(calls == [want], "find_best_configuration asks nnU-Net to compare other models or folds than it was given", "nnunet steps: best configuration", want, calls, why)
        elif part == "predict":
            if p.bool():
                os.environ["CUDA_VISIBLE_DEVICES"] = "5"
            else:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            before = os.environ.get("CUDA_VISIBLE_DEVICES")
            whole = p.bool()
            gpu = p.pick([0, "0", 1, "2"])
            folds = p.pick([(0, 1, 2, 3, 4), (0,), "all"])
            if not whole:
                step, gaussian, mirroring, on_gpu, verbose = p.pick([0.5, 0.25]), p.bool(), p.bool(), p.bool(), p.bool()
                probabilities, overwrite, parts, part_id = p.bool(), p.bool(), p.int(1, 3), p.int(0, 2)
                pre_procs, export_procs = p.pick([-1, 2]), p.pick([-1, 4])
                harness.code(f"runner.predict('in', 'out', 'model', use_folds={folds!r}, tile_step_size={step}, use_gaussian={gaussian}, use_mirroring={mirroring}, "
                             f"save_probabilities={probabilities}, num_parts={parts}, part_id={part_id}, gpu_id={gpu!r})")
                runner.predict("in", "out", "model", use_folds=folds, tile_step_size=step, use_gaussian=gaussian, use_mirroring=mirroring, perform_everything_on_gpu=on_gpu, verbose=verbose,
                               save_probabilities=probabilities, overwrite=overwrite, checkpoint_name="checkpoint_best.pth", num_parts=parts, part_id=part_id,
                               num_processes_preprocessing=pre_procs, num_processes_segmentation_export=export_procs, gpu_id=gpu)
                want = [("predictor", (), dict(tile_step_size=step, use_gaussian=gaussian, use_mirroring=mirroring, perform_everything_on_device=on_gpu, verbose=verbose)),
                        ("initialize", (), dict(model_training_output_dir="model", use_folds=folds, checkpoint_name="checkpoint_best.pth")),
                        ("predict", (), dict(list_of_lists_or_source_folder="in", output_folder_or_list_of_truncated_output_files="out", save_probabilities=probabilities, overwrite=overwrite,
                                             num_processes_preprocessing=3 if pre_procs < 0 else pre_procs, num_processes_segmentation_export=3 if export_procs < 0 else export_procs,
                                             folder_with_segs_from_prev_stage=None, num_parts=parts, part_id=part_id))]
                check(calls == want, "predict passes other settings to the nnU-Net predictor than it was given", "nnunet steps: predict", want, calls, why)
                want_device = before if before is not None and gpu in (0, "0") else str(gpu)
                check(os.environ.get("CUDA_VISIBLE_DEVICES") == want_device, "predict selects another device than `gpu_id` (an existing CUDA_VISIBLE_DEVICES wins only for device 0)",
                      "nnunet steps: predict device", want_device, os.environ.get("CUDA_VISIBLE_DEVICES"), why)
                return
            chosen = [dict(configuration=c, trainer=trainer, plans_identifier="nnUNetPlans") for c in p.pick([["2d"], ["2d", "3d_fullres"], ["3d_lowres", "3d_cascade_fullres", "2d"]])]
            os.makedirs(os.path.join(results, name))
            with open(os.path.join(results, name, "inference_information.json"), "w") as f:
                json.dump({"best_model_or_ensemble": {"selected_model_or_models": chosen}}, f)
            ensemble, predict = p.bool(), p.bool()
            harness.note("prediction", dict(selected=[c["configuration"] for c in chosen], folds=folds, run_ensemble=ensemble, run_predict=predict, gpu_id=gpu))
            harness.code(f"runner.predict_ensemble_postprocessing(folds={folds!r}, run_ensemble={ensemble}, run_predict={predict}, run_postprocessing=False, gpu_id={gpu!r})")
            runner.predict_ensemble_postprocessing(folds=folds, run_ensemble=ensemble, run_predict=predict, run_postprocessing=False, gpu_id=gpu)
            merged = ensemble and len(chosen) > 1
            base = os.path.join(results, name)
            outputs = [os.path.join(base, f"pred_{c['configuration']}") for c in chosen]
            want = []
            for c, out in zip(chosen, outputs):
                if predict:
                    want += [("initialize", dict(model_training_output_dir=f"models/{number}/{trainer}__nnUNetPlans__{c['configuration']}", use_folds=folds, checkpoint_name="checkpoint_final.pth")),
                             ("predict", (os.path.join(raw, name, "imagesTs"), out, merged))]
            if merged:
                want.append(("ensemble", ((outputs, os.path.join(base, "ensemble_predictions")), dict(save_merged_probabilities=False))))
            got = []
            for kind, args, kw in calls:
                if kind == "initialize":
                    got.append((kind, kw))
                elif kind == "predict":
                    got.append((kind, (kw["list_of_lists_or_source_folder"], kw["output_folder_or_list_of_truncated_output_files"], kw["save_probabilities"])))
                elif kind == "ensemble":
                    got.append((kind, (args, kw)))
            check(got == want, "predict_ensemble_postprocessing does not predict each selected model into its own folder and merge them when there are several",
                  "nnunet steps: ensemble prediction", want, got, why)
        else:
            flags = dict(run_convert_dataset=p.bool(), run_plan_and_process=p.bool(), run_train=False, run_find_best_configuration=p.bool(), run_predict_ensemble_postprocessing=False)
            with open(config["datalist"], "w") as f:
                json.dump({"validation": []}, f)
            harness.code(f"runner.run(**{flags!r})")
            runner.run(**flags)
            want = (["fingerprints", "plan", "preprocess"] if flags["run_plan_and_process"] else []) + (["best"] if flags["run_find_best_configuration"] else [])
            check([c[0] for c in calls] == want, "run does not run exactly the chosen steps in order", "nnunet steps: run", want, [c[0] for c in calls], why)
            check(("datalist" not in runner.input_info) == flags["run_convert_dataset"], "run does not start the data set conversion exactly when asked", "nnunet steps: run conversion",
                  flags["run_convert_dataset"], "datalist" not in runner.input_info, why)
    finally:
        runner_module.join = kept_join
        for name_, old in kept_modules.items():
            sys.modules.pop(name_, None) if old is None else sys.modules.__setitem__(name_, old)
        os.environ.clear()
        os.environ.update(kept_env)


def mode_auto_runner(p, seed, work):
    """``AutoRunner`` reads its input, assigns the cross validation folds and keeps the settings. No step is run."""
    import json

    import yaml

    from monai.apps.auto3dseg import AutoRunner

    why = ("AutoRunner drives a whole Auto3DSeg study from these settings. A wrong fold assignment validates a model on cases it trained on, and a lost setting "
           "runs another study than the user asked for.")
    count = p.pick([6, 5, 7, 8, 9, 10, 3, 0])
    fold_kind = p.pick(["none", "none", "all", "some", "gap", "validation list", "no training key"])
    training = [{"image": f"image_{k}.nii.gz", "label": f"label_{k}.nii.gz"} for k in range(count)]
    datalist = {"training": training}
    folds_in = p.int(1, 4)
    if fold_kind in ("all", "some", "gap") and count:
        for k, item in enumerate(training):
            if fold_kind == "some" and k and p.bool():
                continue
            item["fold"] = p.pick([k % folds_in, str(k % folds_in), float(k % folds_in)])
        if fold_kind == "gap":
            training[-1]["fold"] = folds_in + 1 + p.int(0, 2)
    elif fold_kind == "validation list":
        shared = p.int(0, min(count, 2))
        datalist["validation"] = [dict(training[k]) for k in range(shared)] + [{"image": f"val_{k}.nii.gz", "label": f"val_label_{k}.nii.gz"} for k in range(p.int(0, 3))]
    elif fold_kind == "no training key":
        datalist = {"testing": training}
    source = os.path.join(work, "source")
    os.makedirs(source)
    list_path = os.path.join(source, "datalist.json")
    with open(list_path, "w") as handle:
        json.dump(datalist, handle)
    run_dir = os.path.join(work, "study")
    config = {"dataroot": source, "datalist": list_path, "modality": p.pick(["CT", "MRI"])}
    asked_folds = p.pick([None] * 7 + [1, 2, 3, 0])
    if asked_folds is not None:
        config["num_fold"] = asked_folds
    flags = {name: p.bool() for name in ["analyze", "algo_gen", "train", "ensemble", "not_use_cache", "allow_skip"] if p.int(0, 4) == 0}
    config.update(flags)
    extras = {}
    if p.int(0, 3) == 0:
        extras["algos"] = p.pick([["segresnet"], ["dints", "swinunetr"], "segresnet2d"])
    if p.int(0, 4) == 0:
        extras["sigmoid"] = p.bool()
    backend = p.pick(["nni"] * 8 + ["NNI", "optuna"])
    if backend != "nni":
        extras["hpo_backend"] = backend
    config.update(extras)
    problem = p.pick(["none"] * 9 + ["missing key", "missing list file", "not a config"])
    if problem == "missing key":
        del config[p.pick(["dataroot", "datalist", "modality"])]
    elif problem == "missing list file":
        config["datalist"] = os.path.join(source, "absent.json")
    given_as = p.pick(["dict", "file", "default file"])
    in_config_dir = p.bool()
    if in_config_dir:
        config["work_dir"] = os.path.join(work, "from_config")
    final_dir = config.get("work_dir", run_dir)
    if problem == "not a config":
        given = p.pick([os.path.join(work, "absent.yaml"), 5])
    elif given_as == "dict":
        given = dict(config)
    else:
        os.makedirs(run_dir, exist_ok=True)
        given = os.path.join(run_dir, "input.yaml") if given_as == "default file" else os.path.join(work, "my_input.yaml")
        with open(given, "w") as handle:
            yaml.safe_dump(config, handle)
        if given_as == "default file":
            given = None
    seeded_cache = given_as != "dict" and problem == "none" and not in_config_dir and p.bool()
    if seeded_cache:  # only the analysis part of the cache; the other parts would load saved algorithm objects
        stats = os.path.join(run_dir, "datastats.yaml")
        with_stats = p.bool()
        if with_stats:
            with open(stats, "w") as handle:
                handle.write("stats: 1\n")
        with open(os.path.join(run_dir, "cache.yaml"), "w") as handle:
            yaml.safe_dump({"analyze": True, "datastats": stats}, handle)
    env_devices = p.pick([None, None, "0", "0,1,3"])
    env_nodes = p.pick([None, "2"])
    arg_analyze = p.pick([None, True, False])
    harness.note("auto runner", dict(datalist=datalist, config={k: v for k, v in config.items() if k not in ("dataroot", "datalist", "work_dir")}, given_as=given_as, problem=problem,
                                     work_dir_in_config=in_config_dir, cache=seeded_cache, CUDA_VISIBLE_DEVICES=env_devices, NUM_NODES=env_nodes, analyze=arg_analyze))
    harness.code("# datalist.json holds the data list of the note; input holds dataroot, datalist, modality and the other settings of the note",
                 f"runner = AutoRunner(work_dir='study', input=input, analyze={arg_analyze})", "runner.num_fold, json.load(open(runner.datalist_filename))",
                 imports=["from monai.apps.auto3dseg import AutoRunner", "import json"])
    names = ["CUDA_VISIBLE_DEVICES", "NUM_NODES", "MN_START_METHOD", "CMD_PREFIX"]
    saved = {name: os.environ.pop(name, None) for name in names}
    if env_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = env_devices
    if env_nodes is not None:
        os.environ["NUM_NODES"] = env_nodes
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with harness.rejects(ValueError, NotImplementedError) as r:
                runner = AutoRunner(work_dir=run_dir, input=given, analyze=arg_analyze)
    finally:
        for name in names:
            os.environ.pop(name, None)
            if saved[name] is not None:
                os.environ[name] = saved[name]
    # the result that the documentation promises
    folds = [int(d["fold"]) for d in datalist.get("training", []) if "fold" in d]
    refuse = None
    if problem != "none":
        refuse = problem
    elif "training" not in datalist:
        refuse = "no training key"
    elif folds:
        max_fold = max(folds) + 1
        if len(set(folds)) != max_fold:
            refuse = "folds with a gap"
    elif datalist.get("validation"):
        max_fold = 1
    else:
        max_fold = asked_folds if asked_folds is not None else 5
        if not 2 <= max_fold <= count:
            refuse = "fold count out of range"
    if refuse is None:
        num_fold = asked_folds if asked_folds is not None else max_fold
        if num_fold <= 0 or num_fold > max_fold:
            refuse = "asked fold count out of range"
        elif backend.lower() != "nni":
            refuse = "other HPO backend"
    if refuse is not None:
        check(not r.ok, f"AutoRunner accepts an input that it documents as refused ({refuse})", "auto runner: refusals", refuse, "accepted")
        return
    check(r.ok, "AutoRunner refuses a valid input", "auto runner: accepts", "accepted", str(r.error))
    check((runner.max_fold, runner.num_fold) == (max_fold, num_fold), "AutoRunner takes another number of folds than the data list and the input give", "auto runner: fold count",
          (max_fold, num_fold), (runner.max_fold, runner.num_fold), why)
    check(runner.work_dir == os.path.abspath(final_dir) and runner.datalist_filename == os.path.join(os.path.abspath(final_dir), "datalist.json"),
          "AutoRunner works in another folder than the input names (work_dir in the input wins over the argument)", "auto runner: work folder", final_dir, runner.work_dir, why)
    with open(runner.datalist_filename) as handle:
        used = json.load(handle)
    with open(list_path) as handle:
        check(json.load(handle) == datalist, "AutoRunner changes the data list of the user; it promises to work on a copy", "auto runner: source list untouched", "unchanged", "changed", why)
    got_folds = [d.get("fold") for d in used["training"]]
    if folds:
        check(used == datalist, "AutoRunner changes a data list that already has folds", "auto runner: given folds stay", datalist["training"], used["training"], why)
    elif datalist.get("validation"):
        val_labels = {d["label"] for d in datalist["validation"]}
        want = {d["label"]: 0 if d["label"] in val_labels else 1 for d in training}
        want.update({label: 0 for label in val_labels})
        got = {d["label"]: d.get("fold") for d in used["training"]}
        check(got == want and len(used["training"]) == len(want), "With a validation list, AutoRunner does not put exactly the validation cases in fold 0 and the other cases in fold 1",
              "auto runner: validation list becomes fold 0", want, got, why)
    else:
        sizes = [got_folds.count(k) for k in range(max_fold)]
        check(sorted(set(got_folds)) == list(range(max_fold)) and max(sizes) - min(sizes) <= 1 and [d["label"] for d in used["training"]] == [d["label"] for d in training],
              "The folds that AutoRunner generates do not split the cases evenly into the asked number of folds", "auto runner: generated folds", f"{max_fold} folds of equal size", got_folds,
              why)
    with open(os.path.join(runner.work_dir, "input.yaml")) as handle:
        saved_input = yaml.safe_load(handle)
    want_input = dict(config, datalist=runner.datalist_filename)
    check(saved_input == want_input, "The input that AutoRunner saves for a later run differs from the given input (apart from the data list path)", "auto runner: saved input", want_input,
          saved_input, why)
    cache_analyze = bool(seeded_cache and with_stats and not flags.get("not_use_cache", False)) if seeded_cache else False
    if seeded_cache and "not_use_cache" in flags:
        cache_analyze = False  # the flag from the input is read after the cache; skip the claim for this mix
        want_flags = None
    else:
        want_flags = dict(analyze=(not cache_analyze) if arg_analyze is None else arg_analyze, algo_gen=True, train=None, ensemble=True, not_use_cache=False, allow_skip=True)
        want_flags.update(flags)
        got_flags = {name: getattr(runner, name) for name in want_flags}
        check(got_flags == want_flags, "AutoRunner holds other step switches than the input, the arguments and the cache give", "auto runner: step switches", want_flags, got_flags, why)
    devices = {"CUDA_VISIBLE_DEVICES": env_devices if env_devices is not None else "", "n_devices": len(env_devices.split(",")) if env_devices is not None else 0,
               "NUM_NODES": int(env_nodes) if env_nodes else 1, "MN_START_METHOD": "bcprun", "CMD_PREFIX": ""}
    check(runner.device_setting == devices, "AutoRunner reads other device settings than the environment gives", "auto runner: devices from the environment", devices, runner.device_setting,
          why)
    check(runner.algos == extras.get("algos") and runner.kwargs == ({"sigmoid": extras["sigmoid"]} if "sigmoid" in extras else {}) and runner.dataroot == source,
          "AutoRunner does not take the algorithms, the sigmoid switch or the data folder from the input", "auto runner: input values", [extras.get("algos"), extras.get("sigmoid")],
          [runner.algos, runner.kwargs], why)
    # the setters
    for _ in range(p.int(1, 4)):
        what = p.pick(["folds", "devices", "ensemble", "save", "params", "search", "gpu"])
        harness.feature("auto runner setter", what)
        if what == "folds":
            n = p.int(-1, 6)
            with harness.rejects(ValueError) as r:
                back = runner.set_num_fold(n)
            check(r.ok == (0 < n <= max_fold), "set_num_fold accepts a fold count outside 1 to the number of folds in the data list, or refuses one inside", "auto runner: set_num_fold",
                  0 < n <= max_fold, r.ok, why)
            if r.ok:
                num_fold = n
                check(back is runner, "A setter does not return the runner", "auto runner: setters chain", "the runner", type(back).__name__, why)
            check(runner.num_fold == num_fold, "set_num_fold leaves another fold count than the last accepted one", "auto runner: fold count after set", num_fold, runner.num_fold, why)
        elif what == "devices":
            given_devices = p.pick([[0, 2], (1,), "0,1,2", [], "3"])
            nodes, prefix = p.pick([None, 1, 4]), p.pick([None, "python ", "torchrun --nnodes=1 --nproc_per_node=2 "])
            runner.set_device_info(cuda_visible_devices=given_devices, num_nodes=nodes, mn_start_method=p.pick([None, "srun"]), cmd_prefix=prefix)
            text = given_devices if isinstance(given_devices, str) else ",".join(str(x) for x in given_devices)
            got = runner.device_setting
            check(got["CUDA_VISIBLE_DEVICES"] == text and got["n_devices"] == (len(text.split(",")) if isinstance(given_devices, str) else len(given_devices))
                  and got["NUM_NODES"] == (nodes or 1) and got["CMD_PREFIX"] == (prefix or "") and got["MN_START_METHOD"] in ("bcprun", "srun"),
                  "set_device_info keeps other devices, nodes or command prefix than given", "auto runner: set_device_info", [text, nodes, prefix], got, why)
        elif what == "ensemble":
            name = p.pick(["AlgoEnsembleBestN", "AlgoEnsembleBestByFold", "AlgoEnsembleBest", "best"])
            before = dict(runner.kwargs)
            with harness.rejects(ValueError) as r:
                runner.set_ensemble_method(name, n_best=3)
            ok = name in ("AlgoEnsembleBestN", "AlgoEnsembleBestByFold")
            check(r.ok == ok and (not ok or (runner.ensemble_method_name == name and runner.kwargs == dict(before, n_best=3))), "set_ensemble_method accepts an unknown method, or loses the method or its arguments",
                  "auto runner: set_ensemble_method", ok, [r.ok, runner.ensemble_method_name], why)
        elif what == "save":
            good = p.bool()
            args = {"output_postfix": "seg", "resample": False} if good else {"output_postfix": "seg", "no_such_argument": 1}
            before = dict(runner.kwargs)
            with harness.rejects(ValueError) as r:
                runner.set_image_save_transform(**args)
            check(r.ok == good and runner.kwargs == (dict(before, **args) if good else before), "set_image_save_transform accepts an argument that SaveImage does not have, or loses a valid one",
                  "auto runner: set_image_save_transform", good, [r.ok, runner.kwargs], why)
        elif what == "params":
            params = {"num_epochs": p.int(1, 9), "nested": {"a": [1, 2]}}
            runner.set_training_params(params).set_prediction_params(params).set_analyze_params(params if p.bool() else None)
            follow = p.bool()
            runner.set_hpo_params(None if follow else {"maxTrialNumber": 2})
            params["nested"]["a"].append(3)  # a later change of the caller's dict must not reach the runner
            check(runner.train_params == {"num_epochs": params["num_epochs"], "nested": {"a": [1, 2]}} and runner.pred_params == runner.train_params
                  and runner.analyze_params in (runner.train_params, {"do_ccp": False, "device": "cuda"})
                  and runner.hpo_params == (runner.train_params if follow else {"maxTrialNumber": 2}),
                  "The parameter setters keep other values than given, or share the dictionary of the caller", "auto runner: parameter setters", params["num_epochs"],
                  [runner.train_params, runner.pred_params, runner.analyze_params, runner.hpo_params], why)
        elif what == "search":
            sizes = [p.int(0, 4) for _ in range(p.int(0, 3))]
            broken = p.int(0, 4) == 0 and bool(sizes)
            space = {f"param_{k}": {"_type": "choice", "_value": list(range(n))} for k, n in enumerate(sizes)}
            if broken:
                space["param_0"] = {"_type": "choice"}
            with harness.rejects(ValueError) as r:
                runner.set_nni_search_space(space)
            total = int(np.prod(sizes)) if sizes else 1
            check(r.ok != broken and (broken or (runner.hpo_tasks == total and runner.search_space == space)), "set_nni_search_space counts another number of value combinations, or accepts an entry without values",
                  "auto runner: search space size", None if broken else total, [r.ok, runner.hpo_tasks], why)
        else:
            specs = p.pick([None, {"universal": {"num_trials": 2}}])
            switch = p.bool()
            before = dict(runner.gpu_customization_specs)
            runner.set_gpu_customization(switch, specs)
            check(runner.gpu_customization is switch and runner.gpu_customization_specs == (specs if specs is not None else before), "set_gpu_customization keeps other values than given",
                  "auto runner: set_gpu_customization", [switch, specs], [runner.gpu_customization, runner.gpu_customization_specs], why)


MODES.append("auto_runner")
MODES.append("tcia")
MODES.append("nnunet")
MODES.append("nnunet_runner")
MODES.append("nnunet_bundle")
MODES.append("nnunet_steps")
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
