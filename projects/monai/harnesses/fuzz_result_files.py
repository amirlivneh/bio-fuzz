#!/usr/bin/env python3
"""Fuzz how MONAI names, saves and caches data, with file names and tables as they occur in real datasets.

1. ``series_folders``: ``SaveImage`` writes one file for each DICOM series, also when the folders are named by their series number.
2. ``joined_rows``: ``CSVDataset`` gives each row of a table once, also when the table was put together from several tables.
3. ``changed_transform``: ``PersistentDataset`` with ``hash_transform`` does not reuse results of a transform with other settings.
4. ``time_points``: ``SaveImage`` keeps all time points of a volume over time.
"""

import logging
import random
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.data  # noqa: F401
    import monai.transforms  # noqa: F401
    import torch

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["series_folders", "joined_rows", "changed_transform", "time_points"]
IMPORTS = ["import os", "import tempfile", "import numpy as np", "import pandas as pd", "import torch",
           "from monai import data, transforms"]
# The first part of the series numbers of the LIDC lung cancer collection. The part that follows differs for each series.
LIDC = "1.3.6.1.4.1.14519.5.2.1.6279.6001"


def run(lines):
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", got)', imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
    return space["expected"], space["got"]


def mode_series_folders(p):
    gen = random.Random(p.int(0, 999))
    names = [f"{LIDC}.{gen.randrange(10**29, 10**30)}" for _ in range(p.int(2, 4))]
    folder = p.bool()
    want, got = run([
        f"names = {names}",
        "with tempfile.TemporaryDirectory() as out:",
        f"    save = transforms.SaveImage(output_dir=out, output_postfix='seg', separate_folder={folder}, print_log=False)",
        "    for name in names:",
        "        result = data.MetaTensor(torch.zeros(1, 4, 4, 4), meta={'filename_or_obj': f'/data/LIDC/{name}'})",
        "        save(result)",
        "    got = sum(len(files) for _, _, files in os.walk(out))",
        "expected = len(names)",
    ])
    harness.check(got == want, "SaveImage writes the results of different DICOM series to the same file", check="one file for each DICOM series",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The name of the output comes from the name of the DICOM folder without its file extension. A series number contains periods, "
                      "so its last part is removed as an extension. This is the only part that differs between the scans of a collection, and each result replaces the one before it.")


def mode_joined_rows(p):
    first, second = p.int(2, 5), p.int(2, 5)
    want, got = run([
        f"first = pd.DataFrame({{'image': [f'a{{i}}' for i in range({first})]}})",
        f"second = pd.DataFrame({{'image': [f'b{{i}}' for i in range({second})]}})",
        "table = pd.concat([first, second])",
        "expected = table['image'].tolist()",
        "got = [item['image'] for item in data.CSVDataset(table)]",
    ])
    harness.check(got == want, "CSVDataset repeats rows of a table that was put together from several tables", check="rows of a joined table",
                  expected=want, got=got, priority=harness.MID,
                  why="pandas.concat keeps the row numbers of each table, so numbers occur twice. CSVDataset looks up each row by its number and finds two rows each time. "
                      "The images are then used several times in one epoch.")


def mode_changed_transform(p):
    before, after = p.pick([1.0, 2.0]), p.pick([3.0, 9.0])
    want, got = run([
        "image = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)",
        "results = []",
        "with tempfile.TemporaryDirectory() as cache:",
        f"    for factor in ({before}, {after}):",
        "        scale = transforms.ScaleIntensity(minv=None, maxv=None, factor=factor)",
        "        dataset = data.PersistentDataset([image], scale, cache_dir=cache, hash_transform=data.utils.json_hashing)",
        "        results.append(np.asarray(dataset[0]).tolist())",
        f"expected = (image * (1 + {after})).tolist()",
        "got = results[1]",
    ])
    harness.check(got == want, "PersistentDataset with hash_transform=json_hashing returns results of the old settings after a transform changes", check="cache after a changed transform",
                  expected=want, got=got, priority=harness.MID,
                  why="The documentation names json_hashing as a way to notice changed transforms. Transforms cannot be written as JSON, so only the names of their classes are used. "
                      "An experiment with a new setting then runs on the old data.")


def mode_time_points(p):
    times, ext = p.int(2, 5), p.pick([".nii.gz", ".nii"])
    want, got = run([
        f"image = data.MetaTensor(torch.zeros(1, 4, 5, 6, {times}))  # one channel, three axes in space, and time",
        "with tempfile.TemporaryDirectory() as out:",
        f"    transforms.SaveImage(output_dir=out, output_ext={ext!r}, separate_folder=False, print_log=False)(image)",
        "    got = list(transforms.LoadImage()(os.path.join(out, os.listdir(out)[0])).shape)",
        f"expected = [4, 5, 6, {times}]",
    ])
    harness.check(got == want, "SaveImage saves only the first time point of a volume over time", check="saved time points",
                  expected=want, got=got, priority=harness.MID,
                  why="An image with more than three axes in space and time is cut to its first entry without a warning. "
                      "The documentation says that the output has at least three such axes.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
