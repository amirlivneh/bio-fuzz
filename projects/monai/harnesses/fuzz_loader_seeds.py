#!/usr/bin/env python3
"""Fuzz the random numbers of MONAI's ``DataLoader``: each image needs its own random change, in every process and epoch.

Each input is a small dataset whose transform adds a random number to an empty image, so the loaded values are the random
numbers.
Checks:

1. ``processes``: with 2 or 3 loader processes, no random number occurs twice, neither in one epoch nor in the next one. The
   dataset is one of MONAI's dataset classes.
2. ``new_loader``: a new ``DataLoader`` does not turn back the random numbers of PyTorch, which dropout and noise use.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.apps  # noqa: F401 - the calls are in the source text below
    import monai.data  # noqa: F401

IMPORTS = ["import json", "import pathlib", "import tempfile", "import numpy as np", "import torch", "from PIL import Image", "from monai.apps import DecathlonDataset, MedNISTDataset",
           "from monai.data import CacheDataset, DataLoader, Dataset, PersistentDataset, SmartCacheDataset", "from monai.transforms import Compose, Lambdad, RandShiftIntensityd"]
MODES = ["processes", "new_loader"]
DATASETS = {
    "Dataset": ([], "Dataset(items, transform)"),
    "CacheDataset": ([], "CacheDataset(items, transform, progress=False)"),
    "PersistentDataset": ([], "PersistentDataset(items, transform, cache_dir=None)"),
    "SmartCacheDataset": ([], "SmartCacheDataset(items, transform, replace_rate=0.25, cache_num={n}, progress=False)"),
    "DecathlonDataset": ([
        "folder = root / 'Task09_Spleen'", "folder.mkdir()",
        "facts = dict.fromkeys(['name', 'description', 'reference', 'licence', 'tensorImageSize', 'modality', 'labels', 'numTraining', 'numTest'], '')",
        "facts['training'] = [{{'image': f'./image{{k}}.nii.gz', 'label': f'./label{{k}}.nii.gz'}} for k in range({n})]", "(folder / 'dataset.json').write_text(json.dumps(facts))",
    ], "DecathlonDataset(root, 'Task09_Spleen', 'training', transform, val_frac=0.0, progress=False)"),
    "MedNISTDataset": ([
        "for k in range({n}):", "    path = root / 'MedNIST' / ['Hand', 'HeadCT'][k % 2] / f'{{k}}.jpeg'", "    path.parent.mkdir(parents=True, exist_ok=True)",
        "    Image.fromarray(np.zeros((64, 64), np.uint8)).save(path)",
    ], "MedNISTDataset(root, 'training', transform, val_frac=0.0, test_frac=0.0, progress=False)"),
}


def run(lines):
    harness.code(*lines, imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
    return space


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    if mode == "new_loader":
        size, draws, workers = p.int(1, 8), p.int(1, 5), p.pick([0, 0, 2])
        harness.feature("new loader", workers)
        space = run([
            f"torch.manual_seed({p.int(0, 9999)})", f"first = torch.rand({draws}).tolist()", f"loader = DataLoader(Dataset(list(range({size}))), batch_size=1, num_workers={workers})",
            f"second = torch.rand({draws}).tolist()", "print(first, second)",
        ])
        harness.check(
            space["first"] != space["second"], "Creating a DataLoader starts the random numbers of PyTorch from the beginning again", check="loader seeds: new loader", expected="new random numbers",
            got=dict(before=space["first"], after=space["second"]),
            why="DataLoader restores the generator with its initial seed, not with its state. A program that creates a validation loader in every epoch gets the same dropout and the same noise in "
            "every epoch.", priority=harness.MID,
        )
        return
    name = p.pick(sorted(DATASETS))
    workers, batch = p.int(2, 3), p.int(1, 2)
    n = workers * batch * p.int(1, 2)
    if name == "DecathlonDataset" or name == "MedNISTDataset":
        n = max(n, 4)
    files, call = DATASETS[name]
    harness.feature("processes", name, workers)
    space = run([
        *(["root = pathlib.Path(tempfile.mkdtemp())"] if files else [f"items = [{{'image': k}} for k in range({n})]"]), *[line.format(n=n) for line in files],
        "transform = Compose([Lambdad('image', lambda x: torch.zeros(1, 2, 2)), RandShiftIntensityd('image', offsets=10.0, prob=1.0)])", f"dataset = {call.format(n=n)}",
        "values = []", "for epoch in range(2):", f"    for batch in DataLoader(dataset, batch_size={batch}, num_workers={workers}):",
        "        values += [round(float(x), 5) for x in batch['image'][:, 0, 0, 0]]", "different = len(set(values))", "print(different, 'different random numbers for', len(values), 'images')",
    ])
    if files:
        import shutil

        shutil.rmtree(space["root"], ignore_errors=True)
    harness.check(
        space["different"] == len(space["values"]), "Loader processes repeat the same random changes for their images", check="loader seeds: processes", expected=len(space["values"]),
        got=space["different"], why="worker_init_fn gives each process its own seed, but set_rnd stops at a dataset that is Randomizable itself and never reaches its transforms. So each process and "
        "each epoch repeats the same rotations, crops and noise, and training sees far fewer variations.", priority=harness.HIGH,
    )


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
