#!/usr/bin/env python3
"""Fuzz MONAI's whole-slide datasets at every resolution level of a slide.

A slide holds the same picture at several levels. In the test slide, the colors of each pixel give its position at level 0.
``PatchWSIDataset`` takes the center of each patch, so the mean color must give that center at every level.
``SlidingPatchWSIDataset`` lists its patches itself, and each patch must show the place that its metadata names.
``ProbMapProducer`` turns the output of a network for these patches into a map. The network here returns the mean red color, so
each value in the map must give its own row. Slides with the same file name in different folders need separate maps.
"""

import atexit
import logging
import os
import shutil
import tempfile
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import tifffile
    import torch

    from monai.data import DataLoader, PatchWSIDataset, SlidingPatchWSIDataset
    from monai.engines import SupervisedEvaluator
    from monai.handlers import ProbMapProducer

warnings.filterwarnings("ignore")
FOLDER = tempfile.mkdtemp(prefix="slide-levels-")
atexit.register(shutil.rmtree, FOLDER, ignore_errors=True)
IMPORTS = ["import numpy as np", "import tifffile", "from monai.data import PatchWSIDataset, SlidingPatchWSIDataset"]
MAP_IMPORTS = ["import numpy as np", "import tifffile", "import torch", "from monai.data import DataLoader, SlidingPatchWSIDataset", "from monai.engines import SupervisedEvaluator",
               "from monai.handlers import ProbMapProducer"]
SLIDE = [
    "def level_image(scale):  # red = row / 2, green = column / 2, in pixels of level 0",
    "    rows, columns = np.mgrid[:512 // scale, :512 // scale] * scale // 2",
    "    return np.stack([rows, columns, 0 * rows], -1).astype('uint8')",
    "",
    "with tifffile.TiffWriter('slide.tif') as file:  # levels 0, 1 and 2",
    "    for scale in (1, 2, 4):",
    "        file.write(level_image(scale), tile=(64, 64), photometric='rgb', subfiletype=int(scale > 1))",
]


def centers(p) -> None:
    level = p.int(0, 2)
    size = p.pick([32, 16, 48, 64])
    half = size * 2**level // 2
    center = [p.int(half, 512 - half) for _ in range(2)]
    lines = [*SLIDE, f"data = [{{'image': 'slide.tif', 'location': {center}, 'label': 0}}]  # the center of the patch",
             f"patch = PatchWSIDataset(data, patch_size={size}, patch_level={level}, center_location=True, reader='tifffile')[0]['image']",
             f"expected = {center}", "found = [round(2 * float(patch[0].float().mean())), round(2 * float(patch[1].float().mean()))]"]
    space = run(lines)
    harness.check(all(abs(a - b) <= 2**level + 1 for a, b in zip(space["found"], center)), "PatchWSIDataset takes patches away from the requested center at lower slide levels",
                  check="slide patch center", expected=center, got=space["found"], priority=harness.HIGH,
                  why="PatchWSIDataset subtracts half the patch size in pixels of the patch level, but the location is in pixels of level 0. SlidingPatchWSIDataset and MaskedPatchWSIDataset "
                      "multiply the size by the downsample ratio first. The patch then shows tissue below and to the right of the labeled place, without a warning.")


def sliding(p) -> None:
    level = p.int(0, 2)
    size = p.pick([32, 64])
    overlap = p.pick([0.0, 0.5, 0.25])
    lines = [*SLIDE, f"patches = [d['image'] for d in SlidingPatchWSIDataset([{{'image': 'slide.tif'}}], patch_size={size}, patch_level={level}, overlap={overlap}, reader='tifffile')]",
             f"half = {size * 2**level // 2}", "expected = np.array([[int(v) + half for v in patch.meta['location']] for patch in patches])",
             "found = np.array([[2 * float(patch[k].float().mean()) for k in (0, 1)] for patch in patches])"]
    space = run(lines)
    step = int(size * 2**level * (1 - overlap))
    count = len(range(0, 512 - size * 2**level + 1, step)) ** 2
    harness.check(len(space["patches"]) == count, "SlidingPatchWSIDataset lists another number of patches than fit the slide", check="slide sliding count", expected=count, got=len(space["patches"]),
                  priority=harness.HIGH)
    harness.check(np.abs(space["expected"] - space["found"]).max() <= 2**level + 1, "SlidingPatchWSIDataset shows another place than its metadata names", check="slide sliding place",
                  expected="the place in the metadata", got="another place", priority=harness.HIGH)


def probability_map(p) -> None:
    level, mask_level = p.int(0, 2), p.int(0, 2)
    size, overlap, batch = p.pick([32, 64]), p.pick([0.0, 0.5]), p.int(1, 9)
    keys = p.pick(["", ", additional_meta_keys=('mask_location', 'name')"])
    lines = [*SLIDE, "", "class RedNet(torch.nn.Module):  # returns the mean row of each patch", "    def forward(self, x):", "        return 2 * x[:, 0].float().mean((1, 2)).reshape(-1, 1)", "",
             f"patches = SlidingPatchWSIDataset([{{'image': 'slide.tif'}}], patch_size={size}, patch_level={level}, mask_level={mask_level}, overlap={overlap}, reader='tifffile'{keys})",
             f"evaluator = SupervisedEvaluator(device=torch.device('cpu'), val_data_loader=DataLoader(patches, batch_size={batch}), network=RedNet(), decollate=False)",
             "ProbMapProducer(output_dir='maps', dtype=np.float32).attach(evaluator)"]
    if p.int(0, 3) == 3:
        two_patients(mask_level, size, batch)
        return
    if not keys:
        harness.code(*lines, "evaluator.run()", imports=MAP_IMPORTS)
        space = run(lines, imports=None)
        logging.disable(logging.CRITICAL)
        try:
            space["evaluator"].run()
            error = None
        except KeyError as e:
            error = f"KeyError: {e}"
        finally:
            logging.disable(logging.NOTSET)
        harness.check(error is None, "ProbMapProducer fails with the default settings of SlidingPatchWSIDataset", check="slide map name", expected="a probability map", got=error, priority=harness.MID,
                      why="SlidingPatchWSIDataset copies the location, size and count for the map to the metadata, but not the name of the slide. MaskedPatchWSIDataset copies the name.")
        return
    lines += ["evaluator.run()", "result = np.load('maps/slide.npy')", "expected = len(patches)", "found = int((result > 0).sum())"]
    space = run(lines, imports=MAP_IMPORTS)
    rows = np.argwhere(space["result"] > 0)[:, 0] * 2**mask_level
    values = space["result"][space["result"] > 0]
    harness.check(space["found"] == space["expected"], "The probability map of a slide has another number of values than patches", check="slide map count", expected=space["expected"], got=space["found"],
                  priority=harness.HIGH)
    harness.check(np.abs(values - rows).max() <= 2**level + 2**mask_level + 1, "The probability map of a slide puts values at another place than their patches", check="slide map place",
                  expected="each value in its own row", got="other rows", priority=harness.HIGH)


def two_patients(mask_level, size, batch) -> None:
    """Each patient has a folder, and the slides have the same file name. Each slide needs its own map."""
    lines = [
        "work = tempfile.mkdtemp()", "slides = []", "for patient, color in (('patient1', 50), ('patient2', 200)):", "    os.makedirs(f'{work}/{patient}')", "    slides.append(f'{work}/{patient}/slide.tif')",
        "    with tifffile.TiffWriter(slides[-1]) as file:  # one color, at levels 0, 1 and 2", "        for scale in (1, 2, 4):",
        "            file.write(np.full((512 // scale, 512 // scale, 3), color, 'uint8'), tile=(64, 64), photometric='rgb', subfiletype=int(scale > 1))",
        "class MeanColor(torch.nn.Module):", "    def forward(self, x):", "        return x.float().mean((1, 2, 3)).reshape(-1, 1)",
        f"patches = SlidingPatchWSIDataset([{{'image': slide}} for slide in slides], patch_size={size}, patch_level=2, mask_level={mask_level}, reader='tifffile', "
        "additional_meta_keys=('mask_location', 'name'))",
        f"evaluator = SupervisedEvaluator(device=torch.device('cpu'), val_data_loader=DataLoader(patches, batch_size={batch}), network=MeanColor(), decollate=False)",
        "ProbMapProducer(output_dir=f'{work}/maps', dtype=np.float32).attach(evaluator)", "try:", "    evaluator.run()", "    error = None", "except KeyError as e:", "    error = f'KeyError: {e}'",
        "found = [np.unique(np.load(file)[np.load(file) > 0]).round().tolist() for file in sorted(glob.glob(f'{work}/maps/**/*.npy', recursive=True))]", "expected = [[50.0], [200.0]]  # one map for each slide",
        "print('error', error)", "print('expected', expected, 'found', found)",
    ]
    imports = ["import glob", "import os", "import tempfile", *MAP_IMPORTS]
    harness.code(*lines, imports=imports)
    space = {}
    logging.disable(logging.CRITICAL)
    try:
        with tempfile.TemporaryDirectory() as folder:
            exec("\n".join(imports), space)  # noqa: S102 -- source from the lines above
            space["tempfile"] = type("T", (), {"mkdtemp": staticmethod(lambda: folder)})
            exec("\n".join(lines), space)  # noqa: S102
    finally:
        logging.disable(logging.NOTSET)
    harness.check(space["error"] is None and space["found"] == space["expected"], "ProbMapProducer mixes the maps of slides with the same file name in different folders", check="slide map same names",
                  expected=space["expected"], got=space["error"] or space["found"], priority=harness.MID,
                  why="The slide datasets name each slide by its file name without the folder, and ProbMapProducer keeps one map for each name. With one folder for each patient, "
                      "the patches of all patients go into one map, and the run stops with a KeyError.")


def run(lines, imports=IMPORTS) -> dict:
    if imports:
        harness.code(*lines, 'print("expected", expected, "got", found)', imports=imports)
    space = {"np": np, "tifffile": tifffile, "PatchWSIDataset": PatchWSIDataset, "SlidingPatchWSIDataset": SlidingPatchWSIDataset, "torch": torch,
             "DataLoader": DataLoader, "SupervisedEvaluator": SupervisedEvaluator, "ProbMapProducer": ProbMapProducer}
    source = "\n".join(lines)
    for name in ("slide.tif", "maps", "maps/slide.npy"):
        source = source.replace(repr(name), repr(os.path.join(FOLDER, name)))
    exec(source, space)  # noqa: S102 -- source from the lines above
    return space


MODES = [centers, sliding, probability_map]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    mode(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
