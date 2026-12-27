#!/usr/bin/env python3
"""Fuzz MONAI's click-driven segmentation tools with several images, resampled images and clicks near an edge.

1. ``two_images``: one ``AddRandomGuidanceDeepEditd`` handles all images of a training run. The clicks of an image must stay its own.
2. ``resampled``: a click must stay on its voxel after ``Spacingd``, ``Resized`` and the DeepEdit transforms that move clicks.
3. ``edge_windows``: ``point_based_window_inferer`` must give the network windows of the size ``roi_size``, also for a click near the edge.
4. ``whole_axis``: a ``roi_size`` of -1 means the size of the image along that axis, as documented.
5. ``restore_slice``: ``RestoreLabeld`` puts a slice back into the volume, with each of its documented options.
6. ``tall_scan``: ``SpatialCropGuidanced`` with a 2-D size keeps all slices of a volume, as its comment says.
"""

import logging
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.apps.deepedit.transforms  # noqa: F401
    import monai.apps.deepgrow.transforms  # noqa: F401
    import monai.apps.vista3d.inferer  # noqa: F401
    import torch

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["two_images", "resampled", "edge_windows", "whole_axis", "restore_slice", "tall_scan"]
EDIT = ["import numpy as np", "import torch", "from monai.apps.deepedit.transforms import AddGuidanceFromPointsDeepEditd, AddRandomGuidanceDeepEditd",
        "from monai.apps.deepedit.transforms import FindDiscrepancyRegionsDeepEditd, ResizeGuidanceMultipleLabelDeepEditd",
        "from monai.data import MetaTensor", "from monai.transforms import Resized, Spacingd"]
GROW = ["import numpy as np", "from monai.apps.deepgrow.transforms import AddGuidanceFromPointsd, Fetch2DSliced, RestoreLabeld, SpatialCropGuidanced"]
WINDOWS = ["import torch", "from monai.apps.vista3d.inferer import point_based_window_inferer"]


def run(lines, imports):
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", got)', imports=imports)
    space = {}
    exec("\n".join([*imports, *lines]), space)  # noqa: S102 -- source from the lines above
    return space["expected"], space["got"]


def mode_two_images(p):
    corners = [[p.int(1, 14) for _ in range(3)] for _ in range(2)]
    first = p.pick([1.0, 0.5])
    lines = [
        "def image(corner, clicks, probability):",
        "    label = np.zeros((1, 20, 20, 20), dtype=np.float32)",
        "    x, y, z = corner",
        "    label[0, x:x + 5, y:y + 5, z:z + 5] = 1",
        "    data = {'label': label, 'pred': np.zeros_like(label), 'label_names': {'spleen': 1, 'background': 0}}",
        "    data = FindDiscrepancyRegionsDeepEditd(keys='label')(data)",
        "    return {**data, 'guidance': {'spleen': clicks, 'background': []}, 'probability': probability}",
        "",
        "add_click = AddRandomGuidanceDeepEditd(keys='NA')",
        f"add_click.set_random_state({p.int(0, 99)})",
        f"add_click(image({corners[0]}, [], {first}))",
        f"clicks = [[0, *(c + 2 for c in {corners[1]})]]",
        "expected = [list(click) for click in clicks]",
        "# A probability of 0 adds no click, so the second image keeps the clicks that it has.",
        f"second = add_click(image({corners[1]}, clicks, 0.0))",
        "got = [[int(c) for c in click] for click in second['guidance'].get('spleen', [])]",
    ]
    want, got = run(lines, EDIT)
    harness.check(got == want, "AddRandomGuidanceDeepEditd replaces the clicks of an image with the clicks of the image before it", check="clicks of another image",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The transform keeps its clicks in self.guidance and returns that dictionary even if it adds no click. "
                      "In a training run most images then get clicks that belong to another image, without a warning.")


def mode_resampled(p):
    size = [p.pick([32, 40, 48]) for _ in range(3)]
    click = [p.int(6, s - 7) for s in size]
    step = p.pick([1.0, 2.0, 0.5])
    out = p.pick([32, 24])
    lines = [
        f"size, click = {size}, {click}",
        "image = MetaTensor(torch.zeros(1, *size), affine=torch.eye(4), meta={'spatial_shape': np.array(size)})",
        "data = {'image': image, 'spleen': [click]}",
        f"data = Spacingd(keys='image', pixdim=({step}, {step}, {step}))(data)",
        "data = AddGuidanceFromPointsDeepEditd(ref_image='image', label_names={'spleen': 1})(data)",
        f"data = Resized(keys='image', spatial_size=({out}, {out}, {out}))(data)",
        "data = ResizeGuidanceMultipleLabelDeepEditd(guidance='guidance', ref_image='image')(data)",
        f"expected = [round(c * {out} / s, 1) for c, s in zip(click, size)]",
        "got = data['guidance']['spleen'][0]",
    ]
    want, got = run(lines, EDIT)
    harness.check(all(abs(g - w) <= 2.5 for g, w in zip(got, want)), "The DeepEdit transforms put a click at another place if the image is resampled first",
                  check="click after resampling", expected=want, got=got, priority=harness.HIGH,
                  why="AddGuidanceFromPointsDeepEditd scales the click from the original size to the current size. ResizeGuidanceMultipleLabelDeepEditd then scales it "
                      "from the original size again, so the first factor counts twice. The model segments at a place that the user did not click.")


NETWORK = [
    "windows = []",
    "",
    "def network(window, **settings):",
    "    windows.append(list(window.shape[2:]))",
    "    return window[:, :1]",
    "",
]


def mode_edge_windows(p):
    roi = p.pick([16, 24])
    size = [p.pick([32, 40]) for _ in range(3)]
    click = [p.int(0, s - 1) if p.bool() else s // 2 for s in size]
    every = p.bool()
    lines = NETWORK + [
        f"image = torch.rand(1, 1, *{size})",
        f"point_based_window_inferer(image, ({roi}, {roi}, {roi}), network, torch.tensor([[{click}]]).float(), torch.ones(1, 1), center_only={every})",
        f"expected = [[{roi}, {roi}, {roi}]]",
        "got = [size for i, size in enumerate(windows) if size not in windows[:i]]",
    ]
    want, got = run(lines, WINDOWS)
    harness.check(got == want, "point_based_window_inferer gives the network windows that are too small or empty if a click is near the edge", check="click window size",
                  expected=want, got=got, priority=harness.MID,
                  why="With center_only=False the function takes three windows per click and axis. It does not move a window that crosses the edge back into the image. "
                      "A network that needs the size roi_size fails, or its output covers the wrong voxels.")


def mode_whole_axis(p):
    size = [p.pick([32, 40]) for _ in range(3)]
    roi = [16, 16, 16]
    roi[p.int(0, 2)] = -1
    lines = NETWORK + [
        f"size, roi_size = {size}, {roi}",
        "image = torch.rand(1, 1, *size)",
        "point_based_window_inferer(image, roi_size, network, torch.tensor([[[s // 2 for s in size]]]).float(), torch.ones(1, 1))",
        "expected = [[s if r <= 0 else r for s, r in zip(size, roi_size)]]",
        "got = [size for i, size in enumerate(windows) if size not in windows[:i]]",
    ]
    want, got = run(lines, WINDOWS)
    harness.check(got == want, "point_based_window_inferer does not accept a roi_size of -1 for a whole axis", check="click window whole axis", expected=want, got=got,
                  priority=harness.MID, why="The documentation says that a value of None or below 1 means the size of the image. The function gives the network an empty window instead.")


def mode_restore_slice(p):
    depth, height, width = p.int(6, 12), p.pick([20, 24]), p.pick([20, 28])
    click = [p.int(4, height - 5), p.int(4, width - 5), p.int(0, depth - 1)]
    option = p.pick(["restore_spacing=True", "restore_spacing=False", "restore_resizing=False"])
    lines = [
        f"volume = np.arange({depth * height * width}, dtype=np.float32).reshape({depth}, {height}, {width}) + 1",
        f"meta = {{'spatial_shape': np.array([{height}, {width}, {depth}]), 'original_affine': np.eye(4)}}",
        f"data = {{'image': volume, 'image_meta_dict': meta, 'foreground': [{click}], 'background': []}}",
        "data = AddGuidanceFromPointsd(ref_image='image', spatial_dims=2)(data)",
        "data = Fetch2DSliced(keys='image')(data)",
        "data['image'] = data['image'][None]",
        "data = SpatialCropGuidanced(keys='image', guidance='guidance', spatial_size=[12, 12], margin=3)(data)",
        "data['pred'] = np.asarray(data['image'])",
        "(top, left), (bottom, right) = meta['foreground_start_coord'], meta['foreground_end_coord']",
        "answer = np.zeros_like(volume)",
        f"answer[{click[2]}, top:bottom, left:right] = volume[{click[2]}, top:bottom, left:right]",
        "expected = 'the slice in its volume'",
        "try:",
        f"    restored = np.asarray(RestoreLabeld(keys='pred', ref_image='image', {option})(data)['pred'])",
        "    got = expected if np.array_equal(restored, answer) else f'another array of shape {restored.shape}'",
        "except Exception as error:",
        "    got = f'{type(error).__name__}: {error}'",
    ]
    want, got = run(lines, GROW)
    harness.check(got == want, "RestoreLabeld with restore_spacing=False does not put a slice back into its volume", check="restore a slice", expected=want, got=got,
                  priority=harness.MID, why="The code that restores the slice uses a variable that only the code for the spacing sets. Each 2-D prediction fails with this documented option.")


def mode_tall_scan(p):
    depth, side = p.pick([24, 40, 60]), p.pick([32, 40])
    click = [p.int(0, depth - 1), p.int(6, side - 7), p.int(6, side - 7)]
    lines = [
        f"volume = np.zeros((1, {depth}, {side}, {side}), dtype=np.float32)",
        f"data = {{'image': volume, 'image_meta_dict': {{}}, 'guidance': [[{click}], []]}}",
        "data = SpatialCropGuidanced(keys='image', guidance='guidance', spatial_size=[24, 24], margin=5)(data)",
        f"expected = {depth}",
        "got = data['image'].shape[1]",
    ]
    want, got = run(lines, GROW)
    harness.check(got == want, "SpatialCropGuidanced with a 2-D size cuts off the last slices of a scan that has more slices than rows", check="tall scan slices", expected=want,
                  got=got, priority=harness.MID,
                  why="The comment in the code says that a 2-D size keeps all slices. The code takes the height of the image as the number of slices. "
                      "A click on a slice that is cut off is then outside the image, without a warning.")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
