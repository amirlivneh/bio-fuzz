#!/usr/bin/env python3
"""Fuzz how MONAI loads videos and batches, registers images at half resolution, summarizes and shows labeled images, and uses ControlNets.

1. ``video_frames``: ``VideoFileDataset`` gives the frame that was asked for, also when it is prepared for several processes.
2. ``failed_item``: ``ThreadDataLoader`` reports an error of the dataset, as ``DataLoader`` does.
3. ``half_field``: ``VoxelMorph`` with ``half_res`` gives nearly the same deformation as at full resolution.
4. ``half_flat``: ``VoxelMorph`` with ``half_res`` registers 2D images.
5. ``whole_numbers``: ``DatasetSummary`` gives the standard deviation of images that are stored as whole numbers.
6. ``label_colors``: ``blend_images`` draws a label map of whole numbers as it draws the same map of decimal numbers.
7. ``opacity_map``: ``blend_images`` leaves the opacity map of the caller alone.
8. ``coil_maps``: ``CoilSensitivityModel`` gives maps whose squared sizes add up to 1 over the coils.
9. ``cascade_axes``: ``VariationalNetworkModel`` treats all three axes of a volume as k-space in each of its steps.
10. ``nonzero_reference``: ``ReferenceBasedNormalizeIntensityd`` with ``nonzero`` normalizes like ``NormalizeIntensity``.
11. ``control_corrections``: ``DiffusionModelUNetMaisi`` uses the corrections of a ControlNet as ``DiffusionModelUNet`` does.
"""

import logging
import threading
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.apps.generation.maisi.networks.diffusion_model_unet_maisi  # noqa: F401
    import monai.apps.reconstruction.networks.nets.varnet  # noqa: F401
    import monai.data  # noqa: F401
    import monai.networks.nets  # noqa: F401
    import monai.visualize  # noqa: F401
    import torch

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)
threading.excepthook = lambda args: None  # ``failed_item`` stops a thread of MONAI each time, and the log would fill up

MODES = ["video_frames", "failed_item", "half_field", "half_flat", "whole_numbers", "label_colors", "opacity_map",
         "coil_maps", "cascade_axes", "nonzero_reference", "control_corrections"]
IMPORTS = ["import os", "import tempfile", "import cv2", "import numpy as np", "import torch",
           "from monai import data, transforms",
           "from monai.apps.generation.maisi.networks.diffusion_model_unet_maisi import DiffusionModelUNetMaisi",
           "from monai.apps.reconstruction.networks.nets.coil_sensitivity_model import CoilSensitivityModel",
           "from monai.apps.reconstruction.networks.nets.complex_unet import ComplexUnet",
           "from monai.apps.reconstruction.networks.nets.varnet import VariationalNetworkModel",
           "from monai.apps.reconstruction.transforms.dictionary import ReferenceBasedNormalizeIntensityd",
           "from monai.data.video_dataset import VideoFileDataset",
           "from monai.networks.nets import ControlNet, DiffusionModelUNet, VoxelMorph", "from monai.visualize import blend_images"]


def run(lines):
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", got)', imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
    return space["expected"], space["got"]


def mode_video_frames(p):
    count, processes = p.int(3, 8), p.bool()
    want, got = run([
        "with tempfile.TemporaryDirectory() as folder:",
        "    path = os.path.join(folder, 'scan.avi')",
        "    video = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 5, (32, 32))",
        f"    for i in range({count}):  # each frame is brighter than the one before",
        "        video.write(np.full((32, 32, 3), 30 * i, dtype=np.uint8))",
        "    video.release()",
        f"    frames = VideoFileDataset(path, multiprocessing={processes})",
        "    got = [round(float(np.mean(frames[i])) / 30) for i in range(len(frames))]",
        f"expected = list(range({count}))",
    ])
    harness.check(got == want, "VideoFileDataset with multiprocessing=True returns the first frame for every index", check="video frames for several processes",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The dataset moves one reader of the video to the requested frame. It then opens the video again and reads from the start. "
                      "The documentation tells users to set this option when a DataLoader uses several processes.")


def mode_failed_item(p):
    count = p.int(4, 16)
    bad = p.int(0, count - 1)
    want, got = run([
        "def load(i):",
        f"    if i == {bad}:",
        "        raise ValueError('this file is damaged')",
        "    return torch.zeros(1)",
        "",
        "def outcome(loader):",
        "    seen = 0",
        "    try:",
        "        for batch in loader:",
        "            seen += 1",
        "    except Exception:",
        "        return 'an error'",
        "    return f'the end after {seen} of {len(loader)} batches'",
        "",
        f"items = data.Dataset(range({count}), load)",
        "expected = outcome(data.DataLoader(items))",
        "got = outcome(data.ThreadDataLoader(items))",
    ])
    harness.check(got == want, "ThreadDataLoader ends an epoch early without an error when an item cannot be loaded", check="error in a threaded loader",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The error stops the thread that loads the data, and the loop over the batches ends as if the data were complete. "
                      "Training and validation go on with a part of the data. DataLoader raises the error.")


def mode_half_field(p):
    strength, half = -p.int(2, 5) / 10, p.bool()
    want, got = run([
        "class Shrink(torch.nn.Module):  # a network that finds a uniform shrinkage towards the center",
        "    def forward(self, x):",
        "        axis = torch.arange(32.0) - 15.5",
        f"        return {strength} * torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'))[None]",
        "",
        "image = torch.zeros(1, 1, 32, 32, 32)",
        "at = (0, 0, 8, 16, 16)  # a voxel at 7.5 voxels from the center",
        "full = VoxelMorph(Shrink(), half_res=False)(image, image)[1]",
        f"field = VoxelMorph(Shrink(), half_res={half})(image, image)[1]",
        "expected = round(float(full[at]), 2)  # displacement in voxels",
        "got = round(float(field[at]), 2)",
    ])
    harness.check(abs(got - want) <= 0.1 * abs(want), "VoxelMorph with half_res=True gives a wrong deformation", check="deformation at half resolution",
                  expected=want, got=got, priority=harness.HIGH,
                  why="Displacements are counted in voxels, so they must be halved for the smaller grid and doubled after the integration. "
                      "VoxelMorph doubles them first and halves them afterwards. The integration then uses steps that are four times too large.")


def mode_half_flat(p):
    size, half = 8 * p.int(2, 4), p.bool()
    want, got = run([
        "class Still(torch.nn.Module):  # a network that finds no motion",
        "    def forward(self, x):",
        "        return torch.zeros(1, 2, *x.shape[2:])",
        "",
        f"image = torch.rand(1, 1, {size}, {size})",
        "try:",
        f"    got = tuple(VoxelMorph(Still(), half_res={half}, spatial_dims=2)(image, image)[0].shape)",
        "except NotImplementedError as error:",
        "    got = f'{type(error).__name__}: {error}'",
        "expected = tuple(image.shape)",
    ])
    harness.check(got == want, "VoxelMorph with half_res=True cannot register 2D images", check="2D images at half resolution",
                  expected=want, got=got, priority=harness.MID,
                  why="The field is always resized with trilinear interpolation, which needs three axes in space. The network accepts spatial_dims=2 together with half_res=True.")


def mode_whole_numbers(p):
    kind = p.pick(["float32", "int16", "uint8"])
    seed, top = p.int(0, 999), 200 if kind == "uint8" else 1500
    want, got = run([
        f"rng = np.random.default_rng({seed})",
        f"images = [rng.integers(0, {top}, (1, 16, 16, 16)).astype('{kind}') for _ in range(2)]",
        "summary = data.DatasetSummary(data.Dataset([{'image': i, 'label': np.ones_like(i)} for i in images]))",
        "summary.calculate_statistics()",
        "expected = round(float(np.std(np.stack(images), dtype=float)), 1)",
        "got = round(summary.data_std, 1)",
    ])
    harness.check(abs(got - want) <= 0.01 * want, "DatasetSummary gives a wrong standard deviation for images of whole numbers", check="spread of whole-number images",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The intensities are squared in the number type of the image. Squares above 32,767 (int16) or 255 (uint8) wrap around. "
                      "CT images are often stored as int16, and the result is used to normalize the images.")


def blend_lines(seed, tensor):
    make = "torch.as_tensor" if tensor else "np.asarray"
    return [
        f"rng = np.random.default_rng({seed})",
        f"image = {make}(rng.random((1, 6, 6), dtype=np.float32))",
        "label = np.zeros((1, 6, 6), dtype=np.int64)",
        "label[0, 2:4, 2:4] = 1",
    ]


def mode_label_colors(p):
    seed, tensor, kind = p.int(0, 999), p.bool(), p.pick(["float32", "int64", "uint8"])
    make = "torch.as_tensor" if tensor else "np.asarray"
    want, got = run([
        *blend_lines(seed, tensor),
        "",
        "def color(kind):",
        f"    shown = blend_images(image, {make}(label.astype(kind)), cmap='gray', rescale_arrays=False)",
        "    return np.round(np.asarray(shown)[:, 2, 2], 3).tolist()",
        "",
        "# The label has the color white, and it is mixed with the image in equal parts.",
        "expected = np.round(np.full(3, 0.5 * float(image[0, 2, 2]) + 0.5), 3).tolist()",
        f"got = color('{kind}')",
    ])
    harness.check(all(abs(a - b) < 0.01 for a, b in zip(got, want)), "blend_images does not draw a label map of whole numbers", check="colors of a whole-number label",
                  expected=want, got=got, priority=harness.MID,
                  why="The opacity gets the number type of the label, so 0.5 becomes 0 and the label is invisible. This happens with rescale_arrays=False, and label maps normally hold whole numbers.")


def mode_opacity_map(p):
    seed, tensor = p.int(0, 999), p.bool()
    make = "torch.as_tensor" if tensor else "np.asarray"
    want, got = run([
        *blend_lines(seed, tensor),
        f"opacity = {make}(np.full((1, 6, 6), 0.5, dtype=np.float32))",
        "other = label[:, ::-1, ::-1].copy()",
        "other[0, 0, 0] = 1  # a second label that also covers a corner",
        f"expected = np.round(np.asarray(blend_images(image, {make}(other), alpha=opacity + 0))[:, 0, 0], 3).tolist()",
        f"blend_images(image, {make}(label), alpha=opacity)",
        f"got = np.round(np.asarray(blend_images(image, {make}(other), alpha=opacity))[:, 0, 0], 3).tolist()",
    ])
    harness.check(got == want, "blend_images clears the opacity map of the caller, so a second label is not drawn", check="opacity map after blending",
                  expected=want, got=got, priority=harness.MID,
                  why="With a transparent background, the opacity outside the label is set to 0 in the array of the caller. The next label that is drawn with this array is invisible there.")


def mode_coil_maps(p):
    seed, coils = p.int(0, 999), p.int(2, 6)
    want, got = run([
        f"torch.manual_seed({seed})",
        "model = CoilSensitivityModel(spatial_dims=2, features=(4, 4, 4, 4, 4, 4)).eval()",
        f"kspace = torch.randn(1, {coils}, 32, 32, 2)  # one scan, its coils, height, width, and real and imaginary parts",
        "mask = torch.zeros(1, 1, 1, 32, 1, dtype=torch.bool)",
        "mask[..., 10:22, :] = True  # the fully sampled center",
        "with torch.no_grad():",
        "    maps = model(kspace * mask, mask)",
        "got = round(float((maps**2).sum(dim=(1, -1)).mean()), 3)  # the squared sizes, added up over the coils",
        "expected = 1.0",
    ])
    harness.check(abs(got - want) < 0.01, "CoilSensitivityModel normalizes the real and imaginary parts separately", check="normalized coil maps",
                  expected=want, got=got, priority=harness.HIGH,
                  why="Each coil map must be divided by the root of the summed squared sizes of all coils. MONAI divides the real parts by the root of the real parts only, "
                      "and the imaginary parts by their own. This changes the phase of the maps, so the coils no longer add up correctly in the reconstruction. "
                      "The fastMRI code that the documentation names as the source uses one value for both parts.")


def mode_cascade_axes(p):
    seed, dims = p.int(0, 999), p.pick([2, 3])
    size = (32,) * dims
    want, got = run([
        f"torch.manual_seed({seed})",
        f"settings = {{'spatial_dims': {dims}, 'features': (2, 2, 2, 2, 2, 2)}}",
        f"model = VariationalNetworkModel(CoilSensitivityModel(**settings), ComplexUnet(**settings), num_cascades=2, spatial_dims={dims}).eval()",
        f"kspace = torch.randn(1, 2, *{size}, 2)",
        f"mask = torch.zeros(1, 1, *{(1,) * (dims - 1)}, 32, 1, dtype=torch.bool)",
        "mask[..., 12:20, :] = True",
        "with torch.no_grad():",
        "    got = model(kspace * mask, mask).flatten()[:4].tolist()",
        "    for step in model.cascades:",
        f"        step.spatial_dims = {dims}  # the number of axes that the model was made for",
        "    expected = model(kspace * mask, mask).flatten()[:4].tolist()",
    ])
    harness.check(all(abs(a - b) <= 1e-3 * (1 + abs(b)) for a, b in zip(got, want)), "VariationalNetworkModel treats volumes as separate 2D slices in its steps",
                  check="axes of the reconstruction steps", expected=want, got=got, priority=harness.HIGH,
                  why="The model does not pass spatial_dims to its steps, so they keep the default of 2. For a volume, each step transforms only two of the three k-space axes. "
                      "The refinement network then sees data that is no image.")


def mode_nonzero_reference(p):
    seed, nonzero, channel_wise = p.int(0, 999), p.bool(), p.bool()
    want, got = run([
        f"rng = np.random.default_rng({seed})",
        "image = np.zeros((1, 16, 16), dtype=np.float32)  # black background around the body",
        "image[:, 4:12, 4:12] = rng.uniform(100, 120, (1, 8, 8))",
        f"settings = {{'nonzero': {nonzero}, 'channel_wise': {channel_wise}}}",
        "expected = float(transforms.NormalizeIntensity(**settings)(image)[0, 4:12, 4:12].std())",
        "got = float(ReferenceBasedNormalizeIntensityd(['image'], ref_key='image', **settings)({'image': image})['image'][0, 4:12, 4:12].std())",
    ])
    harness.check(abs(got - want) <= 0.01 * want, "ReferenceBasedNormalizeIntensityd with nonzero=True measures the background too", check="reference without background",
                  expected=want, got=got, priority=harness.MID,
                  why="The mean and the standard deviation come from the whole reference image, also when nonzero=True. NormalizeIntensity takes them from the voxels that are not zero. "
                      "The body then does not get a mean of 0 and a standard deviation of 1.")


def mode_control_corrections(p):
    seed, strength = p.int(0, 999), p.pick([0.0, 0.5, 1.0])
    want, got = run([
        f"torch.manual_seed({seed})",
        "settings = dict(spatial_dims=2, in_channels=1, num_res_blocks=(1, 1), attention_levels=(False, False), norm_num_groups=4)",
        "model = DiffusionModelUNet(out_channels=1, channels=(8, 8), include_fc=False, **settings).eval()",
        "control = ControlNet(channels=(8, 8), conditioning_embedding_num_channels=(8,), **settings).eval()",
        "for value in [*model.parameters(), *control.parameters()]:  # new networks start with layers of zeros, trained ones have none",
        "    torch.nn.init.normal_(value, std=0.2)",
        "maisi = DiffusionModelUNetMaisi(out_channels=1, num_channels=(8, 8), **settings).eval()",
        "maisi.load_state_dict(model.state_dict())  # the same layers with the same weights",
        "image, condition, step = torch.randn(1, 1, 16, 16), torch.randn(1, 1, 16, 16), torch.tensor([5])",
        "def predict(network):",
        "    with torch.no_grad():",
        f"        down, middle = control(image, step, condition, conditioning_scale={strength})",
        "        output = network(image, step, down_block_additional_residuals=down, mid_block_additional_residual=middle)",
        "    return [round(v, 4) for v in output.flatten()[:4].tolist()]",
        "expected, got = predict(model), predict(maisi)",
    ])
    harness.check(all(abs(a - b) <= 1e-3 * (1 + abs(b)) for a, b in zip(got, want)), "DiffusionModelUNetMaisi also feeds the ControlNet corrections into the middle block",
                  check="ControlNet corrections in MAISI", expected=want, got=got, priority=harness.HIGH,
                  why="The corrections belong only to the skip connections. MONAI adds them in place, and the last skip connection is the same tensor as the input of the middle block. "
                      "The middle block then gets the last correction too. DiffusionModelUNet with the same weights makes a new tensor.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
