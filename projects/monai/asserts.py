"""How the scripts in MONAI's issues assert the correct result, see biofuzz.asserts.load."""

import math
import re

from biofuzz.asserts import shown


def vs_simpleitk(f):
    """The images agree where the output grid lies inside the input image. The check shows NaN for the other voxels."""
    if "ref = sitk." not in f["reproducer"] or f["values"] is None:
        return None

    def flags(x):
        return [flags(v) for v in x] if isinstance(x, list) else int(not (isinstance(x, float) and math.isnan(x)))

    return f"""
inside = np.array({flags(f["values"]["expected"])}, dtype=bool)  # the voxels that lie inside the input image
result, expected = out[0].numpy(), sitk.GetArrayFromImage(ref).T
difference = np.abs(result - expected)[inside].max()
assert difference <= 0.05, f"expected the values of SimpleITK, got a difference of {{difference}}"
"""


def dict_output(f):
    keys = re.search(r"\[.*\]", shown(f, "expected")).group(0)
    return f"""
keys = sorted(out)
assert keys == {keys}, f"expected the outputs {keys}, got {{keys}}"
"""


def input_unchanged(f):
    first = re.search(r"^x = .*$", f["reproducer"], re.MULTILINE)
    if not first:
        return None
    script = f["reproducer"].replace(first.group(0), first.group(0) + "\nbefore = x.copy()", 1)
    return {"script": script, "then": '\nassert np.array_equal(x, before, equal_nan=True), f"expected the input {before}, got {x}"\n'}


def whole_numbers(f):
    """The values of the float32 image, rounded or limited where the transform returns the type of the image."""
    kind = re.search(r"^found, want = run\('(\w+)'\)", f["reproducer"], re.MULTILINE)
    if not kind:
        return None if "boxes = " in f["reproducer"] else """
difference = np.abs(found - want).max()
assert difference < 0.01, f"expected the values of the float32 image, got values that differ by up to {difference}"
"""
    return f"""
limits = np.iinfo("{kind.group(1)}")
limited = np.clip(want, limits.min, limits.max)  # a fix may also limit the values to what the type can hold
difference = np.minimum(np.abs(found - want), np.abs(found - limited)).max()
assert difference <= {0.01 if "ScaleIntensityRange" in f["reproducer"] else 1.5}, f"expected the values of the float32 image, got values that differ by up to {{difference}}"
"""


PROOFS = {
    "slide map same names": "\nassert error is None and found == expected, \"the slides do not get one map each\"\n",
    "nnunet batches: *": "\nassert found_spacing is not None and np.allclose(found_spacing, spacing, atol=1e-4) and np.array_equal(found, expected), \"nnU-Net gets a wrong spacing or too few images\"\n",
    "gpu readers: *": "\nassert not isinstance(found, str) and found.shape == expected.shape and np.allclose(found, expected, rtol=1e-4, atol=1e-3), \"to_gpu=True does not give the same image\"\n",
    "loader seeds: new loader": "\nassert first != second, f\"expected new random numbers, got {second} again\"",
    "loader seeds: processes": "\nassert different == len(values), f\"expected {len(values)} different random numbers, got {different}\"",
    "codebook: first training step": "\nassert second >= first / 2, f\"expected about {first} codes in use, got {second}\"",
    "strided and dilated unit": "\nassert got == expected, got",
    "response normalization of MedNeXt": "\nassert got == expected, got",
    "ControlNet corrections in MAISI": "\nassert np.allclose(got, expected, atol=0.001), f'the prediction is {got} instead of {expected}'",
    "2D images at half resolution": "\nassert got == expected, got",
    "normalized coil maps": "\nassert abs(got - expected) < 0.01, f'the squared sizes of the coil maps add up to {got} instead of {expected}'",
    "axes of the reconstruction steps": "\nassert np.allclose(got, expected, rtol=1e-3, atol=1e-3), f'the image has the values {got} instead of {expected}'",
    "reference without background": "\nassert abs(got - expected) <= 0.01 * expected, f'the standard deviation of the body is {got} instead of {expected}'",
    "deformation at half resolution": "\nassert abs(got - expected) <= 0.1 * abs(expected), f'the displacement is {got} voxels instead of {expected}'",
    "spread of whole-number images": "\nassert abs(got - expected) <= 0.01 * expected, f'the standard deviation is {expected}, but DatasetSummary gives {got}'",
    "colors of a whole-number label": "\nassert np.allclose(got, expected, atol=0.01), f'the color is {got} instead of {expected}'",
    "divergence of SURELoss": "\nassert abs(got - expected) < 0.01, f'the divergence per pixel is {expected}, but SURELoss measures {got}'",
    "reduction of the hinge loss": "\nassert (got == expected if isinstance(got, list) else abs(got - expected) <= 0.02 + 1e-4 * abs(expected)), "
                                   "f'the reduction gives {got} instead of {expected}'",
    "one file for each DICOM series": "\nassert got == expected, f'{expected} results were saved, but {got} file(s) exist'",
    "foreground crops of a wide image": "\nassert got == expected, f'{got} of {expected} crops contain foreground'",
    "foreground of a wide image": "\nassert got == expected, f'the crop has the shape {got}, expected {expected}'",
    "weighted crops of a large volume": "\nassert abs(got - expected) <= 0.15, f'{got:.0%} of the crops come from the last quarter of the slices, expected about 25%'",
    "growing holes": "\nassert all(abs(g - e) <= 2.5 for g, e in zip(got, expected)), f'the average sizes of the holes are {got}, expected about {expected[0]} for each'",
    "inverted 8-bit image": "\nassert all(abs(g - e) <= 0.5 for g, e in zip(got, expected)), f'the 8-bit image gives {got}, the same image as float gives {expected}'",
    "variance over classes": "\nassert abs(got - expected) < 1e-3, f'the predictions are all the same, but the variance is {got}'",
    "peaks without smoothing": "\nassert all(abs(g - e) <= 4 for g, e in zip(got, expected)), f'the first peak is at {got}, the lesion is at {expected}'",
    "occlusion activation": "\nassert expected[0] - 0.01 <= got[0] <= expected[1] - 0.05 and got[1] <= expected[1] + 0.01, f'the map goes from {got[0]} to {got[1]}, expected values between {expected[0]} and {expected[1]}'",
    "notch filter clips the signal": "\nassert abs(got - expected) <= 0.03, f'the highest value is {got}, SciPy gives {expected}'",
    "click after resampling": "\nassert all(abs(g - e) <= 2.5 for g, e in zip(got, expected)), f\"expected a click near {expected}, got {got}\"\n",
    "nuclei numbers": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "nuclei small image": "\nassert found == expected, f\"expected {expected} pixels, got {found}\"\n",
    "organ names kept": "\nassert all(isinstance(n, int) for n in found), f\"expected {expected}, got {found}\"\n",
    "organ names new": "\nassert all(f == e or (isinstance(e, str) and f not in numbers.values()) for e, f in zip(expected, found)), f\"expected {expected}, got {found}\"\n",
    "organ channels": lambda f: None if "Error: " in str(f.get("got", "")) else "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "anti-aliased edges": "\nassert float(found.min()) >= expected[0] - 0.01 * abs(expected[0]) and float(found.max()) <= expected[1] + 0.01 * abs(expected[1]), \"the resized image leaves the range of the image\"\n",
    "tta padded batch": "\nassert torch.equal(found, expected), \"the predictions are not back in the place of the image\"\n",
    "nuclei threshold": "\nassert (found == expected).all(), \"the label does not hold the pixels above the threshold\"\n",
    "repeated *": "\nassert torch.allclose(found, expected, rtol=1e-4, atol=1e-6), \"the map of the last class is not the map of that class alone\"\n",
    "aperio *": "\nassert found['size'] == expected['size'] and abs(found['ratio'] - expected['ratio']) < 0.01, f\"expected {expected}, got {found}\"\n",
    "slide patch center": "\nassert max(abs(a - b) for a, b in zip(expected, found)) <= 5, f\"expected the center {expected}, got {found}\"\n",
    "grid distortion rows": "\nassert smallest_step > -0.01, f\"the positions go backwards: {positions.tolist()}\"\n",
    "split volume *": "\nassert found.shape == expected.shape, f\"expected {tuple(expected.shape)}, got {tuple(found.shape)}\"\nassert torch.allclose(found, expected, rtol=1e-3, atol=1e-3)\n",
    "image likelihood": "\nassert found < exact + 3, f\"expected about {exact:.2f}, got {found:.2f}\"\n",
    "batch maps: *": lambda f: None if "Error" in str(f["got"]) else "\nassert torch.allclose(found, expected, rtol=1e-3, atol=1e-9), \"the maps of the batch differ from the maps of the single images\"\n",
    "guided gradient": "\nassert difference < 0.01, f\"expected the map with guided ReLU layers, got a relative difference of {difference:.3f}\"\n",
    "stain *": "\nassert np.abs(found - expected).max() < 0.1, \"the stains must be hematoxylin, eosin in this order\"\n",
    "mean recall": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "mean precision": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "fewer steps: *": "\nassert abs(found[0] - mean) < 0.05 + 0.1 * abs(mean) and found[1] < 1.3 * std + 0.01, f\"expected about {(mean, std)}, got {found}\"\n",
    "dicom segments: other slices": lambda f: None if "Error" in str(f["got"]) else "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "dicom segments: palette": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "dicom layouts: dose position": "\nassert np.allclose(found, expected, atol=1e-3), f\"expected {expected}, got {found.tolist()}\"\n",
    "dicom layouts: color channels": "\nassert found.shape == expected.shape, f\"expected {expected.shape}, got {found.shape}\"\n",
    "nrrd layouts: *": lambda f: None if "Error" in str(f["got"]) else "\nassert np.allclose(found, expected, atol=1e-4), f\"expected {expected.tolist()}, got {found.tolist()}\"\n",
    "copies: DynUNet": {"fails": "RuntimeError"},
    "casts: every norm layer wrapped": """
norms = sum(isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.modules.instancenorm._InstanceNorm)) for m in net.modules())
wrapped = sum(isinstance(m, CastToFloat) for m in net.modules())
assert wrapped == norms, f"expected a cast around each of the {norms} norm layers, got {wrapped}"
""",
    "casts: cast_all keeps other values": '\nassert out[1] is not None, "expected the second value of the tuple, got None"\n',
    "ranges: a failing call closes its range": """
opened, closed = (sum(event[0] == kind for event in events) for kind in ("push", "pop"))
assert opened == closed, f"expected {opened} closed ranges, got {closed}"
""",
    **{f"{name}: ignored class is not averaged": """
assert ignored.isnan().all(), f"expected no score for the ignored class, got {ignored.tolist()}, and {float(value)} as the average"
""" for name in ("SurfaceDistanceMetric", "SurfaceDiceMetric")},
    "AsymmetricUnifiedFocalLoss: loss of the other voxels": """
assert abs(float(value) - float(expected)) < 1e-4, f"expected {float(expected)}, got {float(value)}"
""",
    # net_utils
    "recon: coil maps normalised": """
assert (rss - 1).abs().max() < 1e-3, f"expected a root sum of squares of 1, got {float(rss.min())} to {float(rss.max())}"
""",
    "* vs SimpleITK*": vs_simpleitk,
    # bundle
    "dots: nested write through a reference": {"fails": "KeyError"},
    # losses
    "focal loss formula *": ("value", "loss.detach().numpy()"),
    "generalized dice loss formula*": ("value", "loss.detach().numpy().reshape(-1)"),
    # sliding_window
    "tuple output": '\nassert isinstance(out, tuple) and len(out) == 2, f"expected a tuple of 2 tensors, got {type(out)}"\n',
    "dict output": dict_output,
    # spatial, intensity
    "lazy voxels": """
lazy = Compose(t.transforms, lazy=True)(img)
assert np.array_equal(lazy.numpy(), out.numpy()), f"expected the voxels of the eager run, {out.numpy()}, got {lazy.numpy()}"
""",
    "input unchanged": input_unchanged,
    # inferers
    "exact: rflow path end": """
import torch

image, noise = torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2)
steps = scheduler.timesteps
start = steps[0] / scheduler.num_train_timesteps
x = (1 - start) * image + start * noise
for now, then in zip(steps, torch.cat((steps[1:], torch.zeros(1)))):
    x, _ = scheduler.step(image - noise, now, x, then)  # with the exact velocity the last step ends on the image
error = float((x - image).abs().max())
assert error < 2e-3, f"expected the image, with an error below 0.002, got an error of {error}"
""",
    # readers
    "fastmri: suffix": {"script": "from monai.apps.reconstruction.fastmri_reader import FastMRIReader\n", "then": """
accepted = FastMRIReader().verify_suffix("file1000001.h5")
assert accepted, f"expected True, got {accepted}"
"""},
    # options
    "flash attention in evaluation": '\nassert change < 1e-4, f"expected the same output in evaluation mode, got values that differ by up to {change}"\n',
    "flash attention mask": lambda f: (
        {"fails": "RuntimeError"} if "RuntimeError" in f["got"] else '\nassert change < 1e-4, f"expected the output of the ordinary attention, got values that differ by up to {change}"\n'
    ),
    "attention_dtype": {"fails": "RuntimeError"},
    "several slides by resolution": {"fails": "ValueError"},
    "timestep transform": '\nassert error < 1, f"expected the timesteps of the formula, got an error of {error}"\n',
    "deformation of size zero": '\nassert change < 0.01, f"expected the same image, got a change of up to {change}"\n',
    "arguments: *": """
assert difference < 1e-3, f"expected the output of the network with these arguments, got values that differ by up to {difference}"
""",
    # inputs_kept
    "input unchanged: *": """
after = np.array(data)
assert np.array_equal(after, before), f"expected that the call leaves the {before.size} values alone, {(after != before).sum()} of them changed"
""",
    "KSpaceSpikeNoise: default intensity": """
difference = np.abs(found - want).max()
assert difference < 2e-3 * max(1, np.abs(want).max()), f"expected a spike at every location, got values that differ by up to {difference}"
""",
    # number_types
    "whole numbers: *": whole_numbers,
    "seed: *": "\nassert np.allclose(first, second), \"expected the same result for the same seed\"",
    "half precision: *": "\nassert abs(half.item() - full.item()) < 0.1, f\"expected {full.item()} as in full precision, got {half.item()}\"",
    "half precision gradient: *": "\nassert abs(sizes[1] - sizes[0]) <= 0.2 * sizes[0], f\"expected a gradient of size {sizes[0]}, got {sizes[1]}\"",
}
