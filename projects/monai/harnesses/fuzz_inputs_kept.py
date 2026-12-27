#!/usr/bin/env python3
"""Fuzz that MONAI transforms, metrics and losses leave the data of the caller alone.

A transform returns a new image, so a user keeps the original: to compare both, to score the raw prediction, or
to build another branch of the pipeline. Each input calls one transform, metric or loss with a NumPy array, a
tensor or a ``MetaTensor`` and compares the arguments with copies from before the call.

1. ``image``: intensity, noise, dropout and smoothing transforms.
2. ``labels``: post-processing of predicted segmentations.
3. ``signal``: transforms of one-dimensional signals, such as an ECG.
4. ``scores``: metrics and losses, called with a prediction and a reference.
5. ``field``: the conversion of a displacement field from MONAI to ITK.
6. ``spike``: ``KSpaceSpikeNoise`` with its default intensity puts a spike at every location that it is given.
"""

import warnings

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.losses as L
    import monai.metrics as M
    import monai.transforms as T
    from monai.apps.pathology.utils import PathologyProbNMS
    from monai.data import MetaTensor

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
WHY = "The caller still needs the original data, for example to compare it with the result. It is wrong from here on, without an error."

# (name of the check, expression). Transforms that share the line that writes share a name.
IMAGE = [
    ("StdShiftIntensity", "T.StdShiftIntensity(factor=1.0)"),
    ("StdShiftIntensity", "T.RandStdShiftIntensity(factors=1.0, prob=1.0)"),
    ("RandCoarseTransform", "T.RandCoarseDropout(holes=2, spatial_size=4, prob=1.0)"),
    ("RandCoarseTransform", "T.RandCoarseShuffle(holes=2, spatial_size=4, prob=1.0)"),
    ("RandRicianNoise", "T.RandRicianNoise(prob=1.0, std=0.1)"),
    ("RandRicianNoise", "T.RandRicianNoise(prob=1.0, std=0.1, channel_wise=True)"),
    ("ProbNMS", "T.ProbNMS(prob_threshold=0.5, box_size=4)"),
    ("ProbNMS", "PathologyProbNMS(prob_threshold=0.5, box_size=4)"),
    ("NormalizeIntensity", "T.NormalizeIntensity()"),
    ("ScaleIntensity", "T.ScaleIntensity()"),
    ("ScaleIntensity", "T.ScaleIntensity(channel_wise=True)"),
    ("ShiftIntensity", "T.ShiftIntensity(offset=0.5)"),
    ("ThresholdIntensity", "T.ThresholdIntensity(threshold=0.5)"),
    ("ScaleIntensityRangePercentiles", "T.ScaleIntensityRangePercentiles(5, 95, 0, 1, clip=True, channel_wise=True)"),
    ("ClipIntensityPercentiles", "T.ClipIntensityPercentiles(5, 95, channel_wise=True)"),
    ("HistogramNormalize", "T.HistogramNormalize()"),
    ("AdjustContrast", "T.AdjustContrast(gamma=1.5)"),
    ("RandGaussianNoise", "T.RandGaussianNoise(prob=1.0)"),
    ("RandBiasField", "T.RandBiasField(prob=1.0)"),
    ("RandHistogramShift", "T.RandHistogramShift(prob=1.0)"),
    ("RandGibbsNoise", "T.RandGibbsNoise(prob=1.0)"),
    ("KSpaceSpikeNoise", "T.KSpaceSpikeNoise(loc=(5, 5), k_intensity=9.0)"),
    ("GaussianSmooth", "T.GaussianSmooth(sigma=1.0)"),
    ("GaussianSharpen", "T.GaussianSharpen()"),
    ("MedianSmooth", "T.MedianSmooth(radius=1)"),
    ("SavitzkyGolaySmooth", "T.SavitzkyGolaySmooth(window_length=5, order=2)"),
    ("Flip", "T.Flip(spatial_axis=0)"),
    ("Rotate", "T.Rotate(angle=0.4)"),
    ("Zoom", "T.Zoom(zoom=1.3)"),
    ("GridDistortion", "T.GridDistortion(num_cells=3, distort_steps=[(1.1, 0.9, 1.0, 1.2), (1.0, 1.1, 0.9, 1.0)])"),
    ("Activations", "T.Activations(sigmoid=True)"),
    ("AsDiscrete", "T.AsDiscrete(threshold=0.5)"),
    ("SobelGradients", "T.SobelGradients()"),
]
LABELS = [
    ("KeepLargestConnectedComponent", "T.KeepLargestConnectedComponent()"),
    ("KeepLargestConnectedComponent", "T.KeepLargestConnectedComponent(applied_labels=[1], independent=False)"),
    ("FillHoles", "T.FillHoles()"),
    ("RemoveSmallObjects", "T.RemoveSmallObjects(min_size=12)"),
    ("LabelFilter", "T.LabelFilter(applied_labels=[1])"),
    ("LabelToContour", "T.LabelToContour()"),
    ("LabelToMask", "T.LabelToMask(select_labels=[1])"),
    ("MapLabelValue", "T.MapLabelValue(orig_labels=[1, 2], target_labels=[2, 1])"),
    ("FgBgToIndices", "T.FgBgToIndices()"),
    ("DistanceTransformEDT", "T.DistanceTransformEDT()"),
]
SIGNAL = [
    # The first three write in the same line, in ``paste``, and keep the name of the first issue.
    ("SignalRandDrop", "T.SignalRandDrop(boundaries=(0.2, 0.5))"),
    ("SignalRandDrop", "T.SignalRandAddSinePartial()"),
    ("SignalRandDrop", "T.SignalRandAddSquarePulsePartial()"),
    ("SignalRandAddSine", "T.SignalRandAddSine()"),
    ("SignalRandAddSquarePulse", "T.SignalRandAddSquarePulse()"),
    ("SignalRandAddGaussianNoise", "T.SignalRandAddGaussianNoise()"),
    ("SignalRandScale", "T.SignalRandScale()"),
    ("SignalRandShift", "T.SignalRandShift()"),
]
SCORES = [
    ("VarianceMetric", "M.VarianceMetric()", False),
    ("LabelQualityScore", "M.LabelQualityScore()", True),
    ("DiceMetric", "M.DiceMetric()", True),
    ("GeneralizedDiceScore", "M.GeneralizedDiceScore()", True),
    ("MeanIoU", "M.MeanIoU()", True),
    ("HausdorffDistanceMetric", "M.HausdorffDistanceMetric()", True),
    ("SurfaceDistanceMetric", "M.SurfaceDistanceMetric()", True),
    ("ConfusionMatrixMetric", "M.ConfusionMatrixMetric()", True),
    ("PSNRMetric", "M.PSNRMetric(max_val=1.0)", True),
    ("SSIMMetric", "M.SSIMMetric(spatial_dims=2, win_size=5)", True),
    ("DiceLoss", "L.DiceLoss(softmax=True)", True),
    ("DiceCELoss", "L.DiceCELoss(softmax=True)", True),
    ("GeneralizedDiceLoss", "L.GeneralizedDiceLoss(softmax=True)", True),
    ("FocalLoss", "L.FocalLoss()", True),
    ("TverskyLoss", "L.TverskyLoss(softmax=True)", True),
    ("HausdorffDTLoss", "L.HausdorffDTLoss(sigmoid=True)", True),
    ("SoftclDiceLoss", "L.SoftclDiceLoss()", True),
    ("SSIMLoss", "L.SSIMLoss(spatial_dims=2, win_size=5)", True),
    ("LocalNormalizedCrossCorrelationLoss", "L.LocalNormalizedCrossCorrelationLoss(spatial_dims=2)", True),
]
IMPORTS = ["import numpy as np", "import torch", "import monai.losses as L", "import monai.metrics as M", "import monai.transforms as T",
           "from monai.apps.pathology.utils import PathologyProbNMS", "from monai.data import MetaTensor"]
MAKE = {"array": "{x}", "tensor": "torch.tensor({x})", "MetaTensor": "MetaTensor(torch.tensor({x}))"}


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def plain(x):
    return np.array(x.as_tensor() if isinstance(x, MetaTensor) else x)


def call(p, name, expression, source, form=None):
    """Call one transform with ``source`` in one of the three forms."""
    form = form or p.pick(list(MAKE))
    seed = p.int(0, 1000)
    given = source.copy() if form == "array" else torch.tensor(source) if form == "tensor" else MetaTensor(torch.tensor(source))
    transform = eval(expression)  # noqa: S307 -- one of the expressions above
    lines = [f"data = {MAKE[form].format(x=f'np.array({source.tolist()}, dtype=np.float32)')}", "before = np.array(data)", f"transform = {expression}"]
    if hasattr(transform, "set_random_state"):
        transform.set_random_state(seed)
        lines.append(f"transform.set_random_state({seed})")
    harness.code(*lines, "transform(data)", "print(np.array(data) - before)", imports=IMPORTS)
    harness.feature("call", expression)
    transform(given)
    report(name, source, plain(given), expression)


def report(name, before, after, expression):
    changed = int((before != after).sum())
    harness.check(changed == 0, f"{expression.split('(')[0].split('.')[-1]} overwrites the data that it is given", check=f"input unchanged: {name}",
                  expected=before.tolist(), got=after.tolist(), why=f"{WHY} {changed} of {before.size} values changed.", priority=harness.MID)


def mode_image(p, gen):
    name, expression = p.pick(IMAGE)
    size = p.int(10, 14)
    source = np.round(gen.random((p.int(1, 2), size, size)), 3).astype(np.float32)
    call(p, name, expression, source[0] if "ProbNMS" in name else source)


def mode_labels(p, gen):
    name, expression = p.pick(LABELS)
    source = np.zeros((1, 14, 14), np.float32)
    source[0, 1:8, 1:8] = 1  # a large region with a hole, and a small one apart from it
    source[0, p.int(3, 5), p.int(3, 5)] = 0
    a, b = p.int(10, 11), p.int(1, 10)
    source[0, a:a + 2, b:b + 3] = 1
    call(p, name, expression, source)


def mode_signal(p, gen):
    name, expression = p.pick(SIGNAL)
    call(p, name, expression, np.round(gen.normal(size=(p.int(1, 2), p.int(40, 60))), 3).astype(np.float32))


def mode_scores(p, gen):
    name, expression, two = p.pick(SCORES)
    size, batch = p.int(12, 16), p.int(2, 3)
    truth = np.zeros((batch, 2, size, size), np.float32)
    truth[:, 1, 2:8, p.int(1, 3):9] = 1
    truth[:, 0] = 1 - truth[:, 1]
    guess = np.round(gen.random(truth.shape), 2).astype(np.float32)
    if name == "VarianceMetric":
        guess[guess < 0.2] = 0  # a model that is sure gives probabilities of exactly 0
    if name in ("DiceMetric", "GeneralizedDiceScore", "MeanIoU", "HausdorffDistanceMetric", "SurfaceDistanceMetric", "ConfusionMatrixMetric"):
        guess = (guess > 0.5).astype(np.float32)
    given = [torch.tensor(guess), torch.tensor(truth)][: 2 if two else 1]
    harness.code(f"data = torch.tensor(np.array({guess.tolist()}, dtype=np.float32))", *([f"truth = torch.tensor(np.array({truth.tolist()}, dtype=np.float32))"] if two else []),
                 "before = np.array(data)", f"({expression})({'data, truth' if two else 'data'})", "print(np.array(data) - before)", imports=IMPORTS)
    harness.feature("call", expression)
    eval(expression)(*given)  # noqa: S307 -- one of the expressions above
    for before, after in zip((guess, truth), given):
        report(name, before, after.numpy(), expression)


def mode_field(p, gen):
    itk = __import__("importlib").import_module("itk")
    from monai.data.itk_torch_bridge import monai_to_itk_ddf

    size, spacing = p.int(4, 8), [p.pick([0.5, 1.5, 2.0]) for _ in range(2)]
    field = np.round(gen.normal(size=(2, size, size)), 2).astype(np.float32)
    given = field.copy()
    harness.code(f"image = itk.GetImageFromArray(np.zeros(({size}, {size}), np.float32))", f"image.SetSpacing({spacing})", f"data = np.array({field.tolist()}, dtype=np.float32)  # the displacement field",
                 "before = data.copy()", "monai_to_itk_ddf(image, data)", "print(data - before)", imports=["import itk", "import numpy as np", "from monai.data.itk_torch_bridge import monai_to_itk_ddf"])
    image = itk.GetImageFromArray(np.zeros((size, size), np.float32))
    image.SetSpacing(spacing)
    monai_to_itk_ddf(image, given)
    report("monai_to_itk_ddf", field, given, "monai_to_itk_ddf")


def mode_spike(p, gen):
    size = p.int(10, 14)
    image = np.round(gen.random((1, size, size)), 2).astype(np.float32)
    places = [(int(k) // size, int(k) % size) for k in gen.permutation(size * size)[: p.int(1, 3)]]
    loc = places[0] if len(places) == 1 else places
    harness.code(f"image = np.array({image.tolist()}, dtype=np.float32)", "spectrum = np.log(np.abs(np.fft.fftshift(np.fft.fft2(image[0]))) + 1e-10)", "level = float(spectrum.mean() * 2.5)  # the documented default",
                 f"want = T.KSpaceSpikeNoise(loc={loc}, k_intensity={'level' if len(places) == 1 else f'[level] * {len(places)}'})(image).numpy()",
                 f"found = T.KSpaceSpikeNoise(loc={loc})(image).numpy()", "print(np.abs(found - want).max())", imports=["import numpy as np", "import monai.transforms as T"])
    level = float(np.log(np.abs(np.fft.fftshift(np.fft.fft2(image[0]))) + 1e-10).mean() * 2.5)
    want = plain(T.KSpaceSpikeNoise(loc=loc, k_intensity=level if len(places) == 1 else [level] * len(places))(image.copy()))
    found = plain(T.KSpaceSpikeNoise(loc=loc)(image.copy()))
    harness.check(np.allclose(want, found, rtol=1e-3, atol=2e-3 * max(1.0, float(np.abs(want).max()))), "KSpaceSpikeNoise with its default intensity leaves out all spikes but the first", check="KSpaceSpikeNoise: default intensity",
                  expected=want.tolist(), got=found.tolist(), priority=harness.MID, why="A model trained with this augmentation sees fewer artifacts than the user asked for.")


MODES = ["image", "image", "image", "labels", "signal", "scores", "scores", "field", "spike"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12), time_limit=30)
