#!/usr/bin/env python3
"""Fuzz every array transform MONAI ships, and its dictionary twin, with small random images.

The other transform targets check selected transforms against independent references. This
target goes wide: about 150 transforms (intensity, utility, post-processing, spatial, crop and
pad, smooth fields, signals, regularization), each built from fuzzed settings and applied to a
small 1-D, 2-D or 3-D image. A setting MONAI refuses with an error of its own is skipped; an error
on one of MONAI's own lines is a crash. For a call that works:

1. Same call, same result: a transform applied twice to equal inputs (with the same random seed)
   gives equal outputs.
2. NumPy equals PyTorch: the same image as ``numpy.ndarray`` and as ``torch.Tensor`` gives the
   same values (transforms without randomness).
3. Dictionary equals array: ``<Name>d(keys="image", ...)`` gives the image the array transform
   gives, with the same settings and seed.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    import monai.transforms as T
    from monai.data import MetaTensor

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

MODES = ["bilinear", "nearest"]
PAD = ["constant", "edge", "reflect", "symmetric", "wrap", "maximum", "minimum", "mean", "median"]
GRID_PAD = ["zeros", "border", "reflection"]


class Ctx:
    """What a settings builder may use: the image's layout and helpers that draw from the input."""

    def __init__(self, p, nd, ch, shape):
        self.p, self.nd, self.ch, self.shape = p, nd, ch, shape

    def sizes(self, lo=1, hi=None):
        return [self.p.int(lo, hi or s + 3) for s in self.shape]

    def axis(self):
        return self.p.int(0, self.nd - 1)

    def frange(self, lo, hi):
        a, b = sorted((self.p.float(lo, hi), self.p.float(lo, hi)))
        return (a, b)

    def labels(self):
        return np.array([[self.p.int(0, 3) for _ in range(int(np.prod(self.shape)))]], dtype=np.float32).reshape(1, *self.shape)

    def mask(self):
        return (self.labels() > 0).astype(np.float32)


def norm_settings(p, c):
    channel_wise = p.bool()
    sub, div = p.pick([None, 0.5]), p.pick([None, 2.0])
    if channel_wise:  # MONAI documents one value per channel here
        sub, div = sub and [sub] * c.ch, div and [div] * c.ch
    return dict(subtrahend=sub, divisor=div, nonzero=p.bool(), channel_wise=channel_wise)


def f(p, lo=-3.0, hi=3.0):
    return p.float(lo, hi)


# name -> settings builder. A builder returns the constructor's keyword arguments.
ZOO = {
    # ---- intensity
    "ShiftIntensity": lambda p, c: dict(offset=f(p), safe=p.bool()),
    "RandShiftIntensity": lambda p, c: dict(offsets=c.frange(-2, 2), safe=p.bool(), prob=1.0, channel_wise=p.bool()),
    "StdShiftIntensity": lambda p, c: dict(factor=f(p), nonzero=p.bool(), channel_wise=p.bool()),
    "RandStdShiftIntensity": lambda p, c: dict(factors=c.frange(-2, 2), prob=1.0, nonzero=p.bool(), channel_wise=p.bool()),
    "ScaleIntensity": lambda p, c: dict(minv=p.pick([0.0, None, -1.0]), maxv=p.pick([1.0, None, 5.0]), factor=p.pick([None, 0.5, -1.0]), channel_wise=p.bool()),
    "RandScaleIntensity": lambda p, c: dict(factors=c.frange(-0.9, 2), prob=1.0, channel_wise=p.bool()),
    "ScaleIntensityFixedMean": lambda p, c: dict(factor=f(p, -0.9, 2), preserve_range=p.bool(), fixed_mean=p.bool(), channel_wise=p.bool()),
    "RandScaleIntensityFixedMean": lambda p, c: dict(prob=1.0, factors=c.frange(-0.9, 2), fixed_mean=p.bool(), preserve_range=p.bool()),
    "NormalizeIntensity": lambda p, c: dict(**norm_settings(p, c)),
    "ThresholdIntensity": lambda p, c: dict(threshold=f(p), above=p.bool(), cval=f(p)),
    "ScaleIntensityRange": lambda p, c: dict(a_min=f(p, -3, 0), a_max=f(p, 0.1, 3), b_min=p.pick([0.0, None]), b_max=p.pick([1.0, None]), clip=p.bool()),
    "ScaleIntensityRangePercentiles": lambda p, c: dict(lower=f(p, 0, 40), upper=f(p, 60, 100), b_min=p.pick([0.0, None]), b_max=p.pick([1.0, None]),
                                                        clip=p.bool(), relative=p.bool(), channel_wise=p.bool()),
    "AdjustContrast": lambda p, c: dict(gamma=f(p, 0.1, 4), invert_image=p.bool(), retain_stats=p.bool()),
    "RandAdjustContrast": lambda p, c: dict(prob=1.0, gamma=c.frange(0.5, 3), invert_image=p.bool(), retain_stats=p.bool()),
    "MaskIntensity": lambda p, c: dict(mask_data=c.mask()),
    "SavitzkyGolaySmooth": lambda p, c: dict(window_length=p.pick([3, 5]), order=p.int(0, 2), axis=1 + c.axis(), mode=p.pick(["zeros", "replicate", "circular"])),
    "DetectEnvelope": lambda p, c: dict(axis=1 + c.axis(), n=p.pick([None, 8])),
    "MedianSmooth": lambda p, c: dict(radius=p.int(1, 2)),
    "GaussianSmooth": lambda p, c: dict(sigma=f(p, 0.2, 2), approx=p.pick(["erf", "sampled", "scalespace"])),
    "RandGaussianSmooth": lambda p, c: dict(prob=1.0, approx=p.pick(["erf", "sampled"])),
    "GaussianSharpen": lambda p, c: dict(sigma1=f(p, 0.5, 3), sigma2=f(p, 0.2, 1), alpha=f(p, 1, 30), approx=p.pick(["erf", "sampled"])),
    "RandGaussianSharpen": lambda p, c: dict(prob=1.0),
    "RandHistogramShift": lambda p, c: dict(num_control_points=p.pick([10, 3, (3, 6)]), prob=1.0),
    "GibbsNoise": lambda p, c: dict(alpha=f(p, 0, 1)),
    "RandGibbsNoise": lambda p, c: dict(prob=1.0, alpha=c.frange(0, 1)),
    "KSpaceSpikeNoise": lambda p, c: dict(loc=(p.int(0, c.ch - 1), *(p.int(0, s - 1) for s in c.shape)), k_intensity=p.pick([None, 11.0])),
    "RandKSpaceSpikeNoise": lambda p, c: dict(prob=1.0, intensity_range=p.pick([None, (10.0, 12.0)]), channel_wise=p.bool()),
    "RandCoarseDropout": lambda p, c: dict(holes=p.int(1, 3), spatial_size=p.int(1, 3), dropout_holes=p.bool(), fill_value=p.pick([None, 0.0, (0.0, 1.0)]),
                                           max_holes=p.pick([None, 4]), max_spatial_size=p.pick([None, 3]), prob=1.0),
    "RandCoarseShuffle": lambda p, c: dict(holes=p.int(1, 3), spatial_size=p.int(1, 3), max_holes=p.pick([None, 4]), prob=1.0),
    "HistogramNormalize": lambda p, c: dict(num_bins=p.pick([256, 8, 2]), min=p.pick([0, 10]), max=p.pick([255, 20]), mask=p.pick([None, "mask"]) and np.repeat(c.mask(), c.ch, 0)),
    "IntensityRemap": lambda p, c: dict(kernel_size=p.pick([30, 5]), slope=p.pick([0.7, 1.5])),
    "RandIntensityRemap": lambda p, c: dict(prob=1.0, kernel_size=p.pick([30, 5]), slope=0.7, channel_wise=p.bool()),
    "ForegroundMask": lambda p, c: dict(threshold=p.pick(["otsu", 0.5, {"R": 0.5, "G": 0.5, "B": 0.5}]), hsv_threshold=p.pick([None, 0.3]), invert=p.bool()),
    "RandGaussianNoise": lambda p, c: dict(prob=1.0, mean=f(p), std=f(p, 0, 2), sample_std=p.bool()),
    "RandRicianNoise": lambda p, c: dict(prob=1.0, mean=f(p), std=f(p, 0, 2), channel_wise=p.bool(), relative=p.bool(), sample_std=p.bool()),
    "RandBiasField": lambda p, c: dict(degree=p.int(1, 3), coeff_range=(0.0, 0.1), prob=1.0),
    "ClipIntensityPercentiles": lambda p, c: dict(lower=p.pick([f(p, 0, 40), None]), upper=f(p, 60, 100), sharpness_factor=p.pick([None, 2.0]), channel_wise=p.bool(),
                                                  return_clipping_values=p.bool()),
    "RandSmoothFieldAdjustContrast": lambda p, c: dict(spatial_size=c.shape, rand_size=[2] * c.nd, prob=1.0, mode=p.pick(["area", "nearest"])),
    "RandSmoothFieldAdjustIntensity": lambda p, c: dict(spatial_size=c.shape, rand_size=[2] * c.nd, prob=1.0),
    "RandSmoothDeform": lambda p, c: dict(spatial_size=c.shape, rand_size=[2] * c.nd, prob=1.0, def_range=p.pick([1.0, 0.1])),
    "UltrasoundConfidenceMapTransform": lambda p, c: dict(alpha=2.0, beta=90.0, gamma=0.05, mode=p.pick(["B", "RF"]), sink_mode=p.pick(["all", "mid", "min"])),
    # ---- utility
    "Identity": lambda p, c: dict(),
    "AsChannelLast": lambda p, c: dict(channel_dim=p.pick([0, -1, 1])),
    "EnsureChannelFirst": lambda p, c: dict(channel_dim=p.pick([0, -1, "no_channel", 1]), strict_check=p.bool()),
    "RepeatChannel": lambda p, c: dict(repeats=p.int(1, 3)),
    "RemoveRepeatedChannel": lambda p, c: dict(repeats=p.int(1, 3)),
    "SplitDim": lambda p, c: dict(dim=p.int(0, c.nd), keepdim=p.bool(), update_meta=p.bool()),
    "CastToType": lambda p, c: dict(dtype=p.pick([np.float32, np.float64, np.int32, np.uint8, torch.float16, bool])),
    "ToTensor": lambda p, c: dict(dtype=p.pick([None, torch.float64]), wrap_sequence=p.bool(), track_meta=p.bool()),
    "EnsureType": lambda p, c: dict(data_type=p.pick(["tensor", "numpy"]), dtype=p.pick([None, np.float64, torch.float32]), wrap_sequence=p.bool(), track_meta=p.bool()),
    "ToNumpy": lambda p, c: dict(dtype=p.pick([None, np.float64]), wrap_sequence=p.bool()),
    "Transpose": lambda p, c: dict(indices=p.pick([None, list(range(c.nd + 1))[::-1]])),
    "SqueezeDim": lambda p, c: dict(dim=p.pick([0, None, -1, 1]), update_meta=p.bool()),
    "DataStats": lambda p, c: dict(prefix="x", data_type=p.bool(), data_shape=p.bool(), value_range=p.bool(), data_value=p.bool(),
                                   additional_info=p.pick([None, "sum"]) and (lambda x: x.sum()), name="biofuzz-quiet"),
    "SimulateDelay": lambda p, c: dict(delay_time=0.0),
    "LabelToMask": lambda p, c: dict(select_labels=p.pick([1, [1, 2], [0]]), merge_channels=p.bool()),
    "FgBgToIndices": lambda p, c: dict(image_threshold=f(p, -1, 1), output_shape=p.pick([None, "shape"]) and c.shape),
    "ClassesToIndices": lambda p, c: dict(num_classes=p.pick([None, 4]), image_threshold=f(p, -1, 1), output_shape=p.pick([None, "shape"]) and c.shape,
                                          max_samples_per_class=p.pick([None, 2])),
    "ConvertToMultiChannelBasedOnBratsClasses": lambda p, c: dict(),
    "MapLabelValue": lambda p, c: dict(orig_labels=[0, 1, 2, 3], target_labels=[p.int(0, 5) for _ in range(4)], dtype=p.pick([np.float32, np.int32, None])),
    "IntensityStats": lambda p, c: dict(ops=p.pick([["max", "mean"], ["median", "std"], [np.nanmax]]), key_prefix="orig", channel_wise=p.bool()),
    "AddCoordinateChannels": lambda p, c: dict(spatial_dims=p.pick([list(range(c.nd)), [0]])),
    "ImageFilter": lambda p, c: dict(filter=p.pick(["mean", "laplace", "elliptical", "sobel", "sharpen", "median", "gauss", "savitzky_golay"]), filter_size=3,
                                     sigma=1.0, order=1),
    "RandImageFilter": lambda p, c: dict(filter=p.pick(["mean", "laplace", "sharpen"]), filter_size=3, prob=1.0),
    # ---- post-processing
    "Activations": lambda p, c: dict(sigmoid=p.bool(), softmax=p.bool(), other=p.pick([None, "tanh"]) and torch.tanh, dim=p.pick([0, -1])),
    "AsDiscrete": lambda p, c: dict(argmax=p.bool(), to_onehot=p.pick([None, 4]), threshold=p.pick([None, 0.5]), rounding=p.pick([None, "torchrounding"]),
                                    dim=p.pick([0, -1]), keepdim=p.bool()),
    "KeepLargestConnectedComponent": lambda p, c: dict(applied_labels=p.pick([None, [1], [1, 2][: max(1, c.ch - 1) if c.ch > 1 else 2]]), is_onehot=None, independent=p.bool(),
                                                       connectivity=p.pick([None, 1]), num_components=p.int(1, 2)),
    "RemoveSmallObjects": lambda p, c: dict(min_size=p.int(1, 6), connectivity=p.int(1, c.nd), independent_channels=p.bool(), by_measure=p.bool(),
                                            pixdim=p.pick([None, [1.0] * c.nd, [0.5] * c.nd])),
    "LabelFilter": lambda p, c: dict(applied_labels=p.pick([1, [1, 3], [0]])),
    "FillHoles": lambda p, c: dict(applied_labels=p.pick([None, [1], [1, 2][: max(1, c.ch - 1) if c.ch > 1 else 2]]), connectivity=p.pick([None, 1])),
    "LabelToContour": lambda p, c: dict(kernel_type="Laplace"),
    "MeanEnsemble": lambda p, c: dict(weights=p.pick([None, [1.0, 2.0], [0.5, 0.5]])),
    "VoteEnsemble": lambda p, c: dict(num_classes=p.pick([None, 4])),
    "ProbNMS": lambda p, c: dict(spatial_dims=c.nd, sigma=p.pick([0.0, 1.0]), prob_threshold=p.pick([0.5, 0.0]), box_size=p.pick([2, 4])),
    "SobelGradients": lambda p, c: dict(kernel_size=p.pick([3, 5]), spatial_axes=p.pick([None, 0, -1]), normalize_kernels=p.bool(), normalize_gradients=p.bool(),
                                        padding_mode=p.pick(["reflect", "replicate", "circular", "zeros"])),
    "DistanceTransformEDT": lambda p, c: dict(sampling=p.pick([None, 2.0])),
    # ---- spatial
    "Flip": lambda p, c: dict(spatial_axis=p.pick([None, 0, c.nd - 1, list(range(c.nd))])),
    "RandFlip": lambda p, c: dict(prob=1.0, spatial_axis=p.pick([None, 0])),
    "RandAxisFlip": lambda p, c: dict(prob=1.0),
    "Rotate90": lambda p, c: dict(k=p.int(0, 4), spatial_axes=(0, c.nd - 1)),
    "RandRotate90": lambda p, c: dict(prob=1.0, max_k=p.int(1, 3), spatial_axes=(0, c.nd - 1)),
    "Rotate": lambda p, c: dict(angle=f(p) if c.nd == 2 else [f(p) for _ in range(3)], keep_size=p.bool(), mode=p.pick(MODES), padding_mode=p.pick(GRID_PAD),
                                align_corners=p.bool()),
    "RandRotate": lambda p, c: dict(range_x=f(p, 0, 3), prob=1.0, keep_size=p.bool(), mode=p.pick(MODES), padding_mode=p.pick(GRID_PAD), align_corners=p.bool()),
    "Zoom": lambda p, c: dict(zoom=p.pick([f(p, 0.4, 2.5), [f(p, 0.4, 2.5) for _ in range(c.nd)]]), mode=p.pick(["area", "nearest", "bilinear" if c.nd == 2 else "trilinear"]),
                              padding_mode=p.pick(PAD[:4]), keep_size=p.bool()),
    "RandZoom": lambda p, c: dict(prob=1.0, min_zoom=f(p, 0.4, 1), max_zoom=f(p, 1, 2.5), mode=p.pick(["area", "nearest"]), keep_size=p.bool()),
    "Resize": lambda p, c: dict(spatial_size=p.pick([c.sizes(), -1]) if False else c.sizes(), size_mode="all", mode=p.pick(["area", "nearest", "bilinear" if c.nd == 2 else "trilinear"]),
                                anti_aliasing=p.bool()),
    "Affine": lambda p, c: dict(rotate_params=p.pick([None, [f(p)] * (1 if c.nd == 2 else 3)]), shear_params=p.pick([None, [0.1] * (2 if c.nd == 2 else 6)]),
                                translate_params=p.pick([None, [1.0] * c.nd]), scale_params=p.pick([None, [1.2] * c.nd]), spatial_size=p.pick([None, c.sizes()]),
                                mode=p.pick([MODES[0], MODES[1], 0, 1, 3]), padding_mode=p.pick(GRID_PAD), image_only=True),
    "RandAffine": lambda p, c: dict(prob=1.0, rotate_range=p.pick([None, 0.5]), shear_range=p.pick([None, 0.2]), translate_range=p.pick([None, 2.0]),
                                    scale_range=p.pick([None, 0.2]), spatial_size=p.pick([None, c.sizes()]), mode=p.pick(MODES), padding_mode=p.pick(GRID_PAD),
                                    cache_grid=p.bool()),
    "Spacing": lambda p, c: dict(pixdim=[f(p, 0.5, 2.5) for _ in range(c.nd)], diagonal=p.bool(), mode=p.pick(MODES), padding_mode=p.pick(GRID_PAD), align_corners=p.bool(),
                                 scale_extent=p.bool(), recompute_affine=p.bool(), min_pixdim=p.pick([None, 0.9]), max_pixdim=p.pick([None, 1.5])),
    "Orientation": lambda p, c: dict(axcodes=p.pick(["RAS", "LPS", "SAR", "PIL"])[: c.nd] if c.nd == 3 else p.pick(["RA", "LP", "AR"])),
    "ResizeWithPadOrCrop": lambda p, c: dict(spatial_size=c.sizes(), method=p.pick(["symmetric", "end"]), mode=p.pick(PAD)),
    "GridDistortion": lambda p, c: dict(num_cells=p.int(1, 3), distort_steps=[[1.0 + 0.1 * p.int(-3, 3) for _ in range(4)]] * c.nd, mode=p.pick(MODES),
                                        padding_mode=p.pick(GRID_PAD)),
    "RandGridDistortion": lambda p, c: dict(num_cells=p.int(1, 3), prob=1.0, distort_limit=p.pick([(-0.03, 0.03), 0.2]), mode=p.pick(MODES)),
    "GridSplit": lambda p, c: dict(grid=(p.int(1, min(3, c.shape[0])), p.int(1, min(3, c.shape[-1]))), size=p.pick([None, 2])),
    "Rand2DElastic": lambda p, c: dict(spacing=(2, 2), magnitude_range=(0.0, 1.0), prob=1.0, rotate_range=p.pick([None, 0.3]), spatial_size=p.pick([None, c.sizes()]),
                                       mode=p.pick(MODES), padding_mode=p.pick(GRID_PAD)),
    "Rand3DElastic": lambda p, c: dict(sigma_range=(1.0, 2.0), magnitude_range=(0.0, 1.0), prob=1.0, rotate_range=p.pick([None, 0.3]), spatial_size=p.pick([None, c.sizes()]),
                                       mode=p.pick(MODES), padding_mode=p.pick(GRID_PAD)),
    "RandSimulateLowResolution": lambda p, c: dict(prob=1.0, zoom_range=(0.5, 1.0), downsample_mode=p.pick(["nearest", "area"]), align_corners=p.pick([None, True])),
    # ---- crop and pad
    "SpatialPad": lambda p, c: dict(spatial_size=c.sizes(), method=p.pick(["symmetric", "end"]), mode=p.pick(PAD)),
    "BorderPad": lambda p, c: dict(spatial_border=p.pick([p.int(0, 3), [p.int(0, 3) for _ in range(c.nd)], [p.int(0, 3) for _ in range(2 * c.nd)]]), mode=p.pick(PAD)),
    "DivisiblePad": lambda p, c: dict(k=p.pick([p.int(1, 5), [p.int(1, 5) for _ in range(c.nd)]]), mode=p.pick(PAD), method=p.pick(["symmetric", "end"])),
    "SpatialCrop": lambda p, c: dict(roi_center=[p.int(0, s) for s in c.shape], roi_size=c.sizes()) if p.bool() else dict(
        roi_start=[p.int(0, s) for s in c.shape], roi_end=[p.int(0, s + 2) for s in c.shape]),
    "CenterSpatialCrop": lambda p, c: dict(roi_size=p.pick([c.sizes(), p.int(1, 6), -1])),
    "CenterScaleCrop": lambda p, c: dict(roi_scale=p.pick([f(p, 0.1, 1.5), [f(p, 0.1, 1.5) for _ in range(c.nd)]])),
    "RandSpatialCrop": lambda p, c: dict(roi_size=c.sizes(1, 4), max_roi_size=p.pick([None, c.sizes(4, 9)]), random_center=p.bool(), random_size=p.bool()),
    "RandScaleCrop": lambda p, c: dict(roi_scale=f(p, 0.2, 1), max_roi_scale=p.pick([None, 1.0]), random_center=p.bool(), random_size=p.bool()),
    "RandSpatialCropSamples": lambda p, c: dict(roi_size=c.sizes(1, 4), num_samples=p.int(1, 3), random_center=p.bool(), random_size=p.bool()),
    "CropForeground": lambda p, c: dict(channel_indices=p.pick([None, 0]), margin=p.pick([0, 1, [1] * c.nd]), allow_smaller=p.bool(), return_coords=p.bool(),
                                        k_divisible=p.pick([1, 2, 4]), mode=p.pick(PAD[:4])),
    "RandWeightedCrop": lambda p, c: dict(spatial_size=c.sizes(1, 4), num_samples=p.int(1, 3), weight_map=c.mask()),
    "RandCropByPosNegLabel": lambda p, c: dict(spatial_size=c.sizes(1, 4), label=c.mask(), pos=p.pick([1.0, 0.0, 3.0]), neg=1.0, num_samples=p.int(1, 3),
                                               image_threshold=0.0, allow_smaller=p.bool()),
    "RandCropByLabelClasses": lambda p, c: dict(spatial_size=c.sizes(1, 4), ratios=p.pick([None, [1, 2, 0, 1]]), label=c.labels(), num_classes=4, num_samples=p.int(1, 3),
                                                allow_smaller=p.bool(), warn=False),
    "BoundingRect": lambda p, c: dict(),
    # ---- signals (channel, length)
    "SignalRandShift": lambda p, c: dict(mode=p.pick(["wrap", "constant", "reflect", "nearest"]), filling=0.0, boundaries=(-1.0, 1.0)),
    "SignalRandScale": lambda p, c: dict(boundaries=(-1.0, 1.0)),
    "SignalRandDrop": lambda p, c: dict(boundaries=(0.0, 1.0)),
    "SignalRandAddSine": lambda p, c: dict(boundaries=(0.1, 0.3), frequencies=(0.001, 0.02)),
    "SignalRandAddSquarePulse": lambda p, c: dict(boundaries=(0.01, 0.2), frequencies=(0.001, 0.02)),
    "SignalRandAddGaussianNoise": lambda p, c: dict(boundaries=(0.001, 0.02)),
    "SignalRandAddSinePartial": lambda p, c: dict(boundaries=(0.1, 0.3), frequencies=(0.001, 0.02), fraction=(0.01, 0.2)),
    "SignalRandAddSquarePulsePartial": lambda p, c: dict(boundaries=(0.01, 0.2), frequencies=(0.001, 0.02), fraction=(0.01, 0.2)),
    "SignalFillEmpty": lambda p, c: dict(replacement=f(p)),
    # ---- regularization (batch, channel, spatial...)
    "MixUp": lambda p, c: dict(batch_size=2, alpha=p.pick([1.0, 0.3])),
    "CutMix": lambda p, c: dict(batch_size=2, alpha=p.pick([1.0, 0.3])),
    "CutOut": lambda p, c: dict(batch_size=2, alpha=p.pick([1.0, 0.3])),
}
NAMES = list(ZOO)
LABEL = {"LabelToMask", "FgBgToIndices", "ClassesToIndices", "ConvertToMultiChannelBasedOnBratsClasses", "MapLabelValue",
         "KeepLargestConnectedComponent", "RemoveSmallObjects", "LabelFilter", "FillHoles", "LabelToContour", "DistanceTransformEDT",
         "BoundingRect", "CropForeground", "AsDiscrete", "VoteEnsemble"}
SIGNAL = {n for n in NAMES if n.startswith("Signal")}
BATCH = {"MixUp", "CutMix", "CutOut"}
STACK = {"MeanEnsemble", "VoteEnsemble"}
RGB = {"ForegroundMask"}
ONLY_2D = {"Rand2DElastic", "GridSplit", "UltrasoundConfidenceMapTransform", "ForegroundMask"}
ONE_CHANNEL = {"UltrasoundConfidenceMapTransform"}
NO_CHANNEL = {"ProbNMS"}  # takes a probability map without a channel axis
# The dictionary twin names some settings differently, or takes the extra arrays from the dictionary.
TWIN = {
    "CropForeground": lambda kw: (dict(kw, source_key="image"), {}),
    "ImageFilter": lambda kw: ({{"filter": "kernel", "filter_size": "kernel_size"}.get(k, k): v for k, v in kw.items()}, {}),
    "RandImageFilter": lambda kw: ({{"filter": "kernel", "filter_size": "kernel_size"}.get(k, k): v for k, v in kw.items()}, {}),
    "RandWeightedCrop": lambda kw: ({**{k: v for k, v in kw.items() if k != "weight_map"}, "w_key": "w"}, {"w": kw["weight_map"]}),
    "RandCropByPosNegLabel": lambda kw: ({**{k: v for k, v in kw.items() if k != "label"}, "label_key": "label"}, {"label": kw["label"]}),
    "RandCropByLabelClasses": lambda kw: ({**{k: v for k, v in kw.items() if k != "label"}, "label_key": "label"}, {"label": kw["label"]}),
}
# The twin stores its result under other keys, or returns other things than the image.
TWIN_OTHER_OUTPUT = {"SplitDim", "FgBgToIndices", "ClassesToIndices", "IntensityStats", "BoundingRect", "GridSplit", "CropForeground", "DataStats"}
ONLY_3D = {"Rand3DElastic"}
NOT_1D = {"ProbNMS"}
# Random transforms draw their noise with NumPy for arrays and PyTorch for tensors: the two inputs are not expected to agree.
NOISE = {"RandGaussianNoise", "RandRicianNoise", "RandKSpaceSpikeNoise", "RandGibbsNoise", "RandCoarseDropout", "RandCoarseShuffle", "MixUp", "CutMix",
         "CutOut", "RandSmoothFieldAdjustContrast", "RandSmoothFieldAdjustIntensity", "RandSmoothDeform", "RandIntensityRemap", "RandImageFilter",
         "RandBiasField", "RandHistogramShift"} | SIGNAL
TYPE_CHANGING = {"ToTensor", "EnsureType", "ToNumpy", "CastToType"}  # the output type is the setting, not the input type


def plain(value):
    """A transform's output as nested lists of float64 arrays (or strings), for comparison."""
    if isinstance(value, (MetaTensor, torch.Tensor)):
        return value.detach().cpu().numpy().astype(np.float64)
    if isinstance(value, np.ndarray):
        return value.astype(np.float64) if value.dtype.kind in "biuf" else value.astype(str)
    if isinstance(value, dict):
        return [plain(value[k]) for k in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (bool, int, float, np.number)):
        return np.float64(value)
    return repr(value)


def same(a, b, tol):
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, str) or isinstance(b, str):
        return True  # objects without values to compare
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind not in "biuf" or b.dtype.kind not in "biuf":
        return True
    if a.size == 0:
        return True
    scale = float(np.nanmax(np.abs(np.where(np.isfinite(a), a, 0.0)))) if a.size else 0.0
    return bool(np.allclose(a, b, rtol=tol, atol=tol * (1.0 + scale), equal_nan=True))


def first(value):
    while isinstance(value, list) and value:
        value = value[0]
    return value


def build_image(p, name, nd):
    ch = 3 if name in RGB else 1 if name in ONE_CHANNEL | NO_CHANNEL else p.int(1, 3)
    if name in SIGNAL:
        shape = [p.int(8, 40)]
    else:
        shape = [p.int(2, 9) for _ in range(nd)]
    c = Ctx(p, len(shape), ch, shape)
    n = ch * int(np.prod(shape))
    if name in LABEL:
        img = np.array([p.int(0, 3) for _ in range(n)], dtype=np.float32).reshape(ch, *shape)
    elif name in RGB:
        img = np.clip(np.abs(p.floats(n, 0.0, 1.0)), 0, 1).astype(np.float32).reshape(ch, *shape)
    else:
        img = p.floats(n, -5.0, 5.0).astype(np.float32).reshape(ch, *shape)
    if name in NO_CHANNEL:
        img = np.abs(img[0]) / 5.0
    if name in BATCH or name in STACK:
        img = np.stack([img, img[::-1].copy() if ch > 1 else (img + 1.0) % 4 if name in LABEL else img + 1.0])
    return c, img


def run(t, x, seed):
    if hasattr(t, "set_random_state"):
        t.set_random_state(seed)
    torch.manual_seed(seed)
    return t(x)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name = p.pick(NAMES)
    nd = 2 if name in ONLY_2D else 3 if name in ONLY_3D else p.pick([2, 3]) if name in NOT_1D else p.pick([2, 3, 1])
    seed = p.int(0, 10000)
    harness.feature("transform", name, nd)
    cls = getattr(T, name, None)
    if cls is None:
        return
    c, img = build_image(p, name, nd)
    kw = ZOO[name](p, c)
    if kw.get("sink_mode") == "min":
        # This mode leaves out 10% of the columns on each side, which needs 10 columns or more. No ultrasound image is narrower.
        img = np.tile(img, (1, 1, -(-10 // img.shape[-1])))
    shown = ", ".join(f"{k}={'<array>' if isinstance(v, np.ndarray) else repr(v)}" for k, v in kw.items())
    harness.note("transform", f"{name}({shown})")
    harness.note("image", f"shape {img.shape}, values {img.reshape(-1)[:24].tolist()}{' ...' if img.size > 24 else ''}", limit=600)
    harness.code(f"img = np.array({img.reshape(-1).tolist()}, dtype=np.float32).reshape{img.shape}", f"t = T.{name}({shown})",
                 "print(t(img.copy()))", "print(t(torch.as_tensor(img.copy())))", imports=["import numpy as np", "import torch", "import monai.transforms as T"])
    with harness.rejects(strict=True) as r:
        t = cls(**kw)
        before = img.copy()
        out_np = plain(run(t, img, seed))
    if not r.ok:
        return
    harness.feature("applied", name, nd)
    img = before.copy()
    again = plain(run(t, img.copy(), seed))
    harness.check(same(out_np, again, 1e-6), f"{name} gives different results for the same input, settings and random seed",
                  check="same call, same result", expected=first(out_np), got=first(again), why="Preprocessing must be reproducible.")
    if name not in NOISE and name not in TYPE_CHANGING:
        with harness.rejects(strict=True) as rt:
            out_t = plain(run(t, torch.as_tensor(img.copy()), seed))
        if rt.ok:
            harness.check(same(out_np, out_t, 2e-3), f"{name} gives different values for a NumPy array and a PyTorch tensor holding the same image",
                          check="NumPy equals PyTorch", expected=first(out_np), got=first(out_t),
                          why="MONAI documents both as supported inputs; the result should not depend on which one a pipeline happens to pass.")
    twin = getattr(T, name + "d", None)
    if twin is None or name in BATCH:
        return
    tkw, extra = TWIN[name](kw) if name in TWIN else (kw, {})
    tkw = {k: v for k, v in tkw.items() if k not in ("image_only", "return_coords", "return_clipping_values")}
    with harness.rejects(strict=True) as rd:
        out_d = run(twin(keys="image", **tkw), {"image": img.copy(), **extra}, seed)
    # Random twins draw their random numbers in another order, so only fixed transforms are compared.
    if not rd.ok or len(tkw) != len(kw) or name.startswith("Rand") or name in NOISE or name in TWIN_OTHER_OUTPUT:
        return
    got = out_d if isinstance(out_d, list) else [out_d]
    images = plain([g["image"] for g in got if isinstance(g, dict) and "image" in g])
    want = out_np if isinstance(out_np, list) and len(images) > 1 else [out_np]
    if images and len(images) == len(want):
        harness.check(same(want, images, 2e-3), f"{name}d gives a different image from {name} with the same settings and seed",
                      check="dictionary equals array", expected=first(want), got=first(images),
                      why="The dictionary transforms are documented as wrappers of the array transforms.")


def seeds():
    # integers are drawn from the end of the input: the last byte picks the transform, the one before it the dimension
    out = []
    for i in range(len(NAMES)):
        for d in (0, 1, 2):
            out.append(bytes(48) + bytes([d, i]))
            out.append(bytes([(5 * i + 11 * j + d) % 256 for j in range(64)]) + bytes([d, i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
