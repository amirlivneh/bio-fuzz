"""Calls that MONAI documents as refused: wrong settings, shapes that do not match, unknown names.

Each line of a table is a Python expression, then ``|``, then a phrase of the documented error. The expression is also
the script of the issue. Only a call that is accepted is a finding: MONAI may change the error, not the refusal.
"""

import warnings

from biofuzz import harness

SETUP = """\
import torch
import numpy as np
import monai
import monai.transforms as T
import monai.losses as L
import monai.metrics as M
import monai.inferers as I
import monai.networks.nets as N
import monai.networks.blocks as B
import monai.networks.layers as Y
image = torch.rand(1, 8, 8)  # one channel, 8 x 8
two = torch.rand(2, 8, 8)  # two channels
volume = torch.rand(1, 6, 6, 6)
batch = torch.rand(2, 2, 8, 8)  # two samples, two channels, 8 x 8
one = torch.rand(2, 1, 8, 8)  # two samples, one channel
labels = torch.nn.functional.one_hot(torch.arange(128).reshape(2, 8, 8) % 2).permute(0, 3, 1, 2).float()  # one-hot, two classes
features = torch.rand(4, 5)  # four samples, five features
scale = T.ScaleIntensity()
flip = T.Flip(0)"""

TABLES = {
    "intensity": """
T.RandShiftIntensity(offsets=(1, 2, 3)) | offsets should be
T.RandStdShiftIntensity(factors=(1, 2, 3)) | factors should be
T.RandScaleIntensityFixedMean(factors=(1, 2, 3)) | factors should be
T.RandScaleIntensity(factors=(1, 2, 3)) | factors should be
T.RandBiasField(degree=0) | degree
T.NormalizeIntensity(subtrahend=[1.0, 2.0, 3.0], channel_wise=True)(two) | subtrahend
T.NormalizeIntensity(divisor=[1.0, 2.0, 3.0], channel_wise=True)(two) | divisor
T.ThresholdIntensity(threshold='x') | threshold must be
T.ClipIntensityPercentiles(lower=None, upper=None) | must be provided
T.ClipIntensityPercentiles(lower=-1, upper=50) | [0, 100]
T.ClipIntensityPercentiles(lower=5, upper=101) | [0, 100]
T.ClipIntensityPercentiles(lower=60, upper=50) | greater than or equal
T.ClipIntensityPercentiles(lower=5, upper=95, sharpness_factor=0) | sharpness_factor
T.AdjustContrast(gamma='x') | gamma must be
T.RandAdjustContrast(gamma=0.4) | gamma
T.RandAdjustContrast(gamma=(1, 2, 3)) | gamma should be
T.ScaleIntensityRangePercentiles(lower=-1, upper=50, b_min=0, b_max=1) | [0, 100]
T.ScaleIntensityRangePercentiles(lower=5, upper=101, b_min=0, b_max=1) | [0, 100]
T.ScaleIntensityRangePercentiles(lower=5, upper=95, b_min=None, b_max=None, relative=True)(image) | relative
T.MaskIntensity(mask_data=None)(image) | mask_data
T.MaskIntensity(mask_data=torch.ones(3, 8, 8))(two) | mask
T.SavitzkyGolaySmooth(window_length=3, order=1, axis=-1) | axis
T.DetectEnvelope(axis=-1) | axis
T.RandHistogramShift(num_control_points=2) | num_control_points
T.RandHistogramShift(num_control_points=(3, 4, 5)) | pair
T.RandHistogramShift(num_control_points=(2, 5)) | num_control_points
T.GibbsNoise(alpha=1.5) | alpha
T.RandGibbsNoise(alpha=(0.1, 0.2, 0.3)) | length
T.RandGibbsNoise(alpha=(0.1, 1.5)) | interval
T.RandGibbsNoise(alpha=(0.6, 0.2)) | a < b
T.KSpaceSpikeNoise(loc=(1, 2), k_intensity=[1.0, 2.0]) |
T.KSpaceSpikeNoise(loc=[(1, 2), (3, 4)], k_intensity=[1.0]) | one intensity_factor
T.KSpaceSpikeNoise(loc=(0, 99, 99), k_intensity=1.0)(image) |
T.RandKSpaceSpikeNoise(intensity_range=((1, 2), (3, 4)), channel_wise=False) | channel_wise
T.RandCoarseDropout(holes=0, spatial_size=2) | holes
T.RandCoarseDropout(holes=1, spatial_size=2, fill_value=(1, 2, 3)) | fill value
T.ForegroundMask(threshold={'X': 1}) |
T.UltrasoundConfidenceMapTransform(mode='X') | Unknown mode
T.UltrasoundConfidenceMapTransform(sink_mode='x') | sink
T.UltrasoundConfidenceMapTransform(sink_mode='mask')(image) | mask must be provided
T.UltrasoundConfidenceMapTransform()(two) | correct shape
T.RandGaussianNoise(prob=1.0)(image, randomize=False) | randomize
T.RandGaussianSharpen(prob=1.0)(image, randomize=False) | randomize
""",
    "crop and compose": """
T.BorderPad(spatial_border=[1.5])(image) | only ints
T.BorderPad(spatial_border=[1, 2, 3, 4, 5])(image) |
T.SpatialCrop(roi_slices=[slice(0, 4, 2), slice(0, 4)]) | slice steps
T.SpatialCrop() | please specify
T.SpatialCrop(roi_center='ab', roi_size=2) | strings
T.SpatialCrop(roi_center=[1, 2, 3], roi_size=[1, 2]) | matching lengths
T.RandSpatialCrop(roi_size=6, max_roi_size=4, random_size=True)(image) | larger than max
T.RandSpatialCropSamples(roi_size=2, num_samples=0) | num_samples
T.RandWeightedCrop(spatial_size=2)(image) | weight map
T.RandCropByPosNegLabel(spatial_size=2, pos=-1) | nonnegative
T.RandCropByPosNegLabel(spatial_size=2, pos=0, neg=0) | Incompatible
T.RandCropByPosNegLabel(spatial_size=2)(image) | label must be provided
T.RandCropByLabelClasses(spatial_size=2, num_classes=2)(image) | label must not be None
T.Compose([flip], map_items='x') | map_items
T.Compose([flip, scale])(image, start=None) | cannot be None
T.Compose([flip, scale])(image, start=-1) | less than 0
T.Compose([flip, scale])(image, start=2, end=1) | less than 'end'
T.Compose([flip, scale])(image, end=5) | transform count
T.OneOf([flip, scale], weights=[1]) |
T.OneOf([flip, scale], weights=[1, -1]) | greater than or equal to zero
T.OneOf([flip, scale])(image, start=1) | OneOf requires 'start'
T.OneOf([flip, scale])(image, end=1) | OneOf requires 'end'
T.RandomOrder([flip, scale])(image, start=1) | RandomOrder requires 'start'
T.RandomOrder([flip, scale])(image, end=1) | RandomOrder requires 'end'
T.SomeOf([flip, scale], weights=[1]) | len(weights)
T.SomeOf([flip, scale], weights=[1, -1]) | greater than or equal to zero
T.SomeOf([flip, scale])(image, start=1) | SomeOf requires 'start'
T.SomeOf([flip, scale])(image, end=1) | SomeOf requires 'end'
""",
    "utility": """
T.AsChannelLast(channel_dim=-2) | invalid channel dimension
T.EnsureChannelFirst()(np.ones((8, 8))) | channel
T.RepeatChannel(repeats=0) | greater than 0
T.RemoveRepeatedChannel(repeats=0) | greater than 0
T.SqueezeDim(dim=1.5) | dim must be
T.DataStats(prefix=1) | prefix must be
T.DataStats(additional_info=1) | additional_info
T.Lambda(func=1) | func must be
T.Lambda()(image, func=1) | func must be
T.ConvertToMultiChannelBasedOnBratsClasses(et_label=1) | et_label
T.AddExtremePointsChannel()(image) | requires a label
T.AddExtremePointsChannel()(image, label=two) | single channel
T.MapLabelValue(orig_labels=[1, 2], target_labels=[1]) | same length
T.IntensityStats(ops=['mean'], key_prefix='x')(image, mask=np.ones((1, 4, 4), dtype=bool)) | same shape
T.IntensityStats(ops=['mean'], key_prefix='x')(image, mask=np.ones((1, 8, 8))) | bool array
T.IntensityStats(ops=[1], key_prefix='x')(image) | ops must be
T.ToDevice(device='cpu')(np.ones((1, 8, 8))) | PyTorch Tensor
T.AddCoordinateChannels(spatial_dims=(0, 5))(image) | spatial_dims
T.ImageFilter('mean', filter_size=4) | uneven
T.ImageFilter('mean') | filter_size
T.ImageFilter('mystery', filter_size=3) | Supported filters
T.ImageFilter(torch.ones(1, 1, 1, 1)) | 1D, 2D, and 3D
T.ImageFilter(5) |
T.ImageFilter('gauss', filter_size=3) | sigma
T.ImageFilter('savitzky_golay', filter_size=3) | order
T.ApplyTransformToPoints(invert_affine=True)(torch.rand(1, 4, 3)) | affine must be provided
T.ApplyTransformToPoints(affine=torch.eye(4))(torch.rand(4, 3)) | data should be in shape
T.ApplyTransformToPoints(affine=torch.eye(5))(torch.rand(1, 4, 3)) | affine should be in shape
""",
    "spatial": """
T.ResampleToMatch()(image, img_dst=None) | img_dst
T.Spacing(pixdim=1.0, min_pixdim=2.0, max_pixdim=1.0) | min_pixdim
T.Spacing(pixdim=2.0)(torch.rand(3)) | spatial dimension
T.Spacing(pixdim=2.0, recompute_affine=True)(image, lazy=True) | recompute_affine
T.Orientation() | Incompatible values
T.Orientation(axcodes='RAS')(torch.rand(3)) | spatial dimension
T.Orientation(axcodes='R')(volume) |
T.Resize(spatial_size=(4,))(image) |
T.Resize(spatial_size=(4, 4), size_mode='longest')(image) | int number
T.Rotate90(spatial_axes=(0, 1, 2)) | spatial_axes
T.RandZoom(min_zoom=(0.5, 0.5), max_zoom=(1.0,)) |
T.AffineGrid()() | Incompatible values
T.RandAffine(prob=1.0, rotate_range=((0.1, 0.2, 0.3),), spatial_size=(8, 8))(image) | 2 elements
T.GridDistortion(num_cells=2, distort_steps=[(1.0, 1.0, 1.0)])(image) | distort_steps
T.GridSplit(grid=(2, 2), size=16)(image) | smaller than the requested
T.GridPatch(patch_size=(4, 4), num_patches=2, sort_fn='middle')(image) |
T.RandGridPatch(patch_size=(4, 4), num_patches=2, sort_fn='middle')(image) |
T.RandSmoothFieldAdjustContrast(spatial_size=(8, 8), rand_size=(3, 3), gamma=(1, 2, 3)) | gamma
T.RandSmoothFieldAdjustIntensity(spatial_size=(8, 8), rand_size=(3, 3), gamma=(1, 2, 3)) | gamma
T.RandSmoothDeform(spatial_size=(8, 8), rand_size=(3, 3), def_range=(1, 2, 3)) | def_range
""",
    "post": """
T.Activations(other=1) | other must be
T.Activations()(two, sigmoid=True, softmax=True) | Incompatible values
T.Activations()(two, other=1) | other must be
T.AsDiscrete(to_onehot=True) | to_onehot
T.AsDiscrete()(image, to_onehot=True) | to_onehot
T.AsDiscrete()(image, to_onehot=2.5) | must be an integer
T.LabelFilter(applied_labels=1)('image') | can not handle
T.LabelToContour(kernel_type='Sobel') | Laplace
T.GenerateHeatmap(sigma=(1.0, 0.0), spatial_shape=(8, 8)) | positive
T.GenerateHeatmap(sigma=0.0, spatial_shape=(8, 8)) | positive
T.GenerateHeatmap(truncated=0.0, spatial_shape=(8, 8)) | positive
T.GenerateHeatmap(dtype=torch.int32, spatial_shape=(8, 8)) | floating-point
T.GenerateHeatmap(spatial_shape=(8, 8))(torch.rand(3)) |
T.GenerateHeatmap(spatial_shape=(8, 8))(torch.rand(3, 4)) | 2D or 3D
T.GenerateHeatmap()(torch.rand(3, 2)) | spatial_shape
T.GenerateHeatmap(spatial_shape=(8, 8, 8))(torch.rand(3, 2)) |
T.GenerateHeatmap(sigma=(1.0, 1.0, 1.0), spatial_shape=(8, 8))(torch.rand(3, 2)) | sigma
T.ProbNMS(prob_threshold=-0.1) | prob_threshold
T.ProbNMS(spatial_dims=2, box_size=(3, 3, 3)) | box_size
T.ProbNMS(spatial_dims=2, box_size=0) | box_size
T.Invert(transform=T.ToTensor) |
T.SobelGradients(kernel_size=1) | at least three
T.SobelGradients(kernel_size=4) | odd number
T.SobelGradients(dtype=torch.int32) | floating
T.SobelGradients(spatial_axes=5)(image) |
""",
    "losses": """
L.DiceLoss(other_act=1) | other_act
L.DiceLoss(sigmoid=True, softmax=True) | Incompatible values
L.DiceLoss()(batch, one) | different shape
L.DiceLoss(weight=[1.0, 2.0, 3.0])(batch, labels) |
L.DiceLoss(weight=[1.0, -2.0])(batch, labels) | no less than 0
L.DiceLoss(reduction='median') | median
L.MaskedDiceLoss(other_act=1) | other_act
L.MaskedDiceLoss(sigmoid=True, softmax=True) | Incompatible values
L.MaskedDiceLoss(sigmoid=True, other_act=torch.tanh) | Incompatible values
L.GeneralizedDiceLoss(other_act=1) | other_act
L.GeneralizedDiceLoss(sigmoid=True, softmax=True) | Incompatible values
L.GeneralizedDiceLoss()(batch, one) | differing shape
L.GeneralizedWassersteinDiceLoss(dist_matrix=np.ones((2, 3))) | C x C
L.GeneralizedWassersteinDiceLoss(dist_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), weighting_mode='x') | weighting_mode
L.DiceCELoss(lambda_dice=-1.0) | lambda_dice
L.DiceCELoss(lambda_ce=-1.0) | lambda_ce
L.DiceCELoss()(batch, labels[:, 0]) |
L.DiceCELoss()(batch, torch.rand(2, 3, 8, 8)) |
L.DiceFocalLoss(lambda_dice=-1.0) | lambda_dice
L.DiceFocalLoss(lambda_focal=-1.0) | lambda_focal
L.DiceFocalLoss()(batch, labels[:, 0]) |
L.DiceFocalLoss()(batch, torch.rand(2, 3, 8, 8)) |
L.GeneralizedDiceFocalLoss(lambda_gdl=-1.0) | lambda_gdl
L.GeneralizedDiceFocalLoss(lambda_focal=-1.0) | lambda_focal
L.GeneralizedDiceFocalLoss()(batch, labels[:, 0]) |
L.GeneralizedDiceFocalLoss()(batch, torch.rand(2, 3, 8, 8)) |
L.FocalLoss()(batch, one) | different shape
L.FocalLoss(weight=[1.0, 2.0])(one, one) | single-channel
L.FocalLoss(weight=[1.0, 2.0, 3.0])(batch, labels) |
L.FocalLoss(weight=[1.0, -2.0])(batch, labels) | non-negative
L.FocalLoss(weight=-1.0)(batch, labels) | non-negative
L.FocalLoss(alpha=[0.1, 0.2, 0.3])(batch, labels) |
L.FocalLoss(alpha=[0.1, 0.2, 0.3], use_softmax=True)(batch, labels) |
L.TverskyLoss(other_act=1) | other_act
L.TverskyLoss(sigmoid=True, softmax=True) | Incompatible values
L.TverskyLoss()(batch, one) | differing shape
L.AsymmetricUnifiedFocalLoss()(torch.rand(2, 2), torch.rand(2, 2)) | 4 or 5
L.HausdorffDTLoss(other_act=1) | other_act
L.HausdorffDTLoss(sigmoid=True, softmax=True) | Incompatible values
L.HausdorffDTLoss()(torch.rand(2, 1, 8), torch.rand(2, 1, 8)) | Only 2D
L.HausdorffDTLoss()(batch, one) | different shape
L.LocalNormalizedCrossCorrelationLoss(spatial_dims=4) | Unsupported ndim
L.LocalNormalizedCrossCorrelationLoss(spatial_dims=2, kernel_size=4) | odd
L.LocalNormalizedCrossCorrelationLoss(spatial_dims=3)(batch, batch) | spatial dimensions
L.LocalNormalizedCrossCorrelationLoss(spatial_dims=2)(batch, one) | differing shape
L.GlobalMutualInformationLoss(num_bins=0) | num_bins
L.GlobalMutualInformationLoss(num_bins=1) | num_bins
L.GlobalMutualInformationLoss(sigma_ratio=0.0) | sigma_ratio
L.GlobalMutualInformationLoss(kernel_type='b-spline', num_bins=4) | num_bins
L.GlobalMutualInformationLoss()(batch, one) | differing shape
L.BendingEnergyLoss()(torch.rand(2, 2)) | Expecting 3-d
L.BendingEnergyLoss()(torch.rand(1, 2, 2, 8)) | must be > 2
L.BendingEnergyLoss()(one) |
L.DiffusionLoss()(torch.rand(2, 2)) | Expecting 3-d
L.DiffusionLoss()(torch.rand(1, 2, 2, 8)) | must be > 2
L.DiffusionLoss()(one) |
L.MaskedLoss(loss=1) | not callable
L.MaskedLoss(loss=L.DiceLoss)(batch, labels, mask=torch.ones(3, 1, 8, 8)) | Batch size of mask
L.MaskedLoss(loss=L.DiceLoss)(batch, labels, mask=torch.ones(2, 2, 8, 8)) | one channel
L.SoftclDiceLoss(other_act=1) | other_act
L.SoftclDiceLoss(sigmoid=True, softmax=True) | Incompatible values
L.SoftclDiceLoss(iter_=1.5) | integer
L.SoftclDiceLoss(iter_=-1) | non-negative
L.SoftclDiceLoss(smooth=0.0) | positive
L.SoftclDiceLoss()(batch, one) | different shape
L.SoftDiceclDiceLoss(alpha=2.0) | alpha
L.SoftDiceclDiceLoss()(batch, labels[:, 0]) |
L.SoftDiceclDiceLoss()(batch, torch.rand(2, 3, 8, 8)) |
L.ContrastiveLoss(compute_dtype=torch.int32) | compute_dtype
L.ContrastiveLoss()(batch, batch) |
L.ContrastiveLoss()(features, features[:, :3]) | differing shape
L.BoxGIoULoss()(torch.rand(3, 6), torch.rand(2, 6)) | different shape
L.BarlowTwinsLoss()(batch, batch) |
L.BarlowTwinsLoss()(features, features[:, :3]) | differing shape
L.BarlowTwinsLoss()(features[:1], features[:1]) |
""",
    "metrics": """
M.DiceMetric()(torch.rand(2, 2), torch.rand(2, 2)) | 3 dimensions
M.MeanIoU()(torch.rand(2, 2), torch.rand(2, 2)) | 3 dimensions
M.compute_iou(labels, one) | same shapes
M.compute_generalized_dice(torch.rand(2, 2), torch.rand(2, 2)) | 3 dimensions
M.compute_generalized_dice(labels, one) | same sha
M.HausdorffDistanceMetric()(torch.rand(2, 2), torch.rand(2, 2)) | three dimensions
M.compute_hausdorff_distance(labels, one, include_background=True) | same shapes
M.compute_hausdorff_distance(labels, labels, include_background=True, percentile=101) | percentile
M.compute_hausdorff_distance(labels, labels, include_background=True, distance_metric='x') |
M.compute_hausdorff_distance(labels, labels, include_background=True, spacing=[1.0, 1.0, 1.0]) | spacing
M.compute_hausdorff_distance(labels, labels, include_background=True, spacing=[[1.0, 1.0], [1.0]]) | spacing
M.compute_hausdorff_distance(labels, labels, include_background=True, spacing=[[1.0, 1.0]]) | spacing
M.SurfaceDistanceMetric()(torch.rand(2, 2), torch.rand(2, 2)) | three dimensions
M.compute_average_surface_distance(labels, one, include_background=True) | same shapes
M.compute_surface_dice(torch.rand(2, 2, 8), torch.rand(2, 2, 8), class_thresholds=[1.0, 1.0]) | one-hot
M.compute_surface_dice(labels, one, class_thresholds=[1.0, 1.0], include_background=True) |
M.compute_surface_dice(labels, labels, class_thresholds=[1.0], include_background=True) |
M.compute_surface_dice(labels, labels, class_thresholds=[1.0, float('inf')], include_background=True) | finite
M.compute_surface_dice(labels, labels, class_thresholds=[1.0, -1.0], include_background=True) | >= 0
M.ConfusionMatrixMetric()(torch.ones(2), torch.ones(2)) | two dimensions
M.get_confusion_matrix(labels, one) | same shapes
M.compute_confusion_matrix_metric('sensitivity', torch.rand(2, 2, 3)) | should be 4
M.compute_confusion_matrix_metric('mystery', torch.rand(2, 2, 4)) | not implemented
M.compute_roc_auc(batch, batch) |
M.compute_roc_auc(torch.rand(4), torch.ones(4, 2, 2)) | Targets
M.compute_roc_auc(torch.rand(4, 2), torch.ones(4, 3)) | do not match
M.compute_average_precision(batch, batch) |
M.compute_average_precision(torch.rand(4), torch.ones(4, 2, 2)) | Targets
M.compute_average_precision(torch.rand(4, 2), torch.ones(4, 3)) | do not match
M.MSEMetric()(batch, one) | shapes dont match
M.MSEMetric()(torch.rand(3), torch.rand(3)) | batch dimension
M.SSIMMetric(spatial_dims=2)(torch.rand(1, 1, 8, 8, 8), torch.rand(1, 1, 8, 8, 8)) |
M.SSIMMetric(spatial_dims=3)(batch, batch) |
M.MultiScaleSSIMMetric(spatial_dims=2)(torch.rand(1, 1, 8, 8, 8), torch.rand(1, 1, 8, 8, 8)) |
M.MultiScaleSSIMMetric(spatial_dims=3)(batch, batch) |
M.MultiScaleSSIMMetric(spatial_dims=2)(batch, batch) |
M.FIDMetric()(batch, batch) | number images
M.MMDMetric()(batch[:1], batch[:1]) | two samples
M.MMDMetric()(batch, one) |
M.PanopticQualityMetric(num_classes=2)(batch, one) | same shapes
M.PanopticQualityMetric(num_classes=2)(one, one) |
M.PanopticQualityMetric(num_classes=2)(torch.ones(2, 2, 4), torch.ones(2, 2, 4)) |
M.compute_panoptic_quality(torch.ones(8, 8), torch.ones(4, 4)) | same shapes
M.compute_panoptic_quality(torch.ones(8, 8), torch.ones(8, 8), match_iou_threshold=0.0) | match_iou_threshold
M.compute_panoptic_quality(torch.ones(8, 8), torch.ones(8, 8), metric_name='x') | metric name
monai.metrics.panoptic_quality.compute_mean_iou(torch.rand(2, 3)) |
M.CumulativeAverage().append(torch.ones(3), count=torch.ones(2)) |
""",
    "inferers": """
I.PatchInferer(splitter=1) |
I.PatchInferer(splitter=None, merger_cls='Mystery') | does not exist
I.PatchInferer(splitter=None, merger_cls=dict) | subclass of `Merger`
I.PatchInferer(splitter=None, preprocessing=1) | callable
I.PatchInferer(splitter=None, postprocessing=1) | callable
I.PatchInferer(splitter=None, batch_size=0) | positive number
I.PatchInferer(splitter=None)(batch, lambda x: x) |
I.SlidingWindowInferer(roi_size=4)(batch, lambda x, c: x, condition=one) | match shape
I.SaliencyInferer(cam_name='x', target_layers='a') | cam_name
I.SliceInferer(roi_size=(4, 4), spatial_dim=3)(volume[None], lambda x: x) | spatial_dim
I.SliceInferer(roi_size=(4, 4, 4), spatial_dim=0)(volume[None], lambda x: x) |
I.sliding_window_inference(batch, (4, 4, 4), 1, lambda x: x) |
I.sliding_window_inference(batch, 4, 1, lambda x: x, overlap=1.0) | overlap must be
I.sliding_window_inference(batch, 4, 1, lambda x: x, overlap=-0.5) | overlap must be
I.sliding_window_inference(batch, 4, 1, lambda x: x, buffer_steps=1, buffer_dim=5) | buffer_dim
I.SlidingWindowSplitter(patch_size=4, overlap=1.0) |
I.SlidingWindowSplitter(patch_size=4, overlap=-1) | negative
I.SlidingWindowSplitter(patch_size=4, filter_fn=lambda x: True) |
I.SlidingWindowSplitter(patch_size=4, filter_fn=1) |
list(I.SlidingWindowSplitter(patch_size=4, overlap=5)(batch)) | overlap
list(I.SlidingWindowSplitter(patch_size=4, offset=-5)(batch)) | offset
list(I.SlidingWindowSplitter(patch_size=4, offset=9)(batch)) | offset
list(I.SlidingWindowSplitter(patch_size=4)('image')) | should be a tensor
I.AvgMerger(merged_shape=None) | merged_shape
I.LatentDiffusionInferer(scheduler=None, ldm_latent_shape=[4, 4]) | latent_shape
""",
    "layers and blocks": """
Y.ChannelPad(spatial_dims=2, in_channels=4, out_channels=2, mode='pad') | Incompatible values
Y.separable_filtering('x', [torch.ones(3)]) | must be a torch.Tensor
Y.apply_filter('x', torch.ones(3, 3)) | must be a torch.Tensor
Y.apply_filter(torch.rand(1, 1, 2, 2, 2, 2), torch.ones(3)) | up to 3
Y.apply_filter(batch, torch.ones(3)) |
Y.SavitzkyGolayFilter(window_length=3, order=3) | less than window_length
Y.SavitzkyGolayFilter(window_length=4, order=1) | odd
Y.SavitzkyGolayFilter(window_length=3, order=1, axis=7)(batch) | Invalid axis
Y.SavitzkyGolayFilter(window_length=3, order=1)(batch.to(torch.complex64)) | real
Y.HilbertTransform(axis=7)(batch) | Invalid axis
Y.HilbertTransform(n=0)(batch) | positive
Y.HilbertTransform()(batch.to(torch.complex64)) | real
Y.median_filter('x') | not a torch.Tensor
Y.GaussianFilter(spatial_dims=2, sigma=[1.0, 1.0, 1.0]) |
Y.AffineTransform()(batch, 'x') | theta must be
Y.AffineTransform()(batch, torch.rand(3)) | theta must be
Y.AffineTransform()(batch, torch.eye(3, dtype=torch.int64)) | floating point
Y.AffineTransform()('x', torch.eye(3)) | src must be
Y.AffineTransform()(torch.rand(2, 1, 8), torch.eye(3)) | src dimension
Y.AffineTransform()(batch, torch.eye(3).repeat(3, 1, 1)) |
B.UpSample(spatial_dims=2, mode='deconv') | in_channels needs
B.UpSample(spatial_dims=2, mode='deconvgroup') | in_channels needs
B.UpSample(spatial_dims=2, in_channels=2, out_channels=4, mode='nontrainable', pre_conv=None) |
B.SubpixelUpsample(spatial_dims=2, in_channels=4, scale_factor=0) | scale_factor
B.SubpixelUpsample(spatial_dims=2, in_channels=None) | in_channels
B.PatchEmbeddingBlock(1, 8, 4, hidden_size=8, num_heads=2, spatial_dims=2, dropout_rate=2.0) | dropout_rate
B.PatchEmbeddingBlock(1, 8, 4, hidden_size=9, num_heads=2, spatial_dims=2) | divisible
B.PatchEmbeddingBlock(1, 4, 8, hidden_size=8, num_heads=2, spatial_dims=2) | smaller than img_size
B.PatchEmbeddingBlock(1, 9, 4, hidden_size=8, num_heads=2, spatial_dims=2, proj_type='perceptron') | perceptron
B.PatchEmbeddingBlock(1, 8, 4, hidden_size=8, num_heads=2, spatial_dims=2, pos_embed_type='x') |
B.PatchEmbed(spatial_dims=4) | 2 or 3
B.SABlock(hidden_size=8, num_heads=2, dropout_rate=2.0) | dropout_rate
B.SABlock(hidden_size=9, num_heads=2) | divisible
B.SABlock(hidden_size=8, num_heads=2, causal=True) | sequence_length
B.SABlock(hidden_size=8, num_heads=2, use_flash_attention=True, save_attn=True) |
B.SABlock(hidden_size=8, num_heads=2, use_flash_attention=True, rel_pos_embedding='decomposed', input_size=(2, 2)) | rel_pos_embedding
B.CrossAttentionBlock(hidden_size=8, num_heads=2, dropout_rate=2.0) | dropout_rate
B.CrossAttentionBlock(hidden_size=9, num_heads=2) | divisible
B.CrossAttentionBlock(hidden_size=8, num_heads=2, causal=True) | sequence_length
B.CrossAttentionBlock(hidden_size=8, num_heads=2, use_flash_attention=True, save_attn=True) |
B.MLPBlock(hidden_size=8, mlp_dim=16, dropout_rate=2.0) | dropout_rate
B.MLPBlock(hidden_size=8, mlp_dim=16, dropout_mode='x') | not a valid value
B.TransformerBlock(hidden_size=8, mlp_dim=16, num_heads=2, dropout_rate=2.0) | dropout_rate
B.TransformerBlock(hidden_size=9, mlp_dim=16, num_heads=2) | divisible
B.Warp()(torch.rand(1, 1, 8), torch.rand(1, 1, 8)) | unsupported spatial_dims
B.Warp()(batch, torch.rand(2, 2, 4, 4)) |
B.DVF2DDF(num_steps=0) | num_steps
B.ChannelSELayer(spatial_dims=2, in_channels=2, r=4) | r must be
monai.networks.to_norm_affine('x', (8, 8), (8, 8)) | must be a torch.Tensor
monai.networks.to_norm_affine(torch.eye(3), (8, 8), (8, 8)) | Nxdxd
monai.networks.to_norm_affine(torch.eye(3)[None], (8, 8, 8), (8, 8)) | suggests
monai.networks.utils.pixelunshuffle(batch, spatial_dims=2, scale_factor=3) |
""",
    "networks": """
N.UNet(spatial_dims=2, in_channels=1, out_channels=1, channels=(4,), strides=()) | no less than 2
N.UNet(spatial_dims=2, in_channels=1, out_channels=1, channels=(4, 8, 16), strides=(2,)) | strides
N.UNet(spatial_dims=2, in_channels=1, out_channels=1, channels=(4, 8), strides=(2,), kernel_size=(3, 3, 3)) | kernel_size
N.UNet(spatial_dims=2, in_channels=1, out_channels=1, channels=(4, 8), strides=(2,), up_kernel_size=(3, 3, 3)) | up_kernel_size
N.VNet(spatial_dims=4) | 2 or 3
N.VNet(spatial_dims=2, in_channels=3) |
N.DynUNet(2, 1, 1, [3, 3], [1, 2], [2]) |
N.DynUNet(2, 1, 1, [3, 3, (3, 3, 3)], [1, 2, 2], [2, 2]) |
N.DynUNet(2, 1, 1, [3, 3, 3], [1, 2, (2, 2, 2)], [2, 2]) |
N.DynUNet(2, 1, 1, [3, 3, 3], [1, 2, 2], [2, 2], deep_supervision=True, deep_supr_num=2) | deep_supr_num
N.DynUNet(2, 1, 1, [3, 3, 3], [1, 2, 2], [2, 2], deep_supervision=True, deep_supr_num=0) | deep_supr_num
N.DynUNet(2, 1, 1, [3, 3, 3], [1, 2, 2], [2, 2], filters=[4]) | length of filters
N.SegResNet(spatial_dims=4) | 2 or 3
N.UNETR(in_channels=1, out_channels=1, img_size=16, spatial_dims=2, dropout_rate=2.0) | dropout_rate
N.UNETR(in_channels=1, out_channels=1, img_size=16, spatial_dims=2, hidden_size=10, num_heads=3) | divisible
N.SwinUNETR(in_channels=1, out_channels=1, spatial_dims=4) | 2 or 3
N.SwinUNETR(in_channels=1, out_channels=1, drop_rate=2.0) | dropout rate
N.SwinUNETR(in_channels=1, out_channels=1, attn_drop_rate=2.0) | attention dropout
N.SwinUNETR(in_channels=1, out_channels=1, dropout_path_rate=2.0) | drop path
N.SwinUNETR(in_channels=1, out_channels=1, feature_size=13) | divisible by 12
N.DenseNet121(spatial_dims=3, in_channels=1, out_channels=2, pretrained=True) |
N.DenseNet264(spatial_dims=2, in_channels=1, out_channels=2, pretrained=True) |
N.ResNet(block='x', layers=[1, 1, 1, 1], block_inplanes=[4, 8, 16, 32]) | Unknown block
N.ResNetFeatures('resnet7', pretrained=False) | invalid model_name
N.EfficientNetBN('efficientnet-b99') | invalid model_name
N.EfficientNetBNFeatures('efficientnet-b99') | invalid model_name
N.get_efficientnet_image_size('efficientnet-b99') | invalid model_name
N.drop_connect(batch, p=2.0, training=True) | range of [0, 1]
N.AutoEncoder(spatial_dims=2, in_channels=1, out_channels=1, channels=(4, 8), strides=(2,)) | matching number
N.ViT(in_channels=1, img_size=8, patch_size=4, spatial_dims=2, dropout_rate=2.0) | dropout_rate
N.ViT(in_channels=1, img_size=8, patch_size=4, spatial_dims=2, hidden_size=10, num_heads=3) | divisible
N.ViTAutoEnc(in_channels=1, img_size=8, patch_size=3, spatial_dims=2) |
N.AutoencoderKL(spatial_dims=2, channels=(5,), num_res_blocks=(1,), attention_levels=(False,), norm_num_groups=4) | multiple of
N.AutoencoderKL(spatial_dims=2, channels=(4, 8), num_res_blocks=1, attention_levels=(False,), norm_num_groups=4) | same size
N.AutoencoderKL(spatial_dims=2, channels=(4, 8), num_res_blocks=(1,), attention_levels=(False, False), norm_num_groups=4) |
N.VQVAE(spatial_dims=2, in_channels=1, out_channels=1, channels=(4, 8), num_res_channels=(4,)) |
N.VQVAE(spatial_dims=2, in_channels=1, out_channels=1, channels=(4,), num_res_channels=4, downsample_parameters=(2, 4, 1)) | downsample_parameters
N.VQVAE(spatial_dims=2, in_channels=1, out_channels=1, channels=(4,), num_res_channels=4, downsample_parameters=(2, 4, 1, 1), upsample_parameters=(2, 4, 1, 1)) | upsample_parameters
N.DiffusionModelUNet(spatial_dims=2, in_channels=1, out_channels=1, with_conditioning=True) |
N.DiffusionModelUNet(spatial_dims=2, in_channels=1, out_channels=1, cross_attention_dim=4) |
N.DiffusionModelUNet(spatial_dims=2, in_channels=1, out_channels=1, dropout_cattn=2.0) | Dropout
N.DiffusionModelUNet(spatial_dims=2, in_channels=1, out_channels=1, channels=(5,), attention_levels=(False,), norm_num_groups=4) | multiple of
N.DiffusionModelUNet(spatial_dims=2, in_channels=1, out_channels=1, channels=(4, 8), attention_levels=(False,), norm_num_groups=4) | same size
N.DiffusionModelUNet(spatial_dims=2, in_channels=1, out_channels=1, channels=(4, 8), attention_levels=(False, True), norm_num_groups=4, num_head_channels=(4,)) |
N.DiffusionModelUNet(spatial_dims=2, in_channels=1, out_channels=1, channels=(4, 8), attention_levels=(False, False), norm_num_groups=4, num_res_blocks=(1,)) |
N.ControlNet(spatial_dims=2, in_channels=1, with_conditioning=True) |
N.ControlNet(spatial_dims=2, in_channels=1, cross_attention_dim=4) | with_conditioning
N.ControlNet(spatial_dims=2, in_channels=1, channels=(5,), attention_levels=(False,), norm_num_groups=4) |
N.ControlNet(spatial_dims=2, in_channels=1, channels=(4, 8), attention_levels=(False,), norm_num_groups=4) |
N.MILModel(num_classes=2, mil_mode='x', pretrained=False) | mil_mode
N.FlexibleUNet(in_channels=1, out_channels=1, backbone='x') |
N.FlexibleUNet(in_channels=1, out_channels=1, backbone='efficientnet-b0', spatial_dims=4) | 2 or 3
N.HoVerNet(out_classes=200) | exceeds maximum
N.HoVerNet(out_classes=1) | nuclear type classes
N.HoVerNet(dropout_prob=2.0) | Dropout
""",
}
CASES = [(group, *(part.strip() for part in line.rsplit("|", 1))) for group, table in TABLES.items() for line in table.strip().splitlines()]


def documented_refusals(p):
    """One documented refusal: the call must raise an error."""
    import torch

    group, call, phrase = CASES[p.int(0, len(CASES) - 1)]
    harness.feature("refusal", call)
    harness.code("# a call that MONAI documents as refused", *SETUP.splitlines(), f"print({call})")
    accepted = True
    with torch.random.fork_rng(devices=[]), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.manual_seed(p.int(0, 255))
        names: dict = {}
        exec(SETUP, names)  # noqa: S102 - the fixed text above
        try:
            eval(call, names)  # noqa: S307 - a fixed line of the tables above
        except Exception as e:  # noqa: BLE001 - every refusal is right; another error than the documented one is only a hint for the fuzzer
            accepted = False
            harness.feature("refusal error", "documented" if phrase in str(e) else "other")
    harness.check(not accepted, f"MONAI accepts a call that it documents as refused ({group}): {call}", check=f"refusal: {call}",
                  expected=f"an error that names {phrase!r}" if phrase else "an error", got="accepted",
                  why="A documented refusal protects the user from a wrong analysis. A call that passes hides the mistake.", priority=harness.LOW)
