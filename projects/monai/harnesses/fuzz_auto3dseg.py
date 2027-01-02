#!/usr/bin/env python3
"""Fuzz MONAI's Auto3DSeg data analysis: the dataset report must match the data.

Auto3DSeg reads a whole dataset, writes a statistics report and picks network and training
settings from it (patch size, spacing, intensity ranges). A wrong number in the report gives a
wrongly configured model with no error. Each number is compared with a direct NumPy computation.

1. One case through ``SegSummarizer``: image shape, channels, spacing, size in millimetres and
   intensity statistics; statistics of the voxels under the label; per label the share of voxels,
   the intensity statistics, the number of connected components and their bounding boxes; the
   intensity histogram.
2. A dataset summary: the summary of the case reports gives the extremes and means of the cases,
   the sum of the histograms and the union of the labels. It does not depend on the case order.
3. ``DataAnalyzer`` on NIfTI files: every case in the data list is in the report, with its shape,
   and the report file holds what the call returns. YAML and JSON reports agree.
4. Helpers: ``concat_val_to_np``, ``concat_multikeys_to_dict``, ``datafold_read``,
   ``verify_report_format``, the command-line builders and ``get_label_ccp``.
"""

import copy
import json
import logging
import os
import shlex
import shutil
import tempfile
import warnings

from biofuzz import harness
import nibabel as nib
import numpy as np
from scipy import ndimage
import yaml

with harness.instrumented_imports("monai"):
    import torch

    from monai.apps.auto3dseg import DataAnalyzer
    from monai.auto3dseg import SegSummarizer
    from monai.apps.auto3dseg.ensemble_builder import AlgoEnsembleBestByFold, AlgoEnsembleBestN, AlgoEnsembleBuilder
    from monai.auto3dseg.analyzer import FgImageStats, ImageHistogram, ImageStats, LabelStats
    from monai.auto3dseg.operations import SampleOperations, SummaryOperations
    from monai.auto3dseg.utils import (
        _prepare_cmd_bcprun,
        _prepare_cmd_default,
        _prepare_cmd_torchrun,
        check_and_set_optional_args,
        concat_multikeys_to_dict,
        concat_val_to_np,
        datafold_read,
        get_foreground_image,
        get_label_ccp,
        list_to_python_fire_arg_str,
        verify_report_format,
    )
    from monai.data import MetaTensor

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["case", "summary", "analyzer", "utils"]
WORK = tempfile.mkdtemp(prefix="fuzz_auto3dseg_")
WHY = ("Auto3DSeg chooses the network, the patch size, the resampling and the intensity normalisation from this report. "
       "A wrong number in the report configures a wrong model with no error.")
SPACINGS = [1.0, 0.5, 2.0, 3.0, 0.75]


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


LATE = []  # checks that known problems fail; they run after every other check of the input


def late(cond, summary, name, expected=None, got=None):
    LATE.append((bool(cond), summary, name, expected, got))


def close(a, b, tol=1e-3):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.allclose(a, b, rtol=tol, atol=tol)


def case(p, seed, name="case", channels=None, labels=True):
    """One image (channel first) and one label map, with a text description for the report."""
    shape = [p.int(2, 7) for _ in range(3)]
    channels = channels or p.int(1, 3)
    spacing = [p.pick(SPACINGS) for _ in range(3)]
    rng = np.random.default_rng(seed)
    kind = p.pick(["positive", "signed", "border of zeros", "constant", "positive"])  # an image of zeros only has no foreground to report
    image = rng.integers(1, 60, [channels] + shape).astype(np.float32)
    if kind == "signed":
        image -= 30
    elif kind == "border of zeros":
        image[:, :1] = 0
        image[:, :, -1:] = 0
    elif kind == "constant":
        image[:] = 7
    label = np.zeros(shape, dtype=np.float32)
    layout = p.pick(["blocks", "empty", "full", "random", "two parts"]) if labels else "empty"
    classes = p.int(1, 3)
    if layout == "blocks":
        for c in range(1, classes + 1):
            lo = [p.int(0, s - 1) for s in shape]
            hi = [p.int(l + 1, s) for l, s in zip(lo, shape)]
            label[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = c
    elif layout == "full":
        label[:] = classes
    elif layout == "random":
        label = rng.integers(0, classes + 1, shape).astype(np.float32)
    elif layout == "two parts":
        label[0, 0, 0] = 1
        label[-1, -1, -1] = 1
    harness.note(name, dict(shape=shape, channels=channels, spacing=spacing, image=kind, label=layout, classes=classes, seed=seed))
    affine = np.diag(spacing + [1.0])
    return image, label, spacing, affine


def tensors(image, label, affine, name="case"):
    img = MetaTensor(torch.as_tensor(image), affine=torch.as_tensor(affine), meta={"filename_or_obj": name + "_image.nii.gz"})
    lab = MetaTensor(torch.as_tensor(label), affine=torch.as_tensor(affine), meta={"filename_or_obj": name + "_label.nii.gz"})
    return img, lab


def foreground_box(channel):
    """The bounding box of the voxels above zero (the whole image when there is none)."""
    idx = np.argwhere(channel > 0)
    if idx.size == 0:
        return None
    lo, hi = idx.min(0), idx.max(0) + 1
    return channel[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]


def check_stats(name, what, got, values, check=check):
    values = np.sort(np.asarray(values, dtype=np.float64).ravel())
    want = dict(max=values.max(), min=values.min(), mean=values.mean(), stdev=values.std())
    for key, w in want.items():
        check(close(got[key], w, 2e-3), f"{what}: the reported {key} differs from the {key} of the voxels", f"{name}: {key}", float(w), got[key])
    # For an even count, torch.median gives the lower of the two middle values and NumPy gives their mean.
    middle = (values[(len(values) - 1) // 2], values[len(values) // 2])
    check(middle[0] - 1e-3 <= got["median"] <= middle[1] + 1e-3, f"{what}: the reported median is not a middle value of the voxels", f"{name}: median", middle, got["median"])
    check(got["min"] - 1e-3 <= got["percentile_00_5"] <= got["percentile_10_0"] + 1e-3 and got["percentile_10_0"] <= got["percentile_90_0"] + 1e-3
          and got["percentile_90_0"] <= got["percentile_99_5"] + 1e-3 <= got["max"] + 2e-3, f"{what}: the reported percentiles are not in order", f"{name}: percentile order",
          None, {k: got[k] for k in ("min", "percentile_00_5", "percentile_10_0", "percentile_90_0", "percentile_99_5", "max")})


def check_case(report, image, label, spacing, do_ccp, bins, hist_range, has_label=True, histogram_only=False, late_histogram=False):
    """Compare one case report with NumPy."""
    channels, shape = image.shape[0], list(image.shape[1:])
    if not histogram_only:
        stats = report["image_stats"]
        check(stats["shape"] == [shape] * channels, "ImageStats reports another image shape", "image_stats: shape", [shape] * channels, stats["shape"])
        check(stats["channels"] == channels, "ImageStats reports another number of channels", "image_stats: channels", channels, stats["channels"])
        check(close(stats["spacing"], spacing), "ImageStats reports a voxel spacing that differs from the affine", "image_stats: spacing", spacing, stats["spacing"])
        check(close(stats["sizemm"], np.array(shape) * np.array(spacing)), "ImageStats reports a size in millimetres that is not shape times spacing", "image_stats: sizemm",
              (np.array(shape) * np.array(spacing)).tolist(), stats["sizemm"])
        for c in range(channels):
            box = foreground_box(image[c])
            if box is None:
                continue  # no voxel above zero: the crop keeps a degenerate box
            late(stats["cropped_shape"][c] == list(box.shape), "ImageStats reports a foreground box that differs from the box of the voxels above zero",
                 "image_stats: cropped_shape", list(box.shape), stats["cropped_shape"][c])
            check_stats("image_stats", "ImageStats (foreground box)", stats["intensity"][c], box, check=late)
    if has_label and not histogram_only:
        fg = report["image_foreground_stats"]["intensity"]
        stats = report["label_stats"]
        uniq = sorted(int(v) for v in np.unique(label))
        check(stats["labels"] == uniq, "LabelStats reports labels that differ from the values in the label map", "label_stats: labels", uniq, stats["labels"])
        for c in range(channels):
            under = image[c][label > 0]
            if under.size:
                check_stats("image_foreground_stats", "FgImageStats (voxels under the label)", fg[c], under)
                check_stats("label_stats foreground", "LabelStats (voxels under the label)", stats["image_intensity"][c], under)
        total = label.size
        for i, value in enumerate(uniq):
            mask = label == value
            item = stats["label"][i]
            check(close(item["foreground_percentage"], mask.sum() / total, 1e-5), "LabelStats reports a share of voxels for a label that differs from its voxel count",
                  "label_stats: foreground_percentage", dict(label=value, share=float(mask.sum() / total)), item["foreground_percentage"])
            for c in range(channels):
                check_stats("label_stats label", f"LabelStats (voxels of label {value})", item["image_intensity"][c], image[c][mask])
            if do_ccp:
                # skimage.measure.label default: full connectivity (26 neighbours in 3-D).
                parts, count = ndimage.label(mask, structure=np.ones((3, 3, 3)))
                boxes = sorted([list(s.stop - s.start for s in sl) for sl in ndimage.find_objects(parts)])
                check(item["ncomponents"] == count, "LabelStats reports a number of connected components that differs from SciPy's", "label_stats: ncomponents",
                      dict(label=value, components=count), item["ncomponents"])
                check(sorted(item["shape"]) == boxes, "LabelStats reports component bounding boxes that differ from SciPy's", "label_stats: component shape", boxes,
                      sorted(item["shape"]))
            else:
                check("ncomponents" not in item or item["ncomponents"] is None, "LabelStats reports connected components although do_ccp is off", "label_stats: do_ccp off",
                      None, item.get("ncomponents"))
    if bins and (has_label or histogram_only):  # without a label key, SegSummarizer adds no histogram
        verify = late if late_histogram else check
        hist = report["image_histogram"]
        verify(len(hist) == channels, "ImageHistogram reports another number of channels", "image_histogram: channels", channels, len(hist))
        for c in range(channels):
            b = bins[c] if isinstance(bins, list) and len(bins) > 1 else (bins[0] if isinstance(bins, list) else bins)
            r = hist_range[c] if isinstance(hist_range[0], list) and len(hist_range) > 1 else (hist_range[0] if isinstance(hist_range[0], list) else hist_range)
            counts, edges = np.histogram(image[c], bins=b, range=(r[0], r[1]))
            verify(hist[c]["counts"] == counts.tolist() and close(hist[c]["bin_edges"], edges), "ImageHistogram reports counts that differ from numpy.histogram",
                  "image_histogram: counts", counts.tolist(), hist[c]["counts"])


def summarizer_settings(p, channels, has_label=True):
    do_ccp = p.bool()
    average = p.bool()
    histogram_only = p.pick([False, False, False, True])
    style = p.pick(["off", "one", "per channel", "default"])
    one_range = p.pick([[0, 60], [-40, 40], [-500, 500], [10, 20]])
    if style == "off":
        bins, hist_range = 0, None
    elif style == "one":
        bins, hist_range = p.int(1, 12), one_range
    elif style == "per channel":
        bins, hist_range = [p.int(1, 12) for _ in range(channels)], [list(one_range) for _ in range(channels)]
    else:
        bins, hist_range = None, None
    harness.setting("do_ccp", do_ccp, True)
    harness.setting("average", average, True)
    harness.setting("histogram_only", histogram_only, False)
    harness.setting("hist_bins", bins, None)
    harness.setting("hist_range", hist_range, None)
    used_bins = [100] if bins is None else bins
    used_range = [-500, 500] if hist_range is None else hist_range
    return dict(average=average, do_ccp=do_ccp, hist_bins=bins, hist_range=hist_range, histogram_only=histogram_only), used_bins, used_range


def mode_case(p, seed, work):
    image, label, spacing, affine = case(p, seed)
    has_label = p.pick([True, True, True, False])
    kwargs, bins, hist_range = summarizer_settings(p, image.shape[0])
    harness.setting("label_key", "label" if has_label else None, "label")
    img, lab = tensors(image, label, affine)
    plain = p.pick([False, False, True])  # single analyzers on tensors without an affine or a file name
    with harness.rejects(strict=True) as r:
        if plain:
            report = {}
            data = {"image": MetaTensor(torch.as_tensor(image)), "label": MetaTensor(torch.as_tensor(label))}
            report.update(ImageStats("image")(data))
            report.update(FgImageStats("image", "label")(data))
            report.update(LabelStats("image", "label", do_ccp=kwargs["do_ccp"])(data))
            if bins:
                report.update(ImageHistogram("image", hist_bins=kwargs["hist_bins"], hist_range=kwargs["hist_range"])(data))
        else:
            summarizer = SegSummarizer("image", "label" if has_label else None, **kwargs)
            report = summarizer({"image": img, "label": lab} if has_label else {"image": img})
    if not r.ok:
        return
    if plain:
        harness.note("call", "ImageStats, FgImageStats, LabelStats and ImageHistogram on tensors without an affine")
        check_case(report, image, label, [1.0, 1.0, 1.0], kwargs["do_ccp"], bins, hist_range)
        return
    check(report["image_filepath"] == "case_image.nii.gz", "SegSummarizer reports another image file name", "case: image_filepath", "case_image.nii.gz", report["image_filepath"])
    check_case(report, image, label, spacing, kwargs["do_ccp"], bins, hist_range, has_label, kwargs["histogram_only"])


def mode_summary(p, seed, work):
    count = p.int(1, 4)
    channels = p.int(1, 2)
    kwargs, bins, hist_range = summarizer_settings(p, channels)
    kwargs["histogram_only"] = False
    summarizer = SegSummarizer("image", "label", **kwargs)
    cases, reports = [], []
    with harness.rejects(strict=True) as r:
        for i in range(count):
            image, label, spacing, affine = case(p, seed + i, name=f"case {i}", channels=channels)
            img, lab = tensors(image, label, affine, f"case{i}")
            cases.append((image, label, spacing))
            reports.append(summarizer({"image": img, "label": lab}))
        before = json.dumps(plain(reports), sort_keys=True)
        summary = summarizer.summarize(copy.deepcopy(reports))
        again = summarizer.summarize(copy.deepcopy(list(reversed(reports))))
        given = copy.deepcopy(reports)
        summarizer.summarize(given)
    if not r.ok:
        return
    shapes = np.array([c[0].shape[1:] for c in cases])
    spacings = np.array([c[2] for c in cases])
    stats = summary["image_stats"]
    def rows(value, want):  # one row for all channels, or one row per channel when average is off
        value = np.asarray(value, dtype=float).reshape(-1, 3)
        return all(close(row, want) for row in value)

    check(rows(stats["shape"]["max"], shapes.max(0)) and rows(stats["shape"]["min"], shapes.min(0)) and rows(stats["shape"]["mean"], shapes.mean(0)),
          "The dataset summary reports image shape extremes or means that differ from the cases", "summary: shape", dict(max=shapes.max(0).tolist(), min=shapes.min(0).tolist(),
          mean=shapes.mean(0).tolist()), {k: stats["shape"][k] for k in ("max", "min", "mean")})
    check(rows(stats["spacing"]["max"], spacings.max(0)) and rows(stats["spacing"]["min"], spacings.min(0)) and rows(stats["spacing"]["mean"], spacings.mean(0)),
          "The dataset summary reports spacing extremes or a mean that differ from the cases", "summary: spacing", dict(max=spacings.max(0).tolist(),
          min=spacings.min(0).tolist(), mean=spacings.mean(0).tolist()), {k: stats["spacing"][k] for k in ("max", "min", "mean")})
    per_case_max = np.array([[rep["image_stats"]["intensity"][c]["max"] for c in range(channels)] for rep in reports])
    per_case_min = np.array([[rep["image_stats"]["intensity"][c]["min"] for c in range(channels)] for rep in reports])
    got = stats["intensity"]
    want_max, want_min = float(per_case_max.max()), float(per_case_min.min())
    got_max, got_min = float(np.max(got["max"])), float(np.min(got["min"]))
    late(close(got_max, want_max) and close(got_min, want_min), "The dataset summary reports an intensity range that does not cover every channel of every case",
         "summary: intensity range", dict(max=want_max, min=want_min), dict(max=got_max, min=got_min))
    labels = sorted({int(v) for c in cases for v in np.unique(c[1])})
    lstats = summary["label_stats"]
    check(lstats["labels"] == labels, "The dataset summary reports labels that differ from the union of the labels of the cases", "summary: labels", labels, lstats["labels"])
    for i, value in enumerate(labels):
        shares = [float((c[1] == value).sum() / c[1].size) for c in cases if (c[1] == value).any()]
        got = lstats["label"][i]["foreground_percentage"]
        late(close(got["max"], max(shares), 1e-5) and close(got["min"], min(shares), 1e-5) and close(got["mean"], np.mean(shares), 1e-5),
              "The dataset summary reports a label's share of voxels that differs from the cases that hold the label", "summary: foreground_percentage",
              dict(label=value, max=max(shares), min=min(shares), mean=float(np.mean(shares))), {k: got[k] for k in ("max", "min", "mean")})
    if bins:
        hist = summary["image_histogram"]["histogram"]
        for c in range(channels):
            want = np.sum([rep["image_histogram"][c]["counts"] for rep in reports], axis=0).tolist()
            check(hist[c]["counts"] == want, "The dataset histogram is not the sum of the case histograms", "summary: histogram", want, hist[c]["counts"])
    check(json.dumps(plain(summary), sort_keys=True) == json.dumps(plain(again), sort_keys=True) or close_tree(summary, again),
          "The dataset summary changes when the cases come in another order", "summary: case order", plain(summary), plain(again))
    late(json.dumps(plain(given), sort_keys=True) == before, "SegSummarizer.summarize changes the case reports that it is given", "summary: case reports unchanged")


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if hasattr(x, "tolist"):
        return x.tolist()
    return x


def close_tree(a, b):
    a, b = plain(a), plain(b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close_tree(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close_tree(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return bool(np.isclose(a, b, rtol=1e-4, atol=1e-4))
    return a == b


def mode_analyzer(p, seed, work):
    count = p.int(1, 3)
    channels = p.int(1, 2)
    has_label = p.pick([True, True, False])
    fmt = p.pick(["yaml", "json"])
    kwargs, bins, hist_range = summarizer_settings(p, channels)
    kwargs["hist_bins"] = 0 if kwargs["hist_bins"] is None else kwargs["hist_bins"]  # DataAnalyzer's own default
    bins = kwargs["hist_bins"]
    hist_range = [-500, 500] if kwargs["hist_range"] is None else kwargs["hist_range"]
    onehot = has_label and p.pick([False, False, True])  # a label file with one channel per class
    harness.setting("fmt", fmt, "yaml")
    harness.setting("label_key", "label" if has_label else None, "label")
    harness.note("label file", "one channel per class" if onehot else "one label map")
    cases, items = [], []
    for i in range(count):
        image, label, spacing, affine = case(p, seed + i, name=f"case {i}", channels=channels)
        stored = np.moveaxis(image, 0, -1) if channels > 1 else image[0]
        nib.save(nib.Nifti1Image(stored, affine), os.path.join(work, f"image{i}.nii.gz"))
        if onehot and label.max() >= 1:
            top = int(label.max()) + 1
            stack = np.stack([(label == v).astype(np.float32) for v in range(top)], -1)
            nib.save(nib.Nifti1Image(stack, affine), os.path.join(work, f"label{i}.nii.gz"))
        else:
            nib.save(nib.Nifti1Image(label, affine), os.path.join(work, f"label{i}.nii.gz"))
        item = {"image": f"image{i}.nii.gz", "fold": i % 2}
        if has_label:
            item["label"] = f"label{i}.nii.gz"
        items.append(item)
        cases.append((image, label, spacing))
    datalist = {"training": items, "testing": []}
    as_file = p.bool()
    if as_file:
        with open(os.path.join(work, "datalist.json"), "w") as f:
            json.dump(datalist, f)
    harness.note("data list", "a JSON file" if as_file else "a dictionary")
    out = os.path.join(work, "stats." + fmt)
    if fmt == "json":
        harness.code(
            "folder = tempfile.mkdtemp()",
            "nib.save(nib.Nifti1Image(np.random.rand(8, 8, 8), np.eye(4)), f'{folder}/image.nii.gz')",
            "nib.save(nib.Nifti1Image(np.ones((8, 8, 8), np.uint8), np.eye(4)), f'{folder}/label.nii.gz')",
            "cases = {'training': [{'image': 'image.nii.gz', 'label': 'label.nii.gz'}], 'testing': []}",
            "DataAnalyzer(cases, folder, output_path=f'{folder}/stats.json', device='cpu', worker=0, fmt='json').get_all_case_stats()",
            imports=["import tempfile", "import nibabel as nib", "import numpy as np", "from monai.apps.auto3dseg import DataAnalyzer"],
        )
    with harness.rejects(strict=True) as r:
        analyzer = DataAnalyzer(os.path.join(work, "datalist.json") if as_file else datalist, work, output_path=out, device="cpu", worker=0, fmt=fmt,
                                label_key="label" if has_label else None, **kwargs)
        result = analyzer.get_all_case_stats()
    if not r.ok:
        return
    by_case = result["stats_by_cases"]
    late(result["stats_summary"]["n_cases"] == count and len(by_case) == count, "DataAnalyzer drops a case of the data list from its report with no error", "analyzer: n_cases",
         count, dict(n_cases=result["stats_summary"]["n_cases"], cases=len(by_case)))
    names = [os.path.basename(str(c["image_filepath"])) for c in by_case]
    check(names == sorted(names), "DataAnalyzer reports the cases in another order than the data list", "analyzer: case order", sorted(names), names)
    for position, report in enumerate(by_case):
        image, label, spacing = cases[int(names[position][5:-7])]
        # The summary adds the histograms of all cases into the report of the first case.
        check_case(report, image, label, spacing, kwargs["do_ccp"], bins, hist_range, has_label, kwargs["histogram_only"], late_histogram=position == 0 and len(by_case) > 1)
    with open(out) as f:
        stored = json.load(f) if fmt == "json" else yaml.safe_load(f)
    check(close_tree(stored["stats_summary"], result["stats_summary"]), "The report file of DataAnalyzer differs from the report that the call returns", "analyzer: report file",
          plain(result["stats_summary"]), stored["stats_summary"])
    check(os.path.exists(out.replace("." + fmt, "_by_case." + fmt)), "DataAnalyzer does not write the report by case", "analyzer: by-case file")


def mode_utils(p, seed, work):
    what = p.pick(["concat", "multikeys", "datafold", "format", "command", "ccp", "operations", "foreground"])
    harness.note("helper", what)
    rng = np.random.default_rng(seed)
    if what in ("concat", "multikeys"):
        count = p.int(1, 4)
        width = p.int(1, 3)
        rows = [rng.integers(0, 9, width).tolist() for _ in range(count)]
        kind = p.pick(["list", "array", "tensor", "number"])
        cast = {"list": list, "array": np.array, "tensor": torch.tensor, "number": lambda v: float(v[0])}[kind]
        data = [{"stats": {"a": [{"x": cast(row), "y": cast(row[::-1])}]}} for row in rows]
        missing = p.pick([False, False, True])
        if missing:
            data.append({"stats": {"b": 1}})
        ragged = p.bool()
        if kind == "number":
            ragged = False  # zero-dimensional values cannot be concatenated; NumPy refuses
        harness.note("values", dict(rows=rows, kind=kind, ragged=ragged, case_without_the_key=missing))
        with harness.rejects(strict=True) as r:
            if what == "concat":
                got = concat_val_to_np(data, ["stats", "a", 0, "x"], ragged=ragged, allow_missing=missing)
            else:
                got = concat_multikeys_to_dict(data, ["stats", "a"], ["x", "y"], ragged=ragged, allow_missing=missing)
        if not r.ok:
            return
        want = np.array([row[0] for row in rows], dtype=float) if kind == "number" else np.array(rows)
        if kind != "number" and ragged:
            want = want.ravel()
        if what == "concat":
            check(close(np.squeeze(got) if kind == "number" else got, np.squeeze(want) if kind == "number" else want), "concat_val_to_np returns other values than the cases hold",
                  "utils: concat_val_to_np", want, got)
        else:
            flipped = np.array([row[-1] for row in rows], dtype=float) if kind == "number" else (np.array([row[::-1] for row in rows]).ravel() if ragged else np.array([row[::-1] for row in rows]))
            check(close(np.squeeze(got["x"]), np.squeeze(want)) and close(np.squeeze(got["y"]), np.squeeze(flipped)), "concat_multikeys_to_dict returns other values than the cases hold",
                  "utils: concat_multikeys_to_dict", dict(x=want, y=flipped), got)
    elif what == "datafold":
        count = p.int(0, 6)
        folds = [p.int(0, 3) for _ in range(count)]
        with_fold = p.bool()
        fold = p.pick([0, 1, 2, -1])
        items = [{"image": f"im{i}.nii", "label": [f"a{i}.nii", f"b{i}.nii"], "note": "", **({"fold": folds[i]} if with_fold else {})} for i in range(count)]
        harness.note("data list", dict(cases=count, folds=folds if with_fold else None, fold=fold))
        as_file = p.bool()
        path = os.path.join(work, "list.json")
        if as_file:
            with open(path, "w") as f:
                json.dump({"training": items}, f)
        with harness.rejects(strict=True) as r:
            train, val = datafold_read(path if as_file else {"training": items}, "/data", fold=fold)
        if not r.ok:
            return
        want_val = [i for i in range(count) if with_fold and folds[i] == fold]
        check([os.path.basename(v["image"]) for v in val] == [f"im{i}.nii" for i in want_val] and len(train) + len(val) == count,
              "datafold_read puts other cases in the validation fold than the cases with that fold number", "utils: datafold_read", want_val, [v["image"] for v in val])
        every = train + val
        check(all(v["image"].startswith("/data/") and all(x.startswith("/data/") for x in v["label"]) and v["note"] == "" for v in every),
              "datafold_read does not join the base folder to each file name", "utils: datafold_read paths", "/data/...", every[:1])
        check(items[0]["image"] == "im0.nii" if items else True, "datafold_read changes the data list that it is given", "utils: datafold_read input unchanged")
    elif what == "format":
        fmt = {"a": None, "b": [{"c": None, "d": None}]}
        report = {"a": 1}
        if p.bool():
            report["b"] = [{"c": 1, "d": 2}]
        drop = p.pick([None, "c", "d", "a"])
        if drop == "a":
            report.pop("a")
        elif drop and "b" in report:
            report["b"][0].pop(drop)
        extra = p.bool()
        if extra:
            report["z"] = 3
        harness.note("report", report)
        with harness.rejects(strict=True) as r:
            got = verify_report_format(report, fmt)
        if not r.ok:
            return
        want = "a" in report and "b" in report and set(report["b"][0]) >= {"c", "d"}
        check(got == want, "verify_report_format accepts a report without a required key, or refuses a complete one", "utils: verify_report_format", want, got)
    elif what == "command":
        values = {"lr": p.pick([0.1, 1e-4]), "name": p.pick(["run", "my run", "a'b", "x;y", "$HOME"]), "sizes": [p.int(1, 96) for _ in range(p.int(1, 3))], "flag": p.bool()}
        keep = [k for k in values if p.bool()] or ["name"]
        params = {k: values[k] for k in keep}
        prefix = p.pick([None, "python", "python3 -m", "None", "env X=1 python "])
        builder = p.pick(["default", "torchrun", "bcprun", "optional"])
        harness.note("parameters", dict(params=params, prefix=prefix, builder=builder))
        with harness.rejects(strict=True) as r:
            if builder == "default":
                cmd = _prepare_cmd_default("train.py run", cmd_prefix=prefix, **params)
            elif builder == "bcprun":
                cmd = _prepare_cmd_bcprun("train.py run", cmd_prefix=prefix, **params)
            elif builder == "torchrun":
                cmd = _prepare_cmd_torchrun("train.py run", **params)
            else:
                cmd = "train.py run" + check_and_set_optional_args(params)
        if not r.ok:
            return
        words = shlex.split(cmd)
        for key, value in params.items():
            text = list_to_python_fire_arg_str(value) if isinstance(value, list) else str(value)
            check(f"--{key}={text}" in words, "The Auto3DSeg command builder does not pass a parameter as one shell word; the shell would split or expand it",
                  "utils: command quoting", f"--{key}={text}", cmd)
        if builder in ("default", "bcprun"):
            want = "python" if prefix in (None, "None") else prefix.split()[0]
            check(words[0] == want and "train.py" in words, "The Auto3DSeg command builder does not start the command with the prefix", "utils: command prefix", want, cmd)
    elif what == "ccp":
        shape = [max(p.int(1, 6), 2) for _ in range(p.pick([3, 2]))]
        mask = rng.random(shape) < p.pick([0.2, 0.5, 0.8, 0.0, 1.0])
        harness.note("mask", dict(shape=shape, voxels=int(mask.sum())))
        with harness.rejects(strict=True) as r:
            shapes, count = get_label_ccp(MetaTensor(torch.as_tensor(mask)), use_gpu=p.bool())
        if not r.ok:
            return
        parts, want = ndimage.label(mask, structure=np.ones([3] * len(shape)))
        boxes = sorted([list(s.stop - s.start for s in sl) for sl in ndimage.find_objects(parts)])
        check(count == want and sorted(shapes) == boxes, "get_label_ccp returns other connected components than SciPy", "utils: get_label_ccp", dict(count=want, boxes=boxes),
              dict(count=count, boxes=sorted(shapes)))
    elif what == "operations":
        values = rng.integers(-20, 60, [p.int(1, 5), p.int(1, 5)]).astype(np.float32)
        as_tensor = p.bool()
        harness.note("values", dict(shape=list(values.shape), tensor=as_tensor, seed=seed))
        with harness.rejects(strict=True) as r:
            got = SampleOperations().evaluate(torch.as_tensor(values) if as_tensor else values)
            cases = [SampleOperations().evaluate(values + i) for i in range(3)]
            summ = SummaryOperations().evaluate({k: np.array([c[k] for c in cases]) for k in cases[0] if k != "percentile"})
        if not r.ok:
            return
        check_stats("operations", "SampleOperations", got, values)
        want = np.percentile(values, [0.5, 10, 90, 99.5])
        check(close(got["percentile"], want, 2e-2), "SampleOperations reports percentiles that differ from numpy.percentile", "operations: percentile", want.tolist(), got["percentile"])
        check(close(summ["max"], values.max() + 2) and close(summ["min"], values.min()) and close(summ["mean"], values.mean() + 1, 2e-3),
              "SummaryOperations does not report the extremes and the mean of the cases", "operations: summary", dict(max=float(values.max() + 2), min=float(values.min()),
              mean=float(values.mean() + 1)), summ)
    else:
        shape = [max(p.int(1, 6), 2) for _ in range(3)]
        image = rng.integers(-3, 4, shape).astype(np.float32)
        image[rng.random(shape) < p.pick([0.0, 0.5, 0.9])] = 0
        harness.note("image", dict(shape=shape, seed=seed, above_zero=int((image > 0).sum())))
        harness.code(f"image = np.array({image.tolist()!r}, dtype=np.float32)", "result = get_foreground_image(MetaTensor(torch.as_tensor(image)))", "print(np.asarray(result))",
                     imports=["import numpy as np", "import torch", "from monai.auto3dseg import get_foreground_image", "from monai.data import MetaTensor"])
        with harness.rejects(strict=True) as r:
            got = np.asarray(get_foreground_image(MetaTensor(torch.as_tensor(image))))
        if not r.ok:
            return
        box = foreground_box(image)
        if box is not None:
            late(got.shape == box.shape and np.array_equal(got, box), "get_foreground_image does not return the bounding box of the voxels above zero",
                 "utils: get_foreground_image", box, got)


class Trained:
    """A trained network: its score and its predictions are known"""

    def __init__(self, score, maps, path):
        self.score, self.maps, self.output_path, self.asked = score, maps, path, []

    def get_score(self):
        return self.score

    def predict(self, predict_files, predict_params):
        self.asked.append(dict(predict_params))
        shift = predict_params.get("shift", 0.0)
        return [torch.as_tensor(self.maps[f] + shift) for f in predict_files]


def mode_ensemble(p, seed, work):
    """The ensemble uses the best networks, and its maps are the mean or the vote of their maps"""
    rng = np.random.default_rng(seed + 100 * p.int(0, 50))
    nets, folds, channels, sigmoid = p.int(1, 3), p.int(1, 3), p.int(2, 3), p.bool()
    files = [os.path.join(work, f"case{i}.nii.gz") for i in range(p.int(1, 3))]
    scores = rng.permutation(nets * folds * 2)[: nets * folds] / 100 + 0.3  # no two networks have the same score
    history, truth = [], {}
    for i in range(nets * folds):
        name = f"{['segresnet', 'dints', 'swinunetr'][i // folds]}_{i % folds}"
        maps = {f: np.round(rng.random((channels, 3, 4, 2)), 3).astype(np.float32) for f in files}
        truth[name] = (float(scores[i]), maps)
        history.append({"identifier": name, "algo_instance": Trained(float(scores[i]), maps, work)})
    config = os.path.join(work, "task.yaml")
    with open(os.path.join(work, "data.json"), "w") as f:
        json.dump({"testing": [{"image": os.path.basename(x)} for x in files], "training": []}, f)
    with open(config, "w") as f:
        f.write(f"dataroot: {work}\ndatalist: {os.path.join(work, 'data.json')}\n")
    way = p.pick(["best n", "best n later", "best by fold"])
    n = p.int(1, nets * folds + 1)
    method, mode = AlgoEnsembleBestByFold(folds) if way == "best by fold" else AlgoEnsembleBestN(n if way == "best n" else 1), p.pick(["mean", "vote"])
    harness.feature("ensemble", way, mode, sigmoid)
    harness.note("networks", {k: v[0] for k, v in truth.items()})
    harness.note("ensemble", dict(way=way, n=n, folds=folds, mode=mode, sigmoid=sigmoid))
    builder = AlgoEnsembleBuilder(history, config)
    builder.set_ensemble_method(method, **({"n_best": n} if way == "best n later" else {}))
    ensemble = builder.get_ensemble()
    chosen = [a["identifier"] for a in ensemble.get_algo_ensemble()]
    ranked = sorted(truth, key=lambda k: -truth[k][0])
    want = ranked[:n] if way != "best by fold" else [max((k for k in truth if k.endswith(f"_{f}")), key=lambda k: truth[k][0]) for f in range(folds)]
    check(sorted(chosen) == sorted(want), "The ensemble uses other networks than those with the best scores", f"ensemble: {way}", sorted(want), sorted(chosen))
    found_files = [f["image"] if isinstance(f, dict) else f for f in ensemble.infer_files]
    check([os.path.basename(f) for f in found_files] == [os.path.basename(f) for f in files], "The ensemble reads other files than the data list names", "ensemble: files", files, found_files)
    special = ranked[0].split("_")[0]
    part = slice(0, p.int(1, len(files)))
    shift = p.pick([0.0, 0.2])
    params = {"infer_files": files, "files_slices": part, "mode": mode, "sigmoid": sigmoid, "algo_spec_params": {special.upper(): {"shift": shift}}, "other": 1}
    out = ensemble(pred_param=params)
    check(len(out) == len(files[part]), "The ensemble gives another number of maps than files", "ensemble: number of maps", len(files[part]), len(out))
    for f, got in zip(files[part], out):
        maps = np.stack([truth[k][1][f] + (shift if k.startswith(special) else 0.0) for k in chosen])
        if mode == "mean":
            mean = maps.mean(0)
            result = (mean > 0.5).astype(int) if sigmoid else mean.argmax(0)[None]
            sure = np.abs(mean - 0.5) > 1e-5 if sigmoid else (np.sort(mean, 0)[-1] - np.sort(mean, 0)[-2] > 1e-5)[None]
        else:
            votes = (maps > 0.5) if sigmoid else np.stack([maps.argmax(1) == c for c in range(channels)], 1)
            share = votes.mean(0)
            result = np.round(share).astype(int) if sigmoid else share.argmax(0)[None]
            sure = np.abs(share - 0.5) > 1e-5 if sigmoid else (np.sort(share, 0)[-1] - np.sort(share, 0)[-2] > 1e-5)[None]
        got = np.asarray(got).astype(int)
        check(got.shape == result.shape and (got[sure] == result[sure]).all(), f"The ensemble map is not the {mode} of the maps of its networks", f"ensemble: {mode}", result, got)


MODES.append("ensemble")
RUN = {name: globals()["mode_" + name] for name in MODES}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    seed = p.int(0, 20)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    work = tempfile.mkdtemp(dir=WORK)
    LATE.clear()
    try:
        RUN[mode](p, seed, work)
        for cond, summary, name, expected, got in LATE:
            check(cond, summary, name, expected, got)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes([i]) + bytes(64))
        for k in range(10):
            out.append(bytes([i]) + bytes([(5 * i + 11 * j + 29 * k + j * k) % 256 for j in range(120)]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
