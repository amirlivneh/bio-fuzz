#!/usr/bin/env python3
"""Fuzz the parts of MONAI that hand data to another library or to a file.

The last byte of the input picks the mode:

1. ``mlflow``: ``MLFlowHandler`` on an Ignite engine with a local SQLite store. Checks: every iteration loss and
   every epoch metric is stored at its step with its value; experiment parameters, state attributes and the
   learning rate are stored; artifacts are uploaded; logging can be turned off per kind.
2. ``lmdb``: ``LMDBDataset`` vs a plain ``Dataset`` with the same transform: same items, also from a second
   object that reads the existing cache, and ``info`` counts the items.
3. ``patches``: ``PatchInferer`` with an identity network returns the image for every splitter, batch size and
   merger; ``ZarrAvgMerger`` equals ``AvgMerger`` on the same patches.
4. ``onnx``: ``convert_to_onnx`` of a small network (traced or scripted, with dynamic axes): ONNX Runtime
   returns what PyTorch returns, also for another batch size when the batch axis is dynamic.
5. ``video``: ``VideoFileDataset`` on a video written here: frame count, frame shape, channel order, color
   order and ``max_num_frames``.
6. ``collate``: ``list_data_collate`` vs ``torch.stack``, its error text for items of different shapes,
   ``dev_collate``, ``decollate_batch`` after ``list_data_collate`` returns the items, ``pad_list_data_collate``.
7. ``jupyter``: ``plot_metric_graph``, ``plot_metric_images``, ``plot_engine_status`` and ``ThreadContainer`` on a
   short training run: the status reports the last loss and every figure is drawn.
8. ``system``: ``print_config`` / ``print_debug_info`` name the installed versions; ``evenly_divisible_all_gather`` and
   ``string_list_all_gather`` return their input in one process; ``replace_modules_by_type`` and
   ``get_profile_shapes``; ``copy_to_device``.
9. ``mergers``: ``ZarrAvgMerger`` used directly, with its stores, codecs, chunks and data types drawn, against
   ``AvgMerger`` on the same patches: merged values, sums, counts, the cropped shape, ``finalize`` twice, and the
   refusal of patches after ``finalize``.
"""

import contextlib
import io
import logging
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    import torch
    from torch import nn

    from ignite.engine import Engine, Events

    import monai
    from monai.config import print_config, print_debug_info
    from monai.config.deviceconfig import get_system_info
    from monai.data import Dataset, LMDBDataset, MetaTensor, decollate_batch, list_data_collate, pad_list_data_collate
    from monai.data.utils import dev_collate
    from monai.data.video_dataset import VideoFileDataset
    from monai.handlers import MLFlowHandler
    import mlflow
    from monai.inferers import AvgMerger, PatchInferer, SlidingWindowSplitter, ZarrAvgMerger
    from monai.networks.utils import (
        CastTempType,
        CastToFloat,
        CastToFloatAll,
        add_casts_around_norms,
        cast_all,
        convert_to_onnx,
        get_profile_shapes,
        replace_modules_by_type,
        simple_replace,
    )
    from monai.transforms import Compose, Lambdad, ScaleIntensityd
    from monai.utils import copy_to_device
    from monai.utils.dist import evenly_divisible_all_gather, string_list_all_gather
    from monai.utils.jupyter_utils import StatusMembers, ThreadContainer, plot_engine_status, plot_metric_graph, plot_metric_images

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

MODES = ["mlflow", "lmdb", "patches", "onnx", "video", "collate", "jupyter", "system", "mergers"]
WORK = tempfile.mkdtemp(prefix="fuzz_integrations_")
STORE = "sqlite:///" + os.path.join(WORK, "mlflow.db")  # creating the store takes seconds, so all inputs share it
COUNT = [0]
WHY = "Results leave MONAI through these classes. A wrong value in a log, a cache or an exported model is trusted later without a check."


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def close(a, b, tol=1e-4):
    a, b = torch.as_tensor(np.asarray(a)).double(), torch.as_tensor(np.asarray(b)).double()
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=tol, rtol=tol, equal_nan=True))


def mode_mlflow(p, seed, work):
    COUNT[0] += 1
    name = f"exp{os.getpid()}_{COUNT[0]}"
    epochs, length = p.int(1, 3), p.int(1, 3)
    iteration_log, epoch_log = p.bool() or p.bool(), p.bool() or p.bool()
    tag = p.pick(["Loss", "train loss", "x"])
    params = p.pick([None, {"lr0": 0.1, "name": "net"}, {"depth": 3}])
    attributes = p.pick([None, ["best"], ["best", "missing"]])
    with_optimizer = p.bool()
    with_artifact = p.bool()
    dict_output = p.bool()
    close_on_complete = p.bool()
    harness.note("settings", dict(epochs=epochs, epoch_length=length, iteration_log=iteration_log, epoch_log=epoch_log, tag_name=tag, experiment_param=params,
                                  state_attributes=attributes, optimizer=with_optimizer, artifact=with_artifact, output="dict" if dict_output else "tensor",
                                  close_on_complete=close_on_complete))
    losses = []
    weight = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([weight], lr=0.25)

    def step(engine, batch):
        value = float(batch) + engine.state.epoch * 0.5
        losses.append(value)
        return {"loss": torch.tensor(value)} if dict_output else torch.tensor(value)

    engine = Engine(step)
    if with_optimizer:
        engine.optimizer = optimizer

    @engine.on(Events.EPOCH_COMPLETED)
    def metrics(e):
        e.state.metrics["acc"] = e.state.epoch * 0.25
        e.state.best = e.state.epoch * 2.0

    artifact = os.path.join(work, "note.txt")
    with open(artifact, "w") as f:
        f.write("hello")
    # The data sets of the run: file names per sample, logged as inputs of the run.
    datasets = p.pick(["none", "none", "default", "default", "custom", "empty"])
    harness.feature("mlflow datasets", datasets)
    dataset_keys = p.pick(["image", ("image", "label")])
    sizes = {"train": p.int(1, 4), "val": p.int(1, 3)}
    dataset_dict = {kind: Dataset([{"image": f"{kind}_image_{i}.nii.gz", "label": f"{kind}_label_{i}.nii.gz"} for i in range(count)]) for kind, count in sizes.items()}
    handed = []
    extra = {}
    if datasets == "default":
        extra = dict(dataset_dict=dataset_dict, dataset_keys=dataset_keys)
    elif datasets == "custom":
        extra = dict(dataset_dict=dataset_dict, dataset_logger=handed.append)
    elif datasets == "empty":
        extra = dict(dataset_dict={})
    harness.note("datasets", {"how": datasets, "keys": dataset_keys, "sizes": sizes})
    # Recording of CPU and memory use while the run goes on. It needs the tracking address as a process-wide
    # setting, and has to put the old setting back when the run ends.
    sampled = p.int(0, 3) == 0
    harness.feature("mlflow system metrics", sampled)
    if sampled:
        extra.update(log_system_metrics=True)
        if p.bool():
            extra.update(system_metrics_sampling_interval=p.pick([1, 2]), system_metrics_samples_before_logging=p.pick([1, 3]))
        harness.note("system metrics", {k: v for k, v in extra.items() if "system" in k})
    uri_before, env_before = mlflow.get_tracking_uri(), os.environ.get("MLFLOW_TRACKING_URI")
    during = {}

    @engine.on(Events.ITERATION_COMPLETED)
    def look(e):
        during.setdefault("monitor", handler.system_metrics_monitor is not None)
        during.setdefault("runs", set(MLFlowHandler._monitored_run_ids))

    handler = None
    with harness.rejects(strict=True) as r:
        handler = MLFlowHandler(tracking_uri=STORE, iteration_log=iteration_log, epoch_log=epoch_log, tag_name=tag, experiment_name=name, run_name="run",
                                experiment_param=params, state_attributes=attributes, artifacts=artifact if with_artifact else None,
                                output_transform=(lambda x: x["loss"]) if dict_output else (lambda x: x), close_on_complete=close_on_complete,
                                artifact_location=os.path.join(work, "artifacts"), **extra)
        handler.attach(engine)
        engine.run(list(range(length)), max_epochs=epochs)
    if not r.ok:
        if handler is not None:
            handler.close()  # a refused run still holds the store and the sampling of system metrics
        return
    client = handler.client
    run_id = client.search_runs([client.get_experiment_by_name(name).experiment_id])[0].info.run_id  # cur_run is gone after close_on_complete
    try:
        got = [(m.step, m.value) for m in sorted(client.get_metric_history(run_id, tag), key=lambda m: m.step)]
        want = [(i + 1, v) for i, v in enumerate(losses)] if iteration_log else []
        check(len(got) == len(want) and all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-5 for a, b in zip(got, want)),
              "MLFlowHandler stores other iteration losses than the engine produced", "mlflow: iteration losses", want, got)
        got = [(m.step, m.value) for m in sorted(client.get_metric_history(run_id, "acc"), key=lambda m: m.step)]
        want = [(e + 1, (e + 1) * 0.25) for e in range(epochs)] if epoch_log else []
        check(len(got) == len(want) and all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-6 for a, b in zip(got, want)),
              "MLFlowHandler stores other epoch metrics than the engine state holds", "mlflow: epoch metrics", want, got)
        if epoch_log and attributes:
            got = [(m.step, m.value) for m in sorted(client.get_metric_history(run_id, "best"), key=lambda m: m.step)]
            want = [(e + 1, (e + 1) * 2.0) for e in range(epochs)]
            check(got == want, "MLFlowHandler stores other state attributes than the engine state holds", "mlflow: state attributes", want, got)
        stored = client.get_run(run_id).data.params
        for key, value in (params or {}).items():
            check(stored.get(key) == str(value), "MLFlowHandler does not store an experiment parameter", "mlflow: experiment parameters", {key: str(value)}, stored)
        check(stored.get("max_epochs") == str(epochs) and stored.get("epoch_length") == str(length), "MLFlowHandler does not store the length of the run",
              "mlflow: run length", dict(max_epochs=str(epochs), epoch_length=str(length)), stored)
        if with_optimizer and iteration_log:
            got = [m.value for m in client.get_metric_history(run_id, "lr_group_0")]
            check(len(got) == len(losses) and all(abs(v - 0.25) < 1e-9 for v in got), "MLFlowHandler does not store the learning rate of every iteration",
                  "mlflow: learning rate", [0.25] * len(losses), got)
        if with_artifact:
            names = [a.path for a in client.list_artifacts(run_id)]
            check("note.txt" in names, "MLFlowHandler does not upload the artifact", "mlflow: artifact", ["note.txt"], names)
        logged = {d.dataset.name: d.dataset for d in client.get_run(run_id).inputs.dataset_inputs}
        if datasets == "default":
            check(sorted(logged) == ["train_dataset_0", "val_dataset_0"], "MLFlowHandler does not log each data set of the run once", "mlflow: data sets logged",
                  ["train_dataset_0", "val_dataset_0"], sorted(logged))
            for kind, count in sizes.items():
                check(stored.get(f"{kind}_dataset_0_samples") == str(count) and stored.get(f"{kind}_dataset_0_digest") == getattr(logged.get(f"{kind}_dataset_0"), "digest", None),
                      "MLFlowHandler stores another number of samples or another digest than the logged data set has", "mlflow: data set size",
                      {"samples": str(count)}, {k: v for k, v in stored.items() if "dataset" in k})
                profile = getattr(logged.get(f"{kind}_dataset_0"), "schema", "") or ""
                for key in ("image", "label"):
                    check((f'"{key}"' in profile) == (key in ((dataset_keys,) if isinstance(dataset_keys, str) else dataset_keys)), "MLFlowHandler logs other columns of the samples than dataset_keys names",
                          "mlflow: data set columns", list(((dataset_keys,) if isinstance(dataset_keys, str) else dataset_keys)), profile)
        else:
            check(not logged, "MLFlowHandler logs a data set although it has none, or a custom logger is in charge", "mlflow: no data set logged", [], sorted(logged))
        if datasets == "custom":
            check(len(handed) == 1 and handed[0] is dataset_dict, "MLFlowHandler does not hand the data sets to the custom logger once", "mlflow: custom data set logger", 1, len(handed))
        status = client.get_run(run_id).info.status
        check((status == "FINISHED") == close_on_complete, "close_on_complete does not decide whether the run is finished after the last epoch",
              "mlflow: run status", "FINISHED" if close_on_complete else "RUNNING", status)
    finally:
        handler.close()
    if sampled:
        check(during.get("monitor") is True and during.get("runs") == {run_id}, "MLFlowHandler with log_system_metrics does not sample the run while it goes on",
              "mlflow: system metrics sampled", {"monitor": True, "runs": {run_id}}, during)
    else:
        check(during.get("monitor") is False and not during.get("runs"), "MLFlowHandler samples system metrics without being asked", "mlflow: no sampling by default",
              {"monitor": False, "runs": set()}, during)
    left = (handler.system_metrics_monitor, set(MLFlowHandler._monitored_run_ids), mlflow.get_tracking_uri(), os.environ.get("MLFLOW_TRACKING_URI"))
    check(left == (None, set(), uri_before, env_before), "After the run, MLFlowHandler leaves the sampling on or the process-wide tracking address changed",
          "mlflow: settings restored", (None, set(), uri_before, env_before), left,
          "A tracking address that stays changed sends the next run of the process to another store.")


def mode_lmdb(p, seed, work):
    n = p.int(1, 5)
    g = torch.Generator().manual_seed(seed)
    shape = [1, p.int(1, 4), p.int(1, 4)]
    items = [{"image": torch.rand(shape, generator=g).numpy(), "id": i} for i in range(n)]
    if p.int(0, 4) == 0 and n > 1:
        items[-1] = dict(items[0])  # the same item twice shares one cache entry
    factor = p.pick([2.0, -1.0, 0.5])
    transform = Compose([Lambdad("image", lambda x: torch.as_tensor(x) * factor), ScaleIntensityd("image")] if p.bool() else [Lambdad("image", lambda x: torch.as_tensor(x) * factor)])
    protocol = p.pick([2, 4, 5])
    harness.note("settings", dict(items=n, shape=shape, factor=factor, transforms=len(transform.transforms), pickle_protocol=protocol))
    cache = os.path.join(work, "cache")
    with harness.rejects(strict=True) as r:
        ds = LMDBDataset(items, transform, cache_dir=cache, progress=False, pickle_protocol=protocol, lmdb_kwargs={"map_size": 1 << 24})
        first = [ds[i] for i in range(n)]
        info = ds.info()
    if not r.ok:
        return
    plain = Dataset(items, transform)
    want = [plain[i] for i in range(n)]
    for i in range(n):
        check(close(first[i]["image"], want[i]["image"]) and first[i]["id"] == want[i]["id"], "LMDBDataset returns another item than a plain Dataset",
              "lmdb: items equal a plain dataset", torch.as_tensor(want[i]["image"]).tolist(), torch.as_tensor(first[i]["image"]).tolist())
    check(len(ds) == n, "len(LMDBDataset) differs from the number of items", "lmdb: length", n, len(ds))
    check(isinstance(info, dict) and info.get("size") == n and os.path.exists(str(info.get("filename"))), "LMDBDataset.info reports another size or a file that does not exist",
          "lmdb: info", dict(size=n), {k: info.get(k) for k in ("size", "filename")} if isinstance(info, dict) else info)
    with harness.rejects(strict=True) as r:
        again = LMDBDataset(items, transform, cache_dir=cache, progress=False, pickle_protocol=protocol, lmdb_kwargs={"map_size": 1 << 24})
        second = [again[i] for i in range(n)]
    if r.ok:
        check(all(close(a["image"], b["image"]) for a, b in zip(second, want)), "A second LMDBDataset on the same cache returns other items", "lmdb: cache read again")


def mode_patches(p, seed, work):
    dims = p.pick([2, 3])
    g = torch.Generator().manual_seed(seed)
    shape = [1, p.int(1, 2)] + [p.int(2, 9) for _ in range(dims)]
    img = torch.rand(shape, generator=g)
    patch = [p.int(1, 5) for _ in range(dims)]
    overlap = p.pick([0.0, 0.0, 0.25, 0.5])
    pad = p.bool()
    batch = p.int(1, 4)
    merger = p.pick(["avg", "zarr", "avg_name"])
    buffer = p.pick([0, 0, 2])
    match = p.bool() or p.bool()
    if any(round(k * (1.0 - overlap)) < 1 for k in patch):
        return  # a step of 0: `range() arg 3 must not be zero`, already reported by the data_utils target
    harness.note("settings", dict(image_shape=shape, patch_size=patch, overlap=overlap, pad_mode="constant" if pad else None, batch_size=batch, merger=merger,
                                  buffer_size=buffer, match_spatial_shape=match))
    kwargs = {}
    if merger == "zarr":
        kwargs = dict(store=os.path.join(work, "merged.zarr"), value_store=os.path.join(work, "values.zarr"), count_store=os.path.join(work, "counts.zarr"))
    with harness.rejects(strict=True) as r:
        splitter = SlidingWindowSplitter(patch_size=patch, overlap=overlap, pad_mode="constant" if pad else None)
        inferer = PatchInferer(splitter=splitter, merger_cls={"avg": AvgMerger, "zarr": ZarrAvgMerger, "avg_name": "AvgMerger"}[merger], batch_size=batch,
                               match_spatial_shape=match, buffer_size=buffer, **kwargs)
        out = inferer(img, lambda x: x * 2)
    if not r.ok:
        return
    got = torch.as_tensor(np.asarray(out[:] if merger == "zarr" else out))
    why = "Patch inference of a whole slide or volume must put every patch back at its place."
    if not match:
        return
    check(tuple(got.shape) == tuple(img.shape), "PatchInferer with match_spatial_shape returns another shape than the image", "patches: output shape", shape, list(got.shape), why)
    seen = ~torch.isnan(got)  # without padding, voxels that no patch covers have no value
    check(bool(seen.all()) or not pad, "PatchInferer with padding leaves voxels without a value", "patches: padding covers the image", "no missing values",
          int((~seen).sum()), why)
    want = img * 2
    check(close(got[seen], want[seen], 1e-4), "PatchInferer with a network that doubles its input does not return the doubled image", "patches: doubled image",
          want.tolist(), got.tolist(), why)


class SmallNet(nn.Module):
    def __init__(self, dims, channels, out, norm):
        super().__init__()
        conv = nn.Conv2d if dims == 2 else nn.Conv3d
        self.conv = conv(channels, out, 3, padding=1)
        self.norm = (nn.InstanceNorm2d if dims == 2 else nn.InstanceNorm3d)(out) if norm else nn.Identity()

    def forward(self, x):
        return torch.relu(self.norm(self.conv(x)))


def mode_onnx(p, seed, work):
    torch.manual_seed(seed)
    dims = p.pick([2, 3])
    channels, out = p.int(1, 2), p.int(1, 3)
    net = SmallNet(dims, channels, out, p.bool()).eval()
    shape = [p.int(1, 2), channels] + [p.int(2, 5) for _ in range(dims)]
    x = torch.rand(shape)
    trace = p.bool()
    dynamic = p.bool()
    verify = p.bool()
    to_file = p.bool()
    opset = p.pick([None, 17, 18])
    harness.note("settings", dict(input_shape=shape, out_channels=out, use_trace=trace, dynamic_batch=dynamic, verify=verify, filename=to_file, opset_version=opset))
    path = os.path.join(work, "net.onnx") if to_file else None
    with harness.rejects() as r, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):  # PyTorch's exporter refuses some networks
        model = convert_to_onnx(net, [x], input_names=["image"], output_names=["pred"], opset_version=opset,
                                dynamic_axes={"image": {0: "batch"}, "pred": {0: "batch"}} if dynamic else None, filename=path, verify=verify,
                                use_ort=verify, use_trace=trace, rtol=1e-3, atol=1e-4)
    if not r.ok:
        return
    import onnxruntime

    session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        want = net(x)
    got = session.run(None, {"image": x.numpy()})[0]
    check(close(got, want, 1e-3), "The ONNX model made by convert_to_onnx returns other values than the network", "onnx: same output", want.tolist(), got.tolist(),
          why="The exported model is what a hospital deploys. It must predict what the trained network predicts.")
    if to_file:
        check(os.path.getsize(path) > 0, "convert_to_onnx does not write the file", "onnx: file written", "a file", None)
    if dynamic:
        more = torch.rand([shape[0] + 1, *shape[1:]])
        with torch.no_grad():
            want = net(more)
        got = session.run(None, {"image": more.numpy()})[0]
        check(close(got, want, 1e-3), "The ONNX model with a dynamic batch axis returns other values for another batch size", "onnx: dynamic batch",
              want.tolist(), got.tolist())


def mode_video(p, seed, work):
    import cv2

    frames = p.int(1, 6)
    height, width = p.int(1, 4) * 8, p.int(1, 4) * 8  # OpenCV's MJPG writer corrupts memory for other sizes
    rng = np.random.default_rng(seed)
    colors = rng.integers(0, 256, size=(frames, 3))
    path = os.path.join(work, "video.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 5, (width, height))
    for c in colors:
        writer.write(np.broadcast_to(c.astype(np.uint8), (height, width, 3)).copy())  # OpenCV takes blue, green, red
    writer.release()
    limit = p.pick([None, None, 1, 3, 10])
    order = p.pick(["RGB", "BGR"])
    channel_dim = p.pick([0, -1, 2])
    harness.note("settings", dict(frames=frames, height=height, width=width, colors_bgr=colors.tolist(), max_num_frames=limit, color_order=order, channel_dim=channel_dim))
    why = "Surgical and endoscopy models read their frames here. A swapped color order or a skipped frame changes every prediction."
    with harness.rejects(strict=True) as r:
        ds = VideoFileDataset(path, max_num_frames=limit, color_order=order, channel_dim=channel_dim)
        count = len(ds)
        items = [np.asarray(ds[i]) for i in range(count)]
        fps = ds.get_fps()
    if not r.ok:
        return
    want_count = frames if limit is None else min(frames, limit)
    check(count == want_count, "VideoFileDataset reports another number of frames than the file holds or the limit allows", "video: frame count", want_count, count, why)
    check(abs(fps - 5) < 1e-6, "VideoFileDataset reports another frame rate than the file has", "video: frame rate", 5, fps, why)
    for i, item in enumerate(items):
        want_shape = (3, height, width) if channel_dim == 0 else (height, width, 3)
        check(item.shape == want_shape, "A video frame has another shape than the channel position asks for", "video: frame shape", list(want_shape), list(item.shape), why)
        pixels = np.moveaxis(item, 0, -1) if channel_dim == 0 else item
        mean = pixels.reshape(-1, 3).astype(float).mean(0)
        bgr = colors[i].astype(float)
        want = bgr[::-1] if order == "RGB" else bgr
        other = bgr if order == "RGB" else bgr[::-1]
        # JPEG frames lose a little color; the check needs the two orders to be far apart
        if np.abs(want - other).max() > 60:
            check(np.abs(mean - want).max() < 30, "A video frame comes back in another color order than asked for", "video: color order", want.tolist(), mean.tolist(), why)
    if p.int(0, 3) == 0:
        with harness.rejects(strict=True) as r:
            codecs = VideoFileDataset.get_available_codecs()
        if r.ok:
            check(codecs.get("MJPG") == ".mjpeg" and set(codecs.values()) <= {".mp4", ".avi", ".mjpeg"}, "get_available_codecs does not list the MJPG codec that wrote this video",
                  "video: available codecs", {"MJPG": ".mjpeg"}, codecs, why)


def mode_collate(p, seed, work):
    g = torch.Generator().manual_seed(seed)
    n = p.int(1, 4)
    shape = [1, p.int(1, 4), p.int(1, 4)]
    kind = p.pick(["tensor", "meta", "dict", "ragged", "pad", "nested", "dev"])
    harness.feature("collate", kind)
    harness.note("settings", dict(kind=kind, items=n, shape=shape))
    why = "Every batch of every training run goes through collation."
    tensors = [torch.rand(shape, generator=g) for _ in range(n)]
    if kind in ("tensor", "meta", "dict", "nested"):
        if kind == "tensor":
            batch = list(tensors)
        elif kind == "meta":
            batch = [MetaTensor(t, meta={"name": f"case{i}"}) for i, t in enumerate(tensors)]
        elif kind == "dict":
            batch = [{"image": MetaTensor(t, meta={"name": f"case{i}"}), "label": i, "text": f"t{i}"} for i, t in enumerate(tensors)]
        else:
            batch = [[{"image": t, "label": i}, {"image": t + 1, "label": i + 10}] for i, t in enumerate(tensors)]
        with harness.rejects(strict=True) as r:
            out = list_data_collate(batch)
        if not r.ok:
            return
        want = torch.stack(tensors) if kind != "nested" else torch.stack([v for t in tensors for v in (t, t + 1)])
        got = out["image"] if isinstance(out, dict) else out
        check(close(got, want), "list_data_collate differs from stacking the items", "collate: stack", want.tolist(), torch.as_tensor(got).tolist(), why)
        if kind == "dict":
            check(out["label"].tolist() == list(range(n)) and list(out["text"]) == [f"t{i}" for i in range(n)], "list_data_collate changes the labels or the text of a batch",
                  "collate: other items", [list(range(n)), [f"t{i}" for i in range(n)]], [out["label"].tolist(), list(out["text"])], why)
        if kind in ("meta", "dict"):
            with harness.rejects(strict=True) as r:
                items = decollate_batch(out)
            if r.ok:
                imgs = [it["image"] if isinstance(it, dict) else it for it in items]
                check(len(imgs) == n and all(close(a, b) for a, b in zip(imgs, tensors)), "decollate_batch after list_data_collate does not return the items",
                      "collate: decollate values", None, None, why)
                names = [im.meta.get("name") for im in imgs]
                check(names == [f"case{i}" for i in range(n)], "decollate_batch gives an item the metadata of another item", "collate: decollate metadata",
                      [f"case{i}" for i in range(n)], names, why)
    elif kind == "ragged":
        batch = [{"image": t, "label": i} for i, t in enumerate(tensors)] + [{"image": torch.rand([1, shape[1] + 1, shape[2]], generator=g), "label": n}]
        raised = None
        try:
            list_data_collate(batch)
        except Exception as e:  # noqa: BLE001
            raised = e
        check(raised is not None, "list_data_collate stacks items of different shapes", "collate: different shapes are refused", "an error", "no error", why)
        check(isinstance(raised, (RuntimeError, TypeError)) and "image" in str(raised), "The error for items of different shapes does not name the key",
              "collate: error names the key", "an error that names 'image'", repr(raised)[:300], why)
    elif kind == "pad":
        sizes = [[1, p.int(1, 5), p.int(1, 5)] for _ in range(n)]
        batch = [{"image": torch.rand(s, generator=g), "label": i} for i, s in enumerate(sizes)]
        method = p.pick(["symmetric", "end"])
        with harness.rejects(strict=True) as r:
            out = pad_list_data_collate(batch, method=method)
        if not r.ok:
            return
        want = [n, 1, max(s[1] for s in sizes), max(s[2] for s in sizes)]
        check(list(out["image"].shape) == want, "pad_list_data_collate does not pad every item to the largest size", "collate: padded shape", want, list(out["image"].shape), why)
        if method == "end":
            for i, item in enumerate(batch):
                h, w = item["image"].shape[1:]
                check(close(out["image"][i][:, :h, :w], item["image"]), "pad_list_data_collate changes the values of an item", "collate: padded values",
                      item["image"].tolist(), torch.as_tensor(out["image"][i][:, :h, :w]).tolist(), why)
    else:
        batch = [{"image": t, "label": i, "name": f"n{i}"} for i, t in enumerate(tensors)]
        level = p.int(0, 3)
        logging.disable(logging.NOTSET)
        logger = logging.getLogger("fuzz_dev_collate")
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        try:
            with harness.rejects(strict=True) as r:
                dev_collate(batch if p.bool() else tensors, level=level, logger_name="fuzz_dev_collate")
        finally:
            logger.removeHandler(handler)
            logging.disable(logging.CRITICAL)
        if r.ok:
            text = stream.getvalue()
            check("collate" in text, "dev_collate writes nothing to its logger", "collate: dev_collate reports", "a report", text[:200], why)


def mode_jupyter(p, seed, work):
    kind = p.pick(["graph", "images", "status", "thread"])
    harness.feature("jupyter", kind)
    g = torch.Generator().manual_seed(seed)
    why = "Notebook users follow their training with these plots."
    fig = plt.figure(figsize=(4, 3))
    try:
        if kind == "graph":
            points = p.int(1, 6)
            with_steps = p.bool()
            values = torch.rand(points, generator=g).tolist()
            graphmap = {"loss": [(i * 2, v) for i, v in enumerate(values)] if with_steps else values, "empty": []}
            yscale = p.pick(["log", "linear"])
            window = p.pick([0, 0, 2, 10])
            harness.note("settings", dict(graphmap=graphmap, yscale=yscale, avg_keys=["loss"], window_fraction=window))
            ax = fig.add_subplot(1, 1, 1)
            with harness.rejects(strict=True) as r:
                plot_metric_graph(ax, "title", graphmap, yscale=yscale, avg_keys=("loss",), window_fraction=max(window, 1))
            if not r.ok:
                return
            lines = {line.get_label(): line for line in ax.get_lines()}
            label = next((k for k in lines if k.startswith("loss") and "Avg" not in k), None)
            check(label is not None, "plot_metric_graph draws no line for a metric", "jupyter: metric line", "a line labeled loss", list(lines), why)
            if label:
                check(close(lines[label].get_ydata(), values, 1e-6), "plot_metric_graph draws other values than the metric holds", "jupyter: metric values", values,
                      list(lines[label].get_ydata()), why)
                if with_steps:
                    check(list(lines[label].get_xdata()) == [i * 2 for i in range(points)], "plot_metric_graph draws the values at other steps than given",
                          "jupyter: metric steps", [i * 2 for i in range(points)], list(lines[label].get_xdata()), why)
        elif kind == "images":
            count = p.int(0, 3)
            images = {f"img{i}": torch.rand([p.pick([1, 3]), p.int(2, 5), p.int(2, 5)], generator=g).numpy() for i in range(count)}
            graphmap = {"loss": torch.rand(p.int(1, 4), generator=g).tolist()}
            harness.note("settings", dict(images={k: list(v.shape) for k, v in images.items()}, graphmap=graphmap))
            with harness.rejects(strict=True) as r:
                axes = plot_metric_images(fig, "title", graphmap, images, yscale="linear")
            if r.ok:
                check(len(axes) >= 1 and len(fig.axes) >= 1, "plot_metric_images draws nothing", "jupyter: image figure", "at least one axis", len(fig.axes), why)
        else:
            net = nn.Linear(2, 1)
            opt = torch.optim.SGD(net.parameters(), lr=0.1)
            length, epochs = p.int(1, 3), p.int(1, 3)
            torch.manual_seed(seed)

            def step(engine, batch):
                opt.zero_grad()
                loss = (net(batch) ** 2).mean()
                loss.backward()
                opt.step()
                return {"loss": loss, "image": batch.reshape(1, 1, 2)}

            engine = Engine(step)
            data = [torch.rand(1, 2) for _ in range(length)]
            harness.note("settings", dict(epochs=epochs, epoch_length=length))
            if kind == "status":
                logger = type("Logger", (), {"loss": [], "metrics": {}})()

                @engine.on(Events.ITERATION_COMPLETED)
                def record(e):
                    logger.loss.append((e.state.iteration, float(e.state.output["loss"])))

                engine.run(data, max_epochs=epochs)
                with harness.rejects(strict=True) as r:
                    out = plot_engine_status(engine, logger, "status", image_fn=None if p.bool() else (lambda name, t: None), fig=fig)
                if r.ok:
                    check(out is not None and len(fig.axes) >= 1, "plot_engine_status draws nothing", "jupyter: engine status figure", "a figure", None, why)
            else:
                with harness.rejects(strict=True) as r:
                    con = ThreadContainer(engine, loss_transform=lambda o: o["loss"].item(), metric_transform=lambda name, v: v)
                    con.engine.run(data, max_epochs=epochs)
                    status = con.status_dict
                    text = con.status()
                if not r.ok:
                    return
                check(status[StatusMembers.EPOCHS.value] == f"{epochs}/{epochs}", "ThreadContainer reports another epoch than the engine reached",
                      "jupyter: container progress", f"{epochs}/{epochs}", status[StatusMembers.EPOCHS.value], why)
                check(abs(float(status[StatusMembers.LOSS.value]) - float(engine.state.output["loss"])) < 1e-6, "ThreadContainer reports another loss than the last step returned",
                      "jupyter: container loss", float(engine.state.output["loss"]), status[StatusMembers.LOSS.value], why)
                check(isinstance(text, str) and "Loss" in text, "ThreadContainer.status does not name the loss", "jupyter: container status text", "text with Loss", text, why)
                with harness.rejects(strict=True) as r:
                    drawn = con.plot_status(type("Logger", (), {"loss": [(1, 0.5)], "metrics": {}})())
                if r.ok:
                    check(drawn is not None, "ThreadContainer.plot_status returns no figure", "jupyter: container figure", "a figure", None, why)
    finally:
        plt.close(fig)
        plt.close("all")


class _World:
    """Stands in for the other processes of a distributed run: it answers a gather with the data of every rank."""

    def __init__(self, backend):
        self.backend, self.ranks, self.calls = backend, [], 0

    def is_available(self):
        return True

    def is_initialized(self):
        return True

    def get_backend(self):
        return self.backend

    def get_rank(self):
        return 0

    def get_world_size(self):
        return len(self.ranks)

    def _padded(self):
        rows = [r.unsqueeze(0) if r.ndim == 0 else r for r in self.ranks]
        longest = max(len(r) for r in rows)
        return [torch.cat([r, r.new_zeros([longest - len(r)] + list(r.shape[1:]))]) for r in rows]

    def _lengths(self):
        return [1 if r.ndim == 0 else len(r) for r in self.ranks]

    def all_gather(self, first, second=None):
        if second is None:  # the Ignite form: one argument, the result is returned
            return self._lengths() if isinstance(first, int) else torch.cat(self._padded())
        self.calls += 1  # the PyTorch form fills a list: the lengths on the first call, the data on the second
        fill = [torch.as_tensor([n]) for n in self._lengths()] if self.calls % 2 else self._padded()
        for i, value in enumerate(fill):
            first[i] = value
        return None


def several_processes(p, g):
    """``evenly_divisible_all_gather``, ``string_list_all_gather``, ``get_dist_device`` and ``RankFilter`` in a run of several processes."""
    import monai.utils.dist as dist_module

    why = ("In a distributed run every process holds a part of the results, and the parts can have different lengths. "
           "The gather helpers must return every part whole and in rank order; a lost or padded row changes the metric of the whole run.")
    api = p.pick(["ignite", "torch"])
    backend = p.pick(["gloo", "nccl", "mpi"])
    count = p.int(2, 4)
    scalar = p.int(0, 7) == 0
    width = p.int(1, 3)
    parts = [torch.rand([], generator=g) if scalar else torch.rand([p.int(0, 4), width], generator=g) for _ in range(count)]
    concat = p.bool() and not scalar
    idle = p.int(0, 7) == 0  # seldom, one process has no strings: that case is a known finding
    names = [[f"case{r}_{i}" + "é" * p.int(0, 1) for i in range(p.int(1, 3))] for r in range(count)]
    if idle:
        names[p.int(0, count - 1)] = []
    harness.note("distributed run", dict(api=api, backend=backend, processes=count, lengths=[list(x.shape) for x in parts], concat=concat, strings=names))
    harness.code("# Run under several processes (for example `torchrun --nproc_per_node=N`); every rank holds one of the parts above.",
                 f"gathered = evenly_divisible_all_gather(part_of_this_rank, concat={concat})",
                 "names = string_list_all_gather(names_of_this_rank)", imports=["from monai.utils.dist import evenly_divisible_all_gather, string_list_all_gather"])
    world = _World(backend)
    saved = dist_module.idist, dist_module.has_ignite, dist_module.dist
    dist_module.idist, dist_module.has_ignite, dist_module.dist = world, api == "ignite", world
    try:
        device = dist_module.get_dist_device()
        check(device == (torch.device("cpu") if backend == "gloo" else None), "get_dist_device names another device than the CPU for gloo and none for a backend without a GPU",
              "world: device", "cpu for gloo, else None", str(device), why)
        rank = p.int(0, 3)
        chosen = p.pick([None, rank])
        keep = dist_module.RankFilter(rank=chosen).filter(logging.LogRecord("x", logging.INFO, "", 0, "m", None, None))
        check(keep == ((chosen or 0) == 0), "RankFilter does not keep the log records of rank 0 only", "world: rank filter", (chosen or 0) == 0, keep, why)
        custom = dist_module.RankFilter(rank=rank, filter_fn=lambda r: r % 2 == 1).filter(None)
        check(custom == (rank % 2 == 1), "RankFilter does not apply the given rule to its rank", "world: rank filter rule", rank % 2 == 1, custom, why)
        world.ranks = parts
        out = dist_module.evenly_divisible_all_gather(parts[0], concat=concat)
        if concat:
            want = torch.cat(parts)
            check(isinstance(out, torch.Tensor) and close(out, want), "evenly_divisible_all_gather does not return the rows of every process in rank order", "world: gather joined",
                  want.tolist(), torch.as_tensor(out).tolist(), why)
        else:
            same = isinstance(out, list) and len(out) == count and all(close(a, b) for a, b in zip(out, parts))
            check(same, "evenly_divisible_all_gather(concat=False) does not return the part of every process unchanged", "world: gather list",
                  [x.tolist() for x in parts], [torch.as_tensor(x).tolist() for x in out], why)
        with harness.rejects(ValueError, strict=True) as r:
            dist_module.evenly_divisible_all_gather(parts[0].tolist())
        check(not r.ok, "evenly_divisible_all_gather accepts a list in place of a tensor", "world: gather refusal", "ValueError", "a result", why)
        world.ranks = [torch.tensor(bytearray("\t".join(n), "utf-8"), dtype=torch.long) for n in names]
        world.calls = 0
        got = dist_module.string_list_all_gather(names[0])
        want = [n for part in names for n in part]
        if all(names):
            check(got == want, "string_list_all_gather does not return the strings of every process in rank order", "world: gather strings", want, got, why)
        else:  # a known finding, so it has its own check
            check(got == want, "string_list_all_gather adds an empty string for a process that has no strings", "world: gather strings, empty process", want, got,
                  why + " A process with an empty list sends the empty text, and splitting it gives one empty string.")
    finally:
        dist_module.idist, dist_module.has_ignite, dist_module.dist = saved


def mode_system(p, seed, work):
    kind = p.pick(["config", "gather", "replace", "profile", "device", "casts", "world"])
    harness.feature("system", kind)
    g = torch.Generator().manual_seed(seed)
    if kind == "world":
        return several_processes(p, g)
    if kind == "config":
        if COUNT[0] > 15:  # the report is the same for every input
            return
        COUNT[0] += 1
        out = io.StringIO()
        with harness.rejects(strict=True) as r:
            print_config(file=out)
            with contextlib.redirect_stdout(out):
                print_debug_info(file=out) if p.bool() else None
            info = get_system_info()
        if r.ok:
            text = out.getvalue()
            check(monai.__version__ in text and torch.__version__ in text, "print_config does not name the installed MONAI and PyTorch versions", "system: versions",
                  [], [v for v in (monai.__version__, torch.__version__) if v not in text])
            check(isinstance(info, dict) and len(info) > 0, "get_system_info returns nothing", "system: system info", "a dict with entries", type(info).__name__)
    elif kind == "gather":
        n = p.int(0, 4)
        concat = p.bool()
        data = torch.rand([n, p.int(1, 3)], generator=g)
        strings = [f"s{i}" + "\t" * p.int(0, 1) for i in range(n)]
        harness.note("settings", dict(shape=list(data.shape), concat=concat, strings=strings))
        with harness.rejects(strict=True) as r:
            out = evenly_divisible_all_gather(data, concat=concat)
        if r.ok:
            got = out if isinstance(out, torch.Tensor) else (torch.cat(list(out)) if len(out) else data[:0])
            check(close(got, data), "evenly_divisible_all_gather in one process does not return its input", "system: gather tensors", data.tolist(), torch.as_tensor(got).tolist())
        with harness.rejects(strict=True) as r:
            out = string_list_all_gather(strings)
        if r.ok:
            check(list(out) == strings, "string_list_all_gather in one process does not return its input", "system: gather strings", strings, list(out))
    elif kind == "replace":
        layers = [nn.Conv2d(1, 2, 1), nn.ReLU(), nn.Sequential(nn.ReLU(), nn.BatchNorm2d(2)), nn.ReLU()]
        net = nn.Sequential(*layers[: p.int(1, 4)])
        before = sum(isinstance(m, nn.ReLU) for m in net.modules())
        with harness.rejects(strict=True) as r:
            with contextlib.redirect_stdout(io.StringIO()):
                replace_modules_by_type(net, {"ReLU": lambda module: nn.Tanh()})
        if r.ok:
            after = sum(isinstance(m, nn.Tanh) for m in net.modules())
            left = sum(isinstance(m, nn.ReLU) for m in net.modules())
            check(after == before and left == 0, "replace_modules_by_type does not replace every module of the type", "system: replace modules", [before, 0], [after, left])
    elif kind == "casts":
        # The helpers that prepare a network for export in half precision: norm layers run in 32 bit, everything else keeps its type.
        dims = p.int(1, 3)
        conv = [nn.Conv1d, nn.Conv2d, nn.Conv3d][dims - 1]
        norms = {"batch": [nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d][dims - 1], "instance": [nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d][dims - 1]}
        picks = [p.pick(["batch", "instance", "group", "none"]) for _ in range(p.int(1, 3))]
        torch.manual_seed(p.int(0, 999))
        layers, sources = [], []
        for i, name in enumerate(picks):
            layers.append(conv(1 if i == 0 else 2, 2, 1))
            sources.append(f"nn.Conv{dims}d({1 if i == 0 else 2}, 2, 1)")
            if name in norms:
                layers.append(norms[name](2, affine=True))
                sources.append(f"nn.{norms[name].__name__}(2, affine=True)")
            elif name == "group":
                layers.append(nn.GroupNorm(1, 2))
                sources.append("nn.GroupNorm(1, 2)")
            layers.append(nn.ReLU())
            sources.append("nn.ReLU()")
        net = nn.Sequential(*layers).eval()
        x = torch.rand([2, 1] + [p.int(2, 4)] + [p.int(1, 4) for _ in range(dims - 1)], generator=g)  # instance norm needs more than one voxel
        harness.note("settings", dict(dims=dims, norms=picks, input=list(x.shape)))
        harness.code(f"net = nn.Sequential({', '.join(sources)}).eval()", f"x = torch.rand({list(x.shape)})", "want = net(x)", "add_casts_around_norms(net)", "got = net(x)",
                     imports=["import torch", "from torch import nn", "from monai.networks.utils import CastToFloat, add_casts_around_norms, cast_all"])
        with torch.no_grad():
            want = net(x)
        keys = set(net.state_dict())
        expected = sum(name in norms for name in picks)
        with contextlib.redirect_stdout(io.StringIO()):
            add_casts_around_norms(net)
        wrapped = sum(isinstance(m, CastToFloat) for m in net.modules())
        with torch.no_grad():
            after = net(x)
        check(close(after, want), "A network gives another result after add_casts_around_norms", "casts: same result", want.flatten()[:6].tolist(), after.flatten()[:6].tolist())
        check({k.replace(".mod.", ".") for k in net.state_dict()} == keys, "add_casts_around_norms loses or adds weights", "casts: same weights", sorted(keys), sorted(net.state_dict()))
        harness.check(wrapped == expected, "add_casts_around_norms leaves a batch or instance norm layer without a cast", check="casts: every norm layer wrapped",
                      expected=f"{expected} wrapped layers for {picks} in {dims}D", got=wrapped, priority=harness.LOW,
                      why="A norm layer without the cast runs in half precision in the exported network, which the helper exists to prevent.")
        half = torch.rand([3, 2], generator=g).half()
        seen = []

        class Probe(nn.Module):
            def forward(self, *args):
                seen.extend(a.dtype for a in args)
                return args[0] * 2 if len(args) == 1 else (args[0] * 2, {"sum": args[0] + args[1]})

        out = CastToFloat(Probe())(half)
        check(seen == [torch.float32] and out.dtype == torch.float16 and close(out.float(), half.float() * 2, 1e-2), "CastToFloat does not run its module in 32 bit and return the input type",
              "casts: CastToFloat", "module sees float32, result is float16", (seen, str(out.dtype)))
        seen.clear()
        first, second = CastToFloatAll(Probe())(half, half)
        check(seen == [torch.float32] * 2 and first.dtype == torch.float16 and second["sum"].dtype == torch.float16 and close(second["sum"].float(), half.float() * 2, 1e-2),
              "CastToFloatAll does not cast every input and every result", "casts: CastToFloatAll", "float32 inside, float16 results", (seen, str(first.dtype)))
        seen.clear()
        temp = CastTempType(torch.float16, torch.float64, Probe())
        check(temp(half).dtype == torch.float16 and seen == [torch.float64] and temp(half.float()).dtype == torch.float32 and seen[-1] == torch.float32,
              "CastTempType does not cast only tensors of the initial type", "casts: CastTempType", got=seen)
        nested = (half, {"a": half, "b": (half.float(),)})
        got = cast_all(nested)
        check(got[0].dtype == torch.float32 and got[1]["a"].dtype == torch.float32 and got[1]["b"][0].dtype == torch.float32 and torch.equal(got[0], half.float()),
              "cast_all does not cast the tensors inside tuples and dictionaries", "casts: cast_all", got=repr(got)[:200])
        swap = simple_replace(nn.ReLU, nn.SiLU)
        inplace = p.bool()
        made = swap(nn.ReLU(inplace=inplace))
        check(isinstance(made, nn.SiLU) and made.inplace == inplace and swap(nn.Tanh()) is None, "simple_replace does not copy the settings or replaces another type", "casts: simple_replace",
              f"SiLU(inplace={inplace}) and None", repr(made))
        extra = p.pick(["a number", "a list", "text"])
        value = {"a number": 3, "a list": [half], "text": "name"}[extra]
        harness.code(f"out = cast_all((torch.rand(3, 2).half(), {'[torch.rand(3, 2).half()]' if extra == 'a list' else repr(value)}))", "print(out[1])")
        got = cast_all((half, value))
        harness.check(got[1] is not None, f"cast_all replaces {extra} in a tuple by None", check="casts: cast_all keeps other values", expected=repr(value)[:80], got=repr(got[1]),
                      priority=harness.LOW, why="CastToFloatAll passes every result of the wrapped module through cast_all, so such a result is lost.")
    elif kind == "profile":
        shape = [p.int(1, 4) for _ in range(p.int(1, 4))]
        ranges = []
        for _ in shape:
            choice = p.pick(["fixed", "range", "any"])
            ranges.append(p.int(1, 3) if choice == "fixed" else [1, 2, 4] if choice == "range" else None)
        harness.note("settings", dict(shape=shape, dynamic_batchsize=[1, 2, 4], ranges=ranges))
        with harness.rejects(strict=True) as r:
            lo, opt, hi = get_profile_shapes(shape, [1, 2, 4])
        if r.ok:
            check(list(lo)[1:] == shape[1:] and [lo[0], opt[0], hi[0]] == [1, 2, 4], "get_profile_shapes does not put the batch sizes on the first axis only",
                  "system: profile shapes", [[1, *shape[1:]], [2, *shape[1:]], [4, *shape[1:]]], [list(lo), list(opt), list(hi)])
    else:
        t = torch.rand([2, 2], generator=g)
        obj = p.pick(["tensor", "list", "dict", "nested", "other"])
        data = {"tensor": t, "list": [t, t + 1], "dict": {"a": t, "b": "text"}, "nested": {"a": [t, (t + 1, 3)], "b": None}, "other": "text"}[obj]
        harness.note("settings", dict(obj=obj))
        with harness.rejects(strict=True) as r:
            out = copy_to_device(data, "cpu", verbose=p.bool())
        if r.ok:
            check(type(out) is type(data), "copy_to_device returns another container type", "system: copy_to_device type", type(data).__name__, type(out).__name__)
            if obj == "nested":
                check(close(out["a"][1][0], t + 1) and out["a"][1][1] == 3 and out["b"] is None, "copy_to_device changes nested values", "system: copy_to_device values")


def mode_mergers(p, seed, work):
    from zarr.codecs import BytesCodec, GzipCodec, ZstdCodec

    why = "Patch inference of a whole slide or volume must put every patch back at its place."
    g = torch.Generator().manual_seed(seed)
    dims = p.pick([2, 3])
    merged = [1, p.int(1, 2)] + [p.int(2, 7) for _ in range(dims)]
    cropped = [merged[0], merged[1]] + [p.int(1, k) for k in merged[2:]] if p.int(0, 2) == 0 else None
    kw = {}
    if p.bool():
        kw["value_store"] = os.path.join(work, "values.zarr")
    if p.bool():
        kw["count_store"] = os.path.join(work, "counts.zarr")
    packing = p.pick(["none", "none", "codecs", "codec lists", "old name, list", "old name, one codec"])
    pick_codecs = lambda: [BytesCodec()] + ([p.pick([GzipCodec, ZstdCodec])()] if p.bool() else [])  # noqa: E731
    if packing == "codecs":
        kw["codecs"] = pick_codecs()
    elif packing == "codec lists":
        kw.update(codecs=pick_codecs(), value_codecs=pick_codecs(), count_codecs=pick_codecs())
    elif packing == "old name, list":
        kw.update(compressor=pick_codecs(), value_compressor=pick_codecs(), count_compressor=pick_codecs())
    elif packing == "old name, one codec":
        kw[p.pick(["compressor", "value_compressor", "count_compressor"])] = BytesCodec()
    chunks = p.pick([True, True, False, "sizes"])
    if chunks == "sizes":
        chunks = tuple(p.int(1, k) for k in merged)
    kw["chunks"] = chunks
    dtype = p.pick(["float32", "float32", "float64"])
    kw.update(dtype=dtype, value_dtype=dtype, count_dtype=p.pick(["uint8", "uint16", "float32"]), thread_locking=p.bool())
    patches = []
    for _ in range(p.int(1, 6)):
        size = [p.int(1, k) for k in merged[2:]]
        location = [p.int(0, k - n) for k, n in zip(merged[2:], size)]
        patches.append((torch.rand([1, merged[1], *size], generator=g), location))
    shown = {k: ([type(c).__name__ for c in v] if isinstance(v, list) else type(v).__name__ if "compressor" in k else v) for k, v in kw.items()}
    harness.note("settings", dict(merged_shape=merged, cropped_shape=cropped, **{k: (os.path.basename(v) if "store" in k else v) for k, v in shown.items()}))
    harness.note("patches", [(list(v.shape), loc) for v, loc in patches])
    harness.feature("merger", "packing", packing)
    harness.code(f"merger = ZarrAvgMerger(merged_shape={merged}, cropped_shape={cropped}, store='merged.zarr', "
                 + ", ".join(f"{k}={v!r}" for k, v in shown.items() if "store" not in k) + ")",
                 *[f"merger.aggregate(torch.rand({list(v.shape)}), {loc})" for v, loc in patches], "out = merger.finalize()",
                 imports=["import torch", "from monai.inferers import ZarrAvgMerger", "from zarr.codecs import BytesCodec, GzipCodec, ZstdCodec"])
    with harness.rejects(ValueError, strict=True) as empty:
        ZarrAvgMerger(merged_shape=(), store=os.path.join(work, "empty.zarr"))
    check(not empty.ok, "ZarrAvgMerger accepts an empty merged shape", "mergers: empty shape refused", "ValueError", "accepted", why)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            merger = ZarrAvgMerger(merged_shape=merged, cropped_shape=cropped, store=os.path.join(work, "merged.zarr"), **kw)
    except TypeError as exc:
        if packing != "old name, one codec":
            raise
        # One codec under the older, deprecated argument name fails with zarr 3. The argument is about to be removed, so this is not reported.
        harness.note("refused", f"{type(exc).__name__}: {exc}")
        return
    plain = AvgMerger(merged_shape=merged, cropped_shape=cropped)
    sums = np.zeros(merged, dtype=np.float64)
    counts = np.zeros(merged, dtype=np.int64)
    for values, location in patches:
        merger.aggregate(values, location)
        plain.aggregate(values, location)
        where = (slice(None), slice(None), *[slice(a, a + n) for a, n in zip(location, values.shape[2:])])
        sums[where] += values.numpy()
        counts[where] += 1
    check(np.array_equal(np.asarray(merger.get_counts()[:]), counts), "ZarrAvgMerger counts another number of patches per voxel", "mergers: counts",
          counts.tolist(), np.asarray(merger.get_counts()[:]).tolist(), why)
    check(np.allclose(np.asarray(merger.get_values()[:]), sums, atol=1e-5), "ZarrAvgMerger sums other values per voxel", "mergers: sums", sums.tolist(),
          np.asarray(merger.get_values()[:]).tolist(), why)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore")
        out = merger.finalize()
        want = plain.finalize()
    got = np.asarray(out[:])
    final = cropped or merged
    check(list(got.shape) == final and str(out.dtype) == dtype, "ZarrAvgMerger.finalize returns another shape or data type than asked for",
          "mergers: shape and type", (final, dtype), (list(got.shape), str(out.dtype)), why)
    check(close(got, want.numpy(), 1e-5), "ZarrAvgMerger and AvgMerger merge the same patches to other values", "mergers: equals AvgMerger",
          want.tolist(), got.tolist(), why)
    if isinstance(chunks, tuple):
        check(tuple(out.chunks) == chunks, "ZarrAvgMerger does not use the chunk sizes it was given", "mergers: chunk sizes", chunks, tuple(out.chunks), why)
    check(merger.finalize() is out and merger.get_output() is out and np.array_equal(np.asarray(out[:]), got, equal_nan=True),
          "A second ZarrAvgMerger.finalize changes the result", "mergers: finalize twice", why=why)
    with harness.rejects(ValueError, strict=True) as late:
        merger.aggregate(*patches[0])
    check(not late.ok, "ZarrAvgMerger takes a patch after finalize", "mergers: no patch after finalize", "ValueError", "accepted", why)


RUN = {"mergers": mode_mergers, "mlflow": mode_mlflow, "lmdb": mode_lmdb, "patches": mode_patches, "onnx": mode_onnx, "video": mode_video, "collate": mode_collate,
       "jupyter": mode_jupyter, "system": mode_system}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    seed = p.int(0, 20)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    work = tempfile.mkdtemp(dir=WORK)
    try:
        RUN[mode](p, seed, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes(40)] + [bytes((19 * j + 41 * k + j * k) % 256 for j in range(60 + 20 * (k % 5))) for k in range(12)]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
