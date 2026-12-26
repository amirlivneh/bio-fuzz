#!/usr/bin/env python3
"""Fuzz MONAI's remaining handlers, the learning rate finder and smaller network blocks.

1. ``fft_conv``: ``DepthwiseFFTConv2d`` and ``DepthwiseFFTConv3d`` give the result of the plain depthwise
   convolution with the same weights, with and without channel chunks, and refuse other settings.
2. ``fcn``: ``GCN``, ``Refine``, ``FCN`` and ``MCFCN`` keep the image size, give the same output for the
   same input, and treat each item of a batch alone.
3. ``tensorboard``: ``TensorBoardStatsHandler`` writes each loss and metric at its step, and
   ``TensorBoardImageHandler`` writes an image at each interval; the log is read back and compared.
4. ``probmap``: ``ProbMapProducer`` saves, for each slide, a map with each probability at its location.
5. ``config``: ``print_config``, ``print_debug_info`` and the system information helpers name the
   installed versions.
6. ``lrfinder``: ``LearningRateFinder`` tries learning rates inside the requested range in rising
   order, restores the model and the optimizer afterwards, and reports the steepest point of its
   own history.
7. ``tracing``: the NVTX handlers (``RangeHandler``, ``RangePushHandler``, ``RangePopHandler``, ``MarkHandler``)
   push, pop and mark at their events, with a recorder in place of the CUDA library; the ClearML
   handlers ask a stand-in ``clearml`` module for one task and then log like the TensorBoard handlers.
8. ``small_parts``: ``AbsoluteVolumeDifferenceMetric`` vs voxel counts in NumPy, ``ConjugateGradient`` vs a direct
   solve, the detection output helpers and ``predict_with_inferer``, ``MethodReplacer`` and ``RestartGenerator``,
   ``CSVSaver`` rows against the saved values.
"""

import contextlib
import copy
import importlib.machinery
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import types
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    from ignite.engine import Engine
    import torch
    from torch import nn

    import monai
    from monai.config import deviceconfig
    from monai.data import DataLoader, Dataset, MetaTensor
    from monai.handlers import ClearMLImageHandler, ClearMLStatsHandler, ProbMapProducer, TensorBoardImageHandler, TensorBoardStatsHandler
    from monai.handlers import nvtx_handlers
    from monai.apps.detection.utils import predict_utils
    from monai.inferers import SlidingWindowInferer
    from monai.metrics import AbsoluteVolumeDifferenceMetric, compute_absolute_volume_difference
    from monai.networks.layers import ConjugateGradient
    from monai.utils.decorators import MethodReplacer, RestartGenerator
    from monai.handlers.nvtx_handlers import MarkHandler, RangeHandler, RangePopHandler, RangePushHandler
    from monai.networks.blocks.fcn import FCN, GCN, MCFCN, Refine
    from monai.networks.blocks.hyena import DepthwiseFFTConv2d, DepthwiseFFTConv3d
    from monai.optimizers import LearningRateFinder

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["fft_conv", "fcn", "tensorboard", "probmap", "config", "lrfinder", "tracing", "small_parts"]
WORK = tempfile.mkdtemp(prefix="fuzz_extras_")
WHY = "Training scripts rely on these parts without a second look. A wrong result here changes a log, a saved map or a model with no error."
NETS = {}


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def close(a, b, tol=1e-4):
    a, b = torch.as_tensor(np.asarray(a)).double(), torch.as_tensor(np.asarray(b)).double()
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=tol, rtol=tol, equal_nan=True))


def mode_fft_conv(p, seed, work):
    nd = p.pick([2, 3])
    ch = p.int(1, 4)
    k = p.pick([1, 3, 5])
    shape = [max(p.int(1, 7), 2) for _ in range(nd)]
    batch = p.int(1, 2)
    chunk = p.pick([0, 0, 1, 2, 8])
    bad = p.pick(["groups", "padding", "bias", "channels", "even kernel"]) if p.int(0, 7) == 0 else None
    kw = dict(in_channels=ch, out_channels=ch, kernel_size=k, groups=ch, padding=k // 2, bias=False, fft_chunk_size=chunk)
    if bad == "groups":
        kw.update(in_channels=2, out_channels=2, groups=1)
    elif bad == "padding":
        kw.update(kernel_size=3, padding=0)
    elif bad == "bias":
        kw["bias"] = True
    elif bad == "channels":
        kw["out_channels"] = ch * 2
    elif bad == "even kernel":
        kw.update(kernel_size=4, padding=2)
    harness.note("settings", dict(spatial_dims=nd, image=[batch, kw["in_channels"], *shape], **kw))
    harness.feature("fft_conv", nd, k, chunk, bad)
    torch.manual_seed(seed)
    with harness.rejects(strict=True) as r:
        conv = (DepthwiseFFTConv2d if nd == 2 else DepthwiseFFTConv3d)(**kw)
        x = torch.as_tensor(p.floats(batch * kw["in_channels"] * int(np.prod(shape)), -3.0, 3.0).astype(np.float32).reshape(batch, kw["in_channels"], *shape))
        with torch.no_grad():
            got = conv(x)
    if bad in ("groups", "padding", "bias", "channels"):
        check(not r.ok, "The FFT convolution accepts settings that it documents as unsupported", "fft_conv: refused", "an error", bad)
        return
    if not r.ok:
        return
    fn = nn.functional.conv2d if nd == 2 else nn.functional.conv3d
    with torch.no_grad():
        want = fn(x, conv.weight, None, 1, kw["padding"], 1, kw["groups"])
    check(close(got, want, 1e-3), "The FFT convolution differs from the plain depthwise convolution with the same weights", "fft_conv: plain convolution", want, got,
          why="A network gives another prediction when it switches to the faster FFT layer.")


def cached(name, build):
    """Keep one network between inputs: each holds a ResNet-50, about 100 MB."""
    if name not in NETS:
        NETS.clear()
        torch.manual_seed(7)
        NETS[name] = build().eval()
    return NETS[name]


def mode_fcn(p, seed, work):
    kind = p.pick(["gcn", "refine", "fcn", "mcfcn"])
    harness.feature("fcn", kind)
    batch = p.int(1, 2)
    if kind == "gcn":
        cin, planes, ks = p.int(1, 3), p.int(1, 3), p.pick([1, 3, 7])
        side = p.int(2, 9)
        x = torch.as_tensor(p.floats(batch * cin * side * side, -2.0, 2.0).astype(np.float32).reshape(batch, cin, side, side))
        harness.note("settings", dict(inplanes=cin, planes=planes, ks=ks, image=list(x.shape)))
        torch.manual_seed(seed)
        with harness.rejects(strict=True) as r:
            net = GCN(cin, planes, ks).eval()
            with torch.no_grad():
                out, again = net(x), net(x)
                single = net(x[:1])
        want = [batch, planes, side, side]
    elif kind == "refine":
        planes = p.int(1, 3)
        side = p.int(2, 9)
        x = torch.as_tensor(p.floats(batch * planes * side * side, -2.0, 2.0).astype(np.float32).reshape(batch, planes, side, side))
        harness.note("settings", dict(planes=planes, image=list(x.shape)))
        torch.manual_seed(seed)
        with harness.rejects(strict=True) as r:
            net = Refine(planes).eval()
            with torch.no_grad():
                out, again = net(x), net(x)
                single = net(x[:1])
        want = [batch, planes, side, side]
    else:
        out_ch = p.int(1, 2)
        mode = p.pick(["bilinear", "transpose"])
        cin = 3 if kind == "fcn" else p.pick([1, 2, 4])
        side = 32
        x = torch.as_tensor(p.floats(batch * cin * side * side, -2.0, 2.0).astype(np.float32).reshape(batch, cin, side, side))
        harness.note("settings", dict(kind=kind, in_channels=cin, out_channels=out_ch, upsample_mode=mode, image=list(x.shape)))
        with harness.rejects(strict=True) as r:
            if kind == "fcn":
                net = cached(("fcn", out_ch, mode), lambda: FCN(out_channels=out_ch, upsample_mode=mode, pretrained=False, progress=False))
            else:
                net = cached(("mcfcn", cin, out_ch, mode), lambda: MCFCN(in_channels=cin, out_channels=out_ch, upsample_mode=mode, pretrained=False, progress=False))
            with torch.no_grad():
                out, again = net(x), net(x)
                single = net(x[:1])
        want = [batch, out_ch, side, side]
    if not r.ok:
        return
    check(list(out.shape) == want and bool(torch.isfinite(out).all()), "The block gives another output size than documented, or values that are not finite", "fcn: output",
          want, list(out.shape))
    check(torch.equal(out, again), "The block gives another output for the same input", "fcn: same input", out, again)
    scale = float(out.abs().max()) + 1.0
    check(close(out[:1] / scale, single / scale, 1e-3), "The output for an item changes with the other items of its batch in evaluation mode", "fcn: batch items", single, out[:1])


def read_scalars(folder):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(folder, size_guidance={"scalars": 0, "images": 0})
    acc.Reload()
    scalars = {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags().get("scalars", [])}
    images = {tag: [e.step for e in acc.Images(tag)] for tag in acc.Tags().get("images", [])}
    return scalars, images


def mode_tensorboard(p, seed, work):
    epochs, iters = p.int(1, 3), p.int(1, 4)
    losses = np.round(p.floats(epochs * iters, 0.0, 5.0), 3).reshape(epochs, iters)
    form = p.pick(["scalar", "tensor", "dict", "none", "vector"])
    iteration_log = p.pick([True, False, 2])
    epoch_log = p.pick([True, False, 2])
    tag = p.pick(["Loss", "train_loss"])
    with_state = p.bool()
    images = p.bool()
    interval = p.int(1, 2)
    epoch_level = p.bool()
    own_writer = p.bool()
    harness.note("settings", dict(epochs=epochs, iterations=iters, losses=losses.tolist(), output=form, iteration_log=iteration_log, epoch_log=epoch_log, tag_name=tag,
                                  state_attributes=with_state, images=images, interval=interval, epoch_level=epoch_level))
    harness.feature("tensorboard", form, iteration_log, epoch_log, images)

    def step(engine, batch):
        value = float(losses[engine.state.epoch - 1, (engine.state.iteration - 1) % iters])
        engine.state.metrics["accuracy"] = value / 10
        engine.state.best = value + 1
        out = {"scalar": value, "tensor": torch.tensor(value), "dict": {"a": value, "b": torch.tensor(value * 2), "skip": torch.zeros(2)}, "none": None,
               "vector": torch.zeros(3)}[form]
        return [torch.full((1, 1, 4, 5), value), None, out] if images else out

    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(log_dir=work) if own_writer else None
    stats = None
    with harness.rejects(strict=True) as r:
        engine = Engine(step)
        kw = dict(summary_writer=writer) if own_writer else dict(log_dir=work)
        stats = TensorBoardStatsHandler(iteration_log=iteration_log, epoch_log=epoch_log, tag_name=tag, state_attributes=["best"] if with_state else None,
                                        output_transform=(lambda o: o[2]) if images else (lambda o: o), **kw)
        stats.attach(engine)
        if images:
            shower = TensorBoardImageHandler(interval=interval, epoch_level=epoch_level, batch_transform=lambda b: (b, b), output_transform=lambda o: o[0],
                                             summary_writer=stats._writer)
            shower.attach(engine)
        try:
            engine.run([torch.zeros(1, 1, 4, 5)] * iters, max_epochs=epochs)
        finally:
            # Close the log before the work folder is removed, also after an error.
            stats.close()
            if writer is not None:
                writer.close()
    if not r.ok:
        return
    scalars, shown = read_scalars(work)
    flat = losses.reshape(-1)
    every = 1 if iteration_log is True else iteration_log
    want = {}
    if iteration_log is not False and form in ("scalar", "tensor"):
        want[tag] = [(i + 1, float(v)) for i, v in enumerate(flat) if (i + 1) % every == 0]
    elif iteration_log is not False and form == "dict":
        want["a"] = [(i + 1, float(v)) for i, v in enumerate(flat) if (i + 1) % every == 0]
        want["b"] = [(i + 1, float(v) * 2) for i, v in enumerate(flat) if (i + 1) % every == 0]
    every_e = 1 if epoch_log is True else epoch_log
    if epoch_log is not False:
        ends = [(e + 1, float(losses[e, -1])) for e in range(epochs) if (e + 1) % every_e == 0]
        if ends:
            want["accuracy"] = [(e, v / 10) for e, v in ends]
            if with_state:
                want["best"] = [(e, v + 1) for e, v in ends]
    want = {k: v for k, v in want.items() if v}
    same = set(scalars) == set(want) and all(len(scalars[k]) == len(want[k]) and all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-4 for a, b in zip(scalars[k], want[k]))
                                             for k in want)
    check(same, "The TensorBoard log does not hold each loss and metric at its step", "tensorboard: scalars", want, scalars,
          why="The training curve that a researcher reads shows other values than the run produced.")
    if images:
        count = (epochs if epoch_level else epochs * iters) // interval
        got = sum(len(v) for v in shown.values())
        check(got >= count and (count == 0) == (got == 0), "The TensorBoard log does not hold an image for each interval", "tensorboard: images", count, shown)


def mode_probmap(p, seed, work):
    n_images = p.int(1, 3)
    sizes = [(p.int(1, 4), p.int(1, 4)) for _ in range(n_images)]
    postfix = p.pick(["", "_prob"])
    dtype = p.pick([np.float64, np.float32])
    records, samples = [], []
    for i, size in enumerate(sizes):
        locs = [(y, x) for y in range(size[0]) for x in range(size[1])]
        records.append({"name": f"slide{i}", "num_patches": len(locs), "mask_size": size})
        for k, loc in enumerate(locs):
            samples.append((f"slide{i}", loc, round(0.01 * (k + 1) + 0.1 * i, 4)))
    order = np.random.RandomState(seed).permutation(len(samples))
    samples = [samples[j] for j in order]
    batch_size = p.int(1, 3)
    float_loc = p.bool()
    harness.note("settings", dict(sizes=sizes, postfix=postfix, batch_size=batch_size, float_locations=float_loc))
    harness.feature("probmap", n_images, batch_size, float_loc)
    batches = []
    for start in range(0, len(samples), batch_size):
        part = samples[start : start + batch_size]
        locs = torch.as_tensor([s[1] for s in part])
        image = MetaTensor(torch.zeros(len(part), 1, 2, 2), meta={"name": [s[0] for s in part], "mask_location": locs.float() if float_loc else locs})
        batches.append({"image": image, "pred": torch.as_tensor([s[2] for s in part])})

    out_dir = os.path.join(work, "maps")
    with harness.rejects(strict=True) as r:
        engine = Engine(lambda eng, batch: {"pred": batch["pred"]})
        engine.data_loader = types.SimpleNamespace(dataset=types.SimpleNamespace(image_data=records))
        producer = ProbMapProducer(output_dir=out_dir, output_postfix=postfix, dtype=dtype)
        producer.attach(engine)
        engine.run(batches, max_epochs=1)
    if not r.ok:
        return
    for i, size in enumerate(sizes):
        path = os.path.join(out_dir, f"slide{i}{'_' + postfix.strip('_') if postfix else ''}.npy")
        found = [f for f in os.listdir(out_dir)] if os.path.isdir(out_dir) else []
        if not os.path.isfile(path):
            match = [f for f in found if f.startswith(f"slide{i}")]
            check(len(match) == 1, "ProbMapProducer does not save one map for each slide", "probmap: file", f"slide{i}*.npy", found)
            if len(match) != 1:
                return
            path = os.path.join(out_dir, match[0])
        got = np.load(path)
        want = np.zeros(size)
        for name, loc, prob in samples:
            if name == f"slide{i}":
                want[loc] = prob
        check(got.shape == tuple(size) and np.allclose(got, want, atol=1e-6), "A saved probability map does not hold each probability at its location", "probmap: values",
              want.tolist(), got.tolist(), why="A tumour heat map lights up at other places of the slide than the model predicted.")
    check(producer.num_done_images == n_images, "ProbMapProducer reports another number of finished slides", "probmap: count", n_images, producer.num_done_images)
    with harness.rejects(strict=True) as r:
        bad = Engine(lambda eng, batch: batch)
        bad.data_loader = types.SimpleNamespace(dataset=types.SimpleNamespace(image_data=[]))
        ProbMapProducer(output_dir=out_dir).attach(bad)
        bad.run([[1]], max_epochs=1)
    check(not r.ok, "ProbMapProducer accepts a batch that is not a dictionary", "probmap: refuses list batch", "an error", "accepted")


def mode_config(p, seed, work):
    kind = p.pick(["config", "debug", "system", "values"])
    harness.feature("config", kind)
    buf = io.StringIO()
    with harness.rejects(strict=True) as r:
        if kind == "config":
            deviceconfig.print_config(file=buf)
        elif kind == "debug":
            deviceconfig.print_debug_info(file=buf)
        elif kind == "system":
            deviceconfig.print_system_info(file=buf)
            deviceconfig.print_gpu_info(file=buf)
            info = deviceconfig.get_system_info()
            gpu = deviceconfig.get_gpu_info()
        else:
            values = deviceconfig.get_config_values()
            optional = deviceconfig.get_optional_config_values()
    if not r.ok:
        return
    text = buf.getvalue()
    if kind in ("config", "debug"):
        check(monai.__version__ in text and torch.__version__ in text and "Numpy version" in text, "print_config does not name the installed MONAI, NumPy and PyTorch versions",
              "config: versions", (monai.__version__, torch.__version__), text[:400], why="A bug report carries wrong version information.")
    elif kind == "system":
        check("System" in info and "Num GPUs" in gpu and len(text.splitlines()) >= 3, "The system information misses the operating system or the GPU count",
              "config: system info", ("System", "Num GPUs"), (list(info)[:5], list(gpu)[:5]))
    else:
        check(values.get("MONAI") == monai.__version__ and values.get("Pytorch") == torch.__version__ and "Nibabel" in optional and "scikit-image" in optional,
              "get_config_values reports other versions than the installed ones", "config: values", (monai.__version__, torch.__version__), dict(values))


def mode_lrfinder(p, seed, work):
    n, feats = p.int(2, 8), p.int(1, 3)
    xs = torch.as_tensor(p.floats(n * feats, -2.0, 2.0).astype(np.float32).reshape(n, feats))
    ys = torch.as_tensor(p.floats(n, -2.0, 2.0).astype(np.float32).reshape(n, 1))
    data = [{"image": xs[i], "label": ys[i]} for i in range(n)]
    start_lr = p.pick([None, 1e-4, 1e-3])
    end_lr = p.pick([0.1, 1.0, 10.0])
    num_iter = p.int(2, 12)
    kw = dict(start_lr=start_lr, end_lr=end_lr, num_iter=num_iter, step_mode=p.pick(["exp", "linear"]), smooth_f=p.pick([0.0, 0.05, 0.5]), diverge_th=p.pick([5, 2, 1000]),
              accumulation_steps=p.int(1, 2), auto_reset=p.bool())
    with_val = p.bool()
    memory_cache = p.bool()
    batch = p.int(1, 3)
    harness.note("settings", dict(samples=n, batch_size=batch, validation=with_val, memory_cache=memory_cache, **kw))
    harness.feature("lrfinder", kw["step_mode"], with_val, memory_cache, kw["auto_reset"])
    torch.manual_seed(seed)
    model = nn.Linear(feats, 1)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    before = copy.deepcopy(model.state_dict())
    with harness.rejects(strict=True) as r, contextlib.redirect_stdout(io.StringIO()):
        finder = LearningRateFinder(model, opt, nn.MSELoss(), memory_cache=memory_cache, cache_dir=None if memory_cache else work, verbose=False)
        finder.range_test(DataLoader(Dataset(data), batch_size=batch), DataLoader(Dataset(data), batch_size=batch) if with_val else None, **kw)
        lrs, losses = list(finder.history["lr"]), list(finder.history["loss"])
        part = finder.get_lrs_and_losses(skip_start=0, skip_end=0)
        steep = finder.get_steepest_gradient(skip_start=0, skip_end=0)
    if not r.ok:
        return
    first = 1e-2 if start_lr is None else start_lr
    check(1 <= len(lrs) <= num_iter and len(lrs) == len(losses), "The learning rate finder runs more steps than num_iter, or none", "lrfinder: steps", f"1..{num_iter}", len(lrs))
    check(all(b > a for a, b in zip(lrs, lrs[1:])) and lrs[0] >= first * (1 - 1e-6) and lrs[-1] <= end_lr * (1 + 1e-6),
          "The tried learning rates do not rise from the start value to the end value", "lrfinder: range", (first, end_lr), lrs,
          why="The suggested learning rate comes from a range that the user did not ask for.")
    if len(lrs) == num_iter:
        check(abs(lrs[-1] - end_lr) <= 1e-6 * end_lr, "The last tried learning rate is not end_lr", "lrfinder: last rate", end_lr, lrs[-1])
    if kw["auto_reset"]:
        after = model.state_dict()
        check(all(torch.equal(before[k], after[k]) for k in before) and abs(opt.param_groups[0]["lr"] - 1e-2) < 1e-12,
              "After the range test with auto_reset the model or the optimizer differs from its state before", "lrfinder: reset", "the state before the test",
              dict(lr=opt.param_groups[0]["lr"]), why="Training continues from weights that the search damaged.")
    if len(part[1]) >= 2 and all(np.isfinite(part[1])):
        idx = int(np.gradient(np.asarray(part[1])).argmin())
        check(steep == (part[0][idx], part[1][idx]), "get_steepest_gradient does not return the point of the steepest loss decrease", "lrfinder: steepest",
              (part[0][idx], part[1][idx]), steep)
    if p.bool():
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with harness.rejects(strict=True) as r, contextlib.redirect_stdout(io.StringIO()):
            ax = finder.plot(skip_start=0, skip_end=0, log_lr=p.bool(), steepest_lr=p.bool())
        plt.close("all")
        if r.ok:
            check(ax is not None, "plot returns no axes", "lrfinder: plot", "axes", ax)
    # Checked last, so that the checks above still run while this one fails.
    check(len(part[0]) == len(lrs) and len(part[1]) == len(losses), "get_lrs_and_losses without skipping drops a part of the history", "lrfinder: history", len(lrs),
          len(part[0]), why="The plot and the suggested learning rate ignore the last tried value.")


class TraceRecorder:
    """Stands in for ``torch._C._nvtx`` (a CUDA build has it): records each call and keeps the depth of the open ranges."""

    def __init__(self):
        self.calls, self.depth = [], 0

    def rangePushA(self, msg):
        self.calls.append(("push", msg))
        self.depth += 1
        return self.depth - 1

    def rangePop(self):
        self.calls.append(("pop",))
        self.depth -= 1
        return self.depth

    def markA(self, msg):
        self.calls.append(("mark", msg))


class TaskStandIn:
    """Stands in for ``clearml.Task``: records how a task is asked for."""

    current, created = None, []

    @classmethod
    def current_task(cls):
        return cls.current

    @classmethod
    def init(cls, **kwargs):
        cls.created.append(kwargs)
        return ("new task", len(cls.created))


_clearml = types.ModuleType("clearml")
_clearml.Task = TaskStandIn
_clearml.__spec__ = importlib.machinery.ModuleSpec("clearml", None)
_clearml.__version__ = "0.0"
PAIRS = {"": ("STARTED", "COMPLETED"), "ENGINE": ("STARTED", "COMPLETED"), "EPOCH": ("EPOCH_STARTED", "EPOCH_COMPLETED"),
         "ITERATION": ("ITERATION_STARTED", "ITERATION_COMPLETED"), "BATCH": ("GET_BATCH_STARTED", "GET_BATCH_COMPLETED")}
EVENT_NAMES = ["STARTED", "EPOCH_STARTED", "GET_BATCH_STARTED", "GET_BATCH_COMPLETED", "ITERATION_STARTED", "ITERATION_COMPLETED", "EPOCH_COMPLETED", "COMPLETED"]


def mode_tracing(p, seed, work):
    """NVTX handlers push, pop and mark at their events; ClearML handlers ask for one task and then log like the TensorBoard handlers."""
    from ignite.engine import Engine, Events

    if p.int(0, 3) == 0:
        return clearml_task(p, work)
    epochs, iters = p.int(1, 2), p.int(1, 3)
    fired = ["STARTED"]
    for _ in range(epochs):
        fired += ["EPOCH_STARTED"] + ["GET_BATCH_STARTED", "GET_BATCH_COMPLETED", "ITERATION_STARTED", "ITERATION_COMPLETED"] * iters + ["EPOCH_COMPLETED"]
    fired.append("COMPLETED")

    def spell(name):
        form = p.pick(["event", "upper", "lower"])
        return (Events[name], f"Events.{name}") if form == "event" else (name, repr(name)) if form == "upper" else (name.lower(), repr(name.lower()))

    recorder = TraceRecorder()
    old = nvtx_handlers._nvtx
    nvtx_handlers._nvtx = recorder
    try:
        engine = Engine(lambda engine, batch: None)
        handlers, lines, plan = [], [], []  # plan: (event name, call) in the order the handlers are attached
        for _ in range(p.int(1, 3)):
            kind = p.pick(["range", "range", "push", "pop", "mark"])
            msg = p.pick([None, None, "step", "load data"])
            if kind == "range":
                if p.bool():
                    prefix = p.pick(sorted(PAIRS))
                    given, text, pair = (prefix.lower() if p.bool() else prefix), None, PAIRS[prefix]
                    text = repr(given)
                    label = given if msg is None else msg
                else:
                    pair = (p.pick(EVENT_NAMES), p.pick(EVENT_NAMES))
                    (a, text_a), (b, text_b) = spell(pair[0]), spell(pair[1])
                    given, text = (a, b), f"({text_a}, {text_b})"
                    label = "/".join(pair) if msg is None else msg
                handler = RangeHandler(given, msg=msg)
                lines.append(f"RangeHandler({text}, msg={msg!r}).attach(engine)")
                plan += [(pair[0], ("push", label)), (pair[1], ("pop",))]
            else:
                name = p.pick(EVENT_NAMES)
                given, text = spell(name)
                label = name if msg is None else msg
                if kind == "push":
                    handler = RangePushHandler(given, msg=msg)
                    plan.append((name, ("push", label)))
                elif kind == "pop":
                    handler = RangePopHandler(given)
                    plan.append((name, ("pop",)))
                else:
                    handler = MarkHandler(given, msg=msg)
                    plan.append((name, ("mark", label)))
                lines.append({"push": f"RangePushHandler({text}, msg={msg!r})", "pop": f"RangePopHandler({text})", "mark": f"MarkHandler({text}, msg={msg!r})"}[kind]
                             + ".attach(engine)")
            handler.attach(engine)
            handlers.append((kind, handler))
        harness.note("run", dict(epochs=epochs, iterations=iters))
        harness.code("engine = Engine(lambda engine, batch: None)", *lines, f"engine.run([0] * {iters}, max_epochs={epochs})",
                     "# torch._C._nvtx is replaced by a recorder of rangePushA, rangePop and markA",
                     imports=["from ignite.engine import Engine, Events", "from monai.handlers.nvtx_handlers import MarkHandler, RangeHandler, RangePopHandler, RangePushHandler"])
        engine.run([0] * iters, max_epochs=epochs)
        want = [call for event in fired for name, call in plan if name == event]
        check(recorder.calls == want, "The NVTX handlers do not push, pop and mark at their events in the order they were attached", "tracing: calls",
              want, recorder.calls)
        depth, last = 0, {}
        for event in fired:
            for index, (name, call) in enumerate(plan):
                if name == event:
                    if call[0] == "push":
                        last[index] = depth
                        depth += 1
                    elif call[0] == "pop":
                        depth -= 1
        index = 0
        for kind, handler in handlers:
            if kind in ("range", "push"):
                check(handler.depth == last.get(index), "A range handler does not store the depth of the range it started last", "tracing: depth",
                      last.get(index), handler.depth)
            index += 2 if kind == "range" else 1
        bad = p.pick(["three", "unknown", "unknown prefix"])
        with harness.rejects(ValueError, KeyError) as r:
            if bad == "three":
                RangeHandler(("EPOCH_STARTED", "EPOCH_COMPLETED", "COMPLETED"))
            elif bad == "unknown":
                MarkHandler("EPOCH_HALFWAY")
            else:
                RangeHandler("STEP")
        check(not r.ok, "An NVTX handler accepts three events or an unknown event name", "tracing: refusals", "an error", "a handler")
    finally:
        nvtx_handlers._nvtx = old


def clearml_task(p, work):
    from ignite.engine import Engine

    running = p.bool()
    TaskStandIn.current = ("running task",) if running else None
    TaskStandIn.created = []
    kind = p.pick(["stats", "image"])
    given = {}
    if p.bool():
        given["project_name"] = p.pick(["MONAI", "study", None])
    if p.bool():
        given["task_name"] = p.pick(["run 1", None])
    if p.bool():
        given["tags"] = p.pick([None, ["a"], ["a", "b"]])
    if p.bool():
        given["output_uri"] = p.pick([True, False, "file:///tmp/out"])
    if p.bool():
        given["continue_last_task"] = p.bool()
    if p.bool():
        given["reuse_last_task_id"] = p.bool()
    defaults = dict(project_name="MONAI", task_name="monai_experiment", output_uri=True, tags=None, reuse_last_task_id=True, continue_last_task=False,
                    auto_connect_frameworks=True, auto_connect_arg_parser=True)
    name = "ClearMLStatsHandler" if kind == "stats" else "ClearMLImageHandler"
    harness.code(f"handler = {name}(**{given!r}, log_dir='logs', output_transform=...)  # a stand-in clearml module records Task.init; a task {'is' if running else 'is not'} running",
                 "print(handler.clearml_task)", imports=[f"from monai.handlers import {name}"])
    old = sys.modules.get("clearml")
    sys.modules["clearml"] = _clearml
    handler = None
    try:
        extra = dict(output_transform=lambda o: o) if kind == "stats" else dict(batch_transform=lambda b: (b, b), output_transform=lambda o: o[0])
        handler = (ClearMLStatsHandler if kind == "stats" else ClearMLImageHandler)(**given, log_dir=work, **extra)
        if running:
            check(handler.clearml_task == ("running task",) and not TaskStandIn.created, "A ClearML handler starts a new task though one is running",
                  "clearml: running task is used", "the running task", (handler.clearml_task, TaskStandIn.created))
        else:
            check(TaskStandIn.created == [{**defaults, **given}] and handler.clearml_task == ("new task", 1),
                  "A ClearML handler does not start one task with the given settings", "clearml: new task", {**defaults, **given}, TaskStandIn.created)
        engine = Engine((lambda engine, batch: [torch.full((1, 1, 4, 5), 0.5), None, 0.5]) if kind == "image" else (lambda engine, batch: 0.25))
        handler.attach(engine)
        engine.run([torch.zeros(1, 1, 4, 5)] * 2, max_epochs=1)
        handler.close() if hasattr(handler, "close") else handler._writer.close()
        handler = None
        scalars, shown = read_scalars(work)
        if kind == "stats":
            check(any(len(points) == 2 for points in scalars.values()), "A ClearML stats handler does not write the loss of each iteration to the log",
                  "clearml: stats log", "2 points for the loss", {k: len(v) for k, v in scalars.items()})
        else:
            check(len(shown) > 0, "A ClearML image handler does not write an image to the log", "clearml: image log", "an image", shown)
    finally:
        if handler is not None:
            with contextlib.suppress(Exception):
                handler._writer.close()
        if old is None:
            sys.modules.pop("clearml", None)
        else:
            sys.modules["clearml"] = old


def csv_saver_part(p, seed, work):
    """``CSVSaver`` writes one row for each saved item: the name, then the flattened values."""
    from monai.data import CSVSaver

    why = "Classification results go to this file. A lost or mixed row gives a case the prediction of another case."
    rng = np.random.default_rng(seed)
    delimiter = p.pick([",", "\t", ";"])
    flush, overwrite, validate = p.bool(), p.bool(), p.bool()
    existing = p.pick([None, "text", "latin"])
    filename = p.pick(["predictions.csv", "out.csv"])
    folder = os.path.join(work, "csv", "deep") if p.bool() else work
    path = os.path.join(folder, filename)
    old_rows = []
    if existing:
        os.makedirs(folder, exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"old" + delimiter.encode() + b"1.0\n" if existing == "text" else b"caf\xe9" + delimiter.encode() + b"1.0\n")
        old_rows = [["old", "1.0"]] if existing == "text" and not overwrite else []
    harness.note("settings", dict(delimiter=delimiter, flush=flush, overwrite=overwrite, validate_existing_utf8=validate, existing_file=existing, new_folder=folder != work))
    harness.code(f"saver = CSVSaver(output_dir, {filename!r}, overwrite={overwrite}, flush={flush}, delimiter={delimiter!r}, validate_existing_utf8={validate})\n"
                 "saver.save_batch(batch, meta)\nsaver.finalize()", imports=["from monai.data import CSVSaver"])
    saver = CSVSaver(folder, filename, overwrite=overwrite, flush=flush, delimiter=delimiter, validate_existing_utf8=validate)
    check(os.path.exists(path) == bool(existing and not overwrite), "CSVSaver does not remove exactly an existing file that it must overwrite", "csv saver: overwrite",
          bool(existing and not overwrite), os.path.exists(path), why)
    want, counter = {}, 0
    refuse = validate and existing == "latin" and not overwrite
    try:
        for _ in range(p.int(1, 3)):
            n, width = p.int(1, 3), p.int(1, 3)
            values = rng.integers(-50, 50, size=(n, width) if p.bool() else (n, width, 1)) / 4
            named = p.bool()
            meta = {"filename_or_obj": [f"case{p.int(0, 5)}" for _ in range(n)]} if named else None
            batch = torch.tensor(values) if p.bool() else values
            if p.bool() and n == 1:
                saver.save(batch[0], {"filename_or_obj": meta["filename_or_obj"][0]} if named else None)
                if flush and p.bool():
                    saver.finalize()
            else:
                saver.save_batch(batch, meta)
            for i in range(n):
                want[meta["filename_or_obj"][i] if named else str(counter)] = values[i].reshape(-1).tolist()
                counter += 1
            if not flush:
                check(list(saver.get_cache()) == list(want), "CSVSaver does not hold the saved rows until finalize", "csv saver: cache", list(want), list(saver.get_cache()), why)
        saver.finalize()
    except ValueError as exc:
        check(refuse and "UTF-8" in str(exc), "CSVSaver refuses to write although the existing file is valid, or validation is off", "csv saver: refusal", "rows written",
              f"ValueError: {exc}", why)
        return
    check(not refuse, "CSVSaver appends to a file that is not UTF-8 although validate_existing_utf8 is on", "csv saver: validation", "ValueError", "rows appended", why)
    check(len(saver.get_cache()) == 0, "CSVSaver keeps rows after finalize", "csv saver: cache cleared", 0, len(saver.get_cache()), why)
    with open(path, encoding="latin-1") as f:
        rows = [line.split(delimiter) for line in f.read().splitlines()]
    if existing == "latin" and not overwrite:
        rows = rows[1:]
    if flush:  # every flush writes the rows saved so far, so a name that comes again gets a second row
        got = {}
        for row in rows[len(old_rows):]:
            got[row[0]] = [float(x) for x in row[1:]]
        check(rows[:len(old_rows)] == old_rows and got == want, "CSVSaver with flush writes other rows than the saved ones", "csv saver: flushed rows", want, got, why)
        return
    want_rows = old_rows + [[name] + [str(float(v)) for v in values] for name, values in want.items()]
    check(rows == want_rows, "CSVSaver does not write one row for each name with the last saved values, after the rows of the existing file", "csv saver: rows", want_rows, rows, why)


def gpu_kind_part(p):
    """``has_ampere_or_later`` and ``detect_default_tf32`` on a machine whose GPUs are drawn (a stand-in answers for the NVIDIA library)."""
    import sys
    import types

    import monai.utils.tf32 as tf32

    why = ("On Ampere and later GPUs, the TF32 mode trades precision for speed. MONAI warns when a setting may turn that mode on, "
           "and it must look at every GPU of the machine to decide.")
    cuda = p.pick(["12.1", "11.8", "11.0", "10.2", None])
    library = p.pick(["present", "present", "missing", "fails"])
    majors = [p.pick([8, 7, 6, 9, 3]) for _ in range(p.int(0, 4))]
    override = p.pick(["1", None, "0", ""])
    harness.note("machine", dict(cuda_version=cuda, nvidia_library=library, compute_capability_major_of_each_gpu=majors, NVIDIA_TF32_OVERRIDE=override))
    harness.code("# On a machine with the GPUs and the environment variable above:", "print(has_ampere_or_later(), detect_default_tf32())",
                 imports=["from monai.utils.tf32 import has_ampere_or_later, detect_default_tf32"])
    state = {"open": 0}
    fake = types.ModuleType("pynvml")
    fake.__spec__ = None

    def init():
        state["open"] += 1
        if library == "fails":
            raise RuntimeError("no driver")

    def shutdown():
        state["open"] -= 1

    fake.nvmlInit, fake.nvmlShutdown = init, shutdown
    fake.nvmlDeviceGetCount = lambda: len(majors)
    fake.nvmlDeviceGetHandleByIndex = lambda i: i
    fake.nvmlDeviceGetCudaComputeCapability = lambda handle: (majors[handle], 0)
    old_module, old_cuda, old_env = sys.modules.get("pynvml"), torch.version.cuda, os.environ.get("NVIDIA_TF32_OVERRIDE")
    try:
        if library == "missing":
            sys.modules["pynvml"] = None  # the import fails, as on a machine without the package
        else:
            sys.modules["pynvml"] = fake
        torch.version.cuda = cuda
        if override is None:
            os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        else:
            os.environ["NVIDIA_TF32_OVERRIDE"] = override
        new_cuda = cuda is not None and cuda != "10.2"
        want = new_cuda and (library == "missing" or (library == "present" and any(m >= 8 for m in majors)))
        tf32.has_ampere_or_later.cache_clear()  # both functions keep their first answer
        tf32.detect_default_tf32.cache_clear()
        got = tf32.has_ampere_or_later()
        check(got == want, "has_ampere_or_later does not say exactly whether a GPU of the machine is Ampere or later", "gpu kind: ampere", want, got, why)
        check(state["open"] == 0 or not new_cuda or library == "missing", "has_ampere_or_later leaves the NVIDIA library open", "gpu kind: library closed", 0, state["open"], why)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            flagged = tf32.detect_default_tf32()
        warned = any("NVIDIA_TF32_OVERRIDE" in str(w.message) for w in caught)
        check(flagged == (want and override == "1"), "detect_default_tf32 does not flag exactly an Ampere machine with NVIDIA_TF32_OVERRIDE=1", "gpu kind: flag", want and override == "1", flagged, why)
        check(warned == flagged, "detect_default_tf32 warns without a flag, or flags without a warning", "gpu kind: warning", flagged, warned, why)
    finally:
        tf32.has_ampere_or_later.cache_clear()
        tf32.detect_default_tf32.cache_clear()
        torch.version.cuda = old_cuda
        if old_module is None:
            sys.modules.pop("pynvml", None)
        else:
            sys.modules["pynvml"] = old_module
        if old_env is None:
            os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        else:
            os.environ["NVIDIA_TF32_OVERRIDE"] = old_env


def cell_sam_part(p, seed):
    """``CellSamWrapper`` around a small stand-in for the SAM network (the real one needs the segment-anything package and its weights)."""
    import torch.nn.functional as F

    import monai.networks.nets.cell_sam_wrapper as wrapper

    why = ("The wrapper resizes an image to the size that SAM expects, runs the SAM image encoder and its own decoder, and resizes the result back. "
           "A segmentation that does not match the size of its image cannot be laid over the image.")
    roi = (16 * p.int(1, 3), 16 * p.int(1, 3))
    resize, features = p.bool(), p.bool()
    installed = p.int(0, 9) != 0
    batch = p.int(1, 2)
    size = (p.int(5, 40), p.int(5, 40)) if resize else roi
    seen = {}

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 256, kernel_size=16, stride=16)

        def forward(self, x):
            seen["size"] = tuple(x.shape[2:])
            return self.conv(x)

    class Sam(nn.Module):
        def __init__(self):
            super().__init__()
            self.image_encoder, self.prompt_encoder, self.mask_decoder = Encoder(), nn.Identity(), nn.Identity()

    def build(checkpoint=None):
        seen["checkpoint"] = checkpoint
        return Sam()

    harness.note("wrapper", dict(auto_resize_inputs=resize, network_resize_roi=roi, return_features=features, image=[batch, 3, *size], segment_anything_installed=installed))
    harness.code(f"net = CellSamWrapper(auto_resize_inputs={resize}, network_resize_roi={roi}, return_features={features}, checkpoint='sam_vit_b_01ec64.pth')",
                 f"print(net(torch.rand({batch}, 3, {size[0]}, {size[1]})).shape)", imports=["import torch", "from monai.networks.nets.cell_sam_wrapper import CellSamWrapper"])
    saved = wrapper.build_sam_vit_b, wrapper.has_sam
    wrapper.build_sam_vit_b, wrapper.has_sam = build, installed
    try:
        torch.manual_seed(seed)
        with harness.rejects(ValueError, strict=True) as r:
            net = wrapper.CellSamWrapper(auto_resize_inputs=resize, network_resize_roi=roi, checkpoint="weights.pth", return_features=features)
        check(r.ok == installed, "CellSamWrapper does not refuse exactly a machine without the segment-anything package", "cell sam: refusal", installed, r.ok, why)
        if not r.ok:
            return
        check(seen.get("checkpoint") == "weights.pth" and net.model.prompt_encoder is None, "CellSamWrapper does not load the given checkpoint or keeps the prompt encoder",
              "cell sam: build", ["weights.pth", None], [seen.get("checkpoint"), type(net.model.prompt_encoder).__name__], why)
        net.eval()
        x = torch.rand(batch, 3, *size, generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            out = net(x)
            inner = F.interpolate(x, size=roi, mode="bilinear") if resize else x
            want = net.model.image_encoder.conv(inner)
            if not features:
                want = net.model.mask_decoder(want)
                if resize:
                    want = F.interpolate(want, size=size, mode="bilinear")
        check(seen["size"] == roi, "CellSamWrapper gives the SAM encoder an image of another size than network_resize_roi", "cell sam: encoder size", roi, seen["size"], why)
        shape = (batch, 256, roi[0] // 16, roi[1] // 16) if features else (batch, 3, *(size if resize else (roi[0] // 4, roi[1] // 4)))
        check(tuple(out.shape) == shape, "CellSamWrapper returns another shape than the image size (or the encoder size for features)", "cell sam: shape", shape, tuple(out.shape), why)
        check(close(out, want), "CellSamWrapper differs from resize, encoder, decoder, resize back", "cell sam: values", "worst difference 0", float((out - want).abs().max()), why)
    finally:
        wrapper.build_sam_vit_b, wrapper.has_sam = saved


def dependencies_part(p, work):
    """``parse_dependencies``: the required packages plus the chosen optional sections, with ``monai[...]`` entries replaced by the packages they stand for."""
    from monai.config.print_dependencies import parse_dependencies

    names = ["nibabel", "itk", "torchvision", "tqdm", "lmdb", "psutil", "einops"]
    sections = {}
    for label in ["io", "train", "all", "extra"][: p.int(1, 4)]:
        items = [p.pick(names) + p.pick(["", ">=1.0", "; python_version > '3.9'"]) for _ in range(p.int(0, 3))]
        for other in list(sections):
            if p.int(0, 2) == 0:
                items.append(p.pick(["monai", "monai-weekly"]) + "[" + ", ".join([other] + ([p.pick(list(sections))] if p.bool() else [])) + "]")
        sections[label] = items
    required = [p.pick(["torch>=2.4", "numpy", "packaging"]) for _ in range(p.int(1, 3))]
    build = [p.pick(["setuptools", "wheel", "versioneer"]) for _ in range(p.int(0, 2))]
    asked = [k for k in sections if p.bool()] + (["build-system"] if p.bool() else []) + (["*"] if p.int(0, 4) == 0 else [])
    path = os.path.join(work, "pyproject.toml")
    lines = ["[build-system]", f"requires = {json.dumps(build)}", "", "[project]", 'name = "monai"', f"dependencies = {json.dumps(required)}", "", "[project.optional-dependencies]"]
    lines += [f"{k} = {json.dumps(v)}" for k, v in sections.items()]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    harness.note("pyproject.toml", "\n".join(lines))
    harness.code(f"parse_dependencies('pyproject.toml', sections={asked!r})", imports=["from monai.config.print_dependencies import parse_dependencies"])

    def resolve(label, seen=()):
        out = set()
        for item in sections[label]:
            item = item.strip()
            if item.startswith(("monai[", "monai-weekly[")) and item.endswith("]"):
                for inner in item[item.index("[") + 1:-1].split(","):
                    if inner.strip() in sections and inner.strip() not in seen:
                        out |= resolve(inner.strip(), (*seen, label))
            else:
                out.add(item)
        return out

    want = set(required) | (set(build) if "build-system" in asked else set())
    for label in (sections if "*" in asked else [a for a in asked if a in sections]):
        want |= resolve(label)
    with harness.rejects(strict=True) as r:
        got = parse_dependencies(path, sections=asked)
    if not r.ok:
        return
    check(got == sorted(want), "parse_dependencies lists other packages than the required ones plus the chosen optional sections", "dependencies: chosen sections", sorted(want), got,
          why="The list feeds pip. A missing package breaks the install, and an entry such as monai[io] left in the list installs MONAI itself again.")


def text_encoder_part(p, seed):
    """``TextEncoder``: one embedding per class, shaped for a 2-D or 3-D network, from random weights or from a file of text embeddings (a stand-in for the download)."""
    import monai.networks.blocks.text_embedding as te

    classes, hidden, text_dim = p.int(1, 5), p.int(1, 6), p.int(1, 6)
    dims = p.pick([2, 3, 3, 1])
    kind = p.pick(["random", "file", "no file"])
    torch.manual_seed(seed)
    stored = torch.randn(classes, text_dim, dtype=torch.float64)
    calls = []
    old = te.model_zoo.load_url

    def load_url(url, **kw):
        calls.append((url, kw))
        return stored

    kw = dict(out_channels=classes, spatial_dims=dims, text_dim=text_dim, hidden_size=hidden, encoding="rand_embedding" if kind == "random" else "clip_encoding_universal_model_32",
              pretrained=kind == "file")
    harness.note("settings", kw)
    harness.code(f"TextEncoder(**{kw!r})()", imports=["from monai.networks.blocks.text_embedding import TextEncoder"])
    te.model_zoo.load_url = load_url
    try:
        with harness.rejects(ValueError) as r, contextlib.redirect_stdout(io.StringIO()):
            block = te.TextEncoder(**kw)
            out = block().detach()
    finally:
        te.model_zoo.load_url = old
    if not r.ok:
        check(dims == 1, "TextEncoder refuses a 2-D or 3-D network", "text encoder: refusals", "an encoder", repr(r.error))
        return
    check(dims != 1, "TextEncoder accepts one spatial dimension though it documents 2 or 3", "text encoder: refusals", "ValueError", "an encoder")
    want_shape = [classes, hidden] + [1] * dims
    check(list(out.shape) == want_shape, "TextEncoder does not return one embedding per class, shaped for the network", "text encoder: shape", want_shape, list(out.shape))
    if kind == "file":
        check(len(calls) == 1 and calls[0][1].get("weights_only") is True, "TextEncoder does not load the text embeddings once, as weights only", "text encoder: download call",
              "one call with weights_only=True", calls)
        want = torch.relu(block.text_to_vision(stored.float())).reshape(want_shape)
        check(close(out, want.detach(), 1e-5), "TextEncoder does not project the loaded text embeddings", "text encoder: loaded embeddings", want.tolist(), out.tolist(),
              why="The class prompts of the network are not the pretrained text embeddings.")
    else:
        check(not calls, "TextEncoder downloads weights though pretrained is off or the embedding is random", "text encoder: no download", [], calls)


def checkpoint_on_error_part(p, seed, work):
    """``CheckpointSaver(save_final=True)`` when training stops with an error: the weights of that moment are saved, and the error still reaches the caller."""
    from ignite.engine import Engine as _Engine

    from monai.handlers import CheckpointSaver

    fail_at = p.int(1, 6)
    name = p.pick([None, "last.pt", "model at error.pt"])
    key_name = p.pick([None, "key_metric"])
    torch.manual_seed(seed)
    net = nn.Linear(2, 1)
    folder = os.path.join(work, "checkpoints")
    harness.note("settings", dict(fail_at_iteration=fail_at, final_filename=name))
    harness.code(f"saver = CheckpointSaver(save_dir='checkpoints', save_dict={{'net': net}}, save_final=True, final_filename={name!r})",
                 f"# attached to an ignite Engine whose step raises RuntimeError at iteration {fail_at}", imports=["from monai.handlers import CheckpointSaver"])

    def step(engine, batch):
        with torch.no_grad():
            net.weight.add_(1.0)
        if engine.state.iteration == fail_at:
            raise RuntimeError("stop here")
        return 0.0

    engine = _Engine(step)
    why = "A crashed training run keeps its progress only through this file."
    with harness.rejects(strict=True) as r:
        CheckpointSaver(save_dir=folder, save_dict={"net": net}, save_final=True, final_filename=name, key_metric_name=key_name).attach(engine)
    if not r.ok:
        return
    raised = None
    logging.disable(logging.CRITICAL)
    try:
        engine.run(range(8), max_epochs=1)
    except RuntimeError as e:
        raised = e
    finally:
        logging.disable(logging.NOTSET)
    check(raised is not None and "stop here" in str(raised), "The training error does not reach the caller when CheckpointSaver handles it", "checkpoint on error: the error is passed on",
          "RuntimeError('stop here')", repr(raised), why)
    files = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    check(len(files) == 1 and (name is None or files == [name]), "CheckpointSaver(save_final=True) does not write one checkpoint when training stops with an error",
          "checkpoint on error: one file", [name or "one file"], files, why)
    if len(files) == 1:
        state = torch.load(os.path.join(folder, files[0]), weights_only=True)
        state = state.get("net", state)
        check(close(state["weight"], net.weight.detach()), "The checkpoint written at the error does not hold the weights of that moment", "checkpoint on error: weights",
              net.weight.detach().tolist(), state["weight"].tolist(), why)


def mode_small_parts(p, seed, work):
    """Small parts that no other mode calls: a volume metric, a linear solver, detection output helpers, two decorators, the CSV saver, the GPU kind checks, the Cell-SAM wrapper,
    the dependency list of the project file, the text encoder block and the checkpoint that is written when training stops with an error."""
    part = p.pick(["volume", "solver", "detection outputs", "decorators", "csv", "gpu kind", "cell sam", "dependencies", "text encoder", "checkpoint on error"])
    harness.feature("small part", part)
    if part == "dependencies":
        return dependencies_part(p, work)
    if part == "text encoder":
        return text_encoder_part(p, seed)
    if part == "checkpoint on error":
        return checkpoint_on_error_part(p, seed, work)
    if part == "csv":
        return csv_saver_part(p, seed, work)
    if part == "gpu kind":
        return gpu_kind_part(p)
    if part == "cell sam":
        return cell_sam_part(p, seed)
    if part == "volume":
        nd = p.pick([1, 2, 3])
        batch, classes = p.int(1, 3), p.int(1, 3)
        shape = [batch, classes] + [max(p.int(1, 4), 2) for _ in range(nd)]
        rounds = p.int(1, 2)
        include_background, ignore_empty, get_not_nans = p.bool(), p.bool(), p.bool()
        reduction = p.pick(["mean", "sum", "none", "mean_batch", "sum_batch", "mean_channel", "sum_channel"])
        def mask():
            return torch.tensor(np.array([p.int(0, 1) for _ in range(int(np.prod(shape)))], dtype=np.float32).reshape(shape))

        pairs = [(mask(), mask() * (0 if p.int(0, 5) == 0 else 1)) for _ in range(rounds)]
        harness.note("masks", [(a.tolist(), b.tolist()) for a, b in pairs])
        harness.code(f"metric = AbsoluteVolumeDifferenceMetric(include_background={include_background}, reduction={reduction!r}, get_not_nans={get_not_nans}, "
                     f"ignore_empty={ignore_empty})", "for y_pred, y in masks: metric(y_pred, y)", "print(metric.aggregate())",
                     imports=["from monai.metrics import AbsoluteVolumeDifferenceMetric"])
        metric = AbsoluteVolumeDifferenceMetric(include_background=include_background, reduction=reduction, get_not_nans=get_not_nans, ignore_empty=ignore_empty)
        first = include_background or classes == 1  # one channel is kept even without background
        rows = []
        with harness.rejects(strict=True) as r:
            for y_pred, y in pairs:
                each = metric(y_pred, y)
                a, b = y_pred.numpy().reshape(batch, classes, -1).sum(-1), y.numpy().reshape(batch, classes, -1).sum(-1)
                want = np.abs(a - b)
                if ignore_empty:
                    want = np.where(b > 0, want, np.nan)
                want = want if first else want[:, 1:]
                check(close(each, want), "AbsoluteVolumeDifferenceMetric of one batch is not the absolute difference of the voxel counts per class",
                      "volume difference: per class", want, each)
                rows.append(want)
            out = metric.aggregate()
        if not r.ok:
            return
        data = np.concatenate(rows, 0)
        value, counted = out if get_not_nans else (out, None)
        valid = ~np.isnan(data)
        zero = np.where(valid, data, 0.0)

        def mean(total, count):
            return np.where(count > 0, total / np.maximum(count, 1), 0.0)

        per_item = mean(zero.sum(1), valid.sum(1))
        per_class = mean(zero.sum(0), valid.sum(0))
        want = {"none": data, "mean": mean(per_item[valid.sum(1) > 0].sum(), (valid.sum(1) > 0).sum()), "sum": zero.sum(),
                "mean_batch": per_class, "sum_batch": zero.sum(0), "mean_channel": per_item, "sum_channel": zero.sum(1)}[reduction]
        if reduction == "mean":
            value, want = np.asarray(value).reshape(-1), np.asarray(want).reshape(-1)  # the mean comes back with shape [1]
        check(close(np.nan_to_num(np.asarray(value, dtype=np.float64), nan=-1.0), np.nan_to_num(np.asarray(want, dtype=np.float64), nan=-1.0), 1e-3),
              "The aggregated volume difference is not the documented reduction of the values per item and class", "volume difference: reduction", want, value)
        with harness.rejects(ValueError) as r:
            if p.bool():
                compute_absolute_volume_difference(torch.zeros(2, 3), torch.zeros(2, 3))
            else:
                compute_absolute_volume_difference(torch.zeros(1, 2, 3), torch.zeros(1, 2, 4))
        check(not r.ok, "compute_absolute_volume_difference accepts masks without a spatial axis or of two shapes", "volume difference: refusals", "ValueError", "a value")
    elif part == "solver":
        n = p.int(1, 5)
        complex_ = p.bool()
        base = np.array(p.floats(n * n, -1.0, 1.0)).reshape(n, n)
        if complex_:
            base = base + 1j * np.array(p.floats(n * n, -1.0, 1.0)).reshape(n, n)
        matrix = base.conj().T @ base + np.eye(n) * p.pick([1.0, 0.5, 3.0])  # self-adjoint and positive definite
        y = np.array(p.floats(n, -2.0, 2.0)) + (1j * np.array(p.floats(n, -2.0, 2.0)) if complex_ else 0)
        x0 = np.array(p.floats(n, -1.0, 1.0)) + (0j if complex_ else 0) if p.bool() else np.zeros(n, dtype=matrix.dtype)
        steps = p.pick([n, n, 1, 0])
        harness.note("system", {"A": matrix.tolist(), "y": y.tolist(), "start": x0.tolist(), "steps": steps})
        harness.code("solver = ConjugateGradient(lambda v: A @ v, num_iter=steps)", "print(solver(start, y), torch.linalg.solve(A, y))",
                     imports=["import torch", "from monai.networks.layers import ConjugateGradient"])
        a_t, y_t, x_t = torch.tensor(matrix), torch.tensor(y), torch.tensor(x0)
        solver = ConjugateGradient(lambda v: a_t @ v, num_iter=steps)
        got = solver(x_t, y_t)
        if steps == 0:
            check(torch.equal(got, x_t), "ConjugateGradient with no iterations changes the start vector", "solver: no steps", x0, got)
        elif steps >= n and np.linalg.cond(matrix) < 1e4 and len(np.unique(np.round(np.linalg.eigvalsh(matrix), 3))) == n and np.linalg.norm(matrix @ x0 - y) > 1e-3:
            want = np.linalg.solve(matrix, y)
            check(np.allclose(got.numpy(), want, atol=1e-5 * (1 + np.abs(want).max()), rtol=1e-5),
                  "ConjugateGradient does not solve a positive definite system in as many steps as it has unknowns", "solver: solution", want, got)
        elif np.linalg.norm(matrix @ x0 - y) > 1e-3:  # a start at the solution leaves no step to take
            before, after = np.linalg.norm(matrix @ x0 - y), np.linalg.norm(matrix @ got.numpy() - y)
            energy = lambda v: float(np.real(np.vdot(v, matrix @ v) / 2 - np.vdot(y, v)))  # noqa: E731 - the quantity that each step lowers
            check(energy(got.numpy()) <= energy(x0) + 1e-9 * (1 + before * before), "A step of ConjugateGradient moves away from the solution",
                  "solver: progress", f"energy at most {energy(x0)}", energy(got.numpy()), why=f"Residual before {before}, after {after}.")
    elif part == "detection outputs":
        levels = p.int(1, 3)
        form = p.pick(["tensor", "list", "tuple", "mixed", "bad", "uneven"])
        keys = ["cls", "box"]
        made = {k: [torch.tensor(np.array(p.floats(4, -1.0, 1.0), dtype=np.float32)) for _ in range(levels)] for k in keys}
        outputs = {"tensor": {k: v[0] for k, v in made.items()}, "list": {k: list(v) for k, v in made.items()}, "tuple": {k: tuple(v) for k, v in made.items()},
                   "mixed": {"cls": made["cls"][0], "box": list(made["box"][:1])}, "bad": {"cls": [1.0, 2.0], "box": made["box"]},
                   "uneven": {"cls": made["cls"] + made["cls"], "box": made["box"]}}[form]
        harness.code(f"# form {form}: head_outputs maps 'cls' and 'box' to tensors or lists of tensors", "ensure_dict_value_to_list_(head_outputs)",
                     "check_dict_values_same_length(head_outputs)", imports=["from monai.apps.detection.utils.predict_utils import ensure_dict_value_to_list_, "
                                                                             "check_dict_values_same_length, predict_with_inferer"])
        with harness.rejects(ValueError) as r:
            predict_utils.ensure_dict_value_to_list_(outputs)
            predict_utils.check_dict_values_same_length(outputs)
        check(r.ok == (form not in ("bad", "uneven")), "The detection output helpers accept values that are not tensors, or lists of two lengths, or refuse valid outputs",
              "detection outputs: forms", form not in ("bad", "uneven"), r.ok)
        if r.ok:
            count = 1 if form in ("tensor", "mixed") else levels
            check(all(isinstance(v, list) and len(v) == count and all(torch.equal(a, b) for a, b in zip(v, made[k])) for k, v in outputs.items()),
                  "ensure_dict_value_to_list_ does not leave each key with the list of its tensors", "detection outputs: lists", count, {k: len(v) for k, v in outputs.items()})
        side, channels = p.pick([4, 6]), p.int(1, 2)
        images = torch.tensor(np.array(p.floats(channels * side * side, -1.0, 1.0), dtype=np.float32).reshape(1, channels, side, side))

        class Net(torch.nn.Module):
            def forward(self, x):
                return {"cls": [x * 2.0, x + 1.0][:levels], "box": [x - 3.0, -x][:levels]} if levels <= 2 else {"cls": [x * 2.0, x + 1.0, x], "box": [x - 3.0, -x, x * x]}

        roi = p.pick([side, side // 2])
        inferer = SlidingWindowInferer(roi_size=(roi, roi), sw_batch_size=p.int(1, 2), overlap=p.pick([0.0, 0.5]))
        harness.code(f"out = predict_with_inferer(images, network, ['cls', 'box'], SlidingWindowInferer(roi_size=({roi}, {roi}), overlap=...))  # network works per voxel")
        with torch.no_grad():
            got = predict_utils.predict_with_inferer(images, Net(), keys=keys, inferer=inferer)
            want = Net()(images)
        check(sorted(got) == sorted(keys) and all(len(got[k]) == len(want[k]) and all(close(a, b) for a, b in zip(got[k], want[k])) for k in keys),
              "predict_with_inferer returns other outputs than the network gives on the whole image, for a network that works voxel by voxel",
              "detection outputs: sliding window", {k: [v.shape for v in want[k]] for k in keys}, {k: [v.shape for v in got[k]] for k in got})
        with harness.rejects(ValueError) as r:
            predict_utils.predict_with_inferer(images, Net(), keys=keys, inferer=None)
        check(not r.ok, "predict_with_inferer runs without an inferer", "detection outputs: inferer needed", "ValueError", "outputs")
    else:
        calls = []

        class Doubler(MethodReplacer):
            def replace_method(self, meth):
                def wrapped(*args, **kwargs):
                    calls.append(meth.__name__)
                    return 2 * meth(*args, **kwargs)
                return wrapped

        class Base:
            def __init__(self, start):
                self.start = start

            @Doubler
            def value(self, more):
                return self.start + more

            @Doubler
            def other(self):
                return self.start

            def plain(self):
                return self.start

        class Child(Base):
            @Doubler
            def third(self):
                return 5

        start, more = p.int(-5, 5), p.int(-5, 5)
        harness.code("# class Base has two methods under a MethodReplacer that doubles the result; Child adds a third",
                     f"print(Base({start}).value({more}), Child({start}).third())", imports=["from monai.utils.decorators import MethodReplacer, RestartGenerator"])
        base, child = Base(start), Child(start)
        check(base.value(more) == 2 * (start + more) and base.other() == 2 * start and base.plain() == start,
              "A method under a MethodReplacer is not replaced by the wrapped method in a new object", "decorators: replaced methods",
              (2 * (start + more), 2 * start, start), (base.value(more), base.other(), base.plain()))
        check(child.third() == 10 and child.value(more) == 2 * (start + more), "A subclass does not get the replaced methods of its own and of its base class once each",
              "decorators: subclass", (10, 2 * (start + more)), (child.third(), child.value(more)))
        check(Base.value(base, more) == start + more, "The method on the class itself is not the original method", "decorators: class keeps the original",
              start + more, Base.value(base, more))
        count = p.int(0, 4)
        again = RestartGenerator(lambda: (i * i for i in range(count)))
        check(list(again) == [i * i for i in range(count)] and list(again) == [i * i for i in range(count)],
              "RestartGenerator does not give the items again on a second pass", "decorators: restart", [i * i for i in range(count)], list(again))


RUN = {name: globals()["mode_" + name] for name in MODES}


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
    out = []
    for i in range(len(MODES)):
        out.append(bytes(64) + bytes([i]))  # values are read from the end, so the last byte picks the mode
        for k in range(14):
            out.append(bytes([(5 * i + 19 * j + 41 * k + j * k) % 256 for j in range(200)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
