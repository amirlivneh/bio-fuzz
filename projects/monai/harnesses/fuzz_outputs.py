#!/usr/bin/env python3
"""Fuzz options of the MONAI functions that write files, read them back and feed data sets.

1. ``save``: ``SaveImage`` names the file and folder as its options say, and the image reads back the same.
2. ``load``: ``LoadImage`` with fewer header entries (``simple_keys``, ``prune_meta_pattern``) keeps the image.
3. ``checkpoints``: ``CheckpointSaver`` keeps the weights of the best epoch.
4. ``tables``: ``CSVSaver`` and ``write_metrics_reports`` write the numbers that they get.
5. ``datasets``: ``ImageDataset`` and ``ArrayDataset`` apply each transform to its own data.
6. ``unpack``: ``Compose``, ``OneOf``, ``SomeOf`` and ``RandomOrder`` with ``unpack_items`` call functions with several arguments.
7. ``guidance``: ``cfg_fill_value`` is the condition of the unguided half, and the scale mixes the halves.
8. ``partition``: ``partition_dataset`` gives each item to one part.
"""

import csv
import glob
import logging
import os
import shutil
import tempfile
import warnings

import numpy as np

from biofuzz import harness

os.environ.setdefault("OMP_NUM_THREADS", "1")
with harness.instrumented_imports("monai"):
    import torch
    from ignite.engine import Engine, Events
    from monai.data import ArrayDataset, CSVSaver, ImageDataset, MetaTensor, partition_dataset
    from monai.handlers import CheckpointSaver, write_metrics_reports
    from monai.inferers import DiffusionInferer
    from monai.networks.schedulers import DDIMScheduler
    from monai.transforms import Compose, LoadImage, OneOf, RandomOrder, SaveImage, SomeOf

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

TMP = tempfile.mkdtemp(prefix="biofuzz-outputs-")
WHY = "The caller chose this option, so the file or batch must follow it."


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def folder() -> str:
    path = os.path.join(TMP, "case")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


def files(path) -> list[str]:
    return sorted(os.path.relpath(f, path) for f in glob.glob(path + "/**", recursive=True) if os.path.isfile(f))


def image(gen, shape, name):
    affine = np.diag([*np.round(gen.uniform(0.5, 3, 3), 2), 1.0])
    affine[:3, 3] = gen.integers(-50, 50, 3)
    return MetaTensor(torch.tensor(np.round(gen.random(shape), 3).astype(np.float32)), affine=torch.tensor(affine), meta={"filename_or_obj": name})


def mode_save(p, gen):
    shape = [p.int(1, 3), *(p.int(2, 6) for _ in range(3))]
    flat = p.bool()
    if flat:
        shape[-1] = 1
    x = image(gen, shape, "/data/root/patient/scan.nii.gz")
    options = {"separate_folder": p.bool(), "output_postfix": p.pick(["trans", "seg", ""]), "output_ext": p.pick([".nii.gz", ".nii"]), "resample": False, "squeeze_end_dims": not flat}
    if p.bool():
        options["data_root_dir"] = "/data/root"
    path = folder()
    harness.code(f"image = MetaTensor(torch.rand({shape}), meta={{'filename_or_obj': '/data/root/patient/scan.nii.gz'}})", f"saved = SaveImage(output_dir='out', print_log=False, savepath_in_metadict=True, **{options})(image)", "print(saved.meta['saved_to'])",
                 imports=["import torch", "from monai.data import MetaTensor", "from monai.transforms import SaveImage"])
    saved = SaveImage(output_dir=path, print_log=False, savepath_in_metadict=True, **options)(x)
    parts = (["patient"] if "data_root_dir" in options else []) + (["scan"] if options["separate_folder"] else [])
    want = "/".join([*parts, "scan" + ("_" + options["output_postfix"] if options["output_postfix"] else "") + options["output_ext"]])
    harness.check(files(path) == [want], "SaveImage writes to another place than its options say", check="save: file name", expected=want, got=files(path), why=WHY)
    told = os.path.relpath(str(saved.meta["saved_to"]), path)
    harness.check(told == want, "SaveImage reports another file than it wrote", check="save: reported file", expected=want, got=told, why=WHY)
    back = LoadImage(image_only=True, ensure_channel_first=True)(os.path.join(path, want))
    same = back.shape == x.shape and np.allclose(back.numpy(), x.numpy(), atol=1e-5) and np.allclose(back.affine.numpy(), x.affine.numpy(), atol=1e-3)
    harness.check(same, "A saved image reads back with another shape, other values or another position", check="save: read back", expected=(list(x.shape), x.affine.tolist()), got=(list(back.shape), back.affine.tolist()), why=WHY)


def mode_load(p, gen):
    x = image(gen, [1, *(p.int(2, 6) for _ in range(3))], "scan.nii.gz")
    path = folder()
    SaveImage(output_dir=path, print_log=False, separate_folder=False, output_postfix="", resample=False)(x)
    name = os.path.join(path, files(path)[0])
    plain = LoadImage(image_only=True)(name)
    options = p.pick([{"simple_keys": True}, {"prune_meta_pattern": ".*_code$", "prune_meta_sep": " "}, {"prune_meta_pattern": "srow_.*", "prune_meta_sep": " "}])
    harness.note("call", f"LoadImage(image_only=True, **{options})")
    found = LoadImage(image_only=True, **options)(name)
    same = np.allclose(found.numpy(), plain.numpy()) and np.allclose(found.affine.numpy(), plain.affine.numpy())
    harness.check(same, "Leaving out header entries changes the image or its position", check="load: fewer header entries", expected=plain.affine.tolist(), got=found.affine.tolist(), why=WHY)
    extra = set(map(str, found.meta)) - set(map(str, plain.meta))
    harness.check(not extra and len(found.meta) < len(plain.meta), "LoadImage does not leave out the header entries", check="load: header entries", expected="fewer entries", got=len(found.meta), why=WHY)


def mode_checkpoints(p, gen):
    scores = [round(float(x), 2) for x in gen.permutation(np.arange(1, 90))[: p.int(1, 6)] / 100]
    lower = p.bool()
    options = {"save_key_metric": True, "key_metric_n_saved": 1, "key_metric_negative_sign": lower}
    if p.bool():
        options["key_metric_filename"] = "best.pt"
    path = folder()
    net = torch.nn.Linear(1, 1, bias=False)
    engine = Engine(lambda engine, batch: None)

    @engine.on(Events.STARTED)
    def start(engine):
        engine.state.key_metric_name = "score"
        engine.state.metrics = {}

    @engine.on(Events.EPOCH_COMPLETED)
    def finish(engine):
        engine.state.metrics["score"] = scores[engine.state.epoch - 1]
        with torch.no_grad():
            net.weight[...] = float(engine.state.epoch)

    harness.note("scores", scores)
    harness.note("call", f"CheckpointSaver(..., **{options})")
    CheckpointSaver(path, {"net": net}, **options).attach(engine)
    engine.run([0], max_epochs=len(scores))
    kept = [int(torch.load(os.path.join(path, f), weights_only=True)["weight"]) for f in files(path)]
    best = scores.index(min(scores) if lower else max(scores)) + 1
    harness.check(kept == [best], "CheckpointSaver keeps the weights of another epoch than the best one", check="checkpoints: best epoch", expected=[best], got=kept, why=WHY)


def mode_tables(p, gen):
    path = folder()
    rows = np.round(gen.random((p.int(1, 5), p.int(1, 3))), 3)
    names = [f"scan{i}" for i in range(len(rows))]
    if p.bool():
        saver = CSVSaver(path, filename="out.csv", overwrite=True)
        cut = p.int(0, len(rows))
        for row, name in zip(rows[:cut], names):
            saver.save(torch.tensor(row), {"filename_or_obj": name})
        if cut < len(rows):
            saver.save_batch(torch.tensor(rows[cut:]), {"filename_or_obj": names[cut:]})
        saver.finalize()
        with open(os.path.join(path, "out.csv")) as handle:
            found = [(r[0], [float(v) for v in r[1:]]) for r in csv.reader(handle)]
        harness.check([f[0] for f in found] == names and np.allclose([f[1] for f in found], rows), "CSVSaver writes other rows than it gets", check="tables: rows", expected=list(zip(names, rows.tolist())), got=found, why=WHY)
        return
    lost = gen.random(rows.shape) < 0.15
    rows[lost] = np.nan
    write_metrics_reports(path, names, {"dice": 0.5}, {"dice": torch.tensor(rows)}, ["mean", "min", "max", "median", "90percentile", "notnans"], ",", "csv")
    with open(os.path.join(path, "dice_summary.csv")) as handle:
        table = {r["class"]: r for r in csv.DictReader(handle)}
    for i in range(rows.shape[1]):
        column = rows[:, i][~np.isnan(rows[:, i])]
        if not len(column):
            continue
        want = [column.mean(), column.min(), column.max(), np.median(column), np.percentile(column, 90), len(column)]
        found = [float(table[f"class{i}"][k]) for k in ("mean", "min", "max", "median", "90percentile", "notnans")]
        harness.check(np.allclose(found, want, atol=2e-4), "The summary of a metric is wrong", check="tables: summary", expected=[float(v) for v in want], got=found, why=WHY)


def mode_datasets(p, gen):
    n = p.int(1, 4)
    path = folder()
    levels = gen.integers(1, 90, (2, n)).tolist()
    names = [[], []]
    for kind in range(2):
        for i in range(n):
            np.save(os.path.join(path, f"{kind}_{i}.npy"), np.full((1, 2, 3), levels[kind][i], dtype=np.float32))
            names[kind].append(os.path.join(path, f"{kind}_{i}.npy"))
    labels = gen.integers(0, 9, n).tolist()
    harness.note("levels", levels)
    harness.note("labels", labels)
    harness.note("call", "ImageDataset(images, seg_files=..., labels=..., transform=x + 1, seg_transform=x + 2, label_transform=x * 3)")
    data = ImageDataset(names[0], seg_files=names[1], labels=labels, transform=lambda x: x + 1, seg_transform=lambda x: x + 2, label_transform=lambda x: x * 3, image_only=True)
    plain = ArrayDataset(levels[0], lambda x: x + 1, levels[1], lambda x: x + 2, labels, lambda x: x * 3)
    want = [[levels[0][i] + 1, levels[1][i] + 2, labels[i] * 3] for i in range(n)]
    for name, found in (("ImageDataset", [[float(np.max(np.asarray(v))) for v in data[i]] for i in range(n)]), ("ArrayDataset", [[float(v) for v in plain[i]] for i in range(n)])):
        harness.check(found == want, f"{name} mixes its transforms or its data", check=f"datasets: {name}", expected=want, got=found, why=WHY)


def mode_unpack(p, gen):
    a, b, k = p.int(0, 9), p.int(1, 9), p.int(1, 3)
    kind = p.pick(["Compose", "OneOf", "SomeOf", "RandomOrder"])
    steps = [lambda x, y: (x + y, y)] * 3
    options = {"map_items": False, "unpack_items": True}
    made = {"Compose": lambda: Compose(steps, **options), "OneOf": lambda: OneOf(steps, **options), "SomeOf": lambda: SomeOf(steps, num_transforms=k, **options), "RandomOrder": lambda: RandomOrder(steps, **options)}[kind]()
    count = {"OneOf": 1, "SomeOf": k}.get(kind, 3)
    harness.note("call", f"{kind} of three functions that add {b} to {a}")
    found = made((a, b))
    harness.check(tuple(found) == (a + count * b, b), f"{kind} with unpack_items runs another number of functions", check="unpack_items", expected=(a + count * b, b), got=found, why=WHY)


def mode_guidance(p, gen):
    fill, scale, steps = p.pick([-1.0, 0.0, 0.5]), p.pick([1.5, 3.0]), p.int(1, 3)
    noise = torch.tensor(np.round(gen.normal(size=(1, 1, 4, 4)), 2).astype(np.float32))
    condition = torch.tensor(np.round(gen.random((1, 1, 3)), 2).astype(np.float32))

    class Net(torch.nn.Module):
        def forward(self, x, timesteps=None, context=None):
            return 0.1 * x + context.mean((1, 2)).reshape(-1, 1, 1, 1)

    def scheduler():
        s = DDIMScheduler(num_train_timesteps=20, clip_sample=False)
        s.set_timesteps(steps)
        return s

    harness.note("call", f"DiffusionInferer.sample(cfg={scale}, cfg_fill_value={fill}), {steps} steps, condition {condition.flatten().tolist()}")
    s = scheduler()
    found = DiffusionInferer(s).sample(noise, Net(), s, conditioning=condition, cfg=scale, cfg_fill_value=fill, verbose=False)
    s, x = scheduler(), noise
    for t in s.timesteps:
        free, bound = 0.1 * x + fill, 0.1 * x + condition.mean()
        x = s.step(free + scale * (bound - free), t, x)[0]
    harness.check(np.allclose(found.numpy(), x.numpy(), atol=1e-4), "Guided sampling does not follow its formula", check="guidance: fill value", expected=x.tolist(), got=found.tolist(), why=WHY)


def mode_partition(p, gen):
    data = list(range(p.int(3, 20)))
    parts = p.int(1, 3)
    even, shuffle = p.bool(), p.bool()
    drop = even and p.bool()  # the function refuses drop_last without even_divisible
    harness.code(f"print(partition_dataset(list(range({len(data)})), num_partitions={parts}, shuffle={shuffle}, seed=1, even_divisible={even}, drop_last={drop}))", imports=["from monai.data import partition_dataset"])
    found = partition_dataset(data, num_partitions=parts, shuffle=shuffle, seed=1, even_divisible=even, drop_last=drop)
    flat = [x for part in found for x in part]
    if even:
        size = len(data) // parts if drop else -(-len(data) // parts)
        harness.check([len(x) for x in found] == [size] * parts, "partition_dataset gives parts of other sizes", check="partition: even parts", expected=[size] * parts, got=[len(x) for x in found], why=WHY)
        harness.check((len(set(flat)) == len(flat)) if drop else set(flat) == set(data), "partition_dataset loses items or gives one twice", check="partition: items", expected=data, got=sorted(flat), why=WHY)
    else:
        harness.check(sorted(flat) == data, "partition_dataset loses items or gives one twice", check="partition: items", expected=data, got=sorted(flat), why=WHY)


MODES = ["save", "load", "checkpoints", "tables", "datasets", "unpack", "guidance", "partition"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    globals()[f"mode_{mode}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
    shutil.rmtree(TMP, ignore_errors=True)
