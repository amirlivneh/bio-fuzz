#!/usr/bin/env python3
"""Fuzz MONAI's training and evaluation loops: engines, handlers, optimizers and schedulers.

A tiny network is trained and evaluated on a tiny dataset with fuzzed loop settings and a fuzzed
set of handlers. The loop must do what its settings say.

1. ``SupervisedTrainer``: the number of iterations is ``max_epochs * epoch_length``; ``MetricLogger``
   records one finite loss per iteration; ``LrScheduleHandler`` leaves the learning rate the
   scheduler's formula gives; ``ValidationHandler`` runs the evaluator at the documented epochs;
   ``CheckpointSaver`` writes the documented number of files, and ``CheckpointLoader`` restores the
   trained weights from the final one; ``ParamSchedulerHandler`` sets the value of its formula;
   ``EarlyStopHandler`` stops after ``patience`` epochs without improvement.
2. ``SupervisedEvaluator``: every metric handler (Dice, IoU, confusion matrix, surface distances,
   regression metrics, ROC AUC) reports the value its metric class computes on the whole dataset,
   whatever the batch size; ``MetricsSaver`` and ``ClassificationSaver`` write one row per sample;
   ``EnsembleEvaluator`` gives every network's prediction to the post-processing.
3. ``GanTrainer`` and ``AdversarialTrainer`` run the configured number of iterations with finite
   losses.
4. Optimizers: ``WarmupCosineSchedule``, ``LinearLR`` and ``ExponentialLR`` vs their formulas;
   ``generate_param_groups`` puts every parameter in exactly one group; ``Novograd`` keeps weights
   finite and leaves them alone with a zero learning rate; ``LearningRateFinder`` tries rising
   learning rates and restores the model afterwards.
5. After another mode: the weights that ``SupervisedTrainer`` ends with vs a plain PyTorch loop, with gradients added up
   over several batches (``accumulation_steps``) and a second input for the network (``PrepareBatchExtraInput``).
"""

import csv
import glob
import logging
import math
import os
import shutil
import tempfile
import warnings
from bisect import bisect_right

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    import torch
    from ignite.engine import Events

    from monai import handlers as H
    from monai import metrics as M
    from monai.data import DataLoader, Dataset, MetaTensor
    from monai.engines import AdversarialTrainer, EnsembleEvaluator, GanTrainer, PrepareBatchExtraInput, SupervisedEvaluator, SupervisedTrainer
    from monai.engines.utils import default_make_latent
    from monai.handlers.utils import from_engine, stopping_fn_from_metric
    from monai.optimizers import LearningRateFinder, Novograd, generate_param_groups
    from monai.optimizers.lr_scheduler import ExponentialLR, LinearLR, WarmupCosineSchedule
    from monai.transforms import AsDiscreted, Compose, MeanEnsembled

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["train", "evaluate", "gan", "schedulers", "optimizers"]
WORK = tempfile.mkdtemp(prefix="fuzz_engines_")
WHY = ("Training scripts rely on the loop to stop, validate, save and report as configured. A metric that depends on the "
       "batch size, or a checkpoint that does not hold the trained weights, gives wrong published numbers with no error.")
DEVICE = torch.device("cpu")


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


def network(seed, channels=1, out=2):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Conv2d(channels, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(4, out, 1))


def loader(seed, count, batch, out=2, size=6):
    rng = np.random.default_rng(seed)
    items = [{"image": torch.as_tensor(rng.random((1, size, size), dtype=np.float32)),
              "label": torch.as_tensor((rng.random((1, size, size)) > 0.5).astype(np.float32))} for _ in range(count)]
    return DataLoader(Dataset(items), batch_size=batch, shuffle=False, num_workers=0)


def scheduled(kind, kw, step):
    if kind == "linear":
        if step <= kw["step_constant"]:
            return kw["initial_value"]
        if step > kw["step_max_value"]:
            return kw["max_value"]
        return kw["initial_value"] + (kw["max_value"] - kw["initial_value"]) / (kw["step_max_value"] - kw["step_constant"]) * (step - kw["step_constant"])
    if kind == "exponential":
        return kw["initial_value"] * kw["gamma"] ** step
    if kind == "step":
        return kw["initial_value"] * kw["gamma"] ** (step // kw["step_size"])
    return kw["initial_value"] * kw["gamma"] ** bisect_right(kw["milestones"], step)


def mode_train(p, seed, work):
    count, batch = p.int(1, 6), p.int(1, 3)
    epochs = p.int(1, 5)
    per_epoch = math.ceil(count / batch)
    epoch_length = harness.setting("epoch_length", p.pick([None, 1, per_epoch + 1]), None)
    lr0, gamma, step = p.pick([0.1, 0.01]), p.pick([0.5, 0.1, 1.0]), p.int(1, 3)
    interval = p.int(1, 3)
    at_start = harness.setting("exec_at_start", p.bool(), False)
    save_interval = p.int(0, 3)
    n_saved = harness.setting("n_saved", p.pick([None, 1, 2]), None)
    save_final = p.bool()
    epoch_level = harness.setting("epoch_level", p.bool(), True)
    sched_kind = p.pick(["linear", "exponential", "step", "multistep"])
    sched_kw = {"linear": dict(initial_value=1.0, step_constant=p.int(0, 2), step_max_value=p.int(3, 6), max_value=p.pick([5.0, 0.0])),
                "exponential": dict(initial_value=2.0, gamma=p.pick([0.5, 1.5])), "step": dict(initial_value=2.0, gamma=0.5, step_size=p.int(1, 3)),
                "multistep": dict(initial_value=2.0, gamma=0.5, milestones=sorted({p.int(1, 3), p.int(2, 6)}))}[sched_kind]
    patience = p.pick([None, 1, 2])
    amp = p.bool()
    decollate = harness.setting("decollate", p.bool(), True)
    harness.note("data", dict(samples=count, batch_size=batch, seed=seed))
    harness.note("trainer", dict(max_epochs=epochs, epoch_length=epoch_length, amp=amp))
    harness.note("handlers", dict(StepLR=dict(lr=lr0, gamma=gamma, step_size=step), ValidationHandler=dict(interval=interval, exec_at_start=at_start, epoch_level=epoch_level),
                                  CheckpointSaver=dict(save_interval=save_interval, n_saved=n_saved, save_final=save_final, epoch_level=epoch_level),
                                  ParamSchedulerHandler={sched_kind: sched_kw}, EarlyStopHandler=patience))
    net = network(seed)
    opt = torch.optim.SGD(net.parameters(), lr=lr0)
    runs, values = [], []
    with harness.rejects(strict=True) as r:
        evaluator = SupervisedEvaluator(device=DEVICE, val_data_loader=loader(seed + 1, 2, 2), network=net,
                                        postprocessing=AsDiscreted(keys="pred", argmax=True, to_onehot=2),
                                        key_val_metric={"dice": H.MeanDice(include_background=True, output_transform=from_engine(["pred", "label"]))})
        evaluator.add_event_handler(Events.COMPLETED, lambda e: runs.append(e.state.metrics.get("dice")))
        # With decollate=False the output is one dictionary, not a list of them; the default readers expect the list.
        read_loss = (lambda out: out[0]["loss"]) if decollate else (lambda out: out["loss"])
        logger = H.MetricLogger(evaluator=evaluator, loss_transform=lambda out: float(read_loss(out)))
        hs = [H.StatsHandler(name=None, output_transform=read_loss), logger,
              H.LrScheduleHandler(torch.optim.lr_scheduler.StepLR(opt, step_size=step, gamma=gamma), print_lr=p.bool()),
              H.ValidationHandler(interval=interval, validator=evaluator, epoch_level=epoch_level, exec_at_start=at_start),
              H.CheckpointSaver(save_dir=work, save_dict={"net": net, "opt": opt}, save_final=save_final, save_interval=save_interval, n_saved=n_saved, epoch_level=epoch_level),
              H.ParamSchedulerHandler(parameter_setter=values.append, value_calculator=sched_kind, vc_kwargs=sched_kw, epoch_level=True),
              H.GarbageCollector(trigger_event=p.pick(["epoch", "iteration"])), H.LogfileHandler(output_dir=work)]
        trainer = SupervisedTrainer(device=DEVICE, max_epochs=epochs, train_data_loader=loader(seed, count, batch), network=net, optimizer=opt,
                                    loss_function=torch.nn.CrossEntropyLoss() if p.bool() else (lambda pred, label: ((pred[:, :1] - label) ** 2).mean()),
                                    epoch_length=epoch_length, train_handlers=hs, amp=amp, optim_set_to_none=p.bool(), decollate=decollate,
                                    postprocessing=None, key_train_metric=None)
        if patience is not None:  # the score never improves, so training stops after `patience` validations without a new best
            stopper = H.EarlyStopHandler(patience=patience, score_function=lambda e: 0.0, trainer=trainer)
            stopper.attach(evaluator)
        trainer.run()
    if not r.ok:
        return
    length = epoch_length or per_epoch
    done = trainer.state.epoch
    if patience is None:
        check(done == epochs and trainer.state.iteration == epochs * length, "SupervisedTrainer does not run max_epochs * epoch_length iterations", "train: iteration count",
              epochs * length, trainer.state.iteration)
    check(len(logger.loss) == trainer.state.iteration and all(math.isfinite(v) for _, v in logger.loss), "MetricLogger does not record one finite loss per iteration", "train: logged loss",
          trainer.state.iteration, len(logger.loss))
    if patience is None:
        want_lr = lr0 * gamma ** (epochs // step)
        check(abs(opt.param_groups[0]["lr"] - want_lr) <= 1e-9 + 1e-6 * want_lr, "LrScheduleHandler leaves a learning rate that StepLR's formula does not give", "train: learning rate",
              want_lr, opt.param_groups[0]["lr"])
        units = epochs if epoch_level else epochs * length
        want_runs = units // interval + (1 if at_start else 0)
        check(len(runs) == want_runs, "ValidationHandler does not run the evaluator once every `interval`", "train: validation runs", want_runs, len(runs))
        files = glob.glob(os.path.join(work, "*.pt"))
        periodic = units // save_interval if save_interval else 0
        want_files = (min(periodic, n_saved) if n_saved else periodic) + (1 if save_final else 0)
        check(len(files) == want_files, "CheckpointSaver does not write the number of files that save_interval, n_saved and save_final ask for", "train: checkpoint files", want_files,
              sorted(os.path.basename(f) for f in files))
        want_values = [scheduled(sched_kind, sched_kw, e) for e in range(1, epochs + 1) for _ in range(length)]  # set after every iteration, from the epoch number
        check(len(values) == len(want_values) and np.allclose(values, want_values), "ParamSchedulerHandler sets a value that its formula does not give", "train: scheduled parameter", want_values,
              values)
    elif runs:
        check(len(runs) <= patience + 1, "EarlyStopHandler lets training go on after `patience` validations without improvement", "train: early stop", f"at most {patience + 1} validations",
              len(runs))
    final = glob.glob(os.path.join(work, "*final*.pt"))
    if save_final and final:
        fresh = network(seed + 7)
        with harness.rejects(strict=True) as r:
            restorer = SupervisedEvaluator(device=DEVICE, val_data_loader=loader(seed, 1, 1), network=fresh,
                                           val_handlers=[H.CheckpointLoader(load_path=final[0], load_dict={"net": fresh}, strict=p.bool())])
            restorer.run()
        if r.ok:
            same = all(torch.equal(a, b) for a, b in zip(fresh.state_dict().values(), net.state_dict().values()))
            check(same, "CheckpointLoader does not restore the weights that CheckpointSaver saved at the end of training", "train: checkpoint round trip")


def metric_table(p):
    """(name, handler factory, metric factory, kind of data)."""
    reduction = p.pick(["mean", "mean_batch", "sum"])
    bg = p.bool()
    name = p.pick(["dice", "iou", "confusion", "hausdorff", "surface", "mse", "mae", "rmse", "psnr", "rocauc"])
    out = from_engine(["pred", "label"])
    if name == "dice":
        return name, dict(include_background=bg, reduction=reduction), lambda kw: H.MeanDice(output_transform=out, **kw), lambda kw: M.DiceMetric(**kw), "seg"
    if name == "iou":
        return name, dict(include_background=bg, reduction=reduction), lambda kw: H.MeanIoUHandler(output_transform=out, **kw), lambda kw: M.MeanIoU(**kw), "seg"
    if name == "confusion":
        kw = dict(include_background=bg, metric_name=p.pick(["hit_rate", "precision", "f1 score", "accuracy", "specificity"]), reduction=reduction)
        return name, kw, lambda kw: H.ConfusionMatrix(output_transform=out, **kw), lambda kw: M.ConfusionMatrixMetric(**kw), "seg"
    if name == "hausdorff":
        kw = dict(include_background=bg, percentile=p.pick([None, 95.0]), directed=p.bool(), reduction=reduction)
        return name, kw, lambda kw: H.HausdorffDistance(output_transform=out, **kw), lambda kw: M.HausdorffDistanceMetric(**kw), "seg"
    if name == "surface":
        kw = dict(include_background=bg, symmetric=p.bool(), reduction=reduction)
        return name, kw, lambda kw: H.SurfaceDistance(output_transform=out, **kw), lambda kw: M.SurfaceDistanceMetric(**kw), "seg"
    if name == "psnr":
        return name, dict(max_val=1.0, reduction=reduction), lambda kw: H.PeakSignalToNoiseRatio(output_transform=out, **kw), lambda kw: M.PSNRMetric(**kw), "image"
    if name == "rocauc":
        return name, dict(average=p.pick(["macro", "micro", "weighted"])), lambda kw: H.ROCAUC(output_transform=out, **kw), lambda kw: M.ROCAUCMetric(**kw), "class"
    handler = {"mse": H.MeanSquaredError, "mae": H.MeanAbsoluteError, "rmse": H.RootMeanSquaredError}[name]
    metric = {"mse": M.MSEMetric, "mae": M.MAEMetric, "rmse": M.RMSEMetric}[name]
    return name, dict(reduction=reduction), lambda kw: handler(output_transform=out, **kw), lambda kw: metric(**kw), "image"


def mode_evaluate(p, seed, work):
    count = p.int(1, 6)
    name, kw, make_handler, make_metric, kind = metric_table(p)
    batch = p.int(1, count)
    ensemble = p.bool() and kind == "seg"
    compiled = not ensemble and p.int(0, 2) == 0
    rng = np.random.default_rng(seed)
    if kind == "seg":
        classes = 2
        preds = [torch.as_tensor(np.eye(classes, dtype=np.float32)[rng.integers(0, classes, (6, 6))]).permute(2, 0, 1) for _ in range(count)]
        labels = [torch.as_tensor(np.eye(classes, dtype=np.float32)[rng.integers(0, classes, (6, 6))]).permute(2, 0, 1) for _ in range(count)]
    elif kind == "image":
        preds = [torch.as_tensor(rng.random((1, 6, 6), dtype=np.float32)) for _ in range(count)]
        labels = [torch.as_tensor(rng.random((1, 6, 6), dtype=np.float32)) for _ in range(count)]
    else:
        preds = [torch.as_tensor(rng.random(2, dtype=np.float32)) for _ in range(count)]
        labels = [torch.as_tensor(np.eye(2, dtype=np.float32)[i % 2 if count > 1 else 0]) for i in range(count)]
    harness.note("metric handler", {name: kw})
    harness.note("data", dict(samples=count, batch_size=batch, kind=kind, seed=seed, ensemble=ensemble, compiled=compiled))
    if compiled:  # images with metadata: the evaluator takes it off for the compiled network and puts it back
        preds, labels = [MetaTensor(q, affine=torch.diag(torch.tensor([2.0, 3.0, 4.0, 1.0]))) for q in preds], [MetaTensor(q) for q in labels]
    harness.note("predictions", [q.tolist() for q in preds])
    harness.note("labels", [q.tolist() for q in labels])
    items = [{"image": q, "label": lab, "image_meta_dict": {"filename_or_obj": f"case{i}.nii"}} for i, (q, lab) in enumerate(zip(preds, labels))]

    affines = []

    def run(batch_size):
        data = DataLoader(Dataset(items), batch_size=batch_size, shuffle=False, num_workers=0)
        out_dir = tempfile.mkdtemp(dir=work)
        extra = [H.MetricsSaver(save_dir=out_dir, metrics="*", metric_details="*" if kind != "class" else None, batch_transform=from_engine("image_meta_dict"),
                                summary_ops="*" if kind != "class" else None)]
        if kind == "class":
            extra.append(H.ClassificationSaver(output_dir=out_dir, batch_transform=from_engine("image_meta_dict"), output_transform=from_engine("pred")))
        if ensemble:
            ev = EnsembleEvaluator(device=DEVICE, val_data_loader=data, networks=[torch.nn.Identity(), torch.nn.Identity()], pred_keys=["p0", "p1"],
                                   postprocessing=MeanEnsembled(keys=["p0", "p1"], output_key="pred"), key_val_metric={name: make_handler(kw)}, val_handlers=extra)
        else:
            ev = SupervisedEvaluator(device=DEVICE, val_data_loader=data, network=torch.nn.Identity(), key_val_metric={name: make_handler(kw)}, val_handlers=extra,
                                     decollate=True, **(dict(compile=True, compile_kwargs={"backend": "eager"}) if compiled else {}))
            if compiled:
                ev.add_event_handler(Events.ITERATION_COMPLETED, lambda e: affines.extend(getattr(o["pred"], "affine", None) for o in e.state.output))
        ev.run()
        return ev.state.metrics[name], out_dir

    with harness.rejects(strict=True) as r:
        got, out_dir = run(batch)
        whole, _ = run(count)
        metric = make_metric(kw)
        metric(torch.stack(preds), torch.stack(labels))
        direct = metric.aggregate()
        direct = direct[0] if isinstance(direct, (list, tuple)) else direct
    if not r.ok:
        return
    if compiled:
        check(affines and all(a is not None and a.diagonal().tolist() == [2.0, 3.0, 4.0, 1.0] for a in affines), "the predictions of a compiled network lose the position of their image", "evaluate: metadata with compile",
              [2.0, 3.0, 4.0, 1.0], [None if a is None else a.tolist() for a in affines])

    def close(a, b):
        a, b = torch.as_tensor(a, dtype=torch.float64).flatten(), torch.as_tensor(b, dtype=torch.float64).flatten()
        return a.shape == b.shape and torch.allclose(a, b, rtol=1e-4, atol=1e-5, equal_nan=True)

    check(close(got, whole), "A metric handler reports a different value when the same data is evaluated with another batch size", "evaluate: batch size", whole, got)
    check(close(got, direct), "A metric handler reports a different value than its metric class computes on the same data", "evaluate: handler vs metric", direct, got)
    report = os.path.join(out_dir, "metrics.csv")
    check(os.path.exists(report), "MetricsSaver writes no metrics.csv", "evaluate: metrics file")
    raw = os.path.join(out_dir, f"{name}_raw.csv")
    if kind != "class" and os.path.exists(raw):
        with open(raw, newline="") as fh:
            rows = list(csv.reader(fh))
        check(len(rows) == count + 1 and [row[0] for row in rows[1:]] == [f"case{i}.nii" for i in range(count)], "MetricsSaver does not write one row per sample, in order",
              "evaluate: raw metric rows", count + 1, [row[0] for row in rows])
    if kind == "class":
        with open(os.path.join(out_dir, "predictions.csv"), newline="") as fh:
            rows = list(csv.reader(fh))
        check(len(rows) == count and all(np.allclose([float(v) for v in row[1:]], q.tolist(), atol=1e-5) for row, q in zip(rows, preds)),
              "ClassificationSaver does not write one row per sample with its prediction", "evaluate: saved predictions", count, rows)


def mode_gan(p, seed, work):
    count, batch, epochs = p.int(1, 4), p.int(1, 2), p.int(1, 3)
    latent = p.pick([4, 8])
    adversarial = p.bool()
    d_steps = p.int(1, 3)
    harness.note("trainer", dict(kind="AdversarialTrainer" if adversarial else "GanTrainer", max_epochs=epochs, samples=count, batch_size=batch, latent_shape=latent, d_train_steps=d_steps))
    torch.manual_seed(seed)
    disc = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(36, 1))
    d_opt = torch.optim.SGD(disc.parameters(), lr=0.01)
    with harness.rejects(strict=True) as r:
        if adversarial:
            gen = network(seed, out=1)
            trainer = AdversarialTrainer(device=DEVICE, max_epochs=epochs, train_data_loader=loader(seed, count, batch), g_network=gen,
                                         g_optimizer=torch.optim.SGD(gen.parameters(), lr=0.01), g_loss_function=lambda fake: -fake.mean(),
                                         recon_loss_function=torch.nn.L1Loss(), d_network=disc, d_optimizer=d_opt,
                                         d_loss_function=lambda real, fake: (fake - real).mean(), amp=p.bool())
        else:
            gen = torch.nn.Sequential(torch.nn.Linear(latent, 36), torch.nn.Unflatten(1, (1, 6, 6)))
            items = [torch.rand(1, 6, 6) for _ in range(count)]
            trainer = GanTrainer(device=DEVICE, max_epochs=epochs, train_data_loader=DataLoader(Dataset(items), batch_size=batch), g_network=gen,
                                 g_optimizer=torch.optim.SGD(gen.parameters(), lr=0.01), g_loss_function=lambda fake: -disc(fake).mean(), d_network=disc, d_optimizer=d_opt,
                                 d_loss_function=lambda fake, real: (disc(fake) - disc(real)).mean(), d_train_steps=d_steps, latent_shape=latent,
                                 g_update_latents=p.bool(), d_prepare_batch=lambda b, device, non_blocking, **kw: b.to(device), g_prepare_batch=default_make_latent)
        trainer.run()
    if not r.ok:
        return
    want = epochs * math.ceil(count / batch)
    check(trainer.state.iteration == want, "A GAN trainer does not run max_epochs * epoch_length iterations", "gan: iteration count", want, trainer.state.iteration)
    out = trainer.state.output
    losses = [v for k, v in out.items() if "loss" in str(k)] if isinstance(out, dict) else []
    check(losses and all(torch.isfinite(torch.as_tensor(v)).all() for v in losses), "A GAN trainer ends with a loss that is not finite", "gan: finite loss", got=losses)
    check(all(torch.isfinite(q).all() for q in list(gen.parameters()) + list(disc.parameters())), "A GAN trainer leaves weights that are not finite", "gan: finite weights")


def mode_schedulers(p, seed, work):
    net = network(seed)
    lr0 = p.pick([0.1, 1.0, 0.001])
    opt = torch.optim.SGD(net.parameters(), lr=lr0)
    kind = p.pick(["warmup cosine", "linear", "exponential"])
    steps = p.int(1, 12)
    if kind == "warmup cosine":
        kw = dict(warmup_steps=p.int(0, 6), t_total=p.int(1, 12), end_lr=p.pick([0.0, 0.01]), cycles=p.pick([0.5, 1.0, 0.25]), warmup_multiplier=p.pick([0.0, 0.1, 1.0]))
    else:
        kw = dict(end_lr=p.pick([1.0, 0.001, 10.0]), num_iter=p.int(2, 12))
    harness.note("scheduler", {kind: kw, "base_lr": lr0, "steps": steps})
    with harness.rejects(strict=True) as r:
        sched = {"warmup cosine": WarmupCosineSchedule, "linear": LinearLR, "exponential": ExponentialLR}[kind](opt, **kw)
        seen = [opt.param_groups[0]["lr"]]
        for _ in range(steps):
            opt.step()
            sched.step()
            seen.append(opt.param_groups[0]["lr"])
    if not r.ok:
        return
    want = []
    for step in range(steps + 1):
        if kind == "warmup cosine":
            warm = min(max(kw["warmup_steps"], 0), kw["t_total"])
            if step < warm:
                want.append(lr0 * (kw["warmup_multiplier"] + (1 - kw["warmup_multiplier"]) * step / max(1.0, warm)))
            else:
                progress = (step - warm) / max(1, kw["t_total"] - warm)
                want.append(max(kw["end_lr"], lr0 * max(0.0, 0.5 * (1.0 + math.cos(math.pi * kw["cycles"] * 2.0 * progress)))))
        elif kind == "linear":
            want.append(lr0 + step / (kw["num_iter"] - 1) * (kw["end_lr"] - lr0))
        else:
            want.append(lr0 * (kw["end_lr"] / lr0) ** (step / (kw["num_iter"] - 1)))
    check(np.allclose(seen, want, rtol=1e-6, atol=1e-12), "A MONAI learning-rate scheduler gives a learning rate that its documented formula does not give", "schedulers: formula", want, seen)
    if kind != "warmup cosine" and steps >= kw["num_iter"] - 1:
        check(abs(seen[kw["num_iter"] - 1] - kw["end_lr"]) <= 1e-9 + 1e-6 * kw["end_lr"], "The scheduler does not reach end_lr after num_iter steps", "schedulers: end value", kw["end_lr"],
              seen[kw["num_iter"] - 1])


def mode_optimizers(p, seed, work):
    net = network(seed)
    which = p.pick(["groups", "novograd", "finder"])
    if which == "groups":
        lrs = [p.pick([0.1, 0.01]), p.pick([0.2, 0.02])]
        types = [p.pick(["select", "filter"]), p.pick(["select", "filter"])]
        include = p.bool()
        harness.note("generate_param_groups", dict(match_types=types, lr_values=lrs, include_others=include))
        matches = [(lambda x: x[0]) if types[0] == "select" else (lambda x: x[0].startswith("0")), (lambda x: x[2]) if types[1] == "select" else (lambda x: x[0].startswith("2"))]
        with harness.rejects(strict=True) as r:
            groups = generate_param_groups(net, matches, types, lrs, include_others=include)
            opt = torch.optim.Adam(groups, lr=1.0)
        if r.ok:
            ids = [id(q) for g in opt.param_groups for q in g["params"]]
            check(len(ids) == len(set(ids)) == len(list(net.parameters())), "generate_param_groups does not put every parameter in exactly one group", "optimizers: parameter groups",
                  len(list(net.parameters())), len(ids))
            check([g["lr"] for g in opt.param_groups][:2] == lrs, "generate_param_groups does not give the groups their learning rates", "optimizers: group rates", lrs,
                  [g["lr"] for g in opt.param_groups])
    elif which == "novograd":
        kw = dict(lr=p.pick([0.001, 0.0, 0.1]), betas=(p.pick([0.9, 0.0]), p.pick([0.98, 0.0, 0.5])), weight_decay=p.pick([0.0, 0.1]), grad_averaging=p.bool(), amsgrad=p.bool())
        zero_grad = p.bool()
        harness.note("Novograd", {**kw, "zero gradient": zero_grad})
        before = [q.detach().clone() for q in net.parameters()]
        with harness.rejects(strict=True) as r:
            opt = Novograd(net.parameters(), **kw)
            for _ in range(p.int(1, 4)):
                opt.zero_grad()
                loss = net(torch.ones(1, 1, 4, 4)).sum() * (0.0 if zero_grad else 1.0)
                loss.backward()
                opt.step(lambda: loss) if p.bool() else opt.step()
        if r.ok:
            after = list(net.parameters())
            check(all(torch.isfinite(q).all() for q in after), "Novograd makes weights that are not finite", "optimizers: Novograd finite", got=[float(q.abs().max()) for q in after])
            if kw["lr"] == 0.0:
                check(all(torch.equal(a, b) for a, b in zip(before, after)), "Novograd changes the weights with a learning rate of zero", "optimizers: Novograd zero rate")
    else:
        kw = dict(start_lr=p.pick([None, 1e-4, 1e-2]), end_lr=p.pick([10.0, 1.0, 0.1]), num_iter=p.int(2, 12), step_mode=p.pick(["exp", "linear"]), smooth_f=p.pick([0.05, 0.0, 0.5]),
                  diverge_th=p.pick([5, 1, 100]), accumulation_steps=p.int(1, 2), auto_reset=p.bool())
        with_val = p.bool()
        harness.note("LearningRateFinder.range_test", {**kw, "val_loader": with_val})
        lr0 = 1e-3
        opt = torch.optim.SGD(net.parameters(), lr=lr0)
        before = [q.detach().clone() for q in net.parameters()]
        data = loader(seed, 4, 2)
        with harness.rejects(strict=True) as r:
            finder = LearningRateFinder(net, opt, lambda pred, label: ((pred[:, :1] - label) ** 2).mean(), device=DEVICE, verbose=False, memory_cache=p.bool(), cache_dir=work)
            finder.range_test(data, val_loader=loader(seed + 1, 2, 2) if with_val else None, **kw)
            lrs, losses = finder.get_lrs_and_losses()
            finder.get_steepest_gradient()
            if not kw["auto_reset"]:
                finder.reset()
        if r.ok:
            check(len(lrs) == len(losses) <= kw["num_iter"] and len(lrs) >= 1, "LearningRateFinder records the wrong number of steps", "optimizers: finder steps", kw["num_iter"], len(lrs))
            start = kw["start_lr"] or lr0
            if kw["end_lr"] > start:
                check(all(b > a for a, b in zip(lrs, lrs[1:])) and lrs[-1] <= kw["end_lr"] * (1 + 1e-6), "LearningRateFinder does not try rising learning rates up to end_lr",
                      "optimizers: finder rates", f"rising to {kw['end_lr']}", lrs)
            check(all(torch.equal(a, b) for a, b in zip(before, net.parameters())), "LearningRateFinder does not restore the model's weights after the test",
                  "optimizers: finder restores model")
            check(abs(opt.param_groups[0]["lr"] - lr0) < 1e-12, "LearningRateFinder does not restore the optimizer's learning rate after the test", "optimizers: finder restores rate", lr0,
                  opt.param_groups[0]["lr"])


def mode_interaction(p, seed, work):
    """The click simulation of DeepGrow: ``Interaction`` runs the network several times on a batch before the real iteration."""
    from monai.apps.deepgrow.interaction import Interaction
    from monai.engines.utils import IterationEvents

    why = ("DeepGrow trains with simulated clicks: before each training step, the network predicts several times and a transform adds a click from each prediction. "
           "The number of rounds and the probability that is handed to the transform decide what the network learns.")
    rounds = p.int(0, 4)
    train = p.bool()
    as_trainer = p.bool()
    count, batch = p.int(1, 4), p.int(1, 3)
    key = p.pick(["probability", "probability", "p_click"])
    harness.note("settings", dict(max_interactions=rounds, train=train, engine="SupervisedTrainer" if as_trainer else "SupervisedEvaluator", items=count, batch_size=batch, key_probability=key))
    harness.code(f"interaction = Interaction(transforms=[record], max_interactions={rounds}, train={train}, key_probability={key!r})",
                 f"engine = {'SupervisedTrainer' if as_trainer else 'SupervisedEvaluator'}(..., iteration_update=interaction)  # {count} items in batches of {batch}", "engine.run()",
                 imports=["from monai.apps.deepgrow.interaction import Interaction", "from monai.engines import SupervisedEvaluator, SupervisedTrainer"])
    net = network(seed)
    seen, modes, fired = [], [], {"started": 0, "completed": 0}

    def record(item):
        seen.append((float(item[key]), "pred" in item, tuple(item["pred"].shape) if "pred" in item else None, net.training))
        item = dict(item)
        item["image"] = item["image"] + 1.0  # a click changes the image that the next round sees
        return item

    def inferer(inputs, network, *args, **kwargs):
        modes.append((network.training, float(inputs.mean())))
        return network(inputs)

    interaction = Interaction(transforms=[record], max_interactions=rounds, train=train, key_probability=key)
    data = loader(seed, count, batch)
    first = [float(b["image"].mean()) for b in data]
    if as_trainer:
        engine = SupervisedTrainer(device=DEVICE, max_epochs=1, train_data_loader=data, network=net, optimizer=torch.optim.SGD(net.parameters(), lr=0.0),
                                   loss_function=torch.nn.MSELoss(), inferer=inferer, iteration_update=interaction)
    else:
        engine = SupervisedEvaluator(device=DEVICE, val_data_loader=data, network=net, inferer=inferer, iteration_update=interaction)
    engine.add_event_handler(IterationEvents.INNER_ITERATION_STARTED, lambda e: fired.__setitem__("started", fired["started"] + 1))
    engine.add_event_handler(IterationEvents.INNER_ITERATION_COMPLETED, lambda e: fired.__setitem__("completed", fired["completed"] + 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        engine.run()
    batches = -(-count // batch)
    check(fired == {"started": rounds * batches, "completed": rounds * batches}, "Interaction does not fire one start and one end event for each round", "interaction: events",
          rounds * batches, fired)
    want_modes = ([False] * rounds + [as_trainer]) * batches
    check([m for m, _ in modes] == want_modes, "Interaction does not run its rounds with the network in evaluation mode, followed by one real iteration", "interaction: network calls",
          want_modes, [m for m, _ in modes])
    check(len(seen) == rounds * count and all(has and shape[0] == 2 for _, has, shape, _ in seen), "The transform of Interaction does not see every item once per round, with its prediction",
          "interaction: transform calls", rounds * count, len(seen))
    position, want_probability = 0, []
    for b in range(batches):
        size = min(batch, count - b * batch)
        for j in range(rounds):
            want_probability += [(1.0 - j / rounds) if train else 1.0] * size
    got_probability = [value for value, _, _, _ in seen]
    check(np.allclose(got_probability, want_probability), "Interaction hands the transform another probability than 1 - round / max_interactions in training, or 1 otherwise",
          "interaction: probability", want_probability, got_probability)
    for b in range(batches):  # each round sees the image that the transform of the round before returned
        rows = modes[b * (rounds + 1):(b + 1) * (rounds + 1)]
        want_means = [first[b] + j for j in range(rounds + 1)]
        check(np.allclose([mean for _, mean in rows], want_means, atol=1e-4), "A round of Interaction, or the real iteration, does not see the batch that the transform returned",
              "interaction: transformed batch", want_means, [mean for _, mean in rows])
    with harness.rejects(ValueError, strict=True) as r:
        interaction(engine, None)
    check(not r.ok, "Interaction accepts an iteration without batch data", "interaction: no batch", "ValueError", "a result")


MODES.append("interaction")
RUN = {name: globals()["mode_" + name] for name in MODES}


class TwoInputs(torch.nn.Module):
    """A network that takes a second input, as a model with the patient's age or a prior image does."""

    def __init__(self, seed):
        super().__init__()
        self.net = network(seed, channels=1, out=1)

    def forward(self, x, extra=None):
        return self.net(x) if extra is None else self.net(x) + extra


def train_steps(p, seed):
    """Weights after training vs a plain PyTorch loop: gradients added up over several batches, and a second input for the network."""
    count, batch, epochs, every = p.int(2, 7), p.int(1, 3), p.int(1, 3), p.int(1, 4)
    second = p.pick([None, "positional", "keyword"])
    momentum, to_none = p.pick([0.0, 0.9]), p.bool()
    rng = np.random.default_rng(seed)
    items = [{k: torch.as_tensor(rng.random((1, 4, 4), dtype=np.float32)) for k in ("image", "label", "prior")} for _ in range(count)]
    prepare = {None: "None", "positional": "PrepareBatchExtraInput('prior')", "keyword": "PrepareBatchExtraInput({'extra': 'prior'})"}[second]
    harness.feature("train steps", every, second)
    harness.note("training", dict(samples=count, batch_size=batch, max_epochs=epochs, accumulation_steps=every, second_input=second, momentum=momentum))

    def fit(mine):
        model = TwoInputs(seed)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=momentum)
        batches = DataLoader(Dataset(items), batch_size=batch, shuffle=False, num_workers=0)
        if not mine:
            kw = {} if second is None else {"prepare_batch": PrepareBatchExtraInput("prior" if second == "positional" else {"extra": "prior"})}
            trainer = SupervisedTrainer(device=DEVICE, max_epochs=epochs, train_data_loader=batches, network=model, optimizer=optimizer, loss_function=torch.nn.MSELoss(),
                                        accumulation_steps=every, optim_set_to_none=to_none, **kw)
            trainer.run()
        else:
            for _ in range(epochs):
                for i, b in enumerate(batches):
                    if i % every == 0:
                        optimizer.zero_grad()
                    (torch.nn.functional.mse_loss(model(b["image"], b["prior"] if second else None), b["label"]) / every).backward()
                    if (i + 1) % every == 0 or i + 1 == len(batches):
                        optimizer.step()
        return model, torch.cat([w.detach().flatten() for w in model.parameters()])

    harness.code(f"# SupervisedTrainer(max_epochs={epochs}, accumulation_steps={every}, prepare_batch={prepare}) on {count} samples in batches of {batch},",
                 "# against optimizer.step() after every group of batches in a plain loop", imports=["from monai.engines import PrepareBatchExtraInput, SupervisedTrainer"])
    model, got = fit(False)
    want = fit(True)[1]
    check(torch.allclose(got, want, atol=1e-5), "SupervisedTrainer ends with other weights than the same steps in a plain PyTorch loop",
          "train steps: weights" + (" (second input)" if second else ""), want, got)
    if second:
        seen = []
        evaluator = SupervisedEvaluator(device=DEVICE, val_data_loader=DataLoader(Dataset(items), batch_size=batch), network=model,
                                        prepare_batch=PrepareBatchExtraInput("prior" if second == "positional" else {"extra": "prior"}))
        evaluator.add_event_handler(Events.ITERATION_COMPLETED, lambda e: seen.extend(o["pred"] for o in e.state.output))
        evaluator.run()
        with torch.no_grad():
            want = torch.stack([model.eval()(b["image"][None], b["prior"][None])[0] for b in items])
        check(len(seen) == count and torch.allclose(torch.stack([torch.as_tensor(s) for s in seen]), want, atol=1e-5),
              "SupervisedEvaluator predicts something else than the network does with its second input", "evaluate: second input", want, torch.stack(seen))


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    seed = p.int(0, 20)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    work = tempfile.mkdtemp(dir=WORK)
    try:
        RUN[mode](p, seed, work)
        if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
            train_steps(p, seed)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        for handler in list(logging.getLogger().handlers):  # LogfileHandler leaves its file handler on the root logger
            if isinstance(handler, logging.FileHandler):
                logging.getLogger().removeHandler(handler)
                handler.close()


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(64) + bytes([i]))  # values are read from the end, so the last byte picks the mode
        for k in range(10):
            out.append(bytes([(7 * i + 13 * j + 31 * k + j * k) % 256 for j in range(120)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
