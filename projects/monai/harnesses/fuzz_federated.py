#!/usr/bin/env python3
"""Fuzz MONAI's federated learning client (``monai.fl``) against plain training of the same model.

In federated learning, a server sends weights to each site, the site trains on its own data, and the site
sends back its weights or only the change. ``MonaiAlgo`` is the client side: it reads a bundle (a folder
of configuration files), loads the weights of the server, trains, evaluates, and returns an
``ExchangeObject``. The harness writes a small bundle (a linear model, mean squared error, plain gradient
descent, a few samples in memory) and repeats every step with a few lines of PyTorch.

The last byte of the input picks the mode:

1. ``rounds``: one to three rounds of ``train`` and ``get_weights``. Checks: the returned weights, or the
   returned change, equal plain training from the weights of the server; the number of executed iterations
   is that of this round; ``evaluate`` returns the mean squared error of the weights that it received and
   leaves the trained weights alone; weights that arrive as lists or with another shape are reshaped;
   weights with no known name, or of the wrong size, are refused.
2. ``checkpoints``: ``get_weights`` for the best or the final model file: the stored weights come back,
   with and without the wrapping key; a missing file or an unknown model type is refused.
3. ``helpers``: ``convert_global_weights`` and ``compute_weight_diff`` against direct tensor code,
   ``ExchangeObject`` fields and summary, ``disable_ckpt_loaders``, and a client that is built from workflow
   objects.
4. ``stats``: ``MonaiAlgoStats.get_data_stats`` on small NIfTI files: the counts of cases per section and
   in total, the image shape, the intensity range and the histogram against NumPy.
"""

import contextlib
import io
import json
import logging
import math
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("monai"):
    import nibabel as nib
    import torch

    from monai.bundle import ConfigParser, ConfigWorkflow
    from monai.fl.client import MonaiAlgo, MonaiAlgoStats
    from monai.fl.client.monai_algo import compute_weight_diff, convert_global_weights, disable_ckpt_loaders
    from monai.fl.utils.constants import ExtraItems, FlStatistics, ModelType, WeightType
    from monai.fl.utils.exchange_object import ExchangeObject
    from monai.fl.utils.filters import SummaryFilter

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["rounds", "checkpoints", "helpers", "stats"]
WHY = "The server averages what the sites return. A site that returns other weights than its training produced corrupts the shared model for every site."
TMP = tempfile.mkdtemp(prefix="biofuzz-fl-")


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def close(a, b, tol=1e-4):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=tol, rtol=tol))


def fresh(name):
    root = os.path.join(TMP, name)
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, "configs"))
    os.makedirs(os.path.join(root, "models"))
    return root


def samples(feats, n, scale, shift):
    """The data that the configuration builds: the same expression is written into the bundle."""
    x = torch.stack([torch.arange(feats, dtype=torch.float32) * (i + shift) / scale for i in range(n)])
    y = torch.tensor([[float(i) / shift] for i in range(n)])
    return x, y


def data_expression(feats, n, scale, shift):
    return (f"$[{{'image': torch.arange({feats}, dtype=torch.float32) * (i + {shift}) / {scale}, "
            f"'label': torch.tensor([float(i) / {shift}])}} for i in range({n})]")


def write_bundle(root, feats, n_train, n_val, batch, lr, with_filters, with_loader_handler):
    train = {
        "imports": ["$import torch", "$import monai"],
        "bundle_root": root,
        "dataset_dir": "",
        "device": "$torch.device('cpu')",
        "val_interval": 1,
        "network_def": {"_target_": "torch.nn.Linear", "in_features": feats, "out_features": 1},
        "network": "$@network_def.to(@device)",
        "loss": {"_target_": "torch.nn.MSELoss"},
        "optimizer": {"_target_": "torch.optim.SGD", "params": "$@network.parameters()", "lr": lr},
        "train": {
            "dataset": {"_target_": "Dataset", "data": data_expression(feats, n_train, 4, 1)},
            "dataloader": {"_target_": "DataLoader", "dataset": "@train#dataset", "batch_size": batch, "shuffle": False, "num_workers": 0},
            "inferer": {"_target_": "SimpleInferer"},
            "trainer": {"_target_": "SupervisedTrainer", "max_epochs": 7, "device": "@device", "train_data_loader": "@train#dataloader",
                        "network": "@network", "loss_function": "@loss", "optimizer": "@optimizer", "inferer": "@train#inferer"},
        },
        "initialize": [],
        "run": ["$@train#trainer.run()"],
    }
    evaluate = {
        "validate": {
            "dataset": {"_target_": "Dataset", "data": data_expression(feats, n_val, 5, 2)},
            "dataloader": {"_target_": "DataLoader", "dataset": "@validate#dataset", "batch_size": batch, "shuffle": False, "num_workers": 0},
            "inferer": {"_target_": "SimpleInferer"},
            "key_metric": {"mse": {"_target_": "MeanSquaredError", "output_transform": "$monai.handlers.from_engine(['pred', 'label'])"}},
            "handlers": [{"_target_": "CheckpointLoader", "load_path": os.path.join(root, "models", "absent.pt"), "load_dict": {"model": "@network"}}]
            if with_loader_handler else [],
            "evaluator": {"_target_": "SupervisedEvaluator", "device": "@device", "val_data_loader": "@validate#dataloader", "network": "@network",
                          "inferer": "@validate#inferer", "key_val_metric": "@validate#key_metric", "val_handlers": "@validate#handlers"},
        },
        "run": ["$@validate#evaluator.run()"],
    }
    with open(os.path.join(root, "configs", "train.json"), "w") as f:
        json.dump(train, f)
    with open(os.path.join(root, "configs", "evaluate.json"), "w") as f:
        json.dump(evaluate, f)
    if with_filters:
        one = {"_target_": "monai.fl.utils.filters.SummaryFilter"}
        with open(os.path.join(root, "configs", "filters.json"), "w") as f:
            json.dump({"pre_filters": [one], "post_weight_filters": [one], "post_evaluate_filters": [one], "post_statistics_filters": [one]}, f)


def plain_training(weight, bias, x, y, batch, lr, epochs):
    """Gradient descent on the mean squared error of a linear model, batch after batch, no shuffling."""
    weight, bias = weight.clone().double(), bias.clone().double()
    x, y = x.double(), y.double()
    for _ in range(epochs):
        for start in range(0, len(x), batch):
            xb, yb = x[start: start + batch], y[start: start + batch]
            error = xb @ weight.T + bias - yb
            grad_w = 2 * (error.T @ xb) / error.numel()
            grad_b = 2 * error.mean().reshape(1)
            weight, bias = weight - lr * grad_w, bias - lr * grad_b
    return weight, bias


def draw_weights(p, feats):
    weight = torch.tensor([[p.int(-8, 8) / 4 for _ in range(feats)]], dtype=torch.float32)
    bias = torch.tensor([p.int(-8, 8) / 4], dtype=torch.float32)
    return weight, bias


def mode_rounds(p):
    feats, n_train, n_val, batch = p.int(1, 4), p.int(1, 6), p.int(1, 5), p.int(1, 3)
    lr = p.pick([0.05, 0.0, 0.01, 0.1])
    epochs = p.int(1, 3)
    send_diff = p.bool()
    with_filters = p.bool() and p.bool()
    loader_handler = p.bool() and p.bool()
    root = fresh("rounds")
    write_bundle(root, feats, n_train, n_val, batch, lr, with_filters, loader_handler)
    settings = dict(features=feats, train_samples=n_train, validation_samples=n_val, batch_size=batch, lr=lr, local_epochs=epochs,
                    send_weight_diff=send_diff, filters=with_filters, checkpoint_loader_in_config=loader_handler)
    harness.note("settings", settings)
    with harness.rejects(strict=True) as r:
        algo = MonaiAlgo(bundle_root=root, local_epochs=epochs, send_weight_diff=send_diff, config_filters_filename="configs/filters.json" if with_filters else None)
        algo.initialize(extra={ExtraItems.CLIENT_NAME: "site-1"})
    if not r.ok:
        return
    x, y = samples(feats, n_train, 4, 1)
    xv, yv = samples(feats, n_val, 5, 2)
    per_round = epochs * math.ceil(n_train / batch)
    local_bias = algo.trainer.network.bias.detach().clone()
    for round_number in range(p.int(1, 3)):
        weight, bias = draw_weights(p, feats)
        form = p.pick(["tensor", "tensor", "flat", "numpy", "partial", "unknown", "wrong size"])
        harness.feature("weights", form)
        if form == "tensor":
            sent = {"weight": weight, "bias": bias}
        elif form == "flat":
            sent = {"weight": weight.reshape(-1).tolist(), "bias": bias.tolist()}
        elif form == "numpy":
            sent = {"weight": weight.numpy().copy(), "bias": bias.numpy().copy()}
        elif form == "partial":
            sent = {"weight": weight, "other.layer": torch.zeros(2)}
            bias = local_bias
        elif form == "unknown":
            sent = {"other.layer": torch.zeros(2)}
        else:
            sent = {"weight": torch.zeros(feats + 1), "bias": bias}
        harness.note(f"round {round_number}", dict(weights=form, weight=weight.tolist(), bias=bias.tolist()))
        # A wrong size is refused with a ValueError that wraps the error of torch.reshape.
        with harness.rejects(ValueError) if form == "wrong size" else harness.rejects(strict=True) as r:
            algo.train(ExchangeObject(weights=sent, weight_type=WeightType.WEIGHTS))
        if form in ("unknown", "wrong size"):
            check(not r.ok, "The client trains on weights from the server that fit no layer of its model", "rounds: weights that do not fit are refused",
                  "an error", "training ran")
            return
        if not r.ok:
            return
        with harness.rejects(strict=True) as r:
            out = algo.get_weights()
        if not r.ok:
            return
        want_w, want_b = plain_training(weight, bias, x, y, batch, lr, epochs)
        if not (torch.isfinite(want_w).all() and torch.isfinite(want_b).all() and want_w.abs().max() < 1e4):
            return
        if send_diff and form != "partial":
            check(out.weight_type == WeightType.WEIGHT_DIFF, "The client says that it returns full weights when it returns a change", "rounds: weight type",
                  str(WeightType.WEIGHT_DIFF), str(out.weight_type))
            got_w, got_b = out.weights["weight"], out.weights["bias"]
            check(close(got_w, want_w - weight.double()) and close(got_b, want_b - bias.double()),
                  "The change in weights that the client returns differs from plain training on the same data", "rounds: returned change equals plain training",
                  dict(weight=(want_w - weight.double()).tolist(), bias=(want_b - bias.double()).tolist()), dict(weight=got_w.tolist(), bias=got_b.tolist()))
            if lr == 0.0:
                check(float(got_w.abs().max()) == 0.0 and float(got_b.abs().max()) == 0.0, "A learning rate of zero gives a change in weights", "rounds: no change without learning")
        elif not send_diff:
            check(out.weight_type == WeightType.WEIGHTS, "The client says that it returns a change when it returns full weights", "rounds: weight type",
                  str(WeightType.WEIGHTS), str(out.weight_type))
            got_w, got_b = out.weights["weight"], out.weights["bias"]
            check(close(got_w, want_w) and close(got_b, want_b), "The weights that the client returns differ from plain training on the same data",
                  "rounds: returned weights equal plain training", dict(weight=want_w.tolist(), bias=want_b.tolist()), dict(weight=got_w.tolist(), bias=got_b.tolist()))
        executed = out.statistics.get(FlStatistics.NUM_EXECUTED_ITERATIONS)
        check(executed == per_round, "The client reports another number of training iterations than this round ran", "rounds: iterations of this round", per_round, executed,
              "The server weights each site by the amount of training that it reports.")
        check(out.is_valid_weights() and isinstance(str(out), str), "A reply with weights is not valid", "rounds: reply is valid")
        local_bias = want_b.float()
        if p.bool():
            ev_w, ev_b = draw_weights(p, feats)
            before = {k: v.detach().clone() for k, v in algo.trainer.network.state_dict().items()}
            with harness.rejects(strict=True) as r:
                metrics = algo.evaluate(ExchangeObject(weights={"weight": ev_w, "bias": ev_b}, weight_type=WeightType.WEIGHTS))
            if not r.ok:
                return
            want = float(((xv.double() @ ev_w.double().T + ev_b.double() - yv.double()) ** 2).mean())
            got = metrics.metrics.get("mse")
            check(got is not None and abs(got - want) <= 1e-4 * max(1.0, abs(want)), "The client reports another error for the weights of the server than a direct calculation",
                  "rounds: evaluation metric", want, got, "The server selects the best model from the errors that the sites report.")
            # The evaluation workflow reads the configuration again, so it has its own copy of the network.
            after = algo.trainer.network.state_dict()
            check(all(torch.equal(before[k], after[k]) for k in before), "Evaluation changes the weights of the model that the client trains",
                  "rounds: evaluation leaves the trained model alone")
    with harness.rejects(strict=True):
        if p.bool():
            algo.abort()
        algo.finalize()


def mode_checkpoints(p):
    feats = p.int(1, 4)
    root = fresh("checkpoints")
    write_bundle(root, feats, 2, 2, 1, 0.1, False, False)
    key = p.pick(["model", "model", "state", None])
    wrapped = p.bool()
    which = p.pick([ModelType.BEST_MODEL, ModelType.FINAL_MODEL])
    case = p.pick(["stored", "stored", "missing", "bad type", "no path"])
    harness.feature("checkpoint", case)
    weight, bias = draw_weights(p, feats)
    state = {"weight": weight, "bias": bias}
    paths = {ModelType.BEST_MODEL: "models/best.pt", ModelType.FINAL_MODEL: "models/final.pt"}
    harness.note("settings", dict(save_dict_key=key, file_has_key=wrapped, model_type=str(which), case=case, weight=weight.tolist(), bias=bias.tolist()))
    if case != "missing":
        torch.save({key if key is not None else "model": state, "epoch": 3} if wrapped else state, os.path.join(root, paths[which]))
    with harness.rejects(strict=True) as r:
        algo = MonaiAlgo(bundle_root=root, save_dict_key=key, best_model_filepath=paths[ModelType.BEST_MODEL], final_model_filepath=paths[ModelType.FINAL_MODEL],
                         config_evaluate_filename=None if p.bool() else "default")
        algo.initialize(extra={ExtraItems.CLIENT_NAME: "site-2"})
    if not r.ok:
        return
    with harness.rejects(strict=True) as r:
        out = algo.get_weights(extra={ExtraItems.MODEL_TYPE: "best_model" if case == "bad type" else which})
    if case in ("missing", "bad type"):
        check(not r.ok, "The client returns weights for a model file that does not exist, or for an unknown model type", "checkpoints: refusals", "an error", "weights")
        return
    if not r.ok:
        return
    check(out.weight_type == WeightType.WEIGHTS, "Weights from a model file are not marked as full weights", "checkpoints: weight type")
    got = out.weights
    if wrapped and key is None:
        got = got.get("model") if isinstance(got, dict) else got
    ok = isinstance(got, dict) and set(got) == {"weight", "bias"} and close(got["weight"], weight) and close(got["bias"], bias)
    check(ok, "The client returns other weights than the model file holds", "checkpoints: stored weights come back", {k: v.tolist() for k, v in state.items()},
          sorted(got) if isinstance(got, dict) else type(got).__name__)
    with harness.rejects(strict=True):
        algo.finalize()


def mode_helpers(p):
    kind = p.pick(["convert", "diff", "exchange", "loaders", "workflows"])
    harness.feature("helpers", kind)
    if kind == "convert":
        shapes = {f"layer{i}": tuple(p.int(1, 3) for _ in range(p.int(1, 3))) for i in range(p.int(1, 4))}
        local = {k: torch.zeros(s) for k, s in shapes.items()}
        sent, expected = {}, 0
        bad = False
        for k, s in shapes.items():
            how = p.pick(["same", "flat", "list", "absent", "wrong"])
            count = int(np.prod(s))
            values = torch.arange(count, dtype=torch.float32) + p.int(0, 9)
            if how == "same":
                sent[k] = values.reshape(s)
            elif how == "flat":
                sent[k] = values
            elif how == "list":
                sent[k] = values.tolist()
            elif how == "wrong":
                sent[k] = torch.zeros(count + 1)
                bad = True
            if how in ("same", "flat", "list"):
                expected += 1
        sent["extra"] = torch.ones(1)
        harness.note("settings", dict(shapes=shapes, sent={k: list(torch.as_tensor(v).shape) for k, v in sent.items()}))
        with harness.rejects(ValueError) as r:
            out, n = convert_global_weights(sent, dict(local))
        if bad:
            check(not r.ok, "Weights of the wrong size are accepted", "helpers: wrong size is refused", "ValueError", "accepted")
            return
        if not r.ok:
            raise r.error
        check(n == expected, "convert_global_weights counts another number of converted layers", "helpers: converted count", expected, n)
        for k, s in shapes.items():
            if k in sent:
                check(tuple(out[k].shape) == s and close(out[k].reshape(-1), torch.as_tensor(sent[k], dtype=torch.float32).reshape(-1)),
                      "A converted layer has another shape or other values than the server sent", "helpers: converted values", list(s), list(out[k].shape))
            else:
                check(float(out[k].abs().max()) == 0.0, "A layer that the server did not send is changed", "helpers: layers that were not sent stay")
    elif kind == "diff":
        names = [f"layer{i}" for i in range(p.int(1, 4))]
        global_weights, local = {}, {}
        for name in names:
            size = p.int(1, 4)
            global_weights[name] = torch.tensor([p.int(-20, 20) / 4 for _ in range(size)])
            if p.int(0, 5):
                local[name] = torch.tensor([p.int(-20, 20) / 4 for _ in range(size)])
        nan = p.int(0, 7) == 0 and bool(local)
        if nan:
            next(iter(local.values()))[0] = float("nan")
        local["only.local"] = torch.ones(2)
        harness.note("settings", dict(global_weights={k: v.tolist() for k, v in global_weights.items()}, local={k: v.tolist() for k, v in local.items()}))
        with harness.rejects((ValueError, RuntimeError)) as r:
            diff = compute_weight_diff(global_weights, local)
        common = [n for n in names if n in local]
        if nan or not common:
            check(not r.ok, "compute_weight_diff returns a change with NaN, or with no layer", "helpers: unusable change is refused", "an error", "a change")
            return
        if not r.ok:
            raise r.error
        check(sorted(diff) == sorted(common), "The change holds other layers than the two sides share", "helpers: layers of the change", sorted(common), sorted(diff))
        for name in common:
            check(close(diff[name], local[name] - global_weights[name]), "The change of a layer is not local minus global", "helpers: change values",
                  (local[name] - global_weights[name]).tolist(), diff[name].tolist())
        for value in (None,):
            with harness.rejects(ValueError) as r1:
                compute_weight_diff(value, local)
            with harness.rejects(ValueError) as r2:
                compute_weight_diff(global_weights, value)
            check(not r1.ok and not r2.ok, "compute_weight_diff accepts missing weights", "helpers: missing weights are refused")
    elif kind == "exchange":
        weights = {"w": torch.ones(2)} if p.bool() else None
        weight_type = p.pick([WeightType.WEIGHTS, WeightType.WEIGHT_DIFF, None, "other"])
        metrics = p.pick([None, {"mse": 1.0}, [1.0]])
        statistics = p.pick([None, {"n": 3}, "many"])
        harness.note("settings", dict(weights=weights is not None, weight_type=str(weight_type), metrics=repr(metrics), statistics=repr(statistics)))
        valid = weight_type != "other" and not isinstance(metrics, list) and not isinstance(statistics, str)
        with harness.rejects(ValueError) as r:
            obj = ExchangeObject(weights=weights, optim=None, metrics=metrics, weight_type=weight_type, statistics=statistics)
        check(r.ok == valid, "ExchangeObject accepts a field of the wrong type, or refuses a valid one", "helpers: exchange object fields", valid, r.ok)
        if not r.ok:
            return
        check(obj.is_valid_weights() == (weights is not None and weight_type is not None), "is_valid_weights is wrong", "helpers: valid weights",
              weights is not None and weight_type is not None, obj.is_valid_weights())
        obj["note"] = "x"
        summary = obj.summary()
        want = {"note": "x"}
        if weights:
            want["weights"] = 1
        if weight_type:
            want["weight_type"] = weight_type
        if metrics:
            want["metrics"] = len(metrics)
        if statistics:
            want["statistics"] = len(statistics)
        check(dict(summary) == want and str(obj) == str(dict(summary)), "The summary of an ExchangeObject does not list its fields", "helpers: exchange object summary", want, dict(summary))
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            same = SummaryFilter()(obj)
        check(same is obj and "Summary of ExchangeObject" in buffer.getvalue(), "SummaryFilter changes the data or prints nothing", "helpers: summary filter")
    elif kind == "loaders":
        handlers = []
        for i in range(p.int(0, 4)):
            target = p.pick(["CheckpointLoader", "monai.handlers.CheckpointLoader", "StatsHandler", "CheckpointSaver"])
            handlers.append(p.pick([{"_target_": target, "name": f"h{i}"}, {"_target_": target, "name": f"h{i}", "_disabled_": False}]))
        if p.int(0, 4) == 0:
            handlers.append({"name": "not a component"})
        parser = ConfigParser({"validate": {"handlers": handlers}} if p.int(0, 5) else {"validate": {}})
        harness.note("settings", dict(handlers=handlers))
        with harness.rejects(strict=True) as r:
            disable_ckpt_loaders(parser)
        if not r.ok:
            return
        for before, after in zip(handlers, parser.get("validate#handlers", [])):
            is_loader = "CheckpointLoader" in before.get("_target_", "")
            check(bool(after.get("_disabled_", False)) == is_loader, "disable_ckpt_loaders switches off the wrong handlers", "helpers: only checkpoint loaders are disabled",
                  is_loader, after.get("_disabled_", False), "A site must start from the weights of the server, not from a local checkpoint.")
    else:
        feats = p.int(1, 3)
        root = fresh("workflows")
        write_bundle(root, feats, 2, 2, 1, 0.1, False, False)
        files = [os.path.join(root, "configs", "train.json"), os.path.join(root, "configs", "evaluate.json")]
        case = p.pick(["both", "train only", "wrong type", "not a workflow", "stats"])
        harness.note("settings", dict(case=case, features=feats))
        with harness.rejects(strict=True) as r:
            train_flow = ConfigWorkflow(config_file=files[0], meta_file=None, logging_file=None, workflow_type="train")
            eval_flow = ConfigWorkflow(config_file=files, meta_file=None, logging_file=None, workflow_type="train")
        if not r.ok:
            return
        if case in ("wrong type", "not a workflow"):
            with harness.rejects(ValueError) as r:
                if case == "wrong type":
                    infer_flow = ConfigWorkflow(config_file=files[0], meta_file=None, logging_file=None, workflow_type="infer")
                    MonaiAlgo(bundle_root=root, train_workflow=infer_flow)
                else:
                    MonaiAlgo(bundle_root=root, eval_workflow="evaluate")
            check(not r.ok, "MonaiAlgo accepts a training workflow of another type, or an object that is no workflow", "helpers: workflow type is checked", "ValueError", "accepted")
            with harness.rejects(ValueError) as r:
                MonaiAlgoStats(bundle_root=root, workflow="train")
            check(not r.ok, "MonaiAlgoStats accepts an object that is no workflow", "helpers: workflow type is checked")
            return
        if case == "stats":
            with harness.rejects(strict=True) as r:
                stats = MonaiAlgoStats(bundle_root=root, workflow=train_flow)
                stats.initialize(extra={ExtraItems.CLIENT_NAME: "site-3"})
            if r.ok:
                # the bundle has no data folder
                with harness.rejects(ValueError) as r:
                    stats.get_data_stats(extra={FlStatistics.HIST_BINS: 4, FlStatistics.HIST_RANGE: [0, 1]})
                check(not r.ok, "Data statistics are returned for a bundle without a data folder", "helpers: statistics need a data folder", "ValueError", "statistics")
                with harness.rejects(ValueError) as r:
                    stats.get_data_stats()
                check(not r.ok, "Data statistics are returned without the histogram settings", "helpers: statistics need settings")
            return
        with harness.rejects(strict=True) as r:
            algo = MonaiAlgo(bundle_root=root, train_workflow=train_flow, eval_workflow=eval_flow if case == "both" else None,
                             config_evaluate_filename=None, config_train_filename=None, send_weight_diff=False)
            algo.initialize()
        if not r.ok:
            return
        weight, bias = draw_weights(p, feats)
        if case == "train only":
            with harness.rejects(ValueError) as r:
                algo.evaluate(ExchangeObject(weights={"weight": weight, "bias": bias}))
            check(not r.ok, "A client without an evaluator evaluates", "helpers: evaluation needs an evaluator", "ValueError", "metrics")
        with harness.rejects(ValueError) as r:
            algo.train({"weight": weight})
        check(not r.ok, "train accepts data that is no ExchangeObject", "helpers: train needs an ExchangeObject", "ValueError", "accepted")
        with harness.rejects(strict=True) as r:
            out = algo.get_weights()
        if r.ok:
            net = algo.trainer.network.state_dict()
            check(out.weight_type == WeightType.WEIGHTS and close(out.weights["weight"], net["weight"]) and close(out.weights["bias"], net["bias"]),
                  "Before any training, get_weights returns other weights than the model has", "helpers: weights of an untrained client")
        with harness.rejects(strict=True):
            algo.finalize()


def mode_stats(p):
    root, data = fresh("stats"), os.path.join(TMP, "stats-data")
    shutil.rmtree(data, ignore_errors=True)
    os.makedirs(data)
    rng = np.random.default_rng(p.int(0, 255))
    shape = (p.int(3, 6), p.int(3, 6), p.int(2, 4))
    top = p.pick([100, 20, 255])
    arrays = {}

    def items(prefix, n):
        out = []
        for i in range(n):
            image = rng.integers(0, top, shape).astype(np.float32)
            label = (image > top / 2).astype(np.uint8)
            label[0, 0, 0], label[-1, -1, -1] = 0, 1
            nib.save(nib.Nifti1Image(image, np.eye(4)), os.path.join(data, f"{prefix}{i}_image.nii.gz"))
            nib.save(nib.Nifti1Image(label, np.eye(4)), os.path.join(data, f"{prefix}{i}_label.nii.gz"))
            arrays.setdefault(prefix, []).append(image)
            out.append({"image": f"{prefix}{i}_image.nii.gz", "label": f"{prefix}{i}_label.nii.gz"})
        return out

    n_train, n_val = p.int(1, 3), p.int(0, 2)
    bins = p.int(1, 8)
    hist_only = p.bool() and p.bool()
    with_filters = p.bool() and p.bool()
    config = {"imports": ["$import torch"], "bundle_root": root, "dataset_dir": data, "device": "$torch.device('cpu')",
              "train": {"dataset": {"data": items("train", n_train)}}}
    if n_val:
        config["validate"] = {"dataset": {"data": items("val", n_val)}}
    with open(os.path.join(root, "configs", "train.json"), "w") as f:
        json.dump(config, f)
    if with_filters:
        with open(os.path.join(root, "configs", "filters.json"), "w") as f:
            json.dump({"post_statistics_filters": [{"_target_": "monai.fl.utils.filters.SummaryFilter"}]}, f)
    harness.note("settings", dict(shape=shape, train_cases=n_train, validation_cases=n_val, hist_bins=bins, hist_range=[0, top], histogram_only=hist_only, filters=with_filters))
    why = "A federation uses these statistics to compare the data of its sites before training."
    with harness.rejects(strict=True) as r:
        algo = MonaiAlgoStats(bundle_root="stats", histogram_only=hist_only, config_filters_filename="configs/filters.json" if with_filters else None)
        algo.initialize(extra={ExtraItems.CLIENT_NAME: "site-4", ExtraItems.APP_ROOT: TMP})
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            stats = algo.get_data_stats(extra={FlStatistics.HIST_BINS: bins, FlStatistics.HIST_RANGE: [0, top]}).statistics
    if not r.ok:
        return
    sections = {"train": ("train", n_train)}
    if n_val:
        sections["eval"] = ("val", n_val)
    want_keys = set(sections) | ({str(FlStatistics.TOTAL_DATA)} if n_val else set())
    check({str(k) for k in stats} == want_keys, "The statistics hold other sections than the data list", "stats: sections", sorted(want_keys), sorted(str(k) for k in stats), why)
    if n_val:
        total = stats[FlStatistics.TOTAL_DATA]
        check(total[FlStatistics.DATA_COUNT] == n_train + n_val, "The total number of cases is not the sum of the sections", "stats: total count", n_train + n_val,
              total[FlStatistics.DATA_COUNT], why)
    for section, (prefix, n) in sections.items():
        part = stats[section]
        check(part[FlStatistics.DATA_COUNT] == n and part[FlStatistics.FAIL_COUNT] == 0, "A section reports another number of cases than the data list has",
              "stats: case counts", dict(count=n, failed=0), dict(count=part[FlStatistics.DATA_COUNT], failed=part[FlStatistics.FAIL_COUNT]), why)
        summary = part[FlStatistics.DATA_STATS]
        stack = np.stack(arrays[prefix])
        if not hist_only:
            image_stats = summary["image_stats"]
            check(list(image_stats["shape"]["max"]) == list(shape), "The image shape in the statistics differs from the files", "stats: image shape", list(shape),
                  image_stats["shape"]["max"], why)
            intensity = image_stats["intensity"]
            check(abs(intensity["max"] - stack.max()) < 1e-3 and abs(intensity["min"] - stack.min()) < 1e-3, "The intensity range in the statistics differs from the files",
                  "stats: intensity range", [float(stack.min()), float(stack.max())], [intensity["min"], intensity["max"]], why)
            want_mean = float(np.mean([a.mean() for a in arrays[prefix]]))
            check(abs(intensity["mean"] - want_mean) < 1e-2, "The mean intensity in the statistics differs from the files", "stats: mean intensity", want_mean, intensity["mean"], why)
        histogram = summary["image_histogram"]["histogram"][0]
        counts = np.asarray(histogram["counts"], dtype=float)
        want_counts = sum(np.histogram(a, bins=bins, range=(0, top))[0] for a in arrays[prefix]).astype(float)
        check(counts.shape == want_counts.shape and np.allclose(counts, want_counts), "The intensity histogram in the statistics differs from numpy.histogram of the files",
              "stats: histogram with a validation section" if n_val else "stats: histogram", want_counts.tolist(), counts.tolist(), why)


RUN = {"rounds": mode_rounds, "checkpoints": mode_checkpoints, "helpers": mode_helpers, "stats": mode_stats}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    with contextlib.redirect_stdout(io.StringIO()):
        RUN[mode](p)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes(40)] + [bytes((19 * j + 41 * k + j * k) % 256 for j in range(60 + 20 * (k % 5))) for k in range(14)]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
