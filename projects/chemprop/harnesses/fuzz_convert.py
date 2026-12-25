#!/usr/bin/env python3
"""Fuzz chemprop's model converters and its export helpers.

A laboratory that trained models with chemprop 1 keeps using them through ``chemprop convert``. The
converted model must predict what the old weights predict, or every later result is silently wrong.

Modes:

1. ``v1``: build a chemprop 1 checkpoint (the dictionary chemprop 1 saved: ``args``, ``state_dict``,
   ``data_scaler``) with random small weights and fuzzed settings: bond or atom messages, depth,
   undirected, activation, aggregation, number of feed-forward layers, tasks, target weights,
   regression or classification, one or two molecules per row, or a reaction with a solvent.
   Convert it, load it with chemprop 2, and compare its predictions with a NumPy implementation of
   the published message passing equations that reads the chemprop 1 weights directly.
2. ``example``: convert chemprop's own example chemprop 1 model through the command line and
   compare with the predictions stored next to it.
3. ``v2.0``: save a chemprop 2.1 model under the class names chemprop 2.0 used, convert it with the
   2.0 to 2.1 converter, and check the loaded model predicts the same values.
4. ``export``: a batch of molecular graphs flattened and rebuilt through the PyTorch tree helpers
   chemprop registers for model export gives the same predictions.
"""

import argparse
import contextlib
import logging
import os
import sys
import tempfile
import types
import warnings
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils import _pytree as pytree

    import chemprop
    from chemprop import nn as cnn
    from chemprop.cli.convert import ConvertSubcommand
    from chemprop.data import BatchMolGraph
    from chemprop.featurizers import (
        CondensedGraphOfReactionFeaturizer,
        MultiHotAtomFeaturizer,
        SimpleMoleculeMolGraphFeaturizer,
    )
    from chemprop.models import MPNN, MulticomponentMPNN
    from chemprop.models.utils import save_model
    from chemprop.nn import metrics as cmetrics
    from chemprop.utils import make_mol
    from chemprop.utils.export import add_export_checks, register_batch_mol_graph_pytree
    from chemprop.utils.v1_to_v2 import convert_model_dict_v1_to_v2
    from chemprop.utils.v2_0_to_v2_1 import Unpickler, convert_model_file_v2_0_to_v2_1

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

WHY = ("A converted model is used in place of the old one. Different predictions after conversion mean every later "
       "result differs from the validated model, with no error.")
TEST_DATA = harness.upstream("tests", "data") or Path(chemprop.__file__).resolve().parent.parent / "tests" / "data"
WORK = Path(tempfile.mkdtemp(prefix="fuzz_convert_"))
SMILES = ["CCO", "c1ccccc1O", "CC(=O)N", "C", "O=C=O", "CC(C)Cl", "C1CC1N", "[NH4+]", "CS(=O)C", "C#N", "OCC(F)(F)F",
          "c1ccncc1"]
REACTIONS = ["[CH3:1][OH:2]>>[CH2:1]=[O:2]", "[CH3:1][CH2:2][Cl:3]>>[CH2:1]=[CH2:2].[Cl-:3]",
             "[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1[OH:7]>>[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1[O-:7]",
             "[CH3:1][C:2](=[O:3])[OH:4]>>[CH3:1][C:2](=[O:3])[O-:4]"]
MOL_FEATURIZER = SimpleMoleculeMolGraphFeaturizer(atom_featurizer=MultiHotAtomFeaturizer.v1())
RXN_FEATURIZER = CondensedGraphOfReactionFeaturizer(atom_featurizer=MultiHotAtomFeaturizer.v1())
ACTIVATIONS = {
    "ReLU": lambda x: np.maximum(x, 0),
    "LeakyReLU": lambda x: np.where(x > 0, x, 0.1 * x),
    "tanh": np.tanh,
    "ELU": lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0))),
}
METRICS = {"regression": ["rmse", "mae", "mse", "r2"], "classification": ["auc", "prc-auc", "accuracy", "f1", "mcc",
                                                                         "binary_cross_entropy"]}
LOSSES = {"regression": ["mse", "bounded_mse"], "classification": ["binary_cross_entropy", "mcc"]}


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def weights(p, *shape):
    """Small weights with one decimal, so the reproduction script can print them."""
    return torch.tensor(np.round(p.floats(int(np.prod(shape)), -0.5, 0.5), 2).reshape(shape), dtype=torch.float32)


def graphs(p, n, reaction=False):
    if reaction:
        names = [p.pick(REACTIONS) for _ in range(n)]
        mgs = [RXN_FEATURIZER((make_mol(s.split(">>")[0], True, False), make_mol(s.split(">>")[1], True, False)))
               for s in names]
    else:
        names = [p.pick(SMILES) for _ in range(n)]
        mgs = [MOL_FEATURIZER(make_mol(s, False, False)) for s in names]
    return names, BatchMolGraph(mgs)


def encoder_weights(p, d_v, d_e, d_h, atom_messages, bias):
    out = {
        "W_i.weight": weights(p, d_h, d_v if atom_messages else d_v + d_e),
        "W_h.weight": weights(p, d_h, d_h + d_e if atom_messages else d_h),
        "W_o.weight": weights(p, d_h, d_v + d_h),
        "W_o.bias": weights(p, d_h),
    }
    if bias:
        out["W_i.bias"] = weights(p, d_h)
        out["W_h.bias"] = weights(p, d_h)
    return out


def reference_encoding(bmg, w, act, depth, undirected, atom_messages):
    """The published message passing equations in NumPy, reading the chemprop 1 weights."""
    V, E = bmg.V.numpy().astype(np.float64), bmg.E.numpy().astype(np.float64)
    src, dst = bmg.edge_index.numpy()
    rev = bmg.rev_edge_index.numpy()
    w = {k: v.numpy().astype(np.float64) for k, v in w.items()}

    def to_atoms(values):
        total = np.zeros((len(V), values.shape[1]))
        np.add.at(total, dst, values)
        return total

    start = (V[src] if atom_messages else np.concatenate([V[src], E], axis=1)) @ w["W_i.weight"].T
    start = start + w.get("W_i.bias", 0)
    hidden = act(start)
    for _ in range(1, depth):
        if undirected:
            hidden = (hidden + hidden[rev]) / 2
        if atom_messages:
            message = to_atoms(np.concatenate([hidden, E], axis=1))[src]
        else:
            message = to_atoms(hidden)[src] - hidden[rev]
        hidden = act(start + message @ w["W_h.weight"].T + w.get("W_h.bias", 0))
    atoms = act(np.concatenate([V, to_atoms(hidden)], axis=1) @ w["W_o.weight"].T + w["W_o.bias"])
    return atoms, bmg.batch.numpy()


def reference_aggregate(atoms, batch, n, aggregation, norm):
    out = np.zeros((n, atoms.shape[1]))
    for i in range(n):
        rows = atoms[batch == i]
        out[i] = rows.mean(0) if aggregation == "mean" else rows.sum(0)
    return out / norm if aggregation == "norm" else out


def mode_v1(p):
    layout = harness.setting("layout", p.pick(["one molecule", "one molecule", "two molecules", "reaction and solvent"]),
                             "one molecule")
    dataset_type = harness.setting("dataset type", p.pick(["regression", "classification"]), "regression")
    atom_messages = harness.setting("atom messages", p.bool(), False)
    undirected = harness.setting("undirected", p.bool(), False)
    depth = harness.setting("depth", p.int(1, 4), 3)
    activation = harness.setting("activation", p.pick(list(ACTIVATIONS)), "ReLU")
    aggregation = harness.setting("aggregation", p.pick(["mean", "sum", "norm"]), "mean")
    norm = harness.setting("aggregation norm", p.pick([100, 1, 7]), 100)
    d_h = p.pick([4, 6, 9])
    ffn_layers = harness.setting("feed-forward layers", p.int(1, 3), 2)
    ffn_hidden = p.pick([5, 8])
    n_tasks = harness.setting("tasks", p.int(1, 3), 1)
    n_rows = p.int(1, 4)
    args = argparse.Namespace(
        activation=activation, bias=False, atom_messages=atom_messages, hidden_size=d_h, depth=depth, dropout=0.0,
        undirected=undirected, aggregation=aggregation, aggregation_norm=norm, ffn_num_layers=ffn_layers,
        ffn_hidden_size=ffn_hidden, num_tasks=n_tasks, dataset_type=dataset_type, features_generator=None,
        atom_descriptors_size=0, number_of_molecules=1, mpn_shared=False, warmup_epochs=2.0, init_lr=1e-4,
        max_lr=1e-3, final_lr=1e-4, metric=p.pick(METRICS[dataset_type]))
    if p.bool():
        args.loss_function = harness.setting("loss function", p.pick(LOSSES[dataset_type]), None)
    if p.bool():
        args.target_weights = [p.pick([0.5, 1.0, 2.0]) for _ in range(n_tasks)]
        harness.note("target weights", args.target_weights)
    old_names = harness.setting("layer names", p.pick(["readout", "ffn"]), "readout")
    if p.int(0, 7) == 7:
        args.bias = harness.setting("bias", True, False)
    if p.int(0, 7) == 7:
        args.activation = activation = harness.setting("activation", p.pick(["SELU", "PReLU"]), "ReLU")

    state, encoders, inputs, names = {}, [], [], []
    if layout == "reaction and solvent":
        args.reaction_solvent, args.number_of_molecules = True, 2
        args.hidden_size_solvent, args.bias_solvent = p.pick([4, 7]), args.bias
        args.depth_solvent = harness.setting("solvent depth", p.int(1, 3), 3)
        kinds = [("encoder.encoder", True, d_h, depth, args.bias),
                 ("encoder.encoder_solvent", False, args.hidden_size_solvent, args.depth_solvent, args.bias_solvent)]
    elif layout == "two molecules":
        args.number_of_molecules = 2
        kinds = [(f"encoder.encoder.{i}", False, d_h, depth, args.bias) for i in range(2)]
    else:
        kinds = [("encoder.encoder.0", False, d_h, depth, args.bias)]
    for prefix, reaction, width, steps, bias in kinds:
        featurizer = RXN_FEATURIZER if reaction else MOL_FEATURIZER
        d_v, d_e = featurizer.shape
        w = encoder_weights(p, d_v, d_e, width, atom_messages, bias)
        state.update({f"{prefix}.{k}": v for k, v in w.items()})
        state[f"{prefix}.cached_zero_vector"] = torch.zeros(width)
        component_names, bmg = graphs(p, n_rows, reaction)
        encoders.append((w, steps))
        inputs.append(bmg)
        names.append(component_names)
    width = sum(w["W_o.bias"].shape[0] for w, _ in encoders)
    sizes = [width] + [ffn_hidden] * (ffn_layers - 1) + [n_tasks]
    layers = []
    for i in range(ffn_layers):
        W, b = weights(p, sizes[i + 1], sizes[i]), weights(p, sizes[i + 1])
        state[f"{old_names}.{i * 3 + 1}.weight"], state[f"{old_names}.{i * 3 + 1}.bias"] = W, b
        layers.append((W.numpy().astype(np.float64), b.numpy().astype(np.float64)))
    means = [float(p.int(-5, 5)) for _ in range(n_tasks)]
    stds = [float(p.pick([1, 2, 0.5, 3])) for _ in range(n_tasks)]
    scaler = {"means": np.array(means), "stds": np.array(stds)} if dataset_type == "regression" else None
    v1 = {"args": args, "state_dict": state, "data_scaler": scaler, "features_scaler": None}
    harness.note("molecules", names)
    harness.note("chemprop 1 args", {k: v for k, v in vars(args).items()}, limit=1500)
    harness.note("target scaler", scaler)
    harness.code(
        "# The checkpoint has the layout chemprop 1 saved. The weights here are random; the harness report lists the",
        "# settings. Any chemprop 1 model with these settings shows the same difference.",
        "import argparse",
        f"args = argparse.Namespace(**{vars(args)!r})",
        "torch.manual_seed(0)",
        f"shapes = {({k: tuple(v.shape) for k, v in state.items()})!r}",
        "state = {k: torch.rand(s) - 0.5 for k, s in shapes.items()}",
        f"v1 = {{'args': args, 'state_dict': state, 'data_scaler': {None if scaler is None else {k: v.tolist() for k, v in scaler.items()}!r}}}",
        "v2 = convert_model_dict_v1_to_v2(v1)",
        "torch.save(v2, 'converted.pt')",
        f"model = {'MulticomponentMPNN' if len(kinds) > 1 else 'MPNN'}.load_from_checkpoint('converted.pt')",
        "print(model)",
        imports=["import torch", "from chemprop.models import MPNN, MulticomponentMPNN",
                 "from chemprop.utils.v1_to_v2 import convert_model_dict_v1_to_v2"])

    v2 = convert_model_dict_v1_to_v2(v1)
    path = WORK / f"v2-{os.getpid()}.pt"
    torch.save(v2, path)
    cls = MulticomponentMPNN if len(kinds) > 1 else MPNN
    model = cls.load_from_checkpoint(path, map_location="cpu")
    model.eval()
    with torch.no_grad():
        got = model(inputs if len(kinds) > 1 else inputs[0]).numpy().astype(np.float64)

    if activation not in ACTIVATIONS:
        return
    act = ACTIVATIONS[activation]
    parts = []
    for (w, steps), bmg in zip(encoders, inputs):
        atoms, batch = reference_encoding(bmg, w, act, steps, undirected, atom_messages)
        parts.append(reference_aggregate(atoms, batch, n_rows, aggregation, norm))
    x = np.concatenate(parts, axis=1)
    for i, (W, b) in enumerate(layers):
        x = (x if i == 0 else act(x)) @ W.T + b
    want = x * np.array(stds) + np.array(means) if dataset_type == "regression" else 1 / (1 + np.exp(-x))
    check(got.shape == want.shape, "A model converted from chemprop 1 predicts a different number of values than the "
          "old model has tasks", "converted output shape", want.shape, got.shape)
    check(np.allclose(got, want, rtol=1e-3, atol=1e-4),
          f"A {dataset_type} model converted from chemprop 1 ({layout}) does not predict what its chemprop 1 weights "
          "give under the published message passing equations",
          "converted model predictions", np.round(want, 5), np.round(got, 5))
    hparams = v2["hyper_parameters"]
    check(hparams["warmup_epochs"] == args.warmup_epochs and hparams["max_lr"] == args.max_lr,
          "The converted model does not keep the learning rate settings of the chemprop 1 model",
          "converted learning rate settings", (args.warmup_epochs, args.max_lr),
          (hparams["warmup_epochs"], hparams["max_lr"]), priority=harness.LOW)
    want_weights = getattr(args, "target_weights", None) or [1.0] * n_tasks
    got_weights = model.predictor.criterion.task_weights.flatten().tolist()
    check(np.allclose(got_weights, want_weights), "The converted model does not keep the task weights of the chemprop 1 "
          "model", "converted task weights", want_weights, got_weights, priority=harness.MID)


def run_convert(argv):
    parser = argparse.ArgumentParser()
    ConvertSubcommand.add_args(parser)
    with tempfile.TemporaryFile("w+") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        ConvertSubcommand.func(parser.parse_args(argv))


def mode_example(p):
    """chemprop's own chemprop 1 example model, through the command line."""
    source = TEST_DATA / "example_model_v1_regression_mol.pt"
    out = WORK / f"example-{os.getpid()}.pt"
    default_name = p.bool()
    harness.setting("output path", "default" if default_name else "given", "given")
    harness.code(
        "# Run from the root of a chemprop checkout.",
        "subprocess.run(['chemprop', 'convert', '-c', 'v1_to_v2', '-i', 'tests/data/example_model_v1_regression_mol.pt',"
        " '-o', 'converted.pt'], check=True)",
        "model = MPNN.load_from_checkpoint('converted.pt')",
        "print(pd.read_csv('tests/data/example_model_v1_regression_mol_prediction.csv').head())",
        imports=["import subprocess", "import pandas as pd", "from chemprop.models import MPNN"])
    if default_name:
        cwd = os.getcwd()
        os.chdir(WORK)
        try:
            run_convert(["-i", str(source)])
        finally:
            os.chdir(cwd)
        out = WORK / (source.stem + "_v2.pt")
        check(out.exists(), "chemprop convert without an output path does not write <input name>_v2.pt in the current "
              "folder, the name its help text gives", "default output name", out.name, sorted(f.name for f in WORK.iterdir()),
              priority=harness.MID)
    else:
        run_convert(["-c", "v1_to_v2", "-i", str(source), "-o", str(out)])
    model = MPNN.load_from_checkpoint(out, map_location="cpu")
    model.eval()
    table = pd.read_csv(TEST_DATA / "example_model_v1_regression_mol_prediction.csv")
    rows = sorted({p.int(0, len(table) - 1) for _ in range(p.int(1, 6))})
    smiles = [table.iloc[i, 0] for i in rows]
    bmg = BatchMolGraph([MOL_FEATURIZER(make_mol(s, False, False)) for s in smiles])
    with torch.no_grad():
        got = model(bmg).numpy().flatten()
    want = table.iloc[rows, 1].to_numpy(float)
    harness.note("molecules", smiles)
    check(np.allclose(got, want, atol=1e-3, rtol=1e-3), "chemprop's example chemprop 1 model, converted with chemprop "
          "convert, does not give the predictions stored with it", "example model predictions", want, got)
    out.unlink(missing_ok=True)


OLD_NAMES = {new: old for old, new in Unpickler.name_mappings.items() if old.endswith(("Metric", "Loss"))}
OLD_NAMES["BCELoss"] = "BCEMetric"


@contextlib.contextmanager
def saved_as_v2_0(classes):
    """Pickle the given metric classes under the module and names chemprop 2.0 used."""
    module = types.ModuleType("chemprop.nn.loss")
    kept = []
    try:
        for cls in classes:
            old = OLD_NAMES[cls.__name__]
            kept.append((cls, cls.__module__, cls.__name__, cls.__qualname__))
            setattr(module, old, cls)
            cls.__module__, cls.__name__, cls.__qualname__ = "chemprop.nn.loss", old, old
        sys.modules["chemprop.nn.loss"] = module
        yield
    finally:
        sys.modules.pop("chemprop.nn.loss", None)
        for cls, mod, name, qualname in kept:
            cls.__module__, cls.__name__, cls.__qualname__ = mod, name, qualname


def small_model(p, criterion=None, metrics=None, predictor_cls=None, n_tasks=1):
    d_v, d_e = MOL_FEATURIZER.shape
    mp = cnn.BondMessagePassing(d_v=d_v, d_e=d_e, d_h=p.pick([4, 8]), depth=p.int(1, 3))
    predictor_cls = predictor_cls or cnn.RegressionFFN
    kwargs = {"criterion": criterion} if criterion is not None else {}
    predictor = predictor_cls(n_tasks=n_tasks, input_dim=mp.output_dim, hidden_dim=p.pick([4, 8]),
                              n_layers=p.int(0, 2), **kwargs)
    torch.manual_seed(p.int(0, 3))
    for param in list(mp.parameters()) + list(predictor.parameters()):
        torch.nn.init.uniform_(param, -0.5, 0.5)
    return MPNN(mp, p.pick([cnn.MeanAggregation, cnn.SumAggregation, cnn.NormAggregation])(), predictor,
                metrics=metrics)


def mode_v2_0(p):
    kind = harness.setting("model", p.pick(["regression", "bounded", "classification", "spectral"]), "regression")
    if kind == "regression":
        criterion, pool, predictor = cmetrics.MSE(), [cmetrics.MAE, cmetrics.RMSE, cmetrics.MSE, cmetrics.R2Score], None
    elif kind == "bounded":
        criterion, predictor = cmetrics.BoundedMSE(), None
        pool = [cmetrics.BoundedMAE, cmetrics.BoundedRMSE, cmetrics.BoundedMSE]
    elif kind == "classification":
        criterion, predictor = None, cnn.BinaryClassificationFFN
        pool = [cmetrics.BinaryAUROC, cmetrics.BinaryAUPRC, cmetrics.BinaryAccuracy, cmetrics.BinaryF1Score,
                cmetrics.BCELoss]
    else:
        criterion, predictor = p.pick([cmetrics.SID, cmetrics.Wasserstein])(), cnn.SpectralFFN
        pool = [cmetrics.SID, cmetrics.Wasserstein]
    metrics = [cls() for cls in pool if p.bool()] or None
    n_tasks = p.int(2, 4) if kind == "spectral" else p.int(1, 2)
    model = small_model(p, criterion, metrics, predictor, n_tasks)
    model.eval()
    used = {type(m) for m in (metrics or [])} | ({type(criterion)} if criterion is not None else set())
    renamed = sorted((cls for cls in used if cls.__name__ in OLD_NAMES), key=lambda c: c.__name__)
    harness.note("classes saved under their chemprop 2.0 names", [OLD_NAMES[c.__name__] for c in renamed])
    old, new = WORK / f"v20-{os.getpid()}.pt", WORK / f"v21-{os.getpid()}.pt"
    with saved_as_v2_0(renamed):
        save_model(old, model)
    harness.code(
        "# old.pt is a model file written by chemprop 2.0, where the loss and metric classes lived in",
        "# chemprop.nn.loss under the names listed in the report.",
        "convert_model_file_v2_0_to_v2_1('old.pt', 'new.pt')",
        "model = MPNN.load_from_file('new.pt')",
        imports=["from chemprop.models import MPNN",
                 "from chemprop.utils.v2_0_to_v2_1 import convert_model_file_v2_0_to_v2_1"])
    if p.bool():
        harness.setting("converter", "command line", "function")
        run_convert(["-c", "v2_0_to_v2_1", "-i", str(old), "-o", str(new)])
    else:
        convert_model_file_v2_0_to_v2_1(old, new)
    loaded = MPNN.load_from_file(new, map_location="cpu")
    loaded.eval()
    names, bmg = graphs(p, p.int(1, 4))
    harness.note("molecules", names)
    with torch.no_grad():
        want, got = model(bmg).numpy(), loaded(bmg).numpy()
    check(np.array_equal(want, got), "A chemprop 2.0 model file converted to 2.1 predicts different values",
          "2.0 to 2.1 predictions", want, got)
    check(type(loaded.predictor.criterion) is type(model.predictor.criterion),
          "A chemprop 2.0 model file converted to 2.1 loads with a different loss function",
          "2.0 to 2.1 loss function", type(model.predictor.criterion).__name__,
          type(loaded.predictor.criterion).__name__)
    want_metrics = [type(m).__name__ for m in model.metrics]
    got_metrics = [type(m).__name__ for m in loaded.metrics]
    check(want_metrics == got_metrics, "A chemprop 2.0 model file converted to 2.1 loads with different metrics",
          "2.0 to 2.1 metrics", want_metrics, got_metrics, priority=harness.MID)
    old.unlink(missing_ok=True)
    new.unlink(missing_ok=True)


def mode_export(p):
    register_batch_mol_graph_pytree()
    register_batch_mol_graph_pytree()  # a second call must change nothing
    batch_norm = p.bool()
    model = small_model(p)
    if batch_norm:
        harness.setting("batch norm", True, False)
        model.bn = torch.nn.BatchNorm1d(model.message_passing.output_dim)
    model.eval()
    names, bmg = graphs(p, p.int(1, 4))
    harness.note("molecules", names)
    harness.code(
        "register_batch_mol_graph_pytree()",
        "leaves, spec = pytree.tree_flatten(bmg)  # bmg is a chemprop BatchMolGraph",
        "rebuilt = pytree.tree_unflatten(leaves, spec)",
        imports=["from torch.utils import _pytree as pytree",
                 "from chemprop.utils.export import register_batch_mol_graph_pytree"])
    leaves, spec = pytree.tree_flatten(bmg)
    check(len(leaves) == 5, "A batch of molecular graphs does not flatten to its five tensors", "flattened graph",
          5, len(leaves))
    rebuilt = pytree.tree_unflatten(leaves, spec)
    keyed, _ = pytree.tree_flatten_with_path(bmg)
    keys = [str(path[0]) for path, _ in keyed]
    for key, (_, leaf) in zip(["V", "E", "edge_index", "rev_edge_index", "batch"], keyed):
        check(torch.equal(leaf, getattr(rebuilt, key)), "A batch of molecular graphs rebuilt from its flattened "
              f"tensors has a different {key}", "rebuilt graph tensors", key, keys)
    handles = add_export_checks(model)
    check(len(handles) == (1 if batch_norm else 0), "add_export_checks does not add one check per batch norm layer",
          "export checks", 1 if batch_norm else 0, len(handles), priority=harness.LOW)
    with torch.no_grad():
        want, got = model(bmg).numpy(), model(rebuilt).numpy()
    for handle in handles:
        handle.remove()
    check(np.array_equal(want, got), "A model predicts different values for a batch of molecular graphs rebuilt from "
          "its flattened tensors", "rebuilt graph predictions", want, got)


MODES = {"v1": mode_v1, "example": mode_example, "v2.0": mode_v2_0, "export": mode_export}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(["v1", "v1", "v1", "v1", "v1", "example", "v2.0", "v2.0", "export"])
    harness.note("mode", mode)
    MODES[mode](p)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(9))
