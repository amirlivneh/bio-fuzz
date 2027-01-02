#!/usr/bin/env python3
"""Fuzz chemprop as a Python library, the way its Python tutorials use it.

The other targets drive chemprop through its commands or test one component in depth. A user who
writes Python builds the pieces by hand, reads their properties and gets their documented errors.
This target covers that surface.

- ``datasets``: molecule, reaction and multicomponent datasets, their properties, the data loader
  and its samplers, and the split functions.
- ``models``: a model built from fuzzed parts, trained with a Lightning trainer without an epoch
  limit, tested, saved and loaded; multicomponent message passing; rebuilding a part from its
  ``hparams``.
- ``pieces``: featurizers, helper functions, calibrator settings and the argument helpers of the
  command line.
- ``commands``: default output names of ``chemprop predict`` and ``chemprop fingerprint``, and
  file types that the commands document as unsupported.

1. A property returns what the object was built from (weights, targets, SMILES, sizes).
2. Splits partition the data; a seeded loader gives the same order twice; a class-balanced loader
   serves as many positives as negatives.
3. ``trainer.test`` and ``trainer.validate`` give the same metric values on the same data, and
   all of them are finite. A saved model predicts the same after loading.
4. A part rebuilt from its ``hparams`` is the same part.
5. A documented misuse raises the documented error, not another one.
"""

import contextlib
import logging
import shutil
import tempfile
import warnings
from argparse import ArgumentError, ArgumentParser, Namespace
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    from chemprop.uncertainty.estimator import UncertaintyEstimatorRegistry
    import numpy as np
    import pandas as pd
    import torch
    from lightning import pytorch as pl
    from rdkit import Chem

    import chemprop
    from chemprop import data, featurizers, models, nn
    from chemprop.cli.main import construct_parser
    from chemprop.cli.utils import LookupAction, pop_attr
    from chemprop.cli.utils.parsing import get_column_names, make_datapoints
    from chemprop.data.samplers import ClassBalanceSampler, SeededSampler
    from chemprop.exceptions import InvalidShapeError
    from chemprop.featurizers.atom import get_multi_hot_atom_featurizer
    from chemprop.featurizers.bond import MultiHotBondFeaturizer, RIGRBondFeaturizer
    from chemprop.featurizers.molgraph import CuikmolmakerCGRFeaturizer
    from chemprop.featurizers.molgraph.cache import MolGraphCache, MolGraphCacheOnTheFly
    from chemprop.nn.hparams import from_hparams
    from chemprop.nn.metrics import MSE, NLogProbEnrichment
    from chemprop.nn.transforms import ScaleTransform
    from chemprop.nn.utils import Activation, get_activation_function
    from chemprop.uncertainty.calibrator import UncertaintyCalibratorRegistry
    from chemprop.utils import make_mol
    from chemprop.utils.registry import ClassRegistry, Factory
    from chemprop.utils.utils import EnumMapping, get_memory_usage, parallel_execute, pretty_shape

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

TESTS = harness.upstream("tests", "data") or Path(chemprop.__path__[0]).resolve().parent / "tests" / "data"
WORK = Path(tempfile.mkdtemp(prefix="fuzz_python_api_"))
SMILES = ["C", "CC", "CCO", "c1ccccc1", "CC(=O)O", "C[C@H](N)C(=O)O", "C#N", "[Na+].[Cl-]", "C1CC1", "CCN(CC)CC", "O=C=O", "c1ccncc1",
          "CC(C)C", "OCCO", "FC(F)F", "C/C=C/C"]
RXNS = ["[CH3:1][OH:2]>>[CH2:1]=[O:2]", "[C:1][C:2]>>[C:1]=[C:2]", "[CH3:1][Cl:2].[OH2:3]>>[CH3:1][OH:3].[ClH:2]", "[C:1]=[O:2]>[Pt]>[C:1][O:2]",
        "[N:1]#[C:2]>>[N:1]=[C:2]", "[CH4:1]>>[CH4:1]"]
IMPORTS = ["import numpy as np", "import torch", "from chemprop import data, featurizers, models, nn"]


def check(cond, summary, name, expected=None, got=None, why="A user's script reads this value and works with it."):
    harness.check(cond, summary, check=name, expected=expected, got=got, why=why)


def refuses(what, name, errors, call, wrong_errors=(Exception,)):
    """``call`` must raise one of ``errors``, the documented way to say no."""
    try:
        got = call()
    except errors as exc:
        harness.feature("refused", name)
        return exc
    except harness.WrongResult:
        raise
    except wrong_errors as exc:
        check(False, f"{what} fails with {type(exc).__name__} instead of the documented error", name,
              expected=" or ".join(e.__name__ for e in errors), got=f"{type(exc).__name__}: {exc}",
              why="A script that catches the documented error does not catch this one.")
    else:
        check(False, f"{what} is accepted although chemprop documents it as an error", name,
              expected=" or ".join(e.__name__ for e in errors), got=repr(got)[:200],
              why="The mistake goes unnoticed and the result is built from wrong input.")


def picks(p, pool, lo, hi):
    return [pool[p.int(0, len(pool) - 1)] for _ in range(p.int(lo, hi))]


def trainer(**kw):
    return pl.Trainer(logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                      accelerator="cpu", devices=1, **kw)


# --------------------------------------------------------------------------- datasets


def mode_datasets(p):
    smis = picks(p, SMILES, 2, 7)
    n = len(smis)
    weights = [1.0 + 0.25 * p.int(0, 8) for _ in smis]
    Y = np.array([[0.5 * i - 1.0, float(i % 2)] for i in range(n)], dtype=float)
    d_x = p.int(0, 3)
    X = None if d_x == 0 else np.arange(n * d_x, dtype=float).reshape(n, d_x) / 7.0
    harness.note("SMILES", smis)
    harness.note("weights", weights)
    harness.code(f"smis, weights = {smis!r}, {weights!r}",
                 "points = [data.MoleculeDatapoint.from_smi(s, y=np.array([0.5 * i - 1.0, i % 2.0]), weight=w) for i, (s, w) in enumerate(zip(smis, weights))]",
                 "dataset = data.MoleculeDataset(points)", imports=IMPORTS)
    points = [data.MoleculeDatapoint.from_smi(s, y=Y[i].copy(), weight=weights[i], x_d=None if X is None else X[i].copy())
              for i, s in enumerate(smis)]
    ds = data.MoleculeDataset(points)
    check(np.allclose(ds.weights, weights), "MoleculeDataset.weights is not the weights of its datapoints", "dataset weights", weights, ds.weights)
    check(ds.t == 2, "MoleculeDataset.t is not the number of targets", "dataset target count", 2, ds.t)
    want = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in smis]
    check(ds.smiles == want, "MoleculeDataset.smiles is not the SMILES of its molecules", "dataset smiles", want, ds.smiles)
    check(ds.names == smis, "MoleculeDataset.names is not the SMILES the datapoints were made from", "dataset names", smis, ds.names)
    refuses("normalize_inputs with an unknown key", "unknown feature key", (ValueError,), lambda: ds.normalize_inputs("no_such_key"))
    refuses("MoleculeDataset(None)", "dataset without data", (ValueError,), lambda: data.MoleculeDataset(None))
    refuses("Descriptors of another length than the dataset", "descriptor length", (ValueError,),
            lambda: setattr(ds, "X_d", np.zeros((n + 1, 2))))

    # scaling and reset
    scaler = ds.normalize_targets()
    check(np.allclose(scaler.inverse_transform(ds.Y), Y, atol=1e-6, equal_nan=True), "Unscaling the scaled targets does not give the targets back",
          "target scaling round trip", Y, scaler.inverse_transform(ds.Y), why="Predictions are unscaled with this scaler.")
    ds.reset()
    check(np.allclose(ds.Y, Y, equal_nan=True), "MoleculeDataset.reset() does not restore the targets", "dataset reset", Y, ds.Y)

    # caches
    feat = featurizers.SimpleMoleculeMolGraphFeaturizer()
    mols = [d.mol for d in points]
    for cache in (MolGraphCache(mols, [None] * n, [None] * n, feat), MolGraphCacheOnTheFly(mols, [None] * n, [None] * n, feat)):
        k = p.int(0, n - 1)
        check(len(cache) == n and np.array_equal(cache[k].V, feat(mols[k]).V), f"{type(cache).__name__} does not hold one graph per molecule",
              "graph cache", n, len(cache))

    # loader: a last batch of one is dropped by default, and a seed fixes the order
    batch = p.int(1, 4)
    loader = data.build_dataloader(ds, batch_size=batch, shuffle=False)
    served = sum(len(b.Y) for b in loader)
    want_served = n - 1 if n % batch == 1 else n
    harness.note("batch size", batch)
    check(served == want_served, "The data loader serves another number of molecules than documented", "loader drops only a last batch of one",
          want_served, served, why="chemprop documents that it drops a last batch of size 1, and nothing else.")
    seed = p.int(0, 5)
    orders = []
    for _ in range(2):
        seeded = data.build_dataloader(ds, batch_size=64, seed=seed, shuffle=True, drop_last=False)
        orders.append(torch.cat([b.w for b in seeded]).flatten().tolist())
    check(orders[0] == orders[1] and sorted(orders[0]) == sorted(weights), "Two data loaders with the same seed serve the molecules in different orders",
          "seeded loader order", orders[0], orders[1], why="The seed is how a user makes training reproducible.")
    refuses("SeededSampler without a seed", "sampler without seed", (ValueError,), lambda: SeededSampler(n, None))
    labels = np.array([[float(p.bool())] for _ in range(n)])
    sampler = ClassBalanceSampler(labels, seed, shuffle=p.bool())
    idx = [int(i) for i in sampler]
    positives = int(labels[idx].sum()) if idx else 0
    check(len(idx) == len(sampler) and positives * 2 == len(idx) and len(set(idx)) == len(idx),
          "The class-balanced sampler does not serve as many positive as negative molecules", "class balance", "half positive",
          (positives, len(idx)), why="Class balance is the purpose of this sampler.")

    # reactions
    rxns = picks(p, RXNS, 2, 5)
    harness.note("reactions", rxns)
    rpoints = [data.ReactionDatapoint.from_smi(r, y=np.array([float(i)]), keep_h=p.bool()) for i, r in enumerate(rxns)]
    rds = data.ReactionDataset(rpoints)
    k = p.int(0, len(rxns) - 1)
    before = rds[k].mg
    rds.cache = True
    check(rds.cache is True and np.array_equal(rds[k].mg.V, before.V) and np.array_equal(rds[k].mg.E, before.E),
          "A cached ReactionDataset serves another graph than the uncached one", "reaction dataset cache", before.V.shape, rds[k].mg.V.shape,
          why="The cache only saves time; the model must see the same graph.")
    want = [(Chem.MolToSmiles(d.rct), Chem.MolToSmiles(d.pdt)) for d in rpoints]
    check(rds.smiles == want, "ReactionDataset.smiles is not the reactants and products of its reactions", "reaction dataset smiles", want, rds.smiles)
    refuses("ReactionDataset(None)", "reaction dataset without data", (ValueError,), lambda: data.ReactionDataset(None))
    refuses("A reaction without reactants", "reaction without reactant", (ValueError,), lambda: data.ReactionDatapoint(None, rpoints[0].pdt))
    refuses("A reaction without products", "reaction without product", (ValueError,), lambda: data.ReactionDatapoint(rpoints[0].rct, None))

    # two components
    second = data.MoleculeDataset([data.MoleculeDatapoint.from_smi(s[::1], y=Y[i].copy()) for i, s in enumerate(reversed(smis))])
    multi = data.MulticomponentDataset([ds, second])
    check(multi.smiles == list(zip(ds.smiles, second.smiles)) and len(multi.mols) == n and len(multi.mols[0]) == 2,
          "MulticomponentDataset.smiles does not pair the SMILES of its components", "multicomponent smiles", list(zip(ds.smiles, second.smiles)), multi.smiles)
    multi.normalize_targets()
    check(np.allclose(multi.Y, ds.Y, equal_nan=True), "MulticomponentDataset.Y is not the targets of its first component", "multicomponent targets", ds.Y, multi.Y)
    multi.reset()
    check(np.allclose(ds.Y, Y, equal_nan=True), "MulticomponentDataset.reset() does not restore the targets", "multicomponent reset", Y, ds.Y)
    refuses("Components of different lengths", "component lengths", (ValueError,),
            lambda: data.MulticomponentDataset([ds, data.MoleculeDataset(second.data[:-1])]))

    # splits
    sizes = p.pick([(0.8, 0.1, 0.1), (0.5, 0.25, 0.25), (0.6, 0.0, 0.4), (0.4, 0.3, 0.3)])
    replicates = p.int(1, 3)
    count = n + 8
    harness.note("split", dict(sizes=sizes, replicates=replicates, n=count))
    train, val, test = data.make_split_indices(list(range(count)), "random", sizes, seed=seed, num_replicates=replicates)
    for r in range(replicates):
        parts = list(train[r]) + list(val[r]) + list(test[r])
        check(sorted(parts) == list(range(count)), "A random split loses or repeats datapoints", "split is a partition", count, sorted(parts),
              why="A datapoint in two parts leaks test data into training; a lost one is silently not used.")
        check((len(val[r]) == 0) == (sizes[1] == 0), "A split with validation size 0 has validation data, or the reverse", "split validation size",
              sizes, (len(train[r]), len(val[r]), len(test[r])))
    refuses("make_split_indices with num_folds", "num_folds removed", (RuntimeError,), lambda: data.make_split_indices(list(range(count)), num_folds=3))
    refuses("make_split_indices with two sizes", "split sizes", (ValueError,), lambda: data.make_split_indices(list(range(count)), sizes=(0.8, 0.2)))
    more = points + points
    tr, va, te = data.split_data_by_indices(more[:min(len(more), 8)], [[0, 1]], None, [[1], [0]])
    check(va is None and tr[0][0] is more[0] and tr[0][1] is more[1] and te[1][0] is more[0],
          "split_data_by_indices does not return the datapoints at the given positions", "split by indices")
    both = data.split_data_by_indices([points, list(reversed(points))], [[0]], None, None)[0]
    check(both[0][0][0] is points[0] and both[0][1][0] is points[-1], "split_data_by_indices mixes up the components of multicomponent data",
          "split by indices, two components")


# --------------------------------------------------------------------------- models

PREDICTORS = {
    "regression": (nn.RegressionFFN, {}, 1), "regression-mve": (nn.MveFFN, {}, 2), "regression-evidential": (nn.EvidentialFFN, {}, 4),
    "classification": (nn.BinaryClassificationFFN, {}, 1), "classification-dirichlet": (nn.BinaryDirichletFFN, {}, 2),
    "multiclass": (nn.MulticlassClassificationFFN, {"n_classes": 3}, 3), "multiclass-dirichlet": (nn.MulticlassDirichletFFN, {"n_classes": 3}, 3),
}


def _targets(kind, n, tasks):
    if kind.startswith("regression"):
        return np.array([[0.3 * i - 0.5 * t for t in range(tasks)] for i in range(n)], dtype=float)
    if kind.startswith("multiclass"):
        return np.array([[(i + t) % 3 for t in range(tasks)] for i in range(n)], dtype=float)
    return np.array([[(i + t) % 2 for t in range(tasks)] for i in range(n)], dtype=float)


def mode_models(p):
    kind = p.pick(list(PREDICTORS))
    cls, extra, per_task = PREDICTORS[kind]
    tasks = p.int(1, 3)
    d_h = p.pick([8, 12])
    activation = p.pick(["relu", "selu", torch.nn.SELU(), "elu", "tanh", "leakyrelu", "prelu", Activation.RELU, torch.nn.GELU()])
    mp_cls = p.pick([nn.BondMessagePassing, nn.AtomMessagePassing])
    agg_name = p.pick(["mean", "sum", "norm"])
    d_vd = p.pick([0, 0, 2])
    smis = picks(p, SMILES, 4, 8)
    n = len(smis)
    harness.note("model", dict(predictor=kind, tasks=tasks, hidden=d_h, activation=str(activation), message_passing=mp_cls.__name__,
                               aggregation=agg_name, atom_descriptors=d_vd))
    harness.note("SMILES", smis)
    harness.code(f"mp = nn.{mp_cls.__name__}(d_h={d_h}, depth=2, activation={activation!r}, d_vd={d_vd or None})",
                 f"model = models.MPNN(mp, nn.agg.AggregationRegistry[{agg_name!r}](), nn.{cls.__name__}(n_tasks={tasks}, input_dim=mp.output_dim, hidden_dim=8, **{extra!r}))",
                 imports=IMPORTS)
    torch.manual_seed(p.int(0, 3))
    act = get_activation_function(activation)
    check(isinstance(act, torch.nn.Module), "get_activation_function does not return a module", "activation module", "nn.Module", type(act).__name__)
    mp = mp_cls(d_h=d_h, depth=2, activation=activation, d_vd=d_vd or None)
    d_in = mp.output_dim  # the hidden size plus the atom descriptors
    check(d_in == d_h + d_vd, "The message passing block reports another output size than hidden size plus atom descriptors", "encoder output size",
          d_h + d_vd, d_in, why="The predictor's input size is built from this number.")
    predictor = cls(n_tasks=tasks, input_dim=d_in, hidden_dim=8, **extra)
    metrics = [predictor._T_default_metric()] if p.bool() else None
    model = models.MPNN(mp, nn.agg.AggregationRegistry[agg_name](), predictor, metrics=metrics, warmup_epochs=1)
    check(model.n_tasks == tasks and predictor.n_tasks == tasks, "MPNN.n_tasks is not the number of tasks of its predictor", "model task count", tasks, model.n_tasks)
    check(model.output_dim == tasks * per_task == predictor.output_dim and predictor.ffn.output_dim == model.output_dim,
          "MPNN.output_dim is not tasks times values per task", "model output size", tasks * per_task, model.output_dim)
    check(model.n_targets == predictor.n_targets and predictor.input_dim == d_in == predictor.ffn.input_dim,
          "The predictor reports another input size than it was built with", "predictor input size", d_in, predictor.input_dim)

    # a part rebuilt from its hparams is the same part
    again = from_hparams(mp.hparams)
    again.load_state_dict(mp.state_dict())
    check(type(again) is type(mp) and again.hparams.keys() == mp.hparams.keys(), "A message passing block rebuilt from its hparams is another block",
          "rebuild from hparams", type(mp).__name__, type(again).__name__, why="chemprop saves and loads models through these hparams.")

    Y = _targets(kind, n, tasks)
    V_ds = [None if not d_vd else np.full((make_mol(s, False, False).GetNumAtoms(), d_vd), 0.1 * (i + 1)) for i, s in enumerate(smis)]
    points = [data.MoleculeDatapoint.from_smi(s, y=Y[i], V_d=V_ds[i]) for i, s in enumerate(smis)]
    ds = data.MoleculeDataset(points)
    loader = data.build_dataloader(ds, batch_size=64, shuffle=False, drop_last=False)
    batch = next(iter(loader))
    model.eval()
    with torch.no_grad():
        out = model(batch.bmg, batch.V_d)
    check(out.shape[:2] == (n, tasks) and bool(torch.isfinite(out).all()), "The model does not give one finite prediction per molecule and task",
          "model prediction shape", (n, tasks), tuple(out.shape), why="Every later step reads predictions by molecule and task.")
    wrong = torch.zeros((batch.bmg.V.shape[0], d_vd + 1))
    error = refuses("Atom descriptors of another width than the model was built for", "descriptor width", (InvalidShapeError,),
                    lambda: model(batch.bmg, wrong), wrong_errors=(Exception,)) if d_vd else None
    if error is not None:
        check(pretty_shape(wrong.shape) in str(error), "The shape error does not name the shape it got", "shape error text", pretty_shape(wrong.shape),
              str(error))

    # training without an epoch limit, then validate and test on the same data
    model.train()
    t = trainer(max_epochs=-1, max_steps=2)
    t.fit(model, loader, loader)
    val = t.validate(model, loader, verbose=False)[0]
    test = t.test(model, loader, verbose=False)[0]
    harness.note("validation metrics", val)
    harness.note("test metrics", test)
    # a ranking or correlation metric has no value when every target or prediction is the same; an error metric always has one
    check(bool(test) and (not kind.startswith("regression") or all(np.isfinite(v) for v in test.values())),
          "trainer.test gives no metric, or an error metric that is not finite", "test metrics finite", got=test,
          why="The test metric is the number a user reports for the model.")
    for name, value in test.items():
        twin = val.get(name.replace("test/", "val/"))
        check(twin is not None and np.isclose(twin, value, rtol=1e-4, atol=1e-6, equal_nan=True), f"{name} differs from the same metric of trainer.validate on the same data",
              "test metric equals validation metric", twin, value, why="Both run the same model on the same data with the same metric.")

    # save and load
    path = WORK / "model.pt"
    models.save_model(path, model)
    loaded = models.MPNN.load_from_file(path)
    model.eval()
    loaded.eval()
    with torch.no_grad():
        a, b = model(batch.bmg, batch.V_d), loaded(batch.bmg, batch.V_d)
    check(bool(torch.allclose(a, b, atol=1e-6)), "A saved model predicts other values after loading", "save and load", a[:2], b[:2],
          why="The loaded model is the one a user predicts with.")
    broken = WORK / "broken.pt"
    torch.save({"state_dict": model.state_dict()}, broken)
    for loader_cls in (models.MPNN, models.MulticomponentMPNN, models.MolAtomBondMPNN):
        refuses(f"{loader_cls.__name__}.load_from_file on a file without hyperparameters", "model file without hyperparameters", (KeyError,),
                lambda c=loader_cls: c.load_from_file(broken))

    # several components
    blocks = [mp_cls(d_h=d_h, depth=2) for _ in range(p.int(1, 3))]
    shared = len(blocks) == 1 and p.bool()
    mcmp = nn.MulticomponentMessagePassing(blocks, len(blocks) + shared, shared=shared)
    check(len(mcmp) == mcmp.n_components and mcmp.output_dim == d_h * mcmp.n_components, "MulticomponentMessagePassing reports another size than its components",
          "multicomponent size", (mcmp.n_components, d_h * mcmp.n_components), (len(mcmp), mcmp.output_dim))
    refuses("MulticomponentMessagePassing without blocks", "no blocks", (ValueError,), lambda: nn.MulticomponentMessagePassing([], 2))
    refuses("Shared message passing without a component count", "shared without count", (ValueError,),
            lambda: nn.MulticomponentMessagePassing(blocks[:1], None, shared=True))

    # atom and bond level models
    mab = nn.MABBondMessagePassing(d_h=d_h, depth=2)
    refuses("MolAtomBondMPNN without a predictor", "no predictor", (ValueError,), lambda: models.MolAtomBondMPNN(mab))
    refuses("MolAtomBondMPNN with a molecule predictor and no aggregation", "no aggregation", (ValueError,),
            lambda: models.MolAtomBondMPNN(mab, mol_predictor=nn.RegressionFFN(input_dim=d_h)))
    atom_tasks = p.int(1, 3)
    mab_model = models.MolAtomBondMPNN(mab, atom_predictor=cls(n_tasks=atom_tasks, input_dim=d_h, hidden_dim=8, **extra),
                                       bond_predictor=nn.RegressionFFN(n_tasks=2, input_dim=d_h, hidden_dim=8) if p.bool() else None)
    has_bond = mab_model.bond_predictor is not None
    want = ((None, atom_tasks * per_task, 2 if has_bond else None), (None, atom_tasks, 2 if has_bond else None))
    got = (mab_model.output_dimss, mab_model.n_taskss)
    check(got == want and mab_model.n_targetss[0] is None, "MolAtomBondMPNN reports other output sizes than its predictors", "atom and bond model sizes", want, got)

    if "dirichlet" in kind:
        return  # these estimators fail for every atom and bond model: the mab_cli target reports it
    # the uncertainty of an atom and bond model comes from the same outputs as its predictions
    name = {"regression": "none", "regression-mve": "mve", "regression-evidential": p.pick(["evidential-total", "evidential-epistemic", "evidential-aleatoric"]),
            "multiclass": "classification"}.get(kind, kind)
    full = [models.MolAtomBondMPNN(nn.MABBondMessagePassing(d_h=d_h, depth=2), nn.MeanAggregation() if p.bool() else None,
                                   mol_predictor=None, atom_predictor=cls(n_tasks=atom_tasks, input_dim=d_h, hidden_dim=8, **extra),
                                   bond_predictor=cls(n_tasks=1, input_dim=2 * d_h, hidden_dim=8, **extra)).eval() for _ in range(p.int(1, 2))]
    mab_ds = data.MolAtomBondDataset([data.MolAtomBondDatapoint.from_smi(s) for s in smis])
    mab_loader = data.build_dataloader(mab_ds, batch_size=64, shuffle=False, drop_last=False)
    with torch.no_grad():
        direct = [[torch.cat(part) for part in list(zip(*[m(b.bmg, b.V_d, b.E_d, b.X_d)[1:] for b in mab_loader]))] for m in full]
    (_, *found), (_, *doubt) = UncertaintyEstimatorRegistry[name]()(mab_loader, full, trainer())
    for where, values, spread, index in zip(("atom", "bond"), found, doubt, (0, 1)):
        raw = torch.stack([d[index] for d in direct])
        check(values.shape[1] == raw.shape[1] and bool(torch.isfinite(values).all()), f"The uncertainty estimator gives another number of {where}s than the model", f"uncertainty of {where}s: size", raw.shape[1], tuple(values.shape))
        if kind in ("regression", "multiclass", "classification"):
            check(bool(torch.allclose(values.reshape(raw.shape), raw, atol=1e-5)), f"The uncertainty estimator gives other predictions for the {where}s than the model", f"uncertainty of {where}s: predictions", raw, values)


# --------------------------------------------------------------------------- pieces


class _Colors(EnumMapping):
    RED = "red"
    BLUE = "blue"


def mode_pieces(p):
    smi = p.pick(SMILES)
    mol = make_mol(smi, False, False)
    harness.note("SMILES", smi)
    # molecule featurizers: the length they report is the length they give
    for name, cls in featurizers.MoleculeFeaturizerRegistry.items():
        if name.startswith("v1_rdkit") or name == "rdkit_2d":
            if p.int(0, 3):
                continue  # slow: about 200 descriptors
        f = cls()
        x = f(mol)
        check(len(f) == len(x), f"The molecule featurizer {name} reports another length than it returns", "molecule featurizer length", len(f), len(x),
              why="A model's input size is built from this length.")
    radius = p.int(-2, 3)
    if radius < 0:
        refuses("A Morgan fingerprint with a negative radius", "negative radius", (ValueError,), lambda: featurizers.MorganBinaryFeaturizer(radius=radius))
    # atom and bond featurizers: no atom gives zeros, no bond gives the null bit
    mode = p.pick(["V1", "V2", "ORGANIC", "RIGR"])
    af = get_multi_hot_atom_featurizer(mode)
    bf = RIGRBondFeaturizer() if mode == "RIGR" else MultiHotBondFeaturizer()
    check(not af(None).any() and not af.num_only(None).any() and len(af(None)) == len(af), "An atom featurizer gives features for no atom", "features of no atom")
    null = bf(None)
    check(null[0] == 1 and null.sum() == 1, "A bond featurizer does not mark a missing bond as null", "features of no bond", "only the null bit", null)
    idx, size = bf.one_hot_index(p.int(0, 5), [1, 3, 5])
    check(size == 4 and 0 <= idx <= 3, "one_hot_index is out of range", "one hot index", "0..3 of 4", (idx, size))
    refuses("An unknown atom feature mode", "atom feature mode", (KeyError, ValueError), lambda: get_multi_hot_atom_featurizer("NO_SUCH_MODE"))
    refuses("cuik-molmaker with an unknown atom feature mode", "cuik atom feature mode", (ValueError,),
            lambda: featurizers.CuikmolmakerMolGraphFeaturizer("NO_SUCH_MODE"))
    refuses("cuik-molmaker reactions with an unknown atom feature mode", "cuik reaction atom feature mode", (ValueError,),
            lambda: CuikmolmakerCGRFeaturizer("NO_SUCH_MODE"))
    # extra features of the wrong length
    graph = featurizers.SimpleMoleculeMolGraphFeaturizer(extra_atom_fdim=1, extra_bond_fdim=1)
    refuses("Extra atom features for another number of atoms", "extra atom feature rows", (ValueError,),
            lambda: graph(mol, np.zeros((mol.GetNumAtoms() + 1, 1)), np.zeros((mol.GetNumBonds(), 1))))
    refuses("Extra bond features for another number of bonds", "extra bond feature rows", (ValueError,),
            lambda: graph(mol, np.zeros((mol.GetNumAtoms(), 1)), np.zeros((mol.GetNumBonds() + 1, 1))))
    # reactions ignore extra features, with a warning
    rxn = p.pick(RXNS)
    rct, pdt = (make_mol(s, True, False) for s in rxn.replace(">[Pt]>", ">>").split(">>"))
    cgr = featurizers.CondensedGraphOfReactionFeaturizer()
    plain, extra = cgr((rct, pdt)), cgr((rct, pdt), np.zeros((1, 1)), np.zeros((1, 1)))
    check(np.array_equal(plain.V, extra.V) and np.array_equal(plain.E, extra.E), "Extra features change a reaction graph although reactions do not support them",
          "reaction graph ignores extras")

    # helpers
    check(list(_Colors.values()) == ["red", "blue"] and dict(_Colors.items()) == {"RED": "red", "BLUE": "blue"} and _Colors.get("red") is _Colors.RED,
          "EnumMapping does not list its values and items", "enum mapping", ["red", "blue"], list(_Colors.values()))
    shape = tuple(p.int(0, 9) for _ in range(p.int(1, 3)))
    check(pretty_shape(shape) == " x ".join(str(s) for s in shape), "pretty_shape does not join the sizes", "pretty shape", shape, pretty_shape(shape))
    usage = get_memory_usage()
    check(usage.startswith("Memory usage: ") and usage.endswith(" MB") and float(usage.split()[2]) > 0, "get_memory_usage does not report megabytes",
          "memory usage text", "Memory usage: N MB", usage)
    values = [p.int(0, 9) for _ in range(p.int(1, 4))]
    got = parallel_execute(lambda x=0, scale=1: x * scale, func_kwargs=[{"x": v, "scale": 3} for v in values])
    check(got == [3 * v for v in values], "parallel_execute with keyword arguments only gives other results than direct calls", "parallel execute", [3 * v for v in values], got)
    got = parallel_execute(lambda x: x + 1, [(v,) for v in values])
    check(got == [v + 1 for v in values], "parallel_execute gives other results than direct calls", "parallel execute", [v + 1 for v in values], got)
    registry = ClassRegistry()

    @registry.register()
    class Plain:
        def __init__(self, a=1):
            self.a = a

    check(registry == {"plain": Plain} and Plain.alias == "plain", "A class registered without a name is not listed under its lower-case class name",
          "registry default name", {"plain": Plain}, dict(registry))
    built = Factory.build(Plain, a=5, unused=7)
    check(built.a == 5, "Factory.build does not pass the arguments the class accepts", "factory build", 5, built.a)
    refuses("Factory.build with an object that is not a class", "factory needs a class", (TypeError,), lambda: Factory.build(built))
    refuses("ScaleTransform with a mean and a scale of different lengths", "scale transform shapes", (ValueError,), lambda: ScaleTransform([0.0, 1.0], [1.0]))
    loss = NLogProbEnrichment(n1=10, n2=20, method="score")
    check("n1=10" in loss.extra_repr() and "'score'" in loss.extra_repr(), "The enrichment loss does not show its settings", "loss text", "n1=10, method='score'",
          loss.extra_repr())
    ones = torch.ones(2)
    refuses("The enrichment statistic with an unknown method", "enrichment method", (ValueError,),
            lambda: NLogProbEnrichment.get_zstats(ones, ones, ones, 1, 1, "no_such_method"))
    check(isinstance(MSE().extra_repr(), str), "A metric has no text form", "metric text")

    # calibrator settings outside their documented range
    bad = p.pick([-0.5, 1.5, 2.0])
    for name in ("zelikman-interval", "conformal-regression", "conformal-multilabel", "conformal-multiclass", "conformal-adaptive"):
        refuses(f"The {name} calibrator with a level outside 0..1", "calibrator level", (ValueError,), lambda n=name: UncertaintyCalibratorRegistry[n](bad))
    two = torch.tensor([[0.2], [0.7], [0.4], [0.9]])
    not_binary = torch.tensor([[0.0], [2.0], [1.0], [1.0]])
    mask = torch.ones_like(two, dtype=torch.bool)
    refuses("Platt scaling with a target that is not 0 or 1", "platt targets", (ValueError,), lambda: UncertaintyCalibratorRegistry["platt"]().fit(two, not_binary, mask))
    refuses("Isotonic calibration with a target that is not 0 or 1", "isotonic targets", (ValueError,),
            lambda: UncertaintyCalibratorRegistry["isotonic"]().fit(two, not_binary, mask))
    refuses("Multilabel conformal calibration with one task", "multilabel task count", (ValueError,),
            lambda: UncertaintyCalibratorRegistry["conformal-multilabel"](0.1).fit(two, (not_binary > 0).float(), mask))

    # argument helpers of the command line
    space = Namespace(a=1)
    check(pop_attr(space, "a", 9) == 1 and not hasattr(space, "a") and pop_attr(space, "a", 9) == 9, "pop_attr with a default does not behave like dict.pop",
          "pop_attr default", (1, 9))
    refuses("pop_attr with two defaults", "pop_attr arguments", (TypeError,), lambda: pop_attr(space, "a", 1, 2))
    refuses("pop_attr of a missing attribute without a default", "pop_attr missing", (AttributeError,), lambda: pop_attr(space, "a"))
    choices = {"x": 1, "y": 2}
    parser = ArgumentParser(exit_on_error=False)
    parser.add_argument("--pick", action=LookupAction(choices), default="x")
    check(parser.parse_args(["--pick", "y"]).pick == "y" and parser.parse_args([]).pick == "x", "LookupAction does not store the chosen key", "lookup action")
    refuses("LookupAction with a default that is not a choice", "lookup default", (ValueError,),
            lambda: ArgumentParser().add_argument("--pick", action=LookupAction(choices), default="z"))
    table = WORK / "columns.csv"
    names = ["smiles", "t1", "t2", "w", "skip"][: p.int(2, 5)]
    pd.DataFrame({c: ["C", "CC"] if c == "smiles" else [1.0, 2.0] for c in names}).to_csv(table, index=False)
    ignore = ["skip"] if "skip" in names and p.bool() else None
    weight = "w" if "w" in names and p.bool() else None
    given = p.pick([None, ["smiles"]])
    inputs, targets = get_column_names(table, given, None, None, ignore, None, weight)
    want = [c for c in names[1:] if c not in (ignore or []) and c != weight]
    harness.note("columns", dict(file=names, smiles_columns=given, ignore=ignore, weight=weight))
    check(inputs == ["smiles"] and targets == want, "get_column_names does not treat every other column as a target", "default target columns",
          (["smiles"], want), (inputs, targets), why="These names are the header of the prediction file.")
    inputs, targets = get_column_names(table, None, None, None, None, None, None, no_header_row=True)
    check(inputs == ["SMILES"] and targets == [f"pred_{i}" for i in range(len(names) - 1)], "get_column_names without a header row does not number the predictions",
          "column names without header", len(names) - 1, targets)
    rest = dict(Y=np.zeros((2, 1)), weights=None, lt_mask=None, gt_mask=None, X_d=None, V_fss=None, E_fss=None, V_dss=None,
                molecule_featurizers=None, keep_h=False, add_h=False, ignore_stereo=False, reorder_atoms=False, use_cuikmolmaker_featurization=False)
    refuses("make_datapoints without molecules and reactions", "no inputs", (ValueError,), lambda: make_datapoints(None, None, **rest))
    refuses("make_datapoints with molecule and reaction columns of different lengths", "input lengths", (ValueError,),
            lambda: make_datapoints([["C", "CC"]], [[RXNS[0]]], **rest))


# --------------------------------------------------------------------------- commands


def run_cli(argv):
    args = construct_parser().parse_args(argv)
    for attr in ("logfile", "v", "q", "mode"):
        pop_attr(args, attr)
    func = pop_attr(args, "func")
    with tempfile.TemporaryFile("w+") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        func(args)


def shown(argv):
    return "chemprop " + " ".join(str(a).replace(str(TESTS), "tests/data").replace(str(WORK), "out") for a in argv)


def mode_commands(p):
    folder = WORK / "commands"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    rows = p.int(1, 6)
    source = pd.read_csv(TESTS / "regression" / "mol" / "mol.csv").iloc[: rows]
    name = p.pick(["mols.csv", "my.data.csv"])
    source.to_csv(folder / name, index=False)
    model = TESTS / "example_model_v2_regression_mol.pt"
    case = p.pick(["predict default", "fingerprint default", "predict input", "predict output", "fingerprint input", "fingerprint output", "convert output",
                   "model path", "feature list odd", "feature list index", "two components swapped"])
    harness.feature("command", case)
    base = ["-i", str(folder / name), "--smiles-columns", "smiles", "--num-workers", "0"]
    stem = name[: -len(".csv")]

    def refused(argv):
        harness.note("command", shown(argv), limit=1200)
        harness.code(f"# {shown(argv)}")
        outcome = "finished without an error"
        try:
            run_cli(argv)
        except (ArgumentError, ValueError) as exc:
            outcome = None
            harness.note("refusal", f"{type(exc).__name__}: {exc}", limit=300)
        except SystemExit as exc:
            outcome = None if exc.code == 2 else f"exit code {exc.code}"
        check(outcome is None, "chemprop accepts a file type or argument list that it documents as invalid", "invalid file type refused", "a usage error",
              f"{shown(argv)}: {outcome}", why="chemprop's own checks name this as an error, so the command must not run.")

    if case == "predict default":
        argv = ["predict", *base, "--model-paths", str(model)]
        harness.note("command", shown(argv))
        harness.code(f"# {shown(argv)}")
        run_cli(argv)
        out = folder / f"{stem}_preds.csv"
        check(out.exists() and len(pd.read_csv(out)) == rows, "chemprop predict without --output does not write <input name>_preds.csv with one row per molecule",
              "default prediction file", out.name, sorted(f.name for f in folder.iterdir()), why="The documentation names this file as the default output.")
    elif case == "fingerprint default":
        argv = ["fingerprint", *base, "--model-paths", str(model), "--ffn-block-index", "-1"]
        harness.note("command", shown(argv))
        harness.code(f"# {shown(argv)}")
        run_cli(argv)
        out = sorted(folder.glob(f"{stem}_fps*.csv"))
        check(len(out) == 1 and len(pd.read_csv(out[0])) == rows, "chemprop fingerprint without --output does not write <input name>_fps_0.csv with one row per molecule",
              "default fingerprint file", f"{stem}_fps_0.csv", sorted(f.name for f in folder.iterdir()), why="The documentation names this file as the default output.")
    elif case == "predict input":
        (folder / "mols.txt").write_text((folder / name).read_text())
        refused(["predict", "-i", str(folder / "mols.txt"), "--smiles-columns", "smiles", "--model-paths", str(model)])
    elif case == "predict output":
        refused(["predict", *base, "--model-paths", str(model), "-o", str(folder / "preds.txt")])
    elif case == "fingerprint input":
        (folder / "mols.txt").write_text((folder / name).read_text())
        refused(["fingerprint", "-i", str(folder / "mols.txt"), "--smiles-columns", "smiles", "--model-paths", str(model), "--ffn-block-index", "-1"])
    elif case == "fingerprint output":
        refused(["fingerprint", *base, "--model-paths", str(model), "--ffn-block-index", "-1", "-o", str(folder / "fp.txt")])
    elif case == "convert output":
        refused(["convert", "-i", str(TESTS / "example_model_v1_regression_mol.pt"), "-o", str(folder / "converted.ckpt")])
    elif case == "model path":
        (folder / "model.txt").write_text("not a model")
        refused(["predict", *base, "--model-paths", str(folder / "model.txt")])
    elif case == "feature list odd":
        features = str(TESTS / "regression" / "mol" / "atom_features.npz")
        refused(["predict", *base, "--model-paths", str(model), "--atom-features-path", "0", features, "1"])
    elif case == "feature list index":
        features = str(TESTS / "regression" / "mol" / "atom_features.npz")
        refused(["predict", *base, "--model-paths", str(model), "--bond-features-path", "zero", features])
    else:
        # a model of a reaction and a molecule predicts the same whichever of the two columns is named first
        table = pd.read_csv(TESTS / "regression" / "rxn+mol" / "rxn+mol.csv").iloc[: rows]
        table.to_csv(folder / "pairs.csv", index=False)
        cols = [c for c in table.columns]
        argv = ["predict", "-i", str(folder / "pairs.csv"), "--model-paths", str(TESTS / "example_model_v2_regression_rxn+mol.pt"), "--reaction-columns", cols[0],
                "--smiles-columns", cols[1], "--num-workers", "0", "-o", str(folder / "pairs_preds.csv")]
        harness.note("command", shown(argv))
        harness.code(f"# {shown(argv)}")
        run_cli(argv)
        preds = pd.read_csv(folder / "pairs_preds.csv")
        check(len(preds) == rows and bool(np.isfinite(preds.select_dtypes("number").to_numpy(float)).all()),
              "chemprop predict for a reaction and a molecule does not write one finite row per input row", "reaction and molecule prediction rows", rows, len(preds))


MODES = {"datasets": mode_datasets, "models": mode_models, "pieces": mode_pieces, "commands": mode_commands}


def test_one_input(data: bytes) -> None:  # noqa: F811 - `data` is also the chemprop module above, inside the modes
    p = harness.Params(data)
    mode = p.pick(list(MODES))
    harness.note("mode", mode)
    MODES[mode](p)


def seeds():
    out = []
    for mode in range(len(MODES)):
        for k in range(16):
            out.append(bytes([(5 * k + 11 * j + 3 * k * j) % 256 for j in range(48)]) + bytes([mode]))  # Params reads integers from the end
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
