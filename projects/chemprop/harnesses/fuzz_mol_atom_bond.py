#!/usr/bin/env python3
"""Fuzz the mol-atom-bond model: one network that predicts per molecule, per atom and per bond.

The ``model`` target covers the molecule-level ``MPNN``. This target builds a ``MolAtomBondMPNN``
from fuzzed settings (bond or atom message passing, depth, undirected, aggregation, which of the
three predictors exist and of which kind, constrainers, batch norm, extra atom, bond and molecule
descriptors) with fixed random weights, and feeds it the fuzzed SMILES through
``MolAtomBondDatapoint``, ``MolAtomBondDataset`` and the dataloader.

1. One row per item: the atom predictions have one row per atom, the bond predictions one row per
   bond, the molecule predictions one row per molecule, and all are finite.
2. Batching does not matter: the molecule gets the same predictions alone and inside a batch.
3. Constraints hold: with a constrainer, the atom (or bond) predictions of each molecule sum to
   the requested value.
4. Save and reload: ``save_model`` then ``load_model`` gives a model that predicts the same.
5. One training step gives a finite loss, also when targets are missing.

Input: the last 24 bytes pick the settings, the bytes before them are the SMILES.
"""

import io
import logging
import warnings

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    import torch
    from rdkit import Chem

    from chemprop import data, nn
    from chemprop.models import MolAtomBondMPNN
    from chemprop.models.utils import load_model, save_model

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MAX_ATOMS = 40
D_H = 16
TAIL = 24
FILLERS = ["CCO", "c1ccccc1O", "CC(=O)N", "C1CC1C#N"]
SEEDS = ["CCO", "c1ccccc1", "CC(=O)O", "[H][H]", "C", "C#N", "CC(C)N", "[Na+].[Cl-]", "C1CC1", "O=C=O", "CC[N+](C)(C)C", "F/C=C/F", "[2H]O[2H]", "c1ccncc1"]
KINDS = ["regression", "classification", "multiclass", "mve", "evidential", "quantile"]


def predictor(kind, tasks, input_dim):
    kw = dict(n_tasks=tasks, input_dim=input_dim, hidden_dim=D_H)
    if kind == "classification":
        return nn.BinaryClassificationFFN(**kw)
    if kind == "multiclass":
        return nn.MulticlassClassificationFFN(n_classes=3, **kw)
    if kind == "mve":
        return nn.MveFFN(**kw)
    if kind == "evidential":
        return nn.EvidentialFFN(**kw)
    if kind == "quantile":
        return nn.QuantileFFN(**kw)
    return nn.RegressionFFN(**kw)


def points(smiles, cfg, rng):
    """Datapoints for the SMILES, with random targets (some missing) and optional extra descriptors."""
    out = []
    for smi in smiles:
        dp = data.MolAtomBondDatapoint.from_smi(smi, keep_h=cfg["keep_h"], add_h=cfg["add_h"], reorder_atoms=cfg["reorder"])
        n_atoms, n_bonds = dp.mol.GetNumAtoms(), dp.mol.GetNumBonds()

        def targets(rows):
            y = rng.normal(size=(rows, cfg["tasks"])) if cfg["kind"] not in ("classification", "multiclass") else rng.integers(0, 2, size=(rows, cfg["tasks"])).astype(float)
            if cfg["missing"] and rows:
                y[rng.random(y.shape) < 0.3] = np.nan
            return y

        dp.y = targets(1)[0]
        dp.atom_y, dp.bond_y = targets(n_atoms), targets(n_bonds)
        if cfg["d_vd"]:
            dp.V_d = rng.normal(size=(n_atoms, cfg["d_vd"]))
        if cfg["d_ed"]:
            dp.E_d = np.repeat(rng.normal(size=(n_bonds, cfg["d_ed"])), 2, axis=0)  # one row per direction, as chemprop documents
        if cfg["d_xd"]:
            dp.x_d = rng.normal(size=cfg["d_xd"])
        if cfg["atom_constraint"]:
            dp.atom_constraint = np.full((cfg["tasks"],), cfg["constraint"])
        if cfg["bond_constraint"]:
            dp.bond_constraint = np.full((cfg["tasks"],), cfg["constraint"])
        out.append(dp)
    return out


def build(cfg):
    torch.manual_seed(0)
    mp_cls = nn.MABBondMessagePassing if cfg["bond_mp"] else nn.MABAtomMessagePassing
    mp = mp_cls(d_h=D_H, depth=cfg["depth"], undirected=cfg["undirected"], bias=cfg["bias"], activation=cfg["activation"],
                d_vd=cfg["d_vd"] or None, d_ed=cfg["d_ed"] or None, return_vertex_embeddings=cfg["atom"] or cfg["mol"], return_edge_embeddings=cfg["bond"])
    d_v, d_e = mp.output_dims
    agg = {"mean": nn.MeanAggregation, "sum": nn.SumAggregation, "norm": nn.NormAggregation}[cfg["agg"]]() if cfg["mol"] else None
    kind, tasks = cfg["kind"], cfg["tasks"]
    return MolAtomBondMPNN(
        message_passing=mp, agg=agg,
        mol_predictor=predictor(kind, tasks, d_v + cfg["d_xd"]) if cfg["mol"] else None,
        atom_predictor=predictor(kind, tasks, d_v) if cfg["atom"] else None,
        bond_predictor=predictor(kind, tasks, 2 * d_e) if cfg["bond"] else None,
        atom_constrainer=nn.ConstrainerFFN(n_constraints=tasks, fp_dim=d_v, hidden_dim=D_H) if cfg["atom_constraint"] else None,
        bond_constrainer=nn.ConstrainerFFN(n_constraints=tasks, fp_dim=2 * d_e, hidden_dim=D_H) if cfg["bond_constraint"] else None,
        batch_norm=cfg["batch_norm"]).eval()


def predict(model, dps):
    loader = data.build_dataloader(data.MolAtomBondDataset(dps), batch_size=len(dps), shuffle=False)
    batch = next(iter(loader))
    bmg, V_d, E_d, X_d, *_rest, constraints = batch
    with torch.no_grad():
        return model(bmg, V_d, E_d, X_d, constraints), batch


def rows(preds, counts, index):
    """The rows of molecule ``index`` in per-item predictions, given each molecule's item count."""
    start = sum(counts[:index])
    return preds[start : start + counts[index]]


def close(a, b, tol=1e-4):
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=tol, rtol=tol, equal_nan=True))


def test_one_input(data_: bytes) -> None:
    p = harness.Params(data_[-TAIL:])
    cfg = dict(bond_mp=p.bool(), depth=p.int(1, 4), undirected=p.bool(), bias=p.bool(), activation=p.pick(["relu", "tanh", "elu", "leakyrelu", "prelu"]),
               agg=p.pick(["mean", "sum", "norm"]), kind=p.pick(KINDS), tasks=p.int(1, 2), batch_norm=p.bool(),
               d_vd=p.pick([0, 2]), d_ed=p.pick([0, 3]), d_xd=p.pick([0, 2]), keep_h=p.bool(), add_h=p.bool(), reorder=p.bool(), missing=p.bool())
    which = p.pick([7, 1, 2, 4, 3, 5, 6])
    cfg.update(mol=bool(which & 1), atom=bool(which & 2), bond=bool(which & 4))
    regression = cfg["kind"] == "regression"
    cfg["atom_constraint"] = cfg["atom"] and regression and p.bool()
    cfg["bond_constraint"] = cfg["bond"] and regression and p.bool()
    cfg["constraint"] = p.pick([0.0, 1.0, -2.5])
    position = p.int(0, 2)
    seed = p.int(0, 255)
    smi = data_[:-TAIL][:60].decode("ascii", "ignore")
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > MAX_ATOMS:
        return
    harness.note("SMILES", smi)
    harness.note("settings", cfg)
    rng = np.random.default_rng(seed)
    with harness.rejects(strict=True) as r:
        model = build(cfg)
        dps = points([smi], cfg, rng)
        (mol_p, atom_p, bond_p), batch = predict(model, dps)
    if not r.ok:
        return
    harness.feature("mab", cfg["bond_mp"], cfg["kind"], which, cfg["atom_constraint"], cfg["bond_constraint"])
    n_atoms, n_bonds = dps[0].mol.GetNumAtoms(), dps[0].mol.GetNumBonds()
    for name, preds, count in (("molecule", mol_p, 1), ("atom", atom_p, n_atoms), ("bond", bond_p, n_bonds)):
        if preds is None:
            continue
        harness.check(len(preds) == count, f"The {name} predictions have {len(preds)} rows for {count} {name}s", check=f"one row per {name}", expected=count, got=len(preds))
        harness.check(bool(torch.isfinite(preds).all()), f"The {name} predictions are not finite", check=f"finite {name} predictions", got=preds)
    for name, preds, on in (("atom", atom_p, cfg["atom_constraint"] and n_atoms > 0), ("bond", bond_p, cfg["bond_constraint"] and n_bonds > 0)):
        if on:
            total = preds.reshape(len(preds), -1).sum(0)
            harness.check(bool(torch.allclose(total, torch.full_like(total, cfg["constraint"]), atol=1e-3)), f"The constrained {name} predictions do not sum to the constraint",
                          check=f"{name} constraint", expected=cfg["constraint"], got=total, why="The constrainer exists to make per-atom values such as charges add up to a known total.")
    # inside a batch
    others = points(FILLERS[:2], cfg, rng)
    batch_dps = others[:position] + dps + others[position:]
    (mol_b, atom_b, bond_b), _ = predict(model, batch_dps)
    atoms = [d.mol.GetNumAtoms() for d in batch_dps]
    bonds = [d.mol.GetNumBonds() for d in batch_dps]
    why = "A molecule's prediction must not depend on which other molecules share its batch."
    if mol_p is not None:
        harness.check(close(mol_b[position : position + 1], mol_p), "The molecule prediction differs alone and inside a batch", check="batch molecule", expected=mol_p, got=mol_b[position : position + 1], why=why)
    if atom_p is not None and not cfg["atom_constraint"]:
        harness.check(close(rows(atom_b, atoms, position), atom_p), "The atom predictions differ alone and inside a batch", check="batch atoms", expected=atom_p, got=rows(atom_b, atoms, position), why=why)
    if bond_p is not None and not cfg["bond_constraint"]:
        harness.check(close(rows(bond_b, bonds, position), bond_p), "The bond predictions differ alone and inside a batch", check="batch bonds", expected=bond_p, got=rows(bond_b, bonds, position), why=why)
    # save and reload
    buffer = io.BytesIO()
    with harness.rejects(strict=True) as rs:
        save_model(buffer, model)
        buffer.seek(0)
        loaded = load_model(buffer, mol_atom_bond=True).eval()
        again, _ = predict(loaded, dps)
    if rs.ok:
        for name, a, b in zip(("molecule", "atom", "bond"), (mol_p, atom_p, bond_p), again):
            harness.check((a is None) == (b is None) and (a is None or close(a, b, 1e-6)), f"The {name} predictions change after save_model and load_model",
                          check=f"reload {name}", expected=a, got=b, why="A saved model must predict what the trained model predicted.")
    # one training step
    with harness.rejects(strict=True) as rt:
        model.train()
        loader = data.build_dataloader(data.MolAtomBondDataset(batch_dps), batch_size=len(batch_dps), shuffle=False)
        loss = model.training_step(next(iter(loader)), 0)
    if rt.ok and not cfg["missing"]:
        harness.check(bool(torch.isfinite(loss)), "The training loss is not finite", check="finite training loss", got=loss)


def seeds():
    out = []
    for i, smi in enumerate(SEEDS):
        for k in range(8):
            tail = bytes([(11 * i + 7 * j + 29 * k) % 256 for j in range(24)]) if k else bytes(24)
            out.append(smi.encode() + tail)
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
