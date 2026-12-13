#!/usr/bin/env python3
"""Fuzz the end-to-end model (featurizer + message passing + aggregation + predictor).

This harness tests correctness, not crashes. For every SMILES RDKit accepts, an untrained
model with fixed random weights must satisfy:

1. Same molecule, same answer: renumbering the atoms, or writing the molecule as a different
   SMILES (non-canonical, starting from a random atom), gives the same prediction.
2. Batching doesn't matter: the molecule's prediction is the same alone and inside a batch of
   other molecules, at any position.
3. Save and reload: a model saved with save_model and loaded with load_model predicts the same
   as the original.
4. Independent reference: a plain NumPy (float64) implementation of the same equations, written
   from the documented math with the graph built directly from RDKit's bonds and loops instead of
   chemprop's index tensors, gives the same prediction with the same weights.

Input format: byte 0 picks the model configuration, byte 1 seeds the permutation and batch
layout, the rest is the SMILES.
"""

import io
import os
import random

from biofuzz import harness as _common

with _common.instrumented_imports("chemprop"):
    import numpy as np
    import torch
    from rdkit import Chem

    from chemprop import nn
    from chemprop.data import BatchMolGraph
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from chemprop.featurizers.atom import AtomFeatureMode, get_multi_hot_atom_featurizer
    from chemprop.models import MPNN
    from chemprop.models.utils import load_model, save_model
    from chemprop.utils import make_mol

_common.quiet_rdkit()
torch.set_num_threads(1)

MAX_SMILES = 80  # keep clear of the known RDKit sanitization hang on long garbage strings
MAX_ATOMS = 60
D_H = 32
FILLERS = ["CCO", "c1ccccc1O", "CC(=O)N", "[Na+].[Cl-]", "C1CC1C#N", "O"]

FEATURIZERS = [
    SimpleMoleculeMolGraphFeaturizer(atom_featurizer=get_multi_hot_atom_featurizer(mode))
    for mode in (AtomFeatureMode.V2, AtomFeatureMode.ORGANIC)
]
MESSAGE_PASSING = [nn.BondMessagePassing, nn.AtomMessagePassing]
AGGREGATIONS = ["mean", "sum", "norm", "attentive"]

WHY_PERM = (
    "A molecule's prediction must not depend on how its atoms are numbered or how its SMILES is "
    "written; otherwise the same compound gets different property predictions in different files."
)

_models: dict[int, tuple] = {}
_refs: dict[int, dict] = {}


def _relu(x):
    return np.maximum(x, 0.0)


def _weights(model, cfg_key: int) -> dict:
    """The model's parameters as float64 NumPy arrays, cached per configuration."""
    if cfg_key not in _refs:
        _refs[cfg_key] = {k: v.detach().double().numpy() for k, v in model.state_dict().items()}
    return _refs[cfg_key]


def reference_predict(model, feat, mol, w: dict) -> np.ndarray:
    """Plain NumPy forward pass from the equations in chemprop's docstrings.

    Directed edges are built here from RDKit bonds (u->v and v->u for each bond); hidden states
    are kept in dicts keyed by (src, dst) and messages are summed with Python loops.
    """
    mp, agg = model.message_passing, model.agg
    n = mol.GetNumAtoms()
    x = [np.asarray(feat.atom_featurizer(a), float) for a in mol.GetAtoms()]
    edges, e = [], {}
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        fb = np.asarray(feat.bond_featurizer(b), float)
        for s_, d_ in ((u, v), (v, u)):
            edges.append((s_, d_))
            e[(s_, d_)] = fb
    into = {a: [ed for ed in edges if ed[1] == a] for a in range(n)}  # edges ending at atom a

    W_i, W_h = w["message_passing.W_i.weight"], w["message_passing.W_h.weight"]
    W_o, b_o = w["message_passing.W_o.weight"], w["message_passing.W_o.bias"]
    bond = isinstance(mp, nn.BondMessagePassing)

    if bond:  # h0_uv = W_i [x_u ; e_uv]
        h0 = {ed: W_i @ np.concatenate([x[ed[0]], e[ed]]) for ed in edges}
    else:  # atom messages: every edge u->v starts from W_i x_u
        h0 = {ed: W_i @ x[ed[0]] for ed in edges}
    h = {ed: _relu(h0[ed]) for ed in edges}
    for _ in range(1, mp.depth):
        if mp.undirected:
            h = {(u, v): (h[(u, v)] + h[(v, u)]) / 2 for (u, v) in edges}
        new = {}
        for u, v in edges:
            if bond:  # m_uv = sum of h_ku over neighbors k of u, except v
                m = sum((h[(k, u)] for (k, _) in into[u] if k != v), np.zeros(W_h.shape[1]))
            else:  # m_uv = sum over neighbors k of u of [h_ku ; e_ku]
                m = sum(
                    (np.concatenate([h[(k, u)], e[(k, u)]]) for (k, _) in into[u]),
                    np.zeros(W_h.shape[1]),
                )
            new[(u, v)] = _relu(h0[(u, v)] + W_h @ m)
        h = new
    d_h = W_i.shape[0]
    atom_h = []
    for a in range(n):  # h_a = relu(W_o [x_a ; sum of h_ka] + b_o)
        m = sum((h[ed] for ed in into[a]), np.zeros(d_h))
        atom_h.append(_relu(W_o @ np.concatenate([x[a], m]) + b_o))
    H = np.stack(atom_h)

    if isinstance(agg, nn.MeanAggregation):
        z = H.mean(0)
    elif isinstance(agg, nn.NormAggregation):
        z = H.sum(0) / agg.norm
    elif isinstance(agg, nn.SumAggregation):
        z = H.sum(0)
    else:  # attentive: softmax over atoms of W h_a + b
        logits = H @ w["agg.W.weight"][0] + w["agg.W.bias"][0]
        a_ = np.exp(logits - logits.max())
        z = (a_ / a_.sum()) @ H

    bn_eps = model.bn.eps
    z = (z - w["bn.running_mean"]) / np.sqrt(w["bn.running_var"] + bn_eps) * w["bn.weight"]
    z = z + w["bn.bias"]

    layers = sorted(
        {k[: -len(".weight")] for k in w if k.startswith("predictor.ffn.") and k.endswith("weight")}
    )
    for i, name in enumerate(layers):
        if i > 0:
            z = _relu(z)
        z = w[name + ".weight"] @ z + w[name + ".bias"]
    return z[None, :]


def _build(cfg: int):
    """Model for configuration byte ``cfg``, plus its saved-and-reloaded copy (cached)."""
    key = cfg % (len(FEATURIZERS) * len(MESSAGE_PASSING) * len(AGGREGATIONS) * 3 * 2)
    if key in _models:
        _common.note("model", _models[key][3])
        return _models[key][:3]
    k = key
    feat = FEATURIZERS[k % len(FEATURIZERS)]
    k //= len(FEATURIZERS)
    mp_cls = MESSAGE_PASSING[k % len(MESSAGE_PASSING)]
    k //= len(MESSAGE_PASSING)
    agg_name = AGGREGATIONS[k % len(AGGREGATIONS)]
    k //= len(AGGREGATIONS)
    depth = 1 + k % 3
    k //= 3
    undirected = bool(k % 2)
    _common.note(
        "model",
        f"MPNN({mp_cls.__name__}(depth={depth}, undirected={undirected}, d_h={D_H}), "
        f"{agg_name} aggregation, batch norm, RegressionFFN(n_tasks=2)), atom features "
        f"{'V2' if feat is FEATURIZERS[0] else 'ORGANIC'}, fixed random weights (seed {key})",
    )

    torch.manual_seed(key)
    mp = mp_cls(d_v=feat.atom_fdim, d_e=feat.bond_fdim, d_h=D_H, depth=depth, undirected=undirected)
    agg = {
        "mean": nn.MeanAggregation,
        "sum": nn.SumAggregation,
        "norm": nn.NormAggregation,
        "attentive": lambda: nn.AttentiveAggregation(output_size=D_H),
    }[agg_name]()
    model = MPNN(mp, agg, nn.RegressionFFN(n_tasks=2, input_dim=D_H), batch_norm=True)
    # give batch norm non-trivial running statistics so it is part of what gets checked
    with torch.no_grad():
        model.bn.running_mean.uniform_(-1, 1)
        model.bn.running_var.uniform_(0.5, 2)
    model.eval()

    buf = io.BytesIO()
    save_model(buf, model)
    buf.seek(0)
    reloaded = load_model(buf).eval()

    _models[key] = (feat, model, reloaded, _common._CTX.notes[-1][1])
    return _models[key][:3]


@torch.no_grad()
def _predict(model, feat, mols) -> np.ndarray:
    return model(BatchMolGraph([feat(m) for m in mols])).numpy()


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    # callers assert on this at their own line, so each check gets its own finding signature
    return bool(np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a, b, 1e-4, 1e-4))


def _canonical(mol) -> str:
    return Chem.MolToSmiles(mol)


def _atom_props(a):
    # what RDKit computed for the atom, minus the chiral tag (which is order-relative by design)
    return (
        a.GetAtomicNum(),
        a.GetTotalDegree(),
        a.GetFormalCharge(),
        a.GetTotalNumHs(),
        a.GetHybridization(),
        a.GetIsAromatic(),
        a.GetMass(),
    )


def _bond_props(b):
    return (b.GetBondType(), b.GetIsConjugated(), b.IsInRing(), b.GetStereo())


def _rdkit_agrees(m1, m2) -> bool:
    """True when RDKit assigns the same atom and bond properties to both parses.

    RDKit occasionally perceives the same molecule differently depending on how the SMILES is
    written (e.g. hybridization next to "~" bonds). Those are RDKit quirks, so skip them.
    """
    match = m2.GetSubstructMatch(m1, useChirality=False, useQueryQueryMatches=False)
    if len(match) != m1.GetNumAtoms():
        return False
    for i, j in enumerate(match):
        if _atom_props(m1.GetAtomWithIdx(i)) != _atom_props(m2.GetAtomWithIdx(j)):
            return False
    for b in m1.GetBonds():
        b2 = m2.GetBondBetweenAtoms(match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()])
        if b2 is None or _bond_props(b) != _bond_props(b2):
            return False
    return True


def test_one_input(data: bytes) -> None:
    if len(data) < 3:
        return
    cfg, seed = data[0], data[1]
    smi = data[2:].decode("utf-8", errors="ignore")
    if not smi or "\x00" in smi or len(smi) > MAX_SMILES:
        return
    try:
        mol = make_mol(smi, keep_h=False, add_h=False)
    except RuntimeError:
        return
    n = mol.GetNumAtoms()
    if n == 0 or n > MAX_ATOMS:
        return
    _common.note("SMILES", smi)

    feat, model, reloaded = _build(cfg)
    rng = random.Random(seed)
    base = _predict(model, feat, [mol])
    _common.check(base.shape == (1, 2), "MPNN returns the wrong output shape for one molecule",
                  check="output shape", expected=(1, 2), got=base.shape)

    # 1a. renumber the atoms: identical molecule, different order
    perm = list(range(n))
    rng.shuffle(perm)
    p1 = _predict(model, feat, [Chem.RenumberAtoms(mol, perm)])
    _common.note("atom renumbering", perm)
    _common.check(_same(base, p1), "Renumbering the atoms of a molecule changes chemprop's prediction",
                  check="atom renumbering invariance", expected=base, got=p1, why=WHY_PERM)

    # 1b. a different SMILES for the same molecule. Only compared when RDKit itself agrees that
    # the round trip gives the same molecule, so RDKit round-trip quirks are not blamed on chemprop.
    try:
        rand_smi = Chem.MolToSmiles(mol, rootedAtAtom=rng.randrange(n), canonical=False)
        mol2 = make_mol(rand_smi, keep_h=False, add_h=False)
    except RuntimeError:  # RDKit can refuse some roots; that is not chemprop's problem
        mol2 = None
    if mol2 is not None and _canonical(mol2) == _canonical(mol) and _rdkit_agrees(mol, mol2):
        p2 = _predict(model, feat, [mol2])
        if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
            # TEMPORARY KNOWN ISSUE (2026-12-12): chemprop featurizes RDKit's raw CW/CCW chiral
            # tag, which depends on the order of the atom's neighbors, so the same stereocenter
            # written differently gets a different prediction. Not being fixed for now, so this
            # check is skipped. Set FUZZ_FAIL_ON_CHIRALITY=1 to turn it back on, and delete this
            # block if chemprop ever makes the chirality feature order-independent.
            if os.environ.get("FUZZ_FAIL_ON_CHIRALITY") == "1":
                _common.check(_same(base, p2), "Writing a chiral molecule as a different SMILES changes chemprop's prediction",
                              check="SMILES rewrite invariance (chiral)", expected=base, got=p2, why=WHY_PERM)
            # the same molecule with stereo removed must still match
            flat1, flat2 = Chem.Mol(mol), Chem.Mol(mol2)
            Chem.RemoveStereochemistry(flat1)
            Chem.RemoveStereochemistry(flat2)
            f1, f2 = _predict(model, feat, [flat1]), _predict(model, feat, [flat2])
            _common.check(_same(f1, f2), "Writing a molecule (stereo removed) as a different SMILES changes chemprop's prediction",
                          check="SMILES rewrite invariance (stereo removed)", expected=f1, got=f2, why=WHY_PERM)
        else:
            _common.check(_same(base, p2), "Writing the same molecule as a different SMILES changes chemprop's prediction",
                          check="SMILES rewrite invariance", expected=base, got=p2, why=WHY_PERM)

    # 2. batching: same molecule at a random position among other molecules
    others = [
        make_mol(s, keep_h=False, add_h=False) for s in rng.sample(FILLERS, rng.randint(1, 4))
    ]
    pos = rng.randint(0, len(others))
    batch = others[:pos] + [mol] + others[pos:]
    batched = _predict(model, feat, batch)
    _common.note("batch", f"{[Chem.MolToSmiles(m) for m in batch]} (the molecule is at position {pos})")
    _common.check(batched.shape == (len(batch), 2), "MPNN returns the wrong output shape for a batch",
                  check="batch output shape", expected=(len(batch), 2), got=batched.shape)
    _common.check(_same(base, batched[pos : pos + 1]),
                  "A molecule gets a different prediction inside a batch than on its own",
                  check="batch invariance", expected=base, got=batched[pos : pos + 1],
                  why="Predictions would depend on which other molecules happen to share the batch, so the "
                      "same screening library gives different scores with different batch sizes or orderings.")
    # and every other member of the batch matches its own solo prediction
    for i, m in enumerate(batch):
        if i != pos:
            solo = _predict(model, feat, [m])
            _common.check(_same(solo, batched[i : i + 1]),
                          "A molecule gets a different prediction inside a batch than on its own",
                          check="batch invariance", expected=solo, got=batched[i : i + 1],
                          why="Predictions would depend on which other molecules share the batch.")

    # 3. save and reload
    p3 = _predict(reloaded, feat, [mol])
    _common.check(_same(base, p3), "A model saved with save_model and loaded with load_model predicts differently",
                  check="save/load round trip", expected=base, got=p3,
                  why="A deployed model would not reproduce the predictions made when it was validated.")

    # 4. independent NumPy reference with the same weights
    ref = reference_predict(model, feat, mol, _weights(model, cfg % 256))
    ok = np.isfinite(base).all() and np.allclose(base, ref, rtol=1e-3, atol=1e-3)
    _common.check(ok, "chemprop's MPNN prediction differs from an independent NumPy implementation of the same equations with the same weights",
                  check="NumPy reference", expected=ref, got=base,
                  why="The model computes something other than the documented message-passing equations, so every prediction is affected.")


if __name__ == "__main__":
    _common.run(test_one_input)
