#!/usr/bin/env python3
"""Fuzz reaction SMILES parsing and the condensed-graph-of-reaction featurizer in every RxnMode.

Checks the graph's structure (shapes, finite values, reverse edges) and its values: every atom and
bond feature row must equal an independent construction of the condensed graph of reaction (CGR,
Heid & Green 2022) from atom map numbers. Atoms are the reactant atoms followed by the atoms that
only the products have; an atom's reactant-side and product-side features come from its own atom in
each molecule (only the atomic number for a side it is missing from, or the other side's features in
the *_BALANCE modes); and the mode decides which halves are stored: reactant and product
(REAC_PROD), reactant and product minus reactant (REAC_DIFF), or product and product minus
reactant (PROD_DIFF). Bonds are built the same way from the bonds on each side.
"""

from biofuzz import harness as _common

with _common.instrumented_imports("chemprop"):
    import numpy as np

    from chemprop.featurizers import CondensedGraphOfReactionFeaturizer, RxnMode
    from chemprop.utils import make_mol

_common.quiet_rdkit()

FEATURIZERS = [CondensedGraphOfReactionFeaturizer(mode_=m) for m in RxnMode]
MAX_ATOMS = 60  # the CGR featurizer is O(n^2) in atoms; keep iterations fast


def _side_features(f, rct, pdt):
    """Reference (reactant-side, product-side) atom and bond lookups for a reaction, by map number."""
    balance = f.mode.name.endswith("BALANCE")
    r_map = {a.GetIdx(): a.GetAtomMapNum() for a in rct.GetAtoms()}
    p_by_map = {a.GetAtomMapNum(): a.GetIdx() for a in pdt.GetAtoms() if a.GetAtomMapNum() > 0}
    r_maps = {m for m in r_map.values() if m > 0}
    r2p = {i: p_by_map[m] for i, m in r_map.items() if m > 0 and m in p_by_map}
    p_only = [a.GetIdx() for a in pdt.GetAtoms() if a.GetAtomMapNum() == 0 or a.GetAtomMapNum() not in r_maps]
    n_r = rct.GetNumAtoms()
    af = f.atom_featurizer
    rows_r, rows_p = [], []
    for a in rct.GetAtoms():
        rows_r.append(af(a))
        if a.GetIdx() in r2p:
            rows_p.append(af(pdt.GetAtomWithIdx(r2p[a.GetIdx()])))
        else:  # gone in the products
            rows_p.append(af(a) if balance else af.num_only(a))
    for j in p_only:
        b = pdt.GetAtomWithIdx(j)
        rows_r.append(af(b) if balance else af.num_only(b))  # appears in the products
        rows_p.append(af(b))

    def bonds(u, v):
        """(reactant-side bond, product-side bond) between CGR atoms u < v."""
        if u >= n_r:  # both only in the products
            bp = pdt.GetBondBetweenAtoms(p_only[u - n_r], p_only[v - n_r])
            return (bp if balance else None), bp
        if v >= n_r:  # u in the reactants, v only in the products
            return None, (pdt.GetBondBetweenAtoms(r2p[u], p_only[v - n_r]) if u in r2p else None)
        br = rct.GetBondBetweenAtoms(u, v)
        if u in r2p and v in r2p:
            return br, pdt.GetBondBetweenAtoms(r2p[u], r2p[v])
        return br, (br if balance and u not in r2p and v not in r2p else None)

    return np.array(rows_r), np.array(rows_p), bonds


def check_values(f, mode, mg, rct, pdt):
    r, pr, bonds = _side_features(f, rct, pdt)
    skip = len(f.atom_featurizer.atomic_nums) + 1  # the second half leaves out the atomic-number one-hot
    first = pr if mode.name.startswith("PROD") else r
    second = pr if mode.name.startswith("REAC_PROD") else pr - r
    want_v = np.hstack((first, second[:, skip:]))
    m = min(len(want_v), len(mg.V))
    _common.check(len(mg.V) == len(want_v), f"CGR ({mode.name}) has {len(mg.V)} atoms, expected {len(want_v)}",
                  check="CGR atom count", expected=len(want_v), got=len(mg.V),
                  why="Every reactant atom and every atom that appears only in the products is one node of the "
                      "condensed graph of reaction.")
    for i in range(m):
        _common.check(np.array_equal(mg.V[i], want_v[i]),
                      f"CGR ({mode.name}) atom features of atom {i} differ from the reactant/product features of "
                      "that atom", check="CGR atom features", expected=want_v[i], got=mg.V[i],
                      why="The model learns what a reaction does from these features. If, for example, the "
                          "difference half has the wrong sign or comes from the wrong atom, it learns the reverse "
                          "or a different reaction, with no error.")
    bf = f.bond_featurizer
    want_e = {}
    for u in range(len(want_v)):
        for v in range(u + 1, len(want_v)):
            br, bp = bonds(u, v)
            if br is None and bp is None:
                continue
            xr, xp = bf(br), bf(bp)
            first = xp if mode.name.startswith("PROD") else xr
            second = xp if mode.name.startswith("REAC_PROD") else xp - xr
            want_e[(u, v)] = np.hstack((first, second))
    got_e = {(int(a), int(b)): mg.E[k] for k, (a, b) in enumerate(mg.edge_index.T) if a < b}
    _common.check(set(got_e) == set(want_e), f"CGR ({mode.name}) has bonds between the wrong atom pairs",
                  check="CGR bond pairs", expected=sorted(want_e), got=sorted(got_e))
    for k, want in want_e.items():
        _common.check(np.array_equal(got_e[k], want),
                      f"CGR ({mode.name}) bond features between atoms {k[0]} and {k[1]} differ from the "
                      "reactant/product bonds", check="CGR bond features", expected=want, got=got_e[k],
                      why="Bond features say which bonds the reaction breaks and forms.")


def test_one_input(data: bytes) -> None:
    if len(data) < 2:
        return
    flags, mode_idx = data[0], data[1]
    text = data[2:].decode("utf-8", errors="ignore")
    if "\x00" in text or text.count(">") != 2:
        return
    rct_smi, _agt, pdt_smi = text.split(">")
    keep_h, add_h, ignore_stereo = (bool(flags >> i & 1) for i in range(3))
    try:
        rct = make_mol(rct_smi, keep_h, add_h, ignore_stereo)
        pdt = make_mol(pdt_smi, keep_h, add_h, ignore_stereo)
    except RuntimeError:
        return
    if rct.GetNumAtoms() + pdt.GetNumAtoms() > MAX_ATOMS:
        return

    if not rct.GetNumAtoms() or not pdt.GetNumAtoms():
        return  # a reaction with an empty side has no graph to check

    featurizer = FEATURIZERS[mode_idx % len(FEATURIZERS)]
    mode = list(RxnMode)[mode_idx % len(FEATURIZERS)]
    _common.note("reaction SMILES", text)
    _common.note("make_mol flags", dict(keep_h=keep_h, add_h=add_h, ignore_stereo=ignore_stereo))
    _common.note("reaction mode", mode.name)
    _common.code(
        f"rct = make_mol({rct_smi!r}, {keep_h}, {add_h}, {ignore_stereo})",
        f"pdt = make_mol({pdt_smi!r}, {keep_h}, {add_h}, {ignore_stereo})",
        f"mg = CondensedGraphOfReactionFeaturizer(mode_=RxnMode.{mode.name})((rct, pdt))",
        "print(mg.V.shape, mg.E.shape, mg.edge_index, mg.rev_edge_index)",
        imports=["from chemprop.featurizers import CondensedGraphOfReactionFeaturizer, RxnMode",
                 "from chemprop.utils import make_mol"],
    )
    mg = featurizer((rct, pdt))

    n_v = len(mg.V)
    n_e = len(mg.E)
    _common.check(
        mg.V.ndim == 2 and mg.V.shape[1] == featurizer.atom_fdim,
        "The reaction graph's atom feature matrix does not have atom_fdim columns",
        check='cgr atom feature shape',
        got=mg.V.shape,
        why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
    )
    _common.check(
        n_e % 2 == 0,
        'The reaction graph has an odd number of directed edges',
        check='cgr edge count even',
        why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
    )
    if n_e:
        _common.check(
            mg.E.shape[1] == featurizer.bond_fdim,
            "The reaction graph's bond feature matrix does not have bond_fdim columns",
            check='cgr bond feature shape',
            got=mg.E.shape,
            why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
        )
    _common.check(
        mg.edge_index.shape == (2, n_e),
        "The reaction graph's edge_index does not match its bond features",
        check='cgr edge_index shape',
        why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
    )
    _common.check(
        np.isfinite(mg.V).all() and np.isfinite(mg.E).all(),
        'Reaction graph features contain NaN or infinity',
        check='cgr finite features',
        why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
    )
    if n_e:
        _common.check(
            mg.edge_index.min() >= 0 and mg.edge_index.max() < n_v,
            "The reaction graph's edge_index points at an atom that does not exist",
            check='cgr edge_index in range',
            why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
        )
        rev = mg.rev_edge_index
        _common.check(
            (rev[rev] == np.arange(n_e)).all(),
            'In a reaction graph, the reverse of a reverse edge is not the edge itself',
            check='cgr reverse edge is an involution',
            why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
        )
        _common.check(
            (mg.edge_index[0, rev] == mg.edge_index[1]).all(),
            'In a reaction graph, a reverse edge does not start where its edge ends',
            check='cgr reverse edge swaps source',
            why='Every model trained on this graph learns from wrong atom or bond features, or crashes later in message passing.',
        )
    check_values(featurizer, mode, mg, rct, pdt)


if __name__ == "__main__":
    _common.run(test_one_input)
