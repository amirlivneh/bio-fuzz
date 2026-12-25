#!/usr/bin/env python3
"""Fuzz Biotite's ``BondList`` and what is computed from bonds, against a dictionary and NetworkX.

Each input is a set of bonds between a few atoms and a short program of operations (add, remove,
merge, index, concatenate, convert types). The model is a dictionary from atom pairs to bond types.
Checks:

1. After every operation the bond list holds what the dictionary holds, and every view of it
   (array, matrix, per-atom lists, graph, iteration) shows the same bonds.
2. Molecules, connected atoms and rotatable bonds equal the answers of NetworkX.
3. ``connect_via_distances`` finds exactly the pairs within the sum of the covalent radii plus the tolerance.
"""

import pickle

import btgen
import networkx as nx
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc

    btgen.use_ccd()

IMPORTS = btgen.IMPORTS
WHY = "Bonds decide what counts as one molecule, which atoms are neighbours and what is written to a file."
TYPES = btgen.BOND_NAMES
T = struc.BondType
PLAIN = {T.AROMATIC_SINGLE: T.SINGLE, T.AROMATIC_DOUBLE: T.DOUBLE, T.AROMATIC_TRIPLE: T.TRIPLE, T.AROMATIC: T.ANY}


def compare(b, n, model, what):
    want = {(i, j, int(t)) for (i, j), t in model.items()}
    got = {tuple(int(x) for x in row) for row in b.as_array()}
    harness.check(got == want and len(b.as_array()) == len(want), f"A BondList holds the wrong bonds after {what}", check=f"bonds after {what}", expected=sorted(want), got=sorted(got), why=WHY)
    harness.check(b.get_atom_count() == n and b.get_bond_count() == len(want), f"A BondList reports the wrong counts after {what}", check=f"counts after {what}", expected=(n, len(want)),
                  got=(b.get_atom_count(), b.get_bond_count()), why=WHY)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    if p.int(0, 5) == 5:
        return by_distance(p)
    n = p.int(1, 10)
    drawn = btgen.bonds(p, n)
    harness.code(f"bonds = {btgen.bond_code(n, drawn)}", imports=IMPORTS)
    b = btgen.bond_list(n, drawn)
    model = {(i, j): T[t] for i, j, t in drawn}
    compare(b, n, model, "creation")
    for _ in range(p.int(0, 6)):
        b, n, model = step(p, b, n, model)
    views(p, b, n, model)
    graph(p, b, n, model)


def step(p, b, n, model):
    op = p.int(0, 10)
    pair = lambda: (p.int(0, n - 1), p.int(0, n - 1))  # noqa: E731
    key = lambda i, j: (min(i, j), max(i, j))  # noqa: E731
    harness.feature("op", op)
    if n == 0:
        return b, n, model
    if op == 0:
        i, j = pair()
        t = T[p.pick(TYPES)]
        neg = p.int(0, 3) == 3  # negative indices count from the end
        x = i - n if neg else i
        if i == j:
            return b, n, model
        harness.code(f"bonds.add_bond({x}, {j}, struc.BondType.{t.name})")
        b.add_bond(x, j, t)
        model[key(i, j)] = t
        compare(b, n, model, "add_bond")
    elif op == 1:
        i, j = pair()
        if i == j:
            return b, n, model  # refused on purpose
        harness.code(f"bonds.remove_bond({i}, {j})")
        b.remove_bond(i, j)
        model.pop(key(i, j), None)
        compare(b, n, model, "remove_bond")
    elif op == 2:
        i = p.int(-n, n - 1)
        harness.code(f"bonds.remove_bonds_to({i})")
        b.remove_bonds_to(i)
        model = {k: t for k, t in model.items() if i % n not in k}
        compare(b, n, model, "remove_bonds_to")
    elif op in (3, 4):
        drawn = btgen.bonds(p, n)
        other = btgen.bond_list(n, drawn)
        theirs = {(i, j): T[t] for i, j, t in drawn}
        if op == 3:
            harness.code(f"bonds.remove_bonds({btgen.bond_code(n, drawn)})")
            b.remove_bonds(other)
            model = {k: t for k, t in model.items() if k not in theirs}
            compare(b, n, model, "remove_bonds")
        else:
            harness.code(f"bonds = bonds.merge({btgen.bond_code(n, drawn)})")
            b = b.merge(other)
            pairs = {tuple(int(x) for x in r[:2]) for r in b.as_array()}
            harness.check(pairs == set(model) | set(theirs), "Merging bond lists loses or adds a pair of atoms", check="merge: pairs", expected=sorted(set(model) | set(theirs)), got=sorted(pairs), why=WHY)
            # where both lists have the pair, the given list wins, unless it only says ANY
            merged = {**model, **theirs}
            got = {(int(i), int(j)): T(int(t)) for i, j, t in b.as_array()}
            wrong = {k: t for k, t in got.items() if t not in (model.get(k), theirs.get(k)) or (k not in model or k not in theirs) and t != merged[k]}
            harness.check(not wrong, "Merging bond lists changes a bond type", check="merge: types", expected=merged, got=wrong, why=WHY)
            model = got
    elif op == 5:
        kind = p.int(0, 3)
        if kind == 0:
            lo, hi, st = p.int(-n, n), p.int(-n, n), p.pick([None, 1, 2, -1])
            index, src = slice(lo, hi, st), f"{lo}:{hi}:{st}"
        elif kind == 1:
            mask = np.array([p.bool() for _ in range(n)])
            index, src = mask, f"np.array({mask.tolist()})"
        elif kind == 2:
            perm = list(range(n))
            for i in range(n - 1, 0, -1):
                j = p.int(0, i)
                perm[i], perm[j] = perm[j], perm[i]
            perm = perm[: p.int(0, n)]
            index, src = np.array(perm, dtype=int), f"np.array({perm}, dtype=int)"
        else:
            keep = [i - n for i in range(n) if p.bool()]
            index, src = np.array(keep, dtype=int), f"np.array({keep}, dtype=int)"
        harness.code(f"bonds = bonds[{src}]")
        b = b[index]
        kept = np.arange(n)[index].tolist()
        place = {old: new for new, old in enumerate(kept)}
        model = {key(place[i], place[j]): t for (i, j), t in model.items() if i in place and j in place}
        n = len(kept)
        compare(b, n, model, "indexing")
    elif op == 6 and n < 12:
        m = p.int(0, 5)
        drawn = btgen.bonds(p, m, 5)
        harness.code(f"bonds = bonds + {btgen.bond_code(m, drawn)}")
        other = btgen.bond_list(m, drawn)
        b = b + other if p.bool() else struc.BondList.concatenate([b, other])
        model = {**model, **{(i + n, j + n): T[t] for i, j, t in drawn}}
        n += m
        compare(b, n, model, "concatenation")
    elif op == 7 and n < 12:
        k = p.int(0, 3)
        harness.code(f"bonds.offset_indices({k})")
        b.offset_indices(k)
        model = {(i + k, j + k): t for (i, j), t in model.items()}
        n += k
        compare(b, n, model, "offset_indices")
    elif op == 8:
        which = p.pick(["remove_aromaticity", "remove_bond_order", "remove_kekulization"])
        harness.code(f"bonds.{which}()")
        getattr(b, which)()
        if which == "remove_aromaticity":
            model = {k: PLAIN.get(t, t) for k, t in model.items()}
        elif which == "remove_bond_order":
            model = {k: T.ANY for k in model}
        else:
            model = {k: T.AROMATIC if t in (T.AROMATIC_SINGLE, T.AROMATIC_DOUBLE, T.AROMATIC_TRIPLE) else t for k, t in model.items()}
        compare(b, n, model, which)
    elif op == 9:
        x, y = T[p.pick(TYPES)], T[p.pick(TYPES)]
        harness.code(f"bonds.convert_bond_type(struc.BondType.{x.name}, struc.BondType.{y.name})")
        b.convert_bond_type(x, y)
        model = {k: y if t == x else t for k, t in model.items()}
        compare(b, n, model, "convert_bond_type")
    elif op == 10:
        harness.code("import pickle; bonds = pickle.loads(pickle.dumps(bonds))")
        b = pickle.loads(pickle.dumps(b))
        compare(b, n, model, "pickling")
    return b, n, model


def views(p, b, n, model):
    harness.code("print(bonds.as_set(), bonds.adjacency_matrix(), bonds.bond_type_matrix(), bonds.get_all_bonds())")
    want = np.full((n, n), -1)
    for (i, j), t in model.items():
        want[i, j] = want[j, i] = int(t)
    harness.check(np.array_equal(b.adjacency_matrix(), want >= 0), "adjacency_matrix shows other bonds than the list has", check="adjacency_matrix", expected=(want >= 0).tolist(),
                  got=b.adjacency_matrix().tolist(), why=WHY)
    harness.check(np.array_equal(b.bond_type_matrix(), want), "bond_type_matrix shows other bonds than the list has", check="bond_type_matrix", expected=want.tolist(), got=b.bond_type_matrix().tolist(), why=WHY)
    partners, types = b.get_all_bonds()
    for i in range(n):
        mine = {(j, int(want[i, j])) for j in range(n) if want[i, j] >= 0}
        x, t = b.get_bonds(i)
        got = set(zip(np.asarray(x).tolist(), np.asarray(t).tolist()))
        harness.check(got == mine, "get_bonds shows other bonds than the list has", check="get_bonds", expected=sorted(mine), got=sorted(got), why=WHY)
        got = {(int(a), int(c)) for a, c in zip(partners[i], types[i]) if a != -1}
        harness.check(got == mine, "get_all_bonds shows other bonds than the list has", check="get_all_bonds", expected=sorted(mine), got=sorted(got), why=WHY)
    harness.check({tuple(map(int, x)) for x in b.as_set()} == {(i, j, int(t)) for (i, j), t in model.items()}, "as_set gives other bonds than the BondList has", check="as_set", why=WHY)
    c = b.copy()
    harness.check(c == b, "A copy of a BondList does not equal the original", check="copy equals", why=WHY)
    if model:
        i, j = p.pick(sorted(model))
        harness.check((i, j) in b and (j, i) in b, "A bond of a BondList is not found with the in operator", check="contains", expected=True, got=((i, j) in b, (j, i) in b), why=WHY)
        c.remove_bond(i, j)
        harness.check((i, j) in b and c != b, "Changing a copy of a BondList changes the original", check="copy is independent", why=WHY)


def graph(p, b, n, model):
    if n == 0:
        return
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(model)
    harness.code("print(struc.get_molecule_indices(bonds), struc.find_rotatable_bonds(bonds))")
    want = sorted(sorted(x) for x in nx.connected_components(g))
    got = sorted(sorted(np.asarray(x).tolist()) for x in struc.get_molecule_indices(b))
    harness.check(got == want, "get_molecule_indices gives other molecules than the bonds connect", check="molecules", expected=want, got=got, why=WHY)
    masks = struc.get_molecule_masks(b)
    harness.check(sorted(np.flatnonzero(m).tolist() for m in masks) == want, "get_molecule_masks differs from get_molecule_indices", check="molecule masks", expected=want,
                  got=[np.flatnonzero(m).tolist() for m in masks], why=WHY)
    root = p.int(0, n - 1)
    got = sorted(np.asarray(struc.find_connected(b, root)).tolist()) if hasattr(struc, "find_connected") else sorted(nx.node_connected_component(g, root))
    harness.check(got == sorted(nx.node_connected_component(g, root)), "find_connected gives other atoms than the bonds connect", check="find_connected", expected=sorted(nx.node_connected_component(g, root)), got=got,
                  why=WHY)
    if model:
        bridges = {tuple(sorted(e)) for e in nx.bridges(g)}
        want = sorted(k for k, t in model.items() if t == T.SINGLE and k in bridges and g.degree(k[0]) > 1 and g.degree(k[1]) > 1)
        got = sorted(tuple(map(int, r[:2])) for r in struc.find_rotatable_bonds(b).as_array())
        harness.check(got == want, "find_rotatable_bonds gives other bonds than the single bonds outside of rings", check="rotatable bonds", expected=want, got=got, why=WHY)


def by_distance(p):
    atoms, src = btgen.atoms(p, 1, 10, limit=4.0)
    atoms.element = np.array([p.pick(["C", "N", "O", "H", "S", "CL"]) for _ in range(atoms.array_length())], dtype="U2")
    tol = harness.setting("tolerance", p.pick([0.4, 0.0, 1.0]), 0.4)
    radii = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "CL": 1.02}
    periodic = harness.setting("periodic", p.bool(), False)
    side = 15.0
    if periodic:
        atoms.box = np.eye(3) * side
    harness.code(*src, f"atoms.element = np.array({atoms.element.tolist()!r}, dtype='U2')", f"atoms.box = {'np.eye(3) * 15.0' if periodic else None}",
                 f"print(struc.connect_via_distances(atoms, tolerance={tol}, inter_residue=False, periodic={periodic}))", imports=IMPORTS)
    X = atoms.coord.astype(float)
    n = len(X)
    residue = np.cumsum([0] + [any(atoms.get_annotation(k)[i] != atoms.get_annotation(k)[i - 1] for k in ("chain_id", "res_id", "ins_code")) for i in range(1, n)])
    want = set()
    for i in range(n):
        for j in range(i):
            d = X[i] - X[j]
            if periodic:
                d -= side * np.round(d / side)
            gap = np.linalg.norm(d) - (radii[atoms.element[i]] + radii[atoms.element[j]] + tol)
            if abs(gap) < 1e-3:
                return
            if gap < 0 and residue[i] == residue[j]:
                want.add((j, i))
    got = {tuple(map(int, r[:2])) for r in struc.connect_via_distances(atoms, tolerance=tol, inter_residue=False, periodic=periodic).as_array()}
    harness.check(got == want, "connect_via_distances finds other bonds than the covalent radii give", check=f"connect_via_distances (periodic={periodic})", expected=sorted(want), got=sorted(got), why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(6))
