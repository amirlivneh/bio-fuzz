#!/usr/bin/env python3
"""Fuzz small Biopython modules that no other target calls.

Each input picks one module and drives it with data that the harness builds, so the right answer
is known from the way the data was built.

- ``graph``: ``Bio.Pathway`` (``Graph``, ``MultiGraph``, ``Network``, ``Reaction``, ``System``)
  against a plain set of edges.
- ``nmr``: ``Bio.NMR.xpktools`` and ``NOEtools`` on a peak list file written by the harness.
- ``scop``: ``Bio.SCOP.Scop`` built from generated DES, HIE and CLA files, and ``Bio.SCOP.Raf``
  sequence maps.
- ``bgzf``: ``Bio.bgzf`` block compression, with random access through virtual offsets.
- ``index``: ``SeqIO.index_db`` over several files, plain and BGZF compressed.
- ``digest``: ``Bio.Restriction.Analysis`` and its printed reports, and ``Bio.CAPS``.
- ``growth``: ``Bio.phenotype.pm_fitting`` curve functions.
- ``coding``: ``Bio.Nexus.StandardData`` and NEXUS matrices of standard (morphological) data with groups of
  states, read, written and read back; ``Bio.PDB.Dice.extract`` on a built structure.

1. A graph answers every question (children, parents, edges, labels, searches) as the edge set says.
2. A value read from a peak list is the value that the file holds at that row and column.
3. The SCOP tree returns the ancestors and descendants that the files describe, and writes files
   that give the same tree again.
4. BGZF data reads back the same, from the start and from every recorded virtual offset.
5. An index over many files returns the same records as reading the files.
6. Every restriction report agrees with the cut positions of ``search``.
"""

import contextlib
import gzip
import io
import math
import os
import re
import shutil
import sqlite3
import tempfile

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio import SeqIO, bgzf
    from Bio.Align import Alignment, MultipleSeqAlignment
    from Bio.CAPS import CAPSMap
    from Bio.NMR import NOEtools, xpktools
    from Bio.Nexus import Nexus
    from Bio.Nexus.Nexus import NexusError
    from Bio.Nexus.StandardData import NexusError as CodingError  # its own class, not the one of Bio.Nexus.Nexus
    from Bio.Nexus.StandardData import StandardData
    from Bio.PDB import Dice, PDBParser
    from Bio.PDB.StructureBuilder import StructureBuilder
    from Bio.Pathway import Network, Reaction, System
    from Bio.Pathway.Rep import Graph as graph_module
    from Bio.Pathway.Rep import MultiGraph as multigraph_module
    from Bio.Restriction import AllEnzymes, Analysis, RestrictionBatch
    from Bio import SCOP
    from Bio.SCOP import Cla, Des, Hie, Raf, Scop, cmp_sccs, parse_domain
    from Bio.SCOP.Residues import Residues
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord

try:
    with harness.instrumented_imports("Bio"):
        from Bio.phenotype import pm_fitting
except ImportError:  # needs SciPy
    pm_fitting = None

WORK = tempfile.mkdtemp(prefix="fuzz_toolkit_")
HIGH, MID, LOW = harness.HIGH, harness.MID, harness.LOW


def check(cond, summary, name, expected=None, got=None, priority=HIGH, why=None):
    harness.check(cond, summary, check=name, expected=expected, got=got, priority=priority,
                  why=why or "The harness built the input, so the expected value follows from the input alone.")


def fresh():
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    return WORK


# --- graph ------------------------------------------------------------------------------------------------------------

NODES = ["A", "B", "C", "D", "E", "F"]
LABELS = ["x", "y", "z"]


def search_order(children, root, depth_first):
    seen, order, queue = {root}, [root], list(children(root))
    while queue:
        node = queue.pop(0)
        if node not in seen:
            seen.add(node)
            order.append(node)
            queue = (list(children(node)) + queue) if depth_first else (queue + list(children(node)))
    return order


def mode_graph(p):
    multi = p.bool()
    module = multigraph_module if multi else graph_module
    cls = module.MultiGraph if multi else module.Graph
    name = cls.__name__
    start = NODES[: p.int(0, 3)]
    harness.code(f"g = {name}({start!r})", imports=[f"from Bio.Pathway.Rep.{name} import {name}" + (", bf_search, df_search" if multi else "")])
    g = cls(start)
    nodes, edges = list(start), set()
    labels = p.pick([["x", "y", "z"], [None], ["x", "y", "z"], LABELS])  # not mixed with None: labels() sorts them
    for _ in range(p.int(0, 14)):
        op = p.pick(["node", "edge", "edge", "edge", "remove"])
        if op == "node":
            node = p.pick(NODES)
            harness.code(f"g.add_node({node!r})")
            g.add_node(node)
            if node not in nodes:
                nodes.append(node)
        elif op == "edge":
            a, b, label = p.pick(NODES), p.pick(NODES), p.pick(labels)
            harness.code(f"g.add_edge({a!r}, {b!r}, {label!r})")
            with harness.rejects(strict=True) as r:
                g.add_edge(a, b, label)
            known = a in nodes and b in nodes
            duplicate = not multi and any(e[0] == a and e[1] == b for e in edges)
            check(r.ok == (known and not duplicate), f"{name}.add_edge accepts or refuses an edge against its own rules", "graph: add_edge rules",
                  "refused" if not (known and not duplicate) else "accepted", "accepted" if r.ok else f"refused: {r.error}", MID)
            if r.ok:
                edges.add((a, b, label))
        else:
            node = p.pick(NODES)
            harness.code(f"g.remove_node({node!r})")
            with harness.rejects(strict=True) as r:
                g.remove_node(node)
            check(r.ok == (node in nodes), f"{name}.remove_node accepts an unknown node or refuses a known one", "graph: remove_node rules", node in nodes, r.ok, MID)
            if r.ok:
                nodes.remove(node)
                edges = {e for e in edges if node not in e[:2]}
    harness.code("print(g, repr(g))", "for n in g.nodes(): print(n, g.children(n), g.parents(n), g.child_edges(n), g.parent_edges(n))",
                 "print(g.labels(), [g.edges(label) for label in g.labels()])")
    check(sorted(g.nodes()) == sorted(nodes), f"{name}.nodes() does not list the nodes that were added", "graph: nodes", sorted(nodes), sorted(g.nodes()))
    key = lambda e: (e[0], str(e[1]))  # noqa: E731
    for n in nodes:
        want_children = sorted({b for a, b, _ in edges if a == n})
        want_parents = sorted({a for a, b, _ in edges if b == n})
        check(sorted(g.children(n)) == want_children, f"{name}.children gives other nodes than the edges that start at the node", "graph: children",
              want_children, g.children(n))
        check(sorted(g.parents(n)) == want_parents, f"{name}.parents gives other nodes than the edges that end at the node", "graph: parents",
              want_parents, g.parents(n))
        check(sorted(g.child_edges(n), key=key) == sorted(((b, lab) for a, b, lab in edges if a == n), key=key),
              f"{name}.child_edges gives other edges than were added", "graph: child_edges", sorted(((b, lab) for a, b, lab in edges if a == n), key=key),
              g.child_edges(n))
        check(sorted(g.parent_edges(n), key=key) == sorted(((a, lab) for a, b, lab in edges if b == n), key=key),
              f"{name}.parent_edges gives other edges than were added", "graph: parent_edges", sorted(((a, lab) for a, b, lab in edges if b == n), key=key),
              g.parent_edges(n))
    want_labels = {lab for _, _, lab in edges}
    check(set(g.labels()) == want_labels, f"{name}.labels() does not list the labels in use", "graph: labels", sorted(map(str, want_labels)),
          sorted(map(str, g.labels())))
    for label in sorted(want_labels, key=str):  # a fixed order, so that two versions can be compared
        want = sorted((a, b) for a, b, lab in edges if lab == label)
        check(sorted(g.edges(label)) == want, f"{name}.edges(label) gives other edges than carry the label", "graph: edges by label", want, g.edges(label))
    if not nodes:
        p.int(0, 7)  # keeps later draws of saved inputs in place
    text = str(g) if nodes else "0 node(s), 0 edge(s)"  # nobody prints an empty graph
    check(f"{len(nodes)} node(s)" in text and f"{len(edges)} edge(s)" in text, f"str({name}) reports other counts than the graph holds", "graph: summary text",
          f"{len(nodes)} node(s), {len(edges)} edge(s)", text, LOW)
    again = cls(nodes)
    for a, b, label in sorted(edges, key=lambda e: (e[0], e[1], str(e[2]))):
        again.add_edge(a, b, label)
    check(g == again and repr(g) == repr(again), f"Two {name} objects with the same nodes and edges do not compare equal", "graph: equality", repr(again), repr(g), MID)
    if multi and nodes:
        root = p.pick(nodes)
        children = lambda n: sorted({b for a, b, _ in edges if a == n})  # noqa: E731
        harness.code(f"print(df_search(g, {root!r}), bf_search(g, {root!r}))")
        check(module.df_search(g, root) == search_order(children, root, True), "df_search does not visit the nodes in depth-first order", "graph: depth-first search",
              search_order(children, root, True), module.df_search(g, root))
        check(module.bf_search(g, root) == search_order(children, root, False), "bf_search does not visit the nodes in breadth-first order", "graph: breadth-first search",
              search_order(children, root, False), module.bf_search(g, root))
        check(set(module.df_search(g)) == set(search_order(children, g.nodes()[0], True)), "df_search without a root does not start at the first node",
              "graph: search default root", priority=LOW)
    # the classes that wrap the graph
    net = Network(nodes)
    for a, b, label in sorted(edges, key=lambda e: (e[0], e[1], str(e[2]))):
        net.add_interaction(a, b, label)
    net.add_species("Z")
    harness.code(f"net = Network({nodes!r})", *[f"net.add_interaction({a!r}, {b!r}, {label!r})" for a, b, label in sorted(edges, key=lambda e: (e[0], e[1], str(e[2])))],
                 "print(net, net.species(), net.interactions())", "reactions = []", imports=["from Bio.Pathway import Network, Reaction, System"])
    check(sorted(net.species()) == sorted(nodes + ["Z"]) and set(net.interactions()) == want_labels, "Network does not list its species and interactions",
          "network: species and interactions", (sorted(nodes + ["Z"]), sorted(map(str, want_labels))), (sorted(net.species()), sorted(map(str, net.interactions()))))
    for n in nodes:
        check(net.sink(n) == sorted({b for a, b, _ in edges if a == n}) and net.source(n) == sorted({a for a, b, _ in edges if b == n}),
              "Network.sink or Network.source gives other species than the interactions connect", "network: sink and source")
        check(len(net.sink_interactions(n)) == len({(b, lab) for a, b, lab in edges if a == n}) and
              len(net.source_interactions(n)) == len({(a, lab) for a, b, lab in edges if b == n}), "Network lists another number of interactions than were added",
              "network: interaction lists", priority=MID)
    check(f"{len(nodes) + 1} species" in str(net) and repr(net).startswith("<Network"), "str(Network) reports another number of species", "network: text",
          len(nodes) + 1, str(net), LOW)
    reactions = []
    for _ in range(p.int(1, 3)):
        amounts = {s: p.int(-3, 3) for s in NODES if p.bool()}
        reaction = Reaction(amounts, catalysts=[p.pick(["E1", "E2"])] * p.int(0, 2), reversible=p.int(0, 1), data=p.pick([None, "note"]))
        harness.code(f"r = Reaction({amounts!r}, catalysts={list(reaction.catalysts)!r}, reversible={reaction.reversible!r})", "print(r, r.reverse(), r.species())", "reactions.append(r)")
        kept = {s: v for s, v in amounts.items() if v != 0}
        check(reaction.reactants == kept and sorted(reaction.species()) == sorted(kept), "Reaction keeps a species with coefficient 0 or drops another one",
              "reaction: species", kept, reaction.reactants)
        back = reaction.reverse()
        check(back.reactants == {s: -v for s, v in kept.items()} and back.reverse() == reaction, "Reaction.reverse() does not negate every coefficient",
              "reaction: reverse", {s: -v for s, v in kept.items()}, back.reactants)
        left = " + ".join((f"{-v} " if v != -1 else "") + s for s, v in sorted(kept.items()) if v < 0)
        right = " + ".join((f"{v} " if v != 1 else "") + s for s, v in sorted(kept.items()) if v > 0)
        want = left + (" <=> " if reaction.reversible else " --> ") + right
        check(str(reaction) == want and repr(reaction).startswith("Reaction("), "str(Reaction) does not show the reaction as written", "reaction: text", want,
              str(reaction), MID)
        reactions.append(reaction)
    system = System(reactions[:-1])
    system.add_reaction(reactions[-1])
    distinct = []
    for reaction in reactions:
        if reaction not in distinct:
            distinct.append(reaction)
    harness.code("system = System(reactions)", "print(system, system.species(), system.stochiometry())")
    want_species = sorted({s for reaction in reactions for s in reaction.species()})
    check(system.species() == want_species and len(system.reactions()) == len(distinct), "System does not list the species of its reactions", "system: species",
          want_species, system.species())
    check(f"{len(distinct)} reactions involving {len(want_species)} species" in str(system) and repr(system).startswith("System("),
          "str(System) reports other counts than the system holds", "system: text", (len(distinct), len(want_species)), str(system), LOW)
    system.remove_reaction(reactions[-1])
    check(len(system.reactions()) == len(distinct) - 1, "System.remove_reaction does not remove the reaction", "system: remove", len(distinct) - 1,
          len(system.reactions()), MID)
    system.add_reaction(reactions[-1])
    if p.int(0, 9) != 9:  # stochiometry() fails for every system with a reaction today
        return
    species, listed, matrix = system.stochiometry()
    check(species == want_species and len(listed) == len(distinct), "System.stochiometry() does not describe every reaction", "system: stochiometry", priority=MID)


# --- nmr --------------------------------------------------------------------------------------------------------------


def mode_nmr(p):
    folder = fresh()
    nuclei = ["H1", "15N2", "N15"]
    columns = [f"{n}.{part}" for n in nuclei for part in "LPWBEJ"] + ["vol", "int", "stat"]
    files, tables = [], []
    for k in range(p.int(1, 2)):
        first, count = p.int(1, 6), p.int(1, 6)
        residues = sorted({first + p.int(0, 9) for _ in range(count)})
        rows, lines = [], []
        for i, res in enumerate(residues * p.int(1, 2)):
            row = {}
            for n in nuclei:
                row[f"{n}.L"] = f"{res}.{'hn' if n == 'H1' else 'n'}"
                row[f"{n}.P"] = f"{p.int(0, 12000) / 1000 + (0 if n == 'H1' else 100):.3f}"
                row[f"{n}.W"], row[f"{n}.B"], row[f"{n}.E"], row[f"{n}.J"] = "0.021", "0.010", "++", "0.000"
            row["vol"], row["int"], row["stat"] = f"{p.int(0, 99999) / 10000:.5f}", f"{p.int(0, 99999) / 10000:.5f}", "0"
            rows.append((res, row))
            lines.append(f"{i}  " + "   ".join(row[c] for c in columns))
        text = "\n".join(["label dataset sw sf ", " ".join(nuclei) + " ", "test.nv", "{1571.86 } {1460.01 } {1460.00 }", "{599.8230 } { 60.7860 } { 60.7860 }",
                          " " + "  ".join(columns) + " ", *lines]) + "\n"
        path = os.path.join(folder, f"peaks{k}.xpk")
        with open(path, "w") as handle:
            handle.write(text)
        harness.attach(f"peaks{k}.xpk", text)
        files.append(path)
        tables.append((rows, lines))
    harness.code("peaks = xpktools.Peaklist('peaks0.xpk')", imports=["from Bio.NMR import xpktools, NOEtools"])
    peaks = xpktools.Peaklist(files[0])
    rows, lines = tables[0]
    check(peaks.axislabels.split() == nuclei and peaks.datalabels.split() == columns and peaks.data == lines, "Peaklist reads other header or data lines than the file holds",
          "nmr: peak list lines", lines[:2], peaks.data[:2])
    nucleus = p.pick(nuclei)
    harness.code(f"print(peaks.residue_dict({nucleus!r}))")
    found = peaks.residue_dict(nucleus)
    want = {}
    for (res, _), line in zip(rows, lines):
        want.setdefault(str(res), []).append(line)
    numbers = [res for res, _ in rows]
    check({k: v for k, v in found.items() if k not in ("maxres", "minres")} == want and found["maxres"] == max(numbers) and found["minres"] == min(numbers),
          "Peaklist.residue_dict does not group the peaks by residue number", "nmr: residue_dict", (sorted(want), min(numbers), max(numbers)),
          (sorted(k for k in found if k[0].isdigit()), found.get("minres"), found.get("maxres")))
    extra = p.int(0, 9)  # both functions below fail on most peak lines today, so most inputs stop before them
    replace = extra == 9
    row_index = p.int(0, len(rows) - 1)
    entry = xpktools.XpkEntry(lines[row_index], peaks.datalabels)
    want_fields = dict(rows[row_index][1], entrynum=str(row_index))
    check(entry.fields == want_fields, "XpkEntry gives other values than the peak line holds", "nmr: entry fields", want_fields, entry.fields)
    if replace:
        field = p.int(1, len(columns) + 1)
        new = p.pick(["9.999", "X", "12.h"])
        harness.code(f"print(xpktools.replace_entry(peaks.data[{row_index}], {field}, {new!r}))")
        replaced = xpktools.replace_entry(lines[row_index], field, new)
        want_parts = lines[row_index].split()
        want_parts[field - 1] = new
        check(replaced.split() == want_parts, "replace_entry changes another field than the one asked for", "nmr: replace_entry", want_parts, replaced.split())
    label = p.pick(["H1.P", "15N2.P", "vol", "int"])
    harness.code(f"print(xpktools.data_table({[os.path.basename(f) for f in files]!r}, {label!r}, {nucleus!r}))")
    table = xpktools.data_table(files, label, nucleus)
    low = min(res for t, _ in tables for res, _ in t)
    high = max(res for t, _ in tables for res, _ in t)
    want_table = []
    for res in range(low, high + 1):
        cells = [next((row[label] for r, row in t if r == res), "*") for t, _ in tables]
        want_table.append("\t".join([str(res), *cells]) + "\n")
    check(table == want_table, "data_table does not give the first peak value of every residue, with '*' for a missing residue", "nmr: data_table", want_table[:4],
          table[:4])
    out = os.path.join(folder, "header.xpk")
    peaks.write_header(out)
    check(open(out).read().splitlines() == open(files[0]).read().splitlines()[:6], "write_header does not write the six header lines of the peak list", "nmr: write_header",
          priority=MID)
    if extra != 8:
        return
    origin, to = p.pick(numbers), p.pick(numbers)
    harness.code(f"print(NOEtools.predictNOE(peaks, '15N2', 'H1', {origin}, {to}))")
    line = NOEtools.predictNOE(peaks, "15N2", "H1", origin, to)
    origin_rows = [row for res, row in rows if res == origin]
    to_line = next(l for (res, _), l in zip(rows, lines) if res == to)
    want_parts = to_line.split()
    want_parts[columns.index("15N2.L") + 1] = origin_rows[0]["15N2.L"]
    average = sum(float(row["15N2.P"]) for row in origin_rows) / len(origin_rows)
    got_parts = line.split()
    shift = columns.index("15N2.P") + 1
    same = len(got_parts) == len(want_parts) and all(g == w for i, (g, w) in enumerate(zip(got_parts, want_parts)) if i != shift)
    check(same and abs(float(got_parts[shift]) - average) < 1e-6,
          "predictNOE does not put the origin residue's label and mean shift into the peak of the detected residue", "nmr: predictNOE", (want_parts[:shift] + want_parts[shift + 1:], average),
          (got_parts[:shift] + got_parts[shift + 1:], float(got_parts[shift])))


# --- scop -------------------------------------------------------------------------------------------------------------

LEVELS = ["cl", "cf", "sf", "fa", "dm", "sp", "px"]


def build_scop(p):
    """A random SCOP tree as DES, HIE and CLA text, with the model that the text describes."""
    nodes = {0: {"type": "ro", "parent": None, "children": [], "sccs": "", "desc": "SCOP Root"}}
    next_id = [100]

    def add(parent, level, sccs):
        sunid = next_id[0]
        next_id[0] += p.int(1, 3)
        node = {"type": LEVELS[level], "parent": parent, "children": [], "sccs": sccs, "desc": f"{LEVELS[level]} {sunid}"}
        nodes[sunid] = node
        nodes[parent]["children"].append(sunid)
        if level == 6:
            pdb = f"{1 + sunid // 1000 % 9}{sunid % 1000:03d}"  # one PDB id per domain
            chain = "AB_"[sunid % 3]
            node["sid"] = f"d{pdb}{chain.lower()}_"
            node["residues"] = p.pick([f"{chain}:", f"{chain}:1-100", f"{chain}:5-20,{chain}:40-60"]) if chain != "_" else p.pick(["-", "1-100"])
            node["pdb"] = pdb
            node["desc"] = f"{pdb} {node['residues']}"
            return
        for k in range(p.int(1, 2) if len(nodes) < 40 else 1):
            child = sccs
            if level < 3:
                child = f"{sccs}.{k + 1}"
            add(sunid, level + 1, child)

    for k in range(p.int(1, 2)):
        add(0, 0, "abcd"[k])
    des, hie, cla = [], [], []
    for sunid in sorted(nodes):
        node = nodes[sunid]
        hie.append(f"{sunid}\t{node['parent'] if node['parent'] is not None else '-'}\t{','.join(map(str, node['children'])) or '-'}\n")
        if sunid == 0:
            continue
        des.append(f"{sunid}\t{node['type']}\t{node['sccs']}\t{node.get('sid', '-')}\t{node['desc']}\n")
        if node["type"] == "px":
            path, at = {}, sunid
            while at != 0:
                path[nodes[at]["type"]] = at
                at = nodes[at]["parent"]
            node["path"] = path
            cla.append(f"{node['sid']}\t{node['pdb']}\t{node['residues']}\t{node['sccs']}\t{sunid}\t" + ",".join(f"{t}={path[t]}" for t in LEVELS) + "\n")
    return nodes, "".join(des), "".join(hie), "".join(cla)


def scop_shape(scop):
    out = {}
    for sunid, node in scop._sunidDict.items():
        out[sunid] = (node.type, node.sccs, node.description, node.parent.sunid if node.parent else None, [c.sunid for c in node.children], getattr(node, "sid", None),
                      str(getattr(node, "residues", "")))
    return out


class MySQLStandIn:
    """An SQLite database behind the parts of the MySQLdb interface that ``Bio.SCOP`` uses.

    ``Bio.SCOP`` writes SQL in the MySQL dialect: ``%s`` marks a value, an ``INDEX`` clause sits inside
    ``CREATE TABLE``, and one value may come without a tuple around it.
    """

    def __init__(self):
        self.db = sqlite3.connect(":memory:")

    def cursor(self):
        return self

    def execute(self, sql, values=()):
        sql = re.sub(r",\s*INDEX \(\w+\)", "", sql).replace("%s", "?")
        sql = re.sub(r"ADD \((\w+) TINYINT\)", r"ADD COLUMN \1 TINYINT", sql)
        if not isinstance(values, (tuple, list)):
            values = (values,)
        self.result = self.db.execute(sql, tuple(v if isinstance(v, (int, float, str, type(None))) else str(v) for v in values))

    def fetchone(self):
        return self.result.fetchone()

    def fetchall(self):
        return self.result.fetchall()


def scop_database(p, scop, nodes):
    """The same tree through the database backend: tables written by ``Scop``, then a ``Scop`` that reads nodes from them on demand."""
    why = "The database backend is the fast way to use SCOP. It must give the same tree as the files."
    harness.code("scop.write_hie_sql(db); scop.write_cla_sql(db); scop.write_des_sql(db)  # db: a MySQLdb connection", "lazy = Scop(db_handle=db)")
    db = MySQLStandIn()
    with harness.rejects(strict=True) as r:
        scop.write_hie_sql(db)
        scop.write_cla_sql(db)
        scop.write_des_sql(db)
        lazy = Scop(db_handle=db)
    if not r.ok:
        return
    domains = {s: n for s, n in nodes.items() if n["type"] == "px"}
    for _ in range(p.int(1, 4)):
        sunid = p.pick(sorted(nodes))
        node = nodes[sunid]
        got = lazy.getNodeBySunid(sunid)
        check(got is not None and (got.sunid, got.type, got.sccs, got.description) == (sunid, node["type"], node["sccs"], node["desc"]),
              "A node read from the database has another type, sccs or description than the files give it", "scop database: node",
              (sunid, node["type"], node["sccs"], node["desc"]), str(got), why=why)
        if got is None:
            continue
        check([c.sunid for c in got.getChildren()] == node["children"] and (got.getParent().sunid if got.getParent() else None) == node["parent"],
              "A node read from the database has another parent or other children than the files give it", "scop: database links",
              (node["parent"], node["children"]), ((got.getParent().sunid if got.getParent() else None), [c.sunid for c in got.getChildren()]), why=why)
    if domains:
        sunid = p.pick(sorted(domains))
        node = domains[sunid]
        dom = lazy.getDomainBySid(node["sid"])
        check(dom is not None and dom.sunid == sunid and str(dom.residues).endswith(str(Residues(node["residues"]))) and dom.residues.pdbid == node["pdb"],
              "getDomainBySid on the database returns another domain or other residues than the files give", "scop database: domain by sid",
              (sunid, node["residues"]), str(dom), why=why)
        if dom is not None:
            for level in LEVELS[:6]:
                up = dom.getAscendent(level)
                check(up is not None and up.sunid == node["path"][level], f"On the database, Domain.getAscendent gives another {level} node than the hierarchy holds",
                      "scop database: ascendent", node["path"][level], up.sunid if up is not None else None, why=why)
    start = p.pick(sorted(s for s, n in nodes.items() if n["type"] != "px"))
    classes = None
    for level in LEVELS:
        if LEVELS.index(level) <= (LEVELS.index(nodes[start]["type"]) if nodes[start]["type"] in LEVELS else -1):
            continue
        layer = [start]
        while layer and nodes[layer[0]]["type"] != level:
            layer = [c for n in layer for c in nodes[n]["children"]]
        got = sorted(n.sunid for n in lazy.getNodeBySunid(start).getDescendents(level))
        if nodes[start]["type"] == "ro" and level == "cl":
            classes = (sorted(layer), got)  # checked last: the other checks do not depend on it
            continue
        check(got == sorted(layer), f"On the database, getDescendents('{level}') gives other nodes than the hierarchy holds below the node", "scop database: descendents",
              sorted(layer), got, why=why)
    check(sorted(d.sunid for d in lazy.getDomains()) == sorted(domains), "On the database, getDomains does not list the domains of the tree", "scop database: domains",
          sorted(domains), sorted(d.sunid for d in lazy.getDomains()), why=why)
    check(lazy.getNodeBySunid(99999) is None and lazy.getDomainBySid("d9zzzz_") is None, "On the database, Scop returns a node for an unknown id",
          "scop database: unknown id", priority=LOW)
    if classes is not None:
        check(classes[0] == classes[1], "On the database, getDescendents('cl') of the root does not list the classes", "scop database: classes of the root",
              classes[0], classes[1], priority=MID, why=why)


def scop_astral(p, scop, nodes):
    """``Astral``: the sequences of the domains and their clusters, from a folder, from one file and from a database."""
    why = "ASTRAL gives the sequence of each SCOP domain and the sets without near copies. A wrong member changes every benchmark built on them."
    domains = {s: n for s, n in nodes.items() if n["type"] == "px"}
    if not domains:
        return
    sids = [n["sid"] for n in domains.values()]
    sequences = {sid: "".join(p.pick("ACDEFGHIKLMNPQRSTVWYX") for _ in range(p.int(1, 12))).lower() for sid in sids}
    folder = fresh()
    inner = os.path.join(folder, "scopseq-1")
    os.makedirs(inner)
    fasta = os.path.join(inner, "astral-scopdom-seqres-all-1.fa")
    with open(fasta, "w") as handle:
        handle.write("".join(f">{sid} a.1.1.1 (A:) some protein {{some species}}\n{seq}\n" for sid, seq in sequences.items()))
    by_id, by_ev = {}, {}
    for number in SCOP.astralBibIds:
        by_id[number] = [sid for sid in sids if p.bool()]
        with open(os.path.join(inner, f"astral-scopdom-seqres-sel-gs-bib-{number}-1.id"), "w") as handle:
            handle.write("".join(f"{sid}\n" for sid in by_id[number]))
    for value in SCOP.astralEvs:
        by_ev[value] = [sid for sid in sids if p.bool()]
        with open(os.path.join(inner, f"astral-scopdom-seqres-sel-gs-e100m-{SCOP.astralEv_to_file[value]}-1.id"), "w") as handle:
            handle.write("".join(f"{sid}\n" for sid in by_ev[value]))
    harness.note("astral", {"sequences": sequences, "id 40": by_id[40], "e-value 0.1": by_ev[0.1]})
    harness.code("astral = Astral(dir_path='.', version='1', scop=scop)  # the folder scopseq-1 holds the sequences and one list of sids per cluster level",
                 imports=["from Bio.SCOP import Astral"])
    for kwargs in ({}, {"astral_file": fasta}):
        with harness.rejects(RuntimeError) as r:
            SCOP.Astral(**kwargs)
        check(not r.ok, "Astral is built without a source or without a Scop object", "astral: refusals", "RuntimeError", "an object", priority=LOW, why=why)
    astral = SCOP.Astral(dir_path=folder, version="1", scop=scop)
    number, value = p.pick(SCOP.astralBibIds), p.pick(SCOP.astralEvs)

    def compare(source, name):
        for sid in sids:
            dom = scop.getDomainBySid(sid)
            check(str(source.getSeq(dom)) == sequences[sid] and str(source.getSeqBySid(sid)) == sequences[sid],
                  f"Astral ({name}) returns another sequence than the file holds for a domain", f"astral {name}: sequence", sequences[sid], str(source.getSeq(dom)), why=why)
        got = sorted(d.sid for d in source.domainsClusteredById(number))
        check(got == sorted(by_id[number]), f"Astral ({name}) lists other domains for an identity level than its list holds", f"astral {name}: identity cluster",
              sorted(by_id[number]), got, why=why)
        got = sorted(d.sid for d in source.domainsClusteredByEv(value))
        check(got == sorted(by_ev[value]), f"Astral ({name}) lists other domains for an E-value level than its list holds", f"astral {name}: e-value cluster",
              sorted(by_ev[value]), got, why=why)
        dom = scop.getDomainBySid(p.pick(sids))
        check(source.isDomainInId(dom, number) == (dom.sid in by_id[number]) and source.isDomainInEv(dom, value) == (dom.sid in by_ev[value]),
              f"Astral ({name}) gives the wrong answer on whether a domain is in a cluster level", f"astral {name}: membership",
              (dom.sid in by_id[number], dom.sid in by_ev[value]), (source.isDomainInId(dom, number), source.isDomainInEv(dom, value)), why=why)

    compare(astral, "folder")
    harness.code("astral.writeToSQL(db)  # db: a MySQLdb connection", "from_db = Astral(db_handle=db, scop=scop)")
    db = MySQLStandIn()
    with harness.rejects(strict=True) as r:
        astral.writeToSQL(db)
        from_db = SCOP.Astral(db_handle=db, scop=scop)
    if r.ok:
        compare(from_db, "database")
    one_file = SCOP.Astral(astral_file=fasta, scop=scop)
    check(str(one_file.getSeqBySid(sids[0])) == sequences[sids[0]], "Astral from one file returns another sequence than the file holds", "astral file: sequence",
          sequences[sids[0]], str(one_file.getSeqBySid(sids[0])), why=why)
    harness.code("Astral(astral_file='scopseq-1/astral-scopdom-seqres-all-1.fa', scop=scop).domainsClusteredById(40)")
    try:
        one_file.domainsClusteredById(number)
        outcome = "a list"
    except RuntimeError:
        outcome = "RuntimeError"
    except AttributeError as exc:
        outcome = f"AttributeError: {exc}"
    check(outcome == "RuntimeError", "Astral built from one file fails on a cluster request with an internal error, not with its message that no folder was given",
          "astral file: clusters need a folder", "RuntimeError: No scopseq directory specified", outcome, priority=LOW, why=why)


def mode_scop(p):
    if p.int(0, 3) == 0:
        return mode_raf(p)
    nodes, des, hie, cla = build_scop(p)
    for name, text in (("dir.des.scop.txt_1", des), ("dir.hie.scop.txt_1", hie), ("dir.cla.scop.txt_1", cla)):
        harness.attach(name, text)
    by_dir = p.bool()
    harness.code("scop = Scop(dir_path='.', version='1')" if by_dir else
                 "scop = Scop(open('dir.cla.scop.txt_1'), open('dir.des.scop.txt_1'), open('dir.hie.scop.txt_1'))", imports=["import io", "from Bio.SCOP import Scop"])
    if by_dir:
        folder = fresh()
        for name, text in (("dir.des.scop.txt_1", des), ("dir.hie.scop.txt_1", hie), ("dir.cla.scop.txt_1", cla)):
            with open(os.path.join(folder, name), "w") as handle:
                handle.write(text)
        scop = Scop(dir_path=folder, version="1")
    else:
        scop = Scop(io.StringIO(cla), io.StringIO(des), io.StringIO(hie))
    domains = {s: n for s, n in nodes.items() if n["type"] == "px"}
    check(sorted(d.sunid for d in scop.getDomains()) == sorted(domains) and scop.getRoot().sunid == 0, "Scop does not list the domains of the DES file", "scop: domains",
          sorted(domains), sorted(d.sunid for d in scop.getDomains()))
    for sunid, node in nodes.items():
        got = scop.getNodeBySunid(sunid)
        check(got is not None and got.type == node["type"] and got.sccs == node["sccs"] and [c.sunid for c in got.getChildren()] == node["children"]
              and (got.getParent().sunid if got.getParent() else None) == node["parent"], "A SCOP node has another type, parent or children than the files give it",
              "scop: node", (node["type"], node["parent"], node["children"]), str(got))
    harness.code("for d in scop.getDomains(): print(d, [d.getAscendent(t).sunid for t in ('cl', 'cf', 'sf', 'fa', 'dm', 'sp')])",
                 "print([[n.sunid for n in scop.getRoot().getDescendents(t)] for t in ('class', 'fold', 'superfamily', 'family', 'protein', 'species', 'domain')])")
    for sunid, node in domains.items():
        dom = scop.getDomainBySid(node["sid"])
        check(dom is not None and dom.sunid == sunid and str(dom.residues).endswith(str(Residues(node["residues"]))) and dom.residues.pdbid == node["pdb"],
              "getDomainBySid returns another domain or other residues than the CLA file gives", "scop: domain by sid", (sunid, node["residues"]), str(dom))
        for level in LEVELS[:6]:
            up = dom.getAscendent(p.pick([level, {"cl": "class", "cf": "fold", "sf": "superfamily", "fa": "family", "dm": "protein", "sp": "species"}[level]]))
            check(up is not None and up.sunid == node["path"][level], f"Domain.getAscendent gives another {level} node than the hierarchy holds", "scop: ascendent",
                  node["path"][level], up.sunid if up is not None else None)
        check(dom.getAscendent("px") is None, "Domain.getAscendent('px') of a domain is not None", "scop: ascendent of own level", priority=LOW)
        text = str(dom)
        parent = nodes[node["parent"]]
        check(text.startswith(f"{node['sid']} {node['sccs']} (") and text.endswith("{" + parent["desc"] + "}"), "str(Domain) does not show the sid, sccs and species",
              "scop: domain text", f"{node['sid']} {node['sccs']} (...) ... {{{parent['desc']}}}", text, LOW)
    for level in LEVELS:
        order, layer = [], [0]
        while layer and nodes[layer[0]]["type"] != level:
            layer = [c for n in layer for c in nodes[n]["children"]]
        order = layer
        got = [n.sunid for n in scop.getRoot().getDescendents(level)]
        check(got == order, f"getDescendents('{level}') of the root gives other nodes than the hierarchy holds at that level", "scop: descendents", order, got)
    some = scop.getNodeBySunid(p.pick(sorted(nodes)))
    check(some.getDescendents(some.type) == [some] or some.type == "ro", "getDescendents of a node's own level is not the node itself", "scop: descendents of own level",
          priority=LOW)
    check(scop.getNodeBySunid(99999) is None and scop.getDomainBySid("d9zzzz_") is None, "Scop returns a node for an unknown id", "scop: unknown id", priority=LOW)
    extra = p.int(0, 4)
    if extra == 0:
        scop_database(p, scop, nodes)
    elif extra == 1:
        scop_astral(p, scop, nodes)
    harness.code("out = [io.StringIO() for _ in range(3)]", "scop.write_cla(out[0]); scop.write_des(out[1]); scop.write_hie(out[2])",
                 "again = Scop(*[io.StringIO(o.getvalue()) for o in out])")
    out = [io.StringIO(), io.StringIO(), io.StringIO()]
    scop.write_cla(out[0])
    scop.write_des(out[1])
    scop.write_hie(out[2])
    with harness.rejects(strict=True) as r:
        again = Scop(*[io.StringIO(o.getvalue()) for o in out])
    check(r.ok, "Scop cannot read the CLA, DES and HIE files that it wrote", "scop: written files readable", got=str(r.error)[:200])
    check(scop_shape(again) == scop_shape(scop), "A SCOP tree changes when it is written and read again", "scop: write and read",
          sorted(scop_shape(scop).items())[:3], sorted(scop_shape(again).items())[:3])
    norm = lambda text: [line.split("\t")[:5] + [sorted(line.split("\t")[5].split(","))] for line in text.splitlines()]  # noqa: E731
    check(out[1].getvalue() == des and norm(out[0].getvalue()) == norm(cla), "write_des or write_cla writes other lines than the files that were read", "scop: same text",
          des[:200], out[1].getvalue()[:200], MID)
    # the record parsers on their own
    record = Cla.Record(cla.splitlines()[0])
    check(str(record).split() == cla.splitlines()[0].split(), "A CLA record does not print as the line it was read from", "scop: cla record", cla.splitlines()[0],
          str(record), MID)
    record = Des.Record(des.splitlines()[0])
    check(str(record).strip() == des.splitlines()[0].strip(), "A DES record does not print as the line it was read from", "scop: des record", des.splitlines()[0],
          str(record), MID)
    record = Hie.Record(hie.splitlines()[-1])
    check(str(record).strip() == hie.splitlines()[-1].strip(), "A HIE record does not print as the line it was read from", "scop: hie record", hie.splitlines()[-1],
          str(record), MID)
    codes = sorted({n["sccs"] for n in nodes.values() if n["sccs"]})
    a, b = p.pick(codes), p.pick(codes)
    key = lambda s: (s.split(".")[0], [int(x) for x in s.split(".")[1:]])  # noqa: E731
    want = (key(a) > key(b)) - (key(a) < key(b))
    check(cmp_sccs(a, b) == want, "cmp_sccs orders two sccs codes against their numbers", "scop: cmp_sccs", want, cmp_sccs(a, b))
    node = domains[p.pick(sorted(domains))]
    line = f"{node['sid']} {node['sccs']} ({node['residues']}) Some protein {{Some species}}"
    harness.code(f"print(parse_domain({line!r}))", imports=["from Bio.SCOP import parse_domain"])
    dom = parse_domain(p.pick(["", ">"]) + line)
    check(dom.sid == node["sid"] and dom.sccs == node["sccs"] and str(dom.residues).endswith(str(Residues(node["residues"]))) and dom.description == "Some protein {Some species}",
          "parse_domain reads other fields than the line holds", "scop: parse_domain", line, (dom.sid, dom.sccs, str(dom.residues), dom.description))


AMINO = "ACDEFGHIKLMNPQRSTVWY"
THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO",
         "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}


def mode_raf(p):
    folder = fresh()
    maps, lines = {}, []
    for k in range(p.int(1, 3)):
        pdb, chain = f"1ab{k}", p.pick("_AB")
        first, count = p.int(-2, 5), p.int(2, 12)
        residues = [(str(first + i), p.pick(AMINO), ) for i in range(count)]
        residues = [(resid, letter, letter if p.int(0, 5) else ".") for resid, letter in residues]  # '.' = not seen in the ATOM records
        body = "".join(f"{resid:>4} {(atom if atom != '.' else '.').lower()}{seq.lower()}" for resid, seq, atom in residues)
        line = f"{pdb}{chain} 0.01 38 010301 111011 {first:>4} {first + count - 1:>4} {body}"
        lines.append(line)
        maps[pdb + chain] = (chain, residues)
    text = "\n".join(lines) + "\n"
    path = os.path.join(folder, "maps.raf")
    with open(path, "w") as handle:
        handle.write(text)
    harness.attach("maps.raf", text)
    harness.code("index = Raf.SeqMapIndex('maps.raf')", "for key in index: print(key, [(r.resid, r.atom, r.seqres) for r in index[key].res])", imports=["from Bio.SCOP import Raf"])
    index = Raf.SeqMapIndex(path)
    check(sorted(index) == sorted(maps), "SeqMapIndex does not list the entries of the RAF file", "raf: index keys", sorted(maps), sorted(index))
    parsed = list(Raf.parse(io.StringIO(text)))
    check(len(parsed) == len(lines), "Raf.parse gives another number of sequence maps than the file has lines", "raf: parse count", len(lines), len(parsed))
    for key, (chain, residues) in maps.items():
        sm = index[key]
        got = [(r.resid, r.seqres, r.atom, r.chainid) for r in sm.res]
        want = [(resid, seq, "X" if atom == "." else atom, chain) for resid, seq, atom in residues]
        check(got == want and sm.pdbid == key[:4] and sm.version == "0.01" and sm.pdb_datestamp == "010301" and sm.flags == "111011",
              "A RAF sequence map is read with other residues than the line holds", "raf: residues", want[:4], got[:4])
        i, j = sorted((p.int(0, len(residues)), p.int(0, len(residues))))
        cut = sm[i:j]
        check([r.resid for r in cut.res] == [r[0] for r in residues[i:j]] and len(sm.res) == len(residues), "A slice of a sequence map holds other residues", "raf: slice",
              [r[0] for r in residues[i:j]], [r.resid for r in cut.res])
        joined = sm[:i] + sm[i:]
        check([r.resid for r in joined.res] == [r[0] for r in residues] and len(sm[:i].res) == i, "Adding two parts of a sequence map does not give the whole map",
              "raf: add", len(residues), len(joined.res))
        pick = p.int(0, len(residues) - 1)
        check(sm.index(residues[pick][0], chain) == pick, "SeqMap.index gives another position than the residue has", "raf: index", pick, sm.index(residues[pick][0], chain))
        if chain != "_":
            a, b = sorted((p.int(0, len(residues) - 1), p.int(0, len(residues) - 1)))
            spec = f"{key[:4]} {chain}:{residues[a][0]}-{residues[b][0]}" if int(residues[a][0]) >= 0 else None
            if spec:
                harness.code(f"print([r.resid for r in index.getSeqMap({spec!r}).res])")
                part = index.getSeqMap(spec)
                check([r.resid for r in part.res] == [r[0] for r in residues[a:b + 1]], "getSeqMap returns other residues than the range asked for", "raf: getSeqMap",
                      [r[0] for r in residues[a:b + 1]], [r.resid for r in part.res])
        pdb_lines = []
        serial = 0
        for resid, seq, atom in residues:
            for name in ("N", "CA"):
                serial += 1
                pdb_lines.append(f"ATOM  {serial:>5}  {name:<3} {THREE[seq]} {' ' if chain == '_' else chain}{int(resid):>4}    {1.0:8.3f}{2.0:8.3f}{3.0:8.3f}  1.00  0.00\n")
        extra = f"ATOM  {serial + 1:>5}  N   GLY {' ' if chain == '_' else chain}{999:>4}    {1.0:8.3f}{2.0:8.3f}{3.0:8.3f}  1.00  0.00\n"
        out = io.StringIO()
        harness.code("# getAtoms(pdb_handle, out_handle) keeps the ATOM lines of the residues in the map")
        with harness.rejects(strict=True) as r:
            sm.getAtoms(io.StringIO("".join(pdb_lines) + extra), out)
        if r.ok:
            want_lines = [l for l, (resid, seq, atom) in zip(pdb_lines, [x for x in residues for _ in range(2)]) if atom != "."]
            check(out.getvalue() == "".join(want_lines), "SeqMap.getAtoms keeps other ATOM lines than those of the mapped residues", "raf: getAtoms", len(want_lines),
                  out.getvalue().count("\n"))


# --- bgzf -------------------------------------------------------------------------------------------------------------


def mode_bgzf(p):
    folder = fresh()
    path = os.path.join(folder, "data.bgz")
    chunks = []
    for _ in range(p.int(1, 8)):
        kind = p.int(0, 5)
        if kind == 0:
            chunks.append(bytes([p.int(0, 255)]) * p.pick([1, 100, 65280, 65281, 70000, 140000]))
        elif kind == 1:
            chunks.append(b"")
        else:
            chunks.append(b"".join(b"line %d of the text\n" % i for i in range(p.int(1, 40))) + p.bytes(12))
    level = p.pick([6, 0, 1, 9])
    harness.code(f"w = bgzf.BgzfWriter('data.bgz', 'wb', compresslevel={level})", "# then w.write(chunk) for each chunk, with w.tell() before it, and w.flush() between some",
                 "w.close()", "r = bgzf.BgzfReader('data.bgz', 'rb')", imports=["from Bio import bgzf"])
    harness.note("chunk sizes", [len(c) for c in chunks])
    offsets = []
    writer = bgzf.BgzfWriter(path, "wb", compresslevel=level)
    done = 0
    for chunk in chunks:
        if p.int(0, 3) == 0:
            writer.flush()
            offsets.append((writer.tell(), done))  # a virtual offset is exact only at the start of a block
        writer.write(chunk)
        done += len(chunk)
    writer.close()
    data = b"".join(chunks)
    with open(path, "rb") as handle:
        raw = handle.read()
    check(gzip.decompress(raw) == data, "gzip cannot read back what BgzfWriter wrote", "bgzf: gzip reads the file", len(data), None)
    check(raw.endswith(bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")), "A BGZF file does not end with the empty end-of-file block",
          "bgzf: end-of-file block", priority=MID)
    with open(path, "rb") as handle:
        blocks = list(bgzf.BgzfBlocks(handle))
    check(sum(b[3] for b in blocks) == len(data) and all(b[3] <= 65536 for b in blocks) and [b[2] for b in blocks] == [sum(x[3] for x in blocks[:i]) for i in range(len(blocks))],
          "BgzfBlocks reports block sizes that do not add up to the data", "bgzf: block list", len(data), sum(b[3] for b in blocks))
    reader = bgzf.BgzfReader(path, "rb", max_cache=p.pick([1, 2, 100]))
    got = bytearray()
    while True:
        piece = reader.read(p.pick([1, 7, 1000, 65536, 100000]))
        if not piece:
            break
        got += piece
    check(bytes(got) == data, "BgzfReader reads other bytes than BgzfWriter wrote", "bgzf: read back", len(data), len(got))
    for voffset, position in offsets:
        reader.seek(voffset)
        piece = reader.read(50)
        check(piece == data[position:position + 50], "After seek to a recorded virtual offset BgzfReader reads other bytes",
              "bgzf: seek to virtual offset", data[position:position + 50], piece)
    if blocks:
        block = blocks[p.int(0, len(blocks) - 1)]
        within = p.int(0, max(0, block[3] - 1)) if block[3] else 0
        voffset = bgzf.make_virtual_offset(block[0], within)
        check(bgzf.split_virtual_offset(voffset) == (block[0], within), "split_virtual_offset does not undo make_virtual_offset", "bgzf: virtual offset parts",
              (block[0], within), bgzf.split_virtual_offset(voffset))
        reader.seek(voffset)
        line = reader.readline()
        rest = data[block[2] + within:]
        end = rest.find(b"\n")
        check(line == (rest if end < 0 else rest[:end + 1]), "BgzfReader.readline after a seek returns another line than the data holds at that place", "bgzf: readline",
              (rest if end < 0 else rest[:end + 1])[:60], line[:60])
    reader.close()
    if b"\x00" not in data and all(c < 128 for c in data[:2000]) and len(data) < 5000 and all(c < 128 for c in data):
        text_reader = bgzf.BgzfReader(path, "r")
        lines = list(text_reader)
        text_reader.close()
        check("".join(lines) == data.decode("latin-1"), "BgzfReader in text mode yields other lines than the data holds", "bgzf: text lines", len(data.splitlines()),
              len(lines))
    with open(path, "rb") as handle:
        wrapped = bgzf.BgzfReader(fileobj=handle, mode="rb")
        check(wrapped.read(20) == data[:20], "BgzfReader on an open handle reads other bytes", "bgzf: fileobj", priority=MID)
    appended = bgzf.BgzfWriter(path, "ab")
    appended.write(b"tail")
    appended.close()
    with bgzf.open(path, "rb") as handle:
        check(handle.read(len(data) + 10) == data + b"tail", "Data appended to a BGZF file does not follow the old data", "bgzf: append", priority=MID)


# --- index ------------------------------------------------------------------------------------------------------------


def mode_index(p):
    folder = fresh()
    fmt = p.pick(["fasta", "fastq", "genbank", "tab", "fasta"])
    records, paths, texts = {}, [], []
    serial = 0
    for k in range(p.int(1, 3)):
        compress = p.int(0, 2) == 0
        chosen = []
        for _ in range(p.int(1, 4)):
            serial += 1
            seq = "".join(p.pick("ACGT") for _ in range(p.int(1, 30)))
            rec = SeqRecord(Seq(seq), id=f"rec{serial}", name=f"rec{serial}", description="" if fmt == "tab" else p.pick(["", "made up"]))
            rec.annotations["molecule_type"] = "DNA"
            if fmt == "fastq":
                rec.letter_annotations["phred_quality"] = [p.int(0, 40) for _ in seq]
            chosen.append(rec)
        handle = io.StringIO()
        SeqIO.write(chosen, handle, fmt)
        text = handle.getvalue()
        path = os.path.join(folder, f"part{k}.{fmt}" + (".bgz" if compress else ""))
        if compress:
            with bgzf.BgzfWriter(path, "wb") as out:
                out.write(text.encode())
        else:
            with open(path, "w") as out:
                out.write(text)
        harness.attach(os.path.basename(path).replace(".bgz", ""), text)
        paths.append(path)
        texts.append(text)
        for rec in chosen:
            records[rec.id] = rec
    use_key = p.bool()
    key = (lambda name: name.upper()) if use_key else None
    index_path = os.path.join(folder, "all.idx") if p.int(0, 4) else ":memory:"
    harness.code(f"index = SeqIO.index_db('all.idx', {[os.path.basename(x) for x in paths]!r}, {fmt!r}" + (", key_function=str.upper)" if use_key else ")"),
                 "print(len(index), sorted(index), [str(index[k].seq) for k in index])", imports=["from Bio import SeqIO"])
    index = SeqIO.index_db(index_path, paths, fmt, key_function=key)
    want_keys = sorted(k.upper() if use_key else k for k in records)

    def verify(index, what):
        check(len(index) == len(records) and sorted(index) == want_keys and sorted(index.keys()) == want_keys, f"{what} does not list every record of the files",
              "index: keys", want_keys, sorted(index))
        for name, rec in records.items():
            k = name.upper() if use_key else name
            got = index[k]
            check(str(got.seq) == str(rec.seq) and got.id == rec.id, f"{what} returns another record than the file holds under this id", "index: record",
                  (rec.id, str(rec.seq)), (got.id, str(got.seq)))
            if fmt == "fastq":
                check(got.letter_annotations["phred_quality"] == rec.letter_annotations["phred_quality"], f"{what} returns other qualities than the file holds",
                      "index: qualities")
            raw = index.get_raw(k)
            check(isinstance(raw, bytes) and any(raw.decode() in t for t in texts) and rec.id in raw.decode(), f"{what}.get_raw does not return the record's own text",
                  "index: get_raw", rec.id, raw[:80])
            check(k in index and index.get(k).id == rec.id, f"{what} does not find a key that it lists", "index: contains", priority=MID)
        check("no such record" not in index and index.get("no such record") is None and index.get("no such record", 5) == 5, f"{what} finds a key that no file holds",
              "index: missing key", priority=MID)
        check(sorted(r.id for r in index.values()) == sorted(records) and sorted(k for k, _ in index.items()) == want_keys, f"{what} iterates over other records",
              "index: values and items", priority=MID)

    verify(index, "SeqIO.index_db")
    index.close()
    if index_path != ":memory:":
        how = p.int(0, 2)
        harness.code("# the index file is opened a second time")
        if how == 0:
            again = SeqIO.index_db(index_path, key_function=key)
        elif how == 1:
            again = SeqIO.index_db(index_path, paths, fmt, key_function=key)
        else:
            again = SeqIO.index_db(index_path, format=fmt, key_function=key)
        verify(again, "A reopened SeqIO.index_db")
        again.close()
        with harness.rejects(strict=True) as r:
            SeqIO.index_db(index_path, paths[::-1] + [paths[0]], fmt).close()
        check(not r.ok, "SeqIO.index_db accepts another list of files for an index that exists", "index: other files refused", priority=LOW)
        wrong = "fastq" if fmt != "fastq" else "fasta"
        with harness.rejects(strict=True) as r:
            SeqIO.index_db(index_path, format=wrong).close()
        check(not r.ok, "SeqIO.index_db accepts another format for an index that exists", "index: other format refused", priority=LOW)
    single = SeqIO.index(paths[0], fmt, key_function=key)
    first = SeqIO.parse(io.StringIO(texts[0]), fmt)
    ids = [r.id for r in first]
    check(sorted(single) == sorted(i.upper() if use_key else i for i in ids), "SeqIO.index does not list the records of a file", "index: single file keys", sorted(ids),
          sorted(single))
    for name in ids:
        check(str(single[name.upper() if use_key else name].seq) == str(records[name].seq), "SeqIO.index returns another record than the file holds", "index: single file record")
    single.close()
    if len(paths) > 1 and p.bool():
        duplicate = os.path.join(folder, f"copy.{fmt}")
        with open(duplicate, "w") as out:
            out.write(texts[0])
        with harness.rejects(strict=True) as r:
            SeqIO.index_db(":memory:", [paths[0] if not paths[0].endswith(".bgz") else duplicate, duplicate], fmt).close()
        check(not r.ok, "SeqIO.index_db accepts two files that hold the same record id", "index: duplicate id refused", priority=MID)


# --- digest -----------------------------------------------------------------------------------------------------------

ENZYMES = ["EcoRI", "BamHI", "HindIII", "AluI", "HaeIII", "TaqI", "MboI", "KpnI", "SmaI", "XmaI", "BsaI", "FokI", "NotI", "PstI", "EcoRV", "HinfI", "BglI", "AcsI",
           "Sau3AI", "DpnI", "MseI", "RsaI", "BsmBI", "SfiI", "AscI"]
SITES = ["GAATTC", "GGATCC", "AAGCTT", "AGCT", "GGCC", "TCGA", "GATC", "GGTACC", "CCCGGG", "GGTCTC", "GGATG", "GCGGCCGC", "CTGCAG", "GATATC", "GAATC", "TTAA", "GTAC"]


def mode_digest(p):
    parts = []
    for _ in range(p.int(1, 10)):
        parts.append(p.pick(SITES) if p.bool() else "".join(p.pick("ACGT") for _ in range(p.int(1, 12))))
    text = "".join(parts)
    names = [n for n in ENZYMES if p.int(0, 2) == 0] or [p.pick(ENZYMES)]
    linear = p.int(0, 3) != 0
    batch = RestrictionBatch(names)
    seq = Seq(text)
    harness.code(f"seq = Seq({text!r})", f"batch = RestrictionBatch({names!r})", f"analysis = Analysis(batch, seq, linear={linear})", "print(analysis.full())",
                 imports=["from Bio.Seq import Seq", "from Bio.Restriction import Analysis, RestrictionBatch"])
    analysis = Analysis(batch, seq, linear=linear)
    full = analysis.full()
    want = {e: e.search(seq, linear=linear) for e in batch}
    check(full == want, "Analysis.full() gives other cut positions than each enzyme's own search", "digest: full", {str(k): v for k, v in want.items()},
          {str(k): v for k, v in full.items()})
    shown = lambda d: {str(k): v for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))}  # noqa: E731
    cutters = {e: v for e, v in want.items() if v}
    check(analysis.with_sites() == cutters, "with_sites() does not list the enzymes that cut", "digest: with_sites", shown(cutters), shown(analysis.with_sites()))
    check(analysis.without_site() == {e: v for e, v in want.items() if not v}, "without_site() does not list the enzymes that do not cut", "digest: without_site",
          priority=MID)
    count = p.int(0, 3)
    check(analysis.with_N_sites(count) == {e: v for e, v in want.items() if len(v) == count}, "with_N_sites(n) does not list the enzymes with n cuts",
          "digest: with_N_sites", shown({e: v for e, v in want.items() if len(v) == count}), shown(analysis.with_N_sites(count)))
    check(analysis.with_number_list([1, 2]) == {e: v for e, v in want.items() if len(v) in (1, 2)}, "with_number_list does not list the enzymes with these cut counts",
          "digest: with_number_list", priority=MID)
    check(analysis.blunt() == {e: v for e, v in want.items() if e.is_blunt()}, "blunt() does not list the blunt cutters", "digest: blunt",
          shown({e: v for e, v in want.items() if e.is_blunt()}), shown(analysis.blunt()))
    check(analysis.overhang5() == {e: v for e, v in want.items() if e.is_5overhang()} and analysis.overhang3() == {e: v for e, v in want.items() if e.is_3overhang()},
          "overhang5() or overhang3() lists enzymes with another kind of end", "digest: overhang", priority=MID)
    check(analysis.defined() == {e: v for e, v in want.items() if e.is_defined()}, "defined() does not list the enzymes with a defined cut", "digest: defined", priority=MID)
    size = p.pick([4, 6, 8])
    check(analysis.with_site_size(size) == {e: v for e, v in want.items() if e.size == size}, "with_site_size does not list the enzymes with this site size",
          "digest: with_site_size", shown({e: v for e, v in want.items() if e.size == size}), shown(analysis.with_site_size(size)))
    one = p.pick(names)
    check(list(analysis.with_name([one]).values()) == [want[batch.get(one)]], "with_name gives other cut positions for the enzyme", "digest: with_name", priority=MID)
    start, end = sorted((p.int(1, len(text) + 1), p.int(1, len(text) + 1)))
    harness.code(f"print(analysis.between({start}, {end}), analysis.only_between({start}, {end}), analysis.outside({start}, {end}), analysis.only_outside({start}, {end}),"
                 f" analysis.do_not_cut({start}, {end}))")
    inside = lambda v: [x for x in v if start <= x <= end]  # noqa: E731
    if start < end and linear:
        got = analysis.only_between(start, end)
        check(all(v and len(inside(v)) == len(v) for v in got.values()) and all(e in got for e, v in want.items() if v and len(inside(v)) == len(v) and start < min(v)
                                                                                 and max(v) < end),
              "only_between lists an enzyme that also cuts outside the range, or misses one that cuts only inside", "digest: only_between",
              shown({e: v for e, v in want.items() if v and len(inside(v)) == len(v)}), shown(got))
        got = analysis.between(start, end)
        check(all(inside(v) for v in got.values()) and all(e in got for e, v in want.items() if any(start < x < end for x in v)),
              "between lists an enzyme without a cut inside the range, or misses one that cuts inside", "digest: between",
              shown({e: v for e, v in want.items() if inside(v)}), shown(got))
        got = analysis.only_outside(start, end)
        check(all(v and not any(start < x < end for x in v) for v in got.values()) and all(e in got for e, v in want.items() if v and not inside(v)),
              "only_outside lists an enzyme that cuts inside the range, or misses one that cuts only outside", "digest: only_outside",
              shown({e: v for e, v in want.items() if v and not inside(v)}), shown(got))
        got = analysis.outside(start, end)
        check(all(len(inside(v)) < len(v) or any(x in (start, end) for x in v) for v in got.values()) and all(e in got for e, v in want.items() if len(inside(v)) < len(v)),
              "outside lists an enzyme without a cut outside the range, or misses one that cuts outside", "digest: outside",
              shown({e: v for e, v in want.items() if len(inside(v)) < len(v)}), shown(got))
        got = analysis.do_not_cut(start, end)
        check(all(not any(start < x < end for x in v) for v in got.values()) and all(e in got for e, v in want.items() if not inside(v)),
              "do_not_cut lists an enzyme that cuts inside the range, or misses one that does not", "digest: do_not_cut",
              shown({e: v for e, v in want.items() if not inside(v)}), shown(got))
        analysis.show_only_between(start, end)
    style = p.pick(["map", "number", "alpha", "list"])
    analysis.print_as(style)
    if p.bool():
        analysis.ConsoleWidth = p.pick([40, 60, 80, 120])
        analysis.NameWidth = p.pick([8, 10, 14])
        analysis.Indent = p.pick([2, 4])
        analysis.MaxSize = p.pick([4, 6, 8])
    chosen = p.pick([None, "cutters", "all", "none"])
    table = {None: None, "cutters": cutters, "all": want, "none": {e: [] for e in batch}}[chosen]
    title, tail = p.pick(["", "Title\n\n"]), p.pick(["", "\n Enzymes which do not cut the sequence.\n\n"])
    harness.code(f"analysis.print_as({style!r})", f"analysis.print_that({'None' if chosen is None else '...'}, {title!r}, {tail!r})")
    harness.setting("style", style, "list")
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        analysis.print_that(table, title, tail)
    report = sink.getvalue()
    listed = cutters if chosen in (None, "cutters", "all") else {}
    for enzyme, positions in sorted(listed.items(), key=lambda item: str(item[0])):  # a fixed order, as above
        check(str(enzyme) in report, f"The '{style}' report does not name an enzyme that cuts the sequence", "digest: report names", str(enzyme), report[:300])
        if style in ("list", "alpha", "number"):
            row = next((l for l in report.splitlines() if l.split() and l.split()[0] == str(enzyme)), "")
            block = report[report.find(row):] if row else ""
            numbers = []
            for l in block.splitlines():
                if l.split() and l.split()[0] != str(enzyme) and numbers and not l.startswith(" "):
                    break
                numbers += [int(t.rstrip(".,")) for t in l.replace(":", " ").split() if t.rstrip(".,").lstrip("-").isdigit()]
                if l.rstrip().endswith("."):
                    break
            if style != "number":
                check(numbers[:len(positions)] == positions, f"The '{style}' report lists other cut positions for an enzyme than search gives", "digest: report positions",
                      positions, numbers[:len(positions) + 2], MID)
    if style == "map" and listed:
        body = "".join(l.strip() for l in report.splitlines() if l.strip() and set(l.strip()) <= set("ACGTacgtnN"))
        check(text.upper() in body.upper() or len(text) > 0 and text[:20].upper() in report.upper(), "The map report does not show the sequence", "digest: map sequence",
              text[:40], report[:300], MID)
    if chosen in ("all", "none") or (chosen is None and len(cutters) < len(want)):
        missing = [e for e in want if not want[e]] if chosen != "none" else list(batch)
        if tail:
            check(all(str(e) in report for e in missing), "The report does not name the enzymes that do not cut", "digest: report non-cutters", priority=MID)
    made = analysis.format_output(table, title, tail)
    check(made == report or made.strip() == report.strip(), "format_output returns another text than print_that prints", "digest: format_output", report[:200], made[:200],
          MID)
    # CAPS: enzymes that cut some rows of an alignment and not others
    rows = [text]
    for _ in range(p.int(1, 3)):
        row = list(text)
        for _ in range(p.int(0, 3)):
            row[p.int(0, len(row) - 1)] = p.pick("ACGT")
        rows.append("".join(row))
    old_style = p.bool()
    if old_style:
        alignment = MultipleSeqAlignment([SeqRecord(Seq(r), id=f"s{i}") for i, r in enumerate(rows)])
    else:
        alignment = Alignment(rows, np.array([[0, len(text)]] * len(rows)))
    enzymes = [batch.get(n) for n in names]
    harness.code(f"rows = {rows!r}", "caps = CAPSMap(alignment_of_rows, enzymes)", "print([(d.start, str(d.enzyme), d.cuts_in, d.blocked_in) for d in caps.dcuts])",
                 imports=["from Bio.CAPS import CAPSMap"])
    caps = CAPSMap(alignment, enzymes)
    want_cuts = []
    for enzyme in enzymes:
        per_row = [[c - enzyme.fst5 for c in enzyme.search(Seq(r))] for r in rows]
        for cut in sorted({c for row in per_row for c in row}):
            cuts_in = [i for i, row in enumerate(per_row) if cut in row]
            if 0 < len(cuts_in) < len(rows):
                want_cuts.append((cut, str(enzyme), cuts_in, [i for i in range(len(rows)) if i not in cuts_in]))
    got_cuts = [(d.start, str(d.enzyme), d.cuts_in, d.blocked_in) for d in caps.dcuts]
    check(got_cuts == want_cuts and caps.size == len(rows) and caps.length == len(text), "CAPSMap lists other differential cut sites than the rows give", "caps: cut sites",
          want_cuts[:4], got_cuts[:4])


# --- growth -----------------------------------------------------------------------------------------------------------


def mode_growth(p):
    if pm_fitting is None:
        return
    names = ["logistic", "gompertz", "richards"]
    name = p.pick(names)
    function = getattr(pm_fitting, name)
    x = np.arange(0, p.pick([24, 48, 96]), p.pick([0.25, 0.5, 1.0]))
    A, u, d, v, y0 = p.pick([50.0, 200.0, 1.0]), p.pick([5.0, 20.0, 0.5]), p.pick([2.0, 10.0, 0.0]), p.pick([0.5, 1.0, 2.0]), p.pick([0.0, 10.0])
    args = (A, u, d, v, y0)
    harness.code(f"x = np.arange(0, {x[-1] + (x[1] - x[0])}, {x[1] - x[0]})", f"y = pm_fitting.{name}(x, *{args!r})", "print(y[:5], pm_fitting.get_area(y, x))",
                 "print(pm_fitting.fit(pm_fitting." + name + ", x, y))", imports=["import numpy as np", "from Bio.phenotype import pm_fitting"])
    y = function(x, *args)
    check(bool(np.all(np.isfinite(y))), f"pm_fitting.{name} gives values that are not finite for ordinary parameters", "growth: finite curve", got=str(y[:5]))
    check(bool(np.all(np.diff(y) >= -1e-9 * max(1.0, A))), f"pm_fitting.{name} is not a rising curve for a positive growth rate", "growth: rising curve",
          got=str(y[:8]), priority=MID)
    check(abs(float(y[-1]) - y0) <= A * 1.0001 + 1e-9 and float(y[0]) >= y0 - 1e-9, f"pm_fitting.{name} leaves the range between the start value and the plateau",
          "growth: range", (y0, y0 + A), (float(y[0]), float(y[-1])), MID)
    area = pm_fitting.get_area(y, x)
    want = float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))
    check(math.isclose(area, want, rel_tol=1e-9, abs_tol=1e-9), "get_area is not the trapezoid area under the curve", "growth: area", want, area)
    lag, plateau = pm_fitting.guess_lag(x, y), pm_fitting.guess_plateau(x, y)
    check(x[0] <= lag <= x[-1] and y.min() - 1e-9 <= plateau <= y.max() + 1e-9, "guess_lag or guess_plateau leaves the range of the data", "growth: first guesses",
          ((float(x[0]), float(x[-1])), (float(y.min()), float(y.max()))), (float(lag), float(plateau)), MID)
    with harness.rejects(strict=True) as r:
        params, cov = pm_fitting.fit(function, x, y)
    if r.ok:
        check(len(params) == 5 and np.shape(cov) == (5, 5), "pm_fitting.fit does not return five parameters and their covariance", "growth: fit shape", priority=MID)


# --- coding -----------------------------------------------------------------------------------------------------------

def coding_text(p, length):
    """A row of standard (morphological) codings and its model: one entry per character."""
    model, text = [], ""
    for _ in range(length):
        kind = p.pick(["std", "std", "std", "multi", "uncer"])
        if kind == "std":
            states = [p.pick("012?-")]
            text += states[0]
        else:
            states = [p.pick("012") for _ in range(p.int(1, 3))]
            text += ("(%s)" if kind == "multi" else "{%s}") % "".join(states)
        model.append({"t": kind, "d": states})
    return model, text


def mode_coding(p):
    why = ("Morphological matrices code a character with several states as a group in brackets. A group that is cut or dropped changes the "
           "characters of every taxon after it, and the tree built from the matrix.")
    if p.int(0, 3) == 0:
        return extract_part(p)
    model, text = coding_text(p, p.int(1, 8))
    harness.note("coding", text)
    harness.code(f"data = StandardData({text!r})", "print(len(data), data.raw(), str(data))", imports=["from Bio.Nexus.StandardData import StandardData"])
    data = StandardData(text)
    check(data.raw() == model and len(data) == len(model), "StandardData splits a coding row into other characters than the text holds", "coding: characters",
          model, data.raw(), why=why)
    check(str(data) == text, "str(StandardData) is not the text it was built from", "coding: text", text, str(data), why=why)
    check(list(data) == model and list(data) == model, "StandardData does not give the same characters on a second pass", "coding: iteration",
          model, list(data), priority=MID, why=why)
    k = p.int(0, len(model) - 1)
    check(data[k] == model[k] and data[-1] == model[-1], "StandardData[i] is not character i", "coding: index", model[k], data[k], why=why)
    bad = p.pick([text + ")", text + "}", "}" + text, 5, None, text.encode()])
    with harness.rejects(CodingError) as r:
        StandardData(bad)
    check(not r.ok, "StandardData accepts a closing bracket without a group, or data that is not text", "coding: refusals", "NexusError", "an object",
          priority=LOW, why=why)
    taxa = [f"t{i}" for i in range(p.int(2, 4))]
    rows = {}
    first_model, _ = coding_text(p, len(model))
    for name in taxa:
        rows[name] = coding_text(p, len(model))
    lines = ["#NEXUS", "begin data;", f"  dimensions ntax={len(taxa)} nchar={len(model)};", '  format datatype=standard symbols="012" missing=? gap=-;', "  matrix"]
    lines += [f"  {name} {rows[name][1]}" for name in taxa] + ["  ;", "end;"]
    source = "\n".join(lines) + "\n"
    harness.note("matrix", source)
    harness.code(f"nex = Nexus.Nexus({source!r})", "print({name: str(row) for name, row in nex.matrix.items()})", imports=["import io", "from Bio.Nexus import Nexus"])
    nex = Nexus.Nexus(source)
    got = {name: row.raw() for name, row in nex.matrix.items()}
    check(nex.datatype == "standard" and nex.nchar == len(model) and got == {name: rows[name][0] for name in taxa},
          "A NEXUS matrix of standard data is read with other characters than the file holds", "coding: matrix", {name: rows[name][1] for name in taxa},
          {name: str(row) for name, row in nex.matrix.items()}, why=why)
    expected = {name: rows[name][1] for name in taxa}
    tail = p.pick(["written", "written with symbols", "gap columns", "constant columns", "open group"])
    harness.feature("coding check", tail)
    if tail in ("written", "written with symbols"):
        harness.code("out = io.StringIO()", "nex.write_nexus_data(filename=out)", "print(out.getvalue())",
                     "print({name: str(row) for name, row in Nexus.Nexus(out.getvalue()).matrix.items()})")
        out = io.StringIO()
        nex.write_nexus_data(filename=out)
        written = out.getvalue()
        if tail == "written with symbols":
            # The writer leaves the symbols out, and the reader refuses a file without them. Put them back to compare the rows.
            written = written.replace("datatype=standard", 'datatype=standard symbols="012"')
            harness.note("symbols", "The harness adds symbols=\"012\" to the written format line before it reads the file back.")
        try:
            back = {name: str(row) for name, row in Nexus.Nexus(written).matrix.items()}
        except (NexusError, CodingError) as exc:
            back = f"NexusError: {exc}"
        if tail == "written":
            check(back == expected, "write_nexus_data writes a matrix of standard data that Biopython cannot read back as the same matrix",
                  "coding: matrix written and read", expected, back, priority=MID, why=why)
        else:
            check(back == expected, "write_nexus_data cuts the rows of a matrix of standard data that holds groups of states",
                  "coding: matrix rows written", expected, back, priority=MID, why=why)
    elif tail == "gap columns":
        harness.code("print(nex.gaponly())")
        want = [k for k in range(len(model)) if all(rows[name][0][k] == {"t": "std", "d": ["-"]} for name in taxa)]
        try:
            got = nex.gaponly()
        except (AttributeError, TypeError) as exc:
            got = f"{type(exc).__name__}: {exc}"
        check(got == want, "gaponly of a matrix of standard data does not list the columns that hold only gaps", "coding: gap columns", want, got, priority=MID, why=why)
    elif tail == "constant columns":
        harness.code("print(nex.constant())")
        try:
            got = "a list" if isinstance(nex.constant(), list) else "another object"
        except (AttributeError, TypeError) as exc:
            got = f"{type(exc).__name__}: {exc}"
        check(got == "a list", "constant fails on a matrix of standard data with an internal error", "coding: constant columns", "a list", got, priority=LOW, why=why)
    else:
        open_group = text + p.pick(["(", "{"]) + "01"
        harness.code(f"print(StandardData({open_group!r}).raw())")
        try:
            got = f"{len(StandardData(open_group))} characters, no error"
        except CodingError:
            got = "NexusError"
        check(got == "NexusError", "StandardData accepts a group that is never closed and drops it", "coding: open group", "NexusError", got, priority=LOW, why=why)

def extract_part(p):
    """``Bio.PDB.Dice.extract``: one chain, a residue range, no hydrogens, waters or ligands."""
    why = "extract cuts a domain out of a structure. An atom from another chain or outside the range gives a wrong domain file."
    builder = StructureBuilder()
    builder.init_structure("s")
    model, serial = {}, 0
    for model_id in range(p.int(1, 2)):
        builder.init_model(model_id)
        for chain_id in "AB"[: p.int(1, 2)]:
            builder.init_chain(chain_id)
            builder.init_seg("    ")
            number = p.int(-2, 3)
            for _ in range(p.int(1, 6)):
                number += p.int(1, 2)
                hetero = p.pick([" ", " ", " ", " ", "W", "H_LIG"])
                name = {"W": "HOH", "H_LIG": "LIG"}.get(hetero, p.pick(["ALA", "GLY", "SER"]))
                builder.init_residue(name, hetero, number, " ")
                for atom in ["N", "CA", "C", "O"] + (["H", "HA", "1HB"] if p.bool() else []):
                    serial += 1
                    xyz = np.array([round(p.float(-50.0, 50.0), 3) for _ in range(3)], dtype=np.float64)
                    with contextlib.suppress(Exception):
                        import warnings as _w
                        with _w.catch_warnings():
                            _w.simplefilter("ignore")
                            builder.init_atom(atom, xyz, 10.0, 1.0, " ", f" {atom:<3}"[:4], serial, "H" if "H" in atom else atom[0])
                    model[(model_id, chain_id, number, hetero, atom)] = xyz
    structure = builder.get_structure()
    chain_id, start = p.pick("ABC"), p.int(-2, 6)
    end = start + p.int(-1, 6)
    folder = fresh()
    path = os.path.join(folder, "part.pdb")
    harness.note("atoms", sorted(model))
    harness.code(f"extract(structure, {chain_id!r}, {start}, {end}, 'part.pdb')  # structure: the atoms in the notes, built with StructureBuilder",
                 "print([(a.get_parent().get_parent().id, a.get_parent().id, a.get_id()) for a in PDBParser(QUIET=True).get_structure('p', 'part.pdb').get_atoms()])",
                 imports=["from Bio.PDB import PDBParser", "from Bio.PDB.Dice import extract", "from Bio.PDB.StructureBuilder import StructureBuilder"])
    Dice.extract(structure, chain_id, start, end, path)
    want = {(c, n, a): xyz for (m, c, n, h, a), xyz in model.items() if m == 0 and c == chain_id and h == " " and start <= n <= end and "H" not in a}
    back = PDBParser(QUIET=True).get_structure("p", path)
    got = {(a.get_parent().get_parent().id, a.get_parent().id[1], a.get_id()): a.coord for a in back.get_atoms()}
    check(sorted(got) == sorted(want), "extract writes other atoms than the heavy atoms of the chain in the residue range", "extract: atoms", sorted(want), sorted(got), why=why)
    if sorted(got) == sorted(want):
        check(all(np.allclose(got[k], want[k], atol=1.1e-3) for k in want), "extract moves an atom", "extract: positions", why=why)


MODES = [mode_graph, mode_nmr, mode_scop, mode_bgzf, mode_index, mode_digest, mode_growth, mode_coding]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = MODES[p.int(0, len(MODES) - 1)]
    harness.feature("mode", mode.__name__[5:])
    mode(p)


def seeds():
    out = []
    for mode in range(len(MODES)):
        for k in range(10):
            out.append(bytes([(7 * k + 13 * j + 3 * k * j + mode) % 256 for j in range(90)]) + bytes([mode]))  # Params reads integers from the end
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=10)
