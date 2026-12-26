#!/usr/bin/env python3
"""Fuzz edits of a protein structure in Biopython (``Bio.PDB``): copy, move, renumber, rename, remove, insert.

Scripts read a structure, split it into chains, renumber the residues, move a copy onto another protein and save
the result. Each input builds a small structure with known content and does the same steps on plain Python lists.
As in many real entries, some atoms have two alternate positions, and some residues are a mix of two amino acids.

1. The chains, residues and atoms are the ones that the lists hold, in the same order, with the same coordinates.
2. A residue is found under its new number and not under the old one. An atom names the chain and residue that it is in.
3. A change to a copy leaves the original alone, and the other way round.
4. The saved PDB file holds the same atoms.
5. ``strictly_equals`` says yes for the same content and no after one change.
"""

import io
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio.PDB import PDBIO, PDBParser

WHY = "The edited structure is what a script saves, measures or fits. Wrong atoms or numbers go into every later step without an error."
IMPORTS = ["import io", "import numpy as np", "from Bio.PDB import PDBIO, PDBParser"]
LINE = "ATOM  {:5d}  {:<3s}{:1s}{:3s} {:1s}{:4d}    {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}          {:>2s}\n"
RESIDUES = ["ALA", "GLY", "SER", "LYS", "TRP"]
ATOMS = [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]
SHOW = "[[c.id, r.id[1], a.id, [round(float(x), 3) for x in a.coord]] for c in {0}[0] for r in c for a in r]"


class Atom:
    def __init__(self, name, element, positions):
        self.name, self.element, self.positions = name, element, positions  # {alternate location: [coordinates, occupancy]}

    def shown(self):
        """The position that stands for the atom: the one with the highest occupancy, the first of equals."""
        return max(self.positions.values(), key=lambda v: v[1])[0]

    def copy(self):
        return Atom(self.name, self.element, {k: [list(v[0]), v[1]] for k, v in self.positions.items()})


class Residue:
    def __init__(self, number, kinds):
        self.number, self.kinds = number, kinds  # {residue name: atoms}; two names for a mix of two amino acids

    def atoms(self):
        return list(self.kinds.values())[-1]  # Biopython shows the residue that was read last

    def copy(self):
        return Residue(self.number, {k: [a.copy() for a in v] for k, v in self.kinds.items()})


class Model:
    """One structure: its name in the script, the Biopython object, and the chains that it must hold."""

    def __init__(self, name, s, chains):
        self.name, self.s, self.chains = name, s, chains
        self.copied = self.moved = False  # these decide the name of a finding, so that each bug has one

    def copy_chains(self):
        return [[c, [r.copy() for r in rs]] for c, rs in self.chains]


def build(p):
    chains, text, n = [], "", 0
    for c in "AB"[:p.int(1, 2)]:
        residues, number = [], p.int(1, 90)
        for _ in range(p.int(1, 4)):
            mixed = p.int(0, 5) == 0
            names = [p.pick(RESIDUES)]
            if mixed:
                names.append("CYS")
            kinds = {}
            for k, name in enumerate(names):
                atoms = []
                for atom, element in ATOMS[:p.int(1, 4)]:
                    alts = ["AB"[k]] if mixed else ["A", "B"] if p.int(0, 3) == 0 else [" "]
                    share = p.pick([0.5, 0.6, 0.7])
                    atoms.append(Atom(atom, element, {alt: [[p.int(-900, 900) / 10 for _ in range(3)], 1.0 if alt == " " else share if j + k == 0 else round(1 - share, 2)]
                                                      for j, alt in enumerate(alts)}))
                kinds[name] = atoms
                for a in atoms:
                    for alt, (xyz, occupancy) in a.positions.items():
                        n += 1
                        text += LINE.format(n, a.name, alt, name, c, number, *xyz, occupancy, 20.0, a.element)
            residues.append(Residue(number, kinds))
            number += p.pick([1, 1, 1, 4])
        chains.append([c, residues])
    return chains, text + "END\n"


def read(text):
    return PDBParser(QUIET=True).get_structure("s", io.StringIO(text))


def content(s):
    return [[c.id, r.id[1], a.id, [round(float(x), 3) for x in a.coord]] for c in s[0] for r in c for a in r]


def plain(chains):
    return [[c, r.number, a.name, [round(x, 3) for x in a.shown()]] for c, rs in chains for r in rs for a in r.atoms()]


def every(chains):
    """Every atom position of every residue kind, as the PDB file lists them."""
    return sorted([c, r.number, kind, a.name, alt, [round(x, 3) for x in xyz]] for c, rs in chains for r in rs for kind, atoms in r.kinds.items() for a in atoms
                  for alt, (xyz, _) in a.positions.items())


def has(m, what):
    return {"alternate positions": any(len(a.positions) > 1 or " " not in a.positions for _, rs in m.chains for r in rs for a in r.atoms()),
            "a mixed residue": any(len(r.kinds) > 1 for _, rs in m.chains for r in rs)}[what]


def agree(m, op):
    kind = " (alternate positions)" if has(m, "alternate positions") else ""
    cause = "copy" if m.copied and kind else op
    want, got = plain(m.chains), content(m.s)
    if want != got:
        harness.code(f"found = {SHOW.format(m.name)}")
    harness.check([w[:3] for w in want] == [g[:3] for g in got], f"The structure holds the wrong residues or atoms after {op}", check=f"{op}: atoms",
                  expected=want, got=got, why=WHY, priority=harness.HIGH)
    harness.check(want == got, f"Atoms have wrong coordinates after {op}{kind}", check=f"{cause}: coordinates{kind}", expected=want, got=got, why=WHY, priority=harness.HIGH)
    for c, residues in m.chains:
        chain = m.s[0][c]
        numbers = [r.number for r in residues]
        found = [n for n in range(1, 300) if n in chain]
        mixed = " (mixed residue)" if any(len(r.kinds) > 1 for r in residues) else ""
        if found != sorted(numbers):
            harness.code(f"found = [n for n in range(1, 300) if n in {m.name}[0][{c!r}]]")
        harness.check(found == sorted(numbers), f"A chain finds residues under other numbers than they have after {op}{mixed}", check=f"{op}: residue numbers{mixed}",
                      expected=sorted(numbers), got=found, why="chain[number] then fails or returns another residue.", priority=harness.HIGH)


def foreign_atoms(s):
    """True when an atom with alternate positions shows a position of another structure: the one that it was copied from."""
    return any(a.is_disordered() == 2 and all(a.disordered_get() is not x for x in a.child_dict.values()) for a in s.get_atoms())


def saved(m):
    """The PDB file of the structure holds every position of every atom."""
    out = io.StringIO()
    writer = PDBIO()
    writer.set_structure(m.s)
    writer.save(out)
    got = sorted([ln[21], int(ln[22:26]), ln[17:20], ln[12:16].strip(), ln[16], [float(ln[k:k + 8]) for k in (30, 38, 46)]]
                 for ln in out.getvalue().splitlines() if ln.startswith("ATOM"))
    want = every(m.chains)
    kind = (" after a move" if m.moved else "") + (" (mixed residue)" if has(m, "a mixed residue") else "")
    if got != want:
        harness.code("out = io.StringIO()", "writer = PDBIO()", f"writer.set_structure({m.name})", "writer.save(out)",
                     "found = sorted([ln[21], int(ln[22:26]), ln[17:20], ln[12:16].strip(), ln[16], [float(ln[k:k + 8]) for k in (30, 38, 46)]] "
                     "for ln in out.getvalue().splitlines() if ln.startswith('ATOM'))")
        # A change to such an atom goes to the other structure. `agree` reports this bug, and here it gets the same name.
        harness.check(not foreign_atoms(m.s) or m.moved and has(m, "a mixed residue"), "Atoms have wrong coordinates after a change to a copy (alternate positions)",
                      check="copy: coordinates (alternate positions)", expected=want, got=got, why=WHY, priority=harness.HIGH)
    harness.check(got == want, f"The saved PDB file holds other atoms than the edited structure{kind}", check=f"saved file{kind}", expected=want, got=got, why=WHY,
                  priority=harness.HIGH)


def edit(p, m, models):
    """One change to the structure and to its lists. Returns the name of the change."""
    i = p.int(0, len(m.chains) - 1)
    c, residues = m.chains[i]
    chain = m.s[0][c]
    op = p.pick(["copy", "copy", "move", "rename a chain", "renumber", "renumber", "remove a residue", "remove an atom", "add a chain", "change an atom"])
    if op == "copy":
        name = f"copy{len(models)}"
        harness.code(f"{name} = {m.name}.copy()")
        m.copied = True
        models.append(Model(name, m.s.copy(), m.copy_chains()))
        models[-1].copied, models[-1].moved = True, m.moved
    elif op == "move":
        shift = [p.int(-50, 50) for _ in range(3)]
        harness.code(f"{m.name}.transform(np.eye(3), np.array({shift}))")
        m.s.transform(np.eye(3), np.array(shift))
        m.moved = True
        for _, rs in m.chains:
            for r in rs:
                for atoms in r.kinds.values():
                    for a in atoms:
                        for v in a.positions.values():
                            v[0] = [x + d for x, d in zip(v[0], shift)]
    elif op == "rename a chain":
        new = p.pick([x for x in "CDEF" if x not in [k for k, _ in m.chains]])
        harness.code(f"{m.name}[0][{c!r}].id = {new!r}")
        chain.id = new
        m.chains[i][0] = new
        atom = next(chain.get_atoms())
        if atom.full_id[2] != new:
            harness.code(f"found = next({m.name}.get_atoms()).full_id[2]" if i == 0 else f"found = next({m.name}[0][{new!r}].get_atoms()).full_id[2]")
        harness.check(atom.full_id[2] == new, "An atom still names the old chain after the chain is renamed", check="rename a chain: chain of an atom", expected=new,
                      got=atom.full_id[2], priority=harness.MID,
                      why="Two atoms count as equal when these names are equal, so atoms of different chains can be equal.")
    elif op == "renumber" and residues:
        shift = p.pick([20, 1, -residues[0].number + 1])
        order = sorted(residues, key=lambda r: r.number, reverse=shift > 0)
        if not shift or min(r.number for r in residues) + shift < 1:
            return None
        harness.code(f"for residue in {'reversed(' if shift > 0 else ''}list({m.name}[0][{c!r}]){')' if shift > 0 else ''}:",
                     f"    residue.id = (' ', residue.id[1] + {shift}, ' ')")
        for r in (reversed(list(chain)) if shift > 0 else list(chain)):
            r.id = (" ", r.id[1] + shift, " ")
        for r in order:
            r.number += shift
    elif op == "remove a residue" and len(residues) > 1:
        k = p.int(0, len(residues) - 1)
        harness.code(f"{m.name}[0][{c!r}].detach_child((' ', {residues[k].number}, ' '))")
        chain.detach_child((" ", residues[k].number, " "))
        residues.pop(k)
    elif op == "remove an atom" and residues:
        r = residues[p.int(0, len(residues) - 1)]
        if len(r.kinds) > 1 or len(r.atoms()) < 2:
            return None
        k = p.int(0, len(r.atoms()) - 1)
        harness.code(f"{m.name}[0][{c!r}][{r.number}].detach_child({r.atoms()[k].name!r})")
        chain[r.number].detach_child(r.atoms()[k].name)
        r.atoms().pop(k)
    elif op == "add a chain" and len(m.chains) < 4:
        new = p.pick([x for x in "WXYZ" if x not in [k for k, _ in m.chains]])
        first = p.bool()
        harness.code(f"chain = {m.name}[0][{c!r}].copy()", f"chain.id = {new!r}", f"{m.name}[0].insert(0, chain)" if first else f"{m.name}[0].add(chain)")
        m.copied = True
        extra = chain.copy()
        extra.id = new
        m.s[0].insert(0, extra) if first else m.s[0].add(extra)
        m.chains.insert(0 if first else len(m.chains), [new, [r.copy() for r in residues]])
    elif op == "change an atom" and residues:
        r = residues[p.int(0, len(residues) - 1)]
        a = p.pick(r.atoms())
        xyz = [float(p.int(-90, 90)) for _ in range(3)]
        harness.code(f"{m.name}[0][{c!r}][{r.number}][{a.name!r}].set_coord(np.array({xyz}))")
        chain[r.number][a.name].set_coord(np.array(xyz))
        max(a.positions.values(), key=lambda v: v[1])[0] = xyz
    else:
        return None
    return op


def same(p, text):
    """``strictly_equals`` for the same file read twice, and after one change to one atom."""
    one, two = read(text), read(text)
    harness.code("other = PDBParser(QUIET=True).get_structure('s', io.StringIO(text))")
    harness.check(one.strictly_equals(two, True), "strictly_equals says that the same file read twice differs", check="strictly_equals: same file", expected=True, got=False)
    what = p.pick(["element", "coord", "bfactor", "occupancy"])
    value = {"element": "ZN", "coord": np.array([1.0, 2.0, 999.0]), "bfactor": 55.0, "occupancy": 0.25}[what]
    atom = next(two.get_atoms())
    harness.feature("strictly_equals", what)
    harness.code(f"next(other.get_atoms()).{what} = {'np.array([1.0, 2.0, 999.0])' if what == 'coord' else repr(value)}", "found = structure.strictly_equals(other, True)")
    setattr(atom.disordered_get() if atom.is_disordered() == 2 else atom, what, value)
    harness.check(not one.strictly_equals(two, True), f"strictly_equals does not see that an atom has another {what}", check=f"strictly_equals: other {what}", expected=False,
                  got=True, why="The documentation lists this property among the ones that the method compares.", priority=harness.MID)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    warnings.simplefilter("ignore")
    chains, text = build(p)
    harness.note("structure", text)
    harness.code(f"text = {text!r}", "structure = PDBParser(QUIET=True).get_structure('s', io.StringIO(text))", imports=IMPORTS)
    models = [Model("structure", read(text), chains)]
    harness.feature("structure", has(models[0], "alternate positions"), has(models[0], "a mixed residue"))
    agree(models[0], "reading")
    if p.int(0, 7) == 7:
        same(p, text)
        return
    for _ in range(p.int(1, 6)):
        m = p.pick(models)
        op = edit(p, m, models)
        if op is None:
            continue
        harness.feature("edit", op, len(models))
        for other in models:
            agree(other, op if other is m or op == "copy" else "a change to a copy")
    for m in models:
        saved(m)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__)
