#!/usr/bin/env python3
"""Fuzz Biotite's CIF and BinaryCIF support, with Biopython's mmCIF tokenizer as the reference.

Each input is a small structure, a table of difficult strings, or a number column. Checks:

1. A structure and its bonds are the same after writing and reading CIF, BinaryCIF and compressed BinaryCIF.
2. Any text in a CIF table is read back unchanged, by Biotite and by Biopython's MMCIF2Dict.
3. Every BinaryCIF encoding, alone or chained, gives back the data; ``compress`` stays within its tolerance.
"""

import io
import re

import btgen
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx

    btgen.use_ccd()

IMPORTS = [*btgen.IMPORTS, "import biotite.structure.io.pdbx as pdbx", "import io"]
WHY = "CIF and BinaryCIF are the formats of the Protein Data Bank; a changed value there is a wrong structure for every later step."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    [structure, structure, table, columns, encodings][p.int(0, 4)](p)


def text_of(file):
    buffer = io.StringIO()
    file.write(buffer)
    return buffer.getvalue()


def binary_copy(file):
    buffer = io.BytesIO()
    file.write(buffer)
    buffer.seek(0)
    return pdbx.BinaryCIFFile.read(buffer)


def structure(p):
    atoms, src = btgen.atoms(p, 1, 10, with_bonds=p.bool(), sorted_chains=p.bool(), limit=900.0)
    n = atoms.array_length()
    if p.int(0, 3) == 3:  # names that need quotes in a CIF file
        names = [p.pick(["O5'", 'C"', "H5''", "N", "_A", "#1", "data_", "'X", ";"]) for _ in range(n)]
        atoms.atom_name = np.array(names, dtype="U6")
        src.append(f"atoms.atom_name = {btgen.lit(atoms.atom_name)}")
    extra = []
    for name, draw in (("b_factor", lambda: float(p.int(-999, 9999)) / 100), ("occupancy", lambda: p.pick([1.0, 0.5, 0.33])), ("charge", lambda: p.int(-3, 3)), ("entity_id", lambda: p.pick(["1", "2"]))):
        if p.bool():
            values = np.array([draw() for _ in range(n)])
            atoms.set_annotation(name, values)
            src.append(f"atoms.set_annotation({name!r}, {btgen.lit(values)})")
            extra.append(name)
    depth = p.pick([0, 1, 2, 3])  # 0: a single model
    if depth:
        bonds, atoms = atoms.bonds, struc.stack([atoms] * depth)
        atoms.coord = atoms.coord + np.arange(depth, dtype=np.float32)[:, None, None]
        atoms.bonds = bonds
        src += [f"atoms = struc.stack([atoms] * {depth})", f"atoms.coord = atoms.coord + np.arange({depth}, dtype=np.float32)[:, None, None]"]
    kind = harness.setting("format", p.pick(["cif", "bcif", "compressed"]), "cif")
    author = harness.setting("use_author_fields", p.bool(), False)
    make = "pdbx.CIFFile()" if kind == "cif" else "pdbx.BinaryCIFFile()"
    harness.code(*src, f"file = {make}", "pdbx.set_structure(file, atoms)", *(["file = pdbx.compress(file)"] if kind == "compressed" else []), f"file.write('out.{kind[-3:]}')", imports=IMPORTS)
    file = pdbx.CIFFile() if kind == "cif" else pdbx.BinaryCIFFile()
    pdbx.set_structure(file, atoms)
    if kind == "compressed":
        file = pdbx.compress(file)
    if kind == "cif":
        text = text_of(file)
        harness.attach("out.cif", text)
        again = pdbx.CIFFile.read(io.StringIO(text))
        table = MMCIF2Dict(io.StringIO(text))
        want = atoms.atom_name.tolist() * max(depth, 1)
        harness.check(table["_atom_site.label_atom_id"] == want, "Biopython reads other atom names from the CIF file that Biotite writes", check="Biopython: atom names", expected=want,
                      got=table["_atom_site.label_atom_id"], why=WHY)
        xyz = np.array([table[f"_atom_site.Cartn_{c}"] for c in "xyz"], dtype=float).T
        harness.check(np.allclose(xyz, atoms.coord.reshape(-1, 3), atol=6e-4), "Biopython reads other coordinates from the CIF file that Biotite writes", check="Biopython: coordinates",
                      expected=atoms.coord.reshape(-1, 3).tolist(), got=xyz.tolist(), why=WHY)
    else:
        again = binary_copy(file)
    harness.check(pdbx.get_model_count(again) == max(depth, 1), "The number of models changes in a PDBx round trip", check="models", expected=max(depth, 1), got=pdbx.get_model_count(again), why=WHY)
    models = [(1, atoms[0] if depth else atoms)] + ([(None, atoms), (-1, atoms[-1])] if depth else [])
    for model, part in models:
        harness.code(f"print(pdbx.get_structure(file, model={model}, extra_fields={extra}, use_author_fields={author}))")
        got = pdbx.get_structure(again, model=model, extra_fields=extra, use_author_fields=author)
        diff = btgen.differences(part, got, atol=6e-4)
        if (atoms.res_id == -1).any():
            harness.check(not diff, "The residue number -1 changes in a PDBx round trip", check="round trip: residue number -1", expected="no difference", got=diff, why=WHY)
        harness.check(not diff, f"A structure changes in a PDBx round trip ({kind})", check=f"round trip: {kind}", expected="no difference", got=diff, why=WHY)
        for name in extra:
            x, y = part.get_annotation(name), got.get_annotation(name)
            harness.check(np.allclose(x, y, atol=6e-3) if x.dtype.kind == "f" else x.tolist() == y.tolist(), f"The {name} changes in a PDBx round trip", check=f"round trip: {name}", expected=x.tolist(), got=y.tolist(),
                          why=WHY)
    if atoms.bonds is not None:
        first = models[0][1]
        keys = list(zip(first.chain_id.tolist(), first.res_id.tolist(), first.ins_code.tolist(), first.atom_name.tolist()))
        # components are identified by name, so two residues of one name must have the same atoms and bonds
        if len(set(keys)) == n and len(set(first.res_name[struc.get_residue_starts(first)].tolist())) == struc.get_residue_count(first):
            harness.code("print(pdbx.get_structure(file, model=1, include_bonds=True).bonds)")
            got = {tuple(map(int, b[:2])) for b in pdbx.get_structure(again, model=1, include_bonds=True).bonds.as_array()}
            want = {tuple(map(int, b[:2])) for b in atoms.bonds.as_array()}
            place = struc.get_residue_positions(first, np.arange(first.array_length()))
            inside = lambda s: {b for b in s if place[b[0]] == place[b[1]]}  # noqa: E731
            harness.check(want <= got, "A bond is lost in a PDBx round trip", check="round trip: bonds", expected=sorted(want), got=sorted(got), why=WHY)
            if inside(want):
                harness.check(inside(got) == inside(want), "A bond within a residue appears in a PDBx round trip", check="round trip: extra bonds", expected=sorted(inside(want)), got=sorted(inside(got)), why=WHY)


PIECES = ["a", "B", "1", " ", "  ", "'", '"', "\n", "\n;", ";", "#", "_", "?", ".", "data_", "loop_", "save_", "stop_", "$", "[", "]", "\t", "' ", '" ', "-", "é", "1.5"]


# Biotite ends a text at an indented semicolon. The text of 3,000 random PDB entries has no such line.
INDENTED = re.compile(r"\n[ \t]+;")


def table(p):
    """A category of difficult strings."""
    rows, cols = p.int(1, 4), p.int(1, 3)
    columns = {f"col{c}": ["".join(p.pick(PIECES) for _ in range(p.int(0, 5))) for _ in range(rows)] for c in range(cols)}
    # a bare "?" or "." stands for a missing value
    harness.code(f"columns = {columns!r}", "file = pdbx.CIFFile({'x': pdbx.CIFBlock({'test': pdbx.CIFCategory(columns)})})", "text = file.serialize()", "print(text)",
                 "print({k: v.as_array(str).tolist() for k, v in pdbx.CIFFile.deserialize(text)['x']['test'].items()})", imports=IMPORTS)
    file = pdbx.CIFFile({"x": pdbx.CIFBlock({"test": pdbx.CIFCategory({k: np.array(v) for k, v in columns.items()})})})
    both = any(("\n;" in v) for c in columns.values() for v in c)
    if not both and any(INDENTED.search(v) for c in columns.values() for v in c):
        return
    text = file.serialize()
    harness.attach("table.cif", text)
    again = pdbx.CIFFile.deserialize(text)["x"]["test"]
    got = {k: v.as_array(str).tolist() for k, v in again.items()}
    label = "with a line that begins with a semicolon" if both else "multi-line" if any("\n" in v for c in columns.values() for v in c) else "single-line"
    harness.check(got == columns, f"Text changes when a CIF table is written and read again ({label})", check=f"table: round trip ({label})", expected=columns, got=got, why=WHY,
                  priority=harness.LOW if both else harness.MID)
    # MMCIF2Dict trims multi-line text (also used for both kinds of quotes) and takes a quoted value that begins with an underscore for a name
    if not any("\n" in v or ("'" in v and '"' in v) or v.startswith(("_", "loop_", "data_")) for c in columns.values() for v in c):
        theirs = MMCIF2Dict(io.StringIO(text))
        got = {k: theirs.get(f"_test.{k}") for k in columns}
        harness.check(got == columns, f"Biopython reads other text from a CIF table that Biotite writes ({label})", check=f"table: Biopython ({label})", expected=columns, got=got, why=WHY, priority=harness.LOW)


def numbers(p, kind=None):
    n = p.pick([1, 2, 5, 12, 40, 200])
    kind = kind or p.pick(["int", "small", "constant", "steps", "float", "wide"])
    rng = np.random.default_rng(p.int(0, 65535))
    dtype = p.pick([np.int32, np.int8, np.int16, np.uint8, np.uint16, np.uint32, np.int64])
    if kind == "float":
        a = np.round(rng.normal(0, 10.0 ** p.int(-2, 4), n), p.int(0, 5)).astype(p.pick([np.float32, np.float64]))
        return a
    lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
    lo, hi = max(lo, -(2**31)), min(hi, 2**32 - 1)
    if dtype == np.int64:
        hi = 2**31 - 1
    if kind == "int":
        a = np.array([p.pick([lo, hi, 0, 1, lo + 1, hi - 1, 127, 100, 126]) for _ in range(min(n, 12))])
    elif kind == "small":
        a = rng.integers(max(lo, -5), 6, n)
    elif kind == "constant":
        a = np.full(n, p.pick([0, 1, hi, lo]))
    elif kind == "steps":
        a = np.minimum(np.arange(n) * p.pick([1, 3, 100]), hi)
    else:
        a = rng.integers(lo, hi, n, endpoint=True)
    return a.astype(dtype)


def columns(p):
    """compress() and the default encodings of a column of numbers or strings, with a mask."""
    if p.bool():
        a = numbers(p)
    else:
        words = [p.pick(["", "A", "BB", "é", "x" * 20, ".", "?", " "]) for _ in range(p.int(1, 4))]
        a = np.array([p.pick(words) for _ in range(p.pick([1, 3, 30]))])
    rtol, atol = harness.setting("rtol", p.pick([1e-6, 1e-3, 0]), 1e-6), harness.setting("atol", p.pick([1e-4, 1e-2, 1e-8]), 1e-4)
    mask = np.array([p.int(0, 2) for _ in range(len(a))], dtype=np.uint8) if p.int(0, 2) == 2 else None
    src = f"column = pdbx.BinaryCIFColumn(pdbx.BinaryCIFData({btgen.lit(a)}){'' if mask is None else f', pdbx.BinaryCIFData({btgen.lit(mask)})'})"
    harness.code(src, "file = pdbx.BinaryCIFFile({'x': pdbx.BinaryCIFBlock({'test': pdbx.BinaryCIFCategory({'col': column})})})", f"small = pdbx.compress(file, rtol={rtol}, atol={atol})",
                 "small.write('out.bcif')", "print(pdbx.BinaryCIFFile.read('out.bcif')['x']['test']['col'].data.array)", imports=IMPORTS)
    column = pdbx.BinaryCIFColumn(pdbx.BinaryCIFData(a), None if mask is None else pdbx.BinaryCIFData(mask))
    file = pdbx.BinaryCIFFile({"x": pdbx.BinaryCIFBlock({"test": pdbx.BinaryCIFCategory({"col": column})})})
    if a.dtype.kind in "iu" and a.dtype.itemsize == 8 and a.max() > 2**31 - 1:
        return  # the format has no 64-bit integers
    for name, f in (("uncompressed", file), ("compressed", pdbx.compress(file, rtol=rtol, atol=atol))):
        c = binary_copy(f)["x"]["test"]["col"]
        got = c.data.array
        if a.dtype.kind == "f":
            slack = np.maximum(rtol * np.abs(a), atol) + 4 * np.finfo(np.float32).eps * np.abs(a) if name == "compressed" else 0
            ok = got.shape == a.shape and np.all(np.abs(got.astype(float) - a.astype(float)) <= slack * 1.01)
        else:
            ok = got.tolist() == a.tolist()
        label = {"f": "floats", "U": "strings"}.get(a.dtype.kind, "integers")
        harness.check(bool(ok), f"A BinaryCIF column of {label} changes when it is written {name} and read again", check=f"column: {name} {label}", expected=a.tolist()[:20], got=got.tolist()[:20], why=WHY)
        if mask is not None:
            harness.check(c.mask.array.tolist() == mask.tolist(), "A BinaryCIF mask changes when it is written and read again", check=f"column: {name} mask", expected=mask.tolist(), got=c.mask.array.tolist(), why=WHY)


def encodings(p):
    """A chain of encodings that a file may use."""
    a = numbers(p, p.pick(["small", "constant", "steps", "wide", "int", "float"]))
    chain, src = [], []

    def add(text):
        src.append(f"pdbx.{text}")
        chain.append(eval(f"pdbx.{text}", {"pdbx": pdbx, "np": np}))  # noqa: S307 - our own text

    slack = 0.0
    if a.dtype.kind == "f":
        if p.bool():
            factor = p.pick([1, 10, 1000, 100000])
            if np.abs(a).max() * factor > 2**31 - 1:
                return
            add(f"FixedPointEncoding({factor})")
            slack = 0.5 / factor
        else:
            lo, hi, steps = float(a.min()), float(a.max()) + 1.0, p.pick([2, 16, 1000])
            add(f"IntervalQuantizationEncoding({lo}, {hi}, {steps})")
            slack = (hi - lo) / (steps - 1) / 2
        slack = slack * 1.001 + 8 * np.finfo(np.float32).eps * float(np.abs(a).max()) + 1e-12
    elif a.dtype == np.int64:
        a = a.astype(np.int32)
    if p.bool():
        add("DeltaEncoding()")
    if p.bool():
        add("RunLengthEncoding()")
    if p.bool():
        add(f"IntegerPackingEncoding({p.pick([1, 2])})")
    add("ByteArrayEncoding()")
    harness.code(f"a = {btgen.lit(a)}", f"data = pdbx.BinaryCIFData(a, [{', '.join(src)}])", "again = pdbx.BinaryCIFData.deserialize(data.serialize())", "print(again.array)", imports=IMPORTS)
    harness.feature("chain", [type(x).__name__ for x in chain])
    with harness.rejects(ValueError, OverflowError) as r:  # values that do not fit into the integer types of the format
        content = pdbx.BinaryCIFData(a, chain).serialize()
    if not r.ok:
        return
    got = pdbx.BinaryCIFData.deserialize(content).array
    ok = got.shape == a.shape and (np.all(np.abs(got.astype(float) - a.astype(float)) <= slack) if slack else got.tolist() == a.tolist())
    names = ", ".join(type(x).__name__.replace("Encoding", "") for x in chain)
    harness.check(bool(ok), f"Data changes when it is encoded and decoded with BinaryCIF ({names})", check=f"encoding: {names}", expected=a.tolist()[:20], got=got.tolist()[:20], why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(5))
