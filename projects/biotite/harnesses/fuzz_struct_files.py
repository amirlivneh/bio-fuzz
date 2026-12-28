#!/usr/bin/env python3
"""Fuzz Biotite's structure file parsers with the bytes of a file.

Seeds are Biotite's own test files. A damaged file may be refused; checks run on files that are accepted:

1. Writing the parsed file and reading it again gives the same content.
2. The structure of an accepted file can be written in its own format and read again unchanged.
3. The number of models equals the number of structures that the file gives.
"""

import io

import btgen
import filefuzz
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    import biotite.structure.io.gro as gro
    import biotite.structure.io.mol as mol
    import biotite.structure.io.pdb as pdb
    import biotite.structure.io.pdbqt as pdbqt
    import biotite.structure.io.pdbx as pdbx

    btgen.use_ccd()

WHY = "A file that Biotite accepts must keep its content when it is processed and written again."
FORMATS = ["pdb", "cif", "bcif", "mol", "sdf", "gro", "pdbqt"]
SUFFIXES = {"pdb": [".pdb"], "cif": [".cif"], "bcif": [".bcif"], "mol": [".sdf"], "sdf": [".sdf"], "gro": [".gro"], "pdbqt": [".pdbqt", ".pdb"]}
READ = {"pdb": pdb.PDBFile, "cif": pdbx.CIFFile, "bcif": pdbx.BinaryCIFFile, "mol": mol.MOLFile, "sdf": mol.SDFile, "gro": gro.GROFile, "pdbqt": pdbqt.PDBQTFile}


def load(fmt, body):
    if fmt == "bcif":
        return pdbx.BinaryCIFFile.read(io.BytesIO(body))
    return READ[fmt].read(io.StringIO(body.decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")))


def readable(body):
    return body.decode("latin-1")


def written(fmt, file):
    buffer = io.BytesIO() if fmt == "bcif" else io.StringIO()
    file.write(buffer)
    out = buffer.getvalue()
    return out if fmt == "bcif" else out.encode("latin-1", "replace")


def promises_too_much(body):
    """True when a GRO file gives far more atoms than it has lines. Biotite makes room for that number of atoms before it
    reads them, so a damaged number of a few bytes takes gigabytes. A file that lost some of its lines is still tested."""
    lines = body.splitlines()
    for line in lines:
        try:
            atoms = int(line)  # Biotite takes every line with only a number as the number of atoms of a model
        except ValueError:
            continue
        if atoms > len(lines) + 1000:
            return True
    return False


def structure(fmt, file, model=1):
    if fmt in ("cif", "bcif"):
        return pdbx.get_structure(file, model=model)
    if fmt in ("mol", "sdf"):
        return mol.get_structure(file)
    return file.get_structure(model=model)


def accepts(fmt, body):
    structure(fmt, load(fmt, body))


def test_one_input(data: bytes) -> None:
    parts = filefuzz.split(data, FORMATS)
    if parts is None:
        return
    fmt, option, body = parts
    if fmt != "bcif" and not filefuzz.plain_text(body):
        return
    if fmt == "gro" and promises_too_much(body):
        return
    harness.note("format", fmt)
    harness.attach(f"input.{fmt}", readable(body))
    module = {"cif": "pdbx.CIFFile", "bcif": "pdbx.BinaryCIFFile", "mol": "mol.MOLFile", "sdf": "mol.SDFile"}.get(fmt, f"{fmt}.{READ[fmt].__name__}")
    getter = {"cif": "pdbx.get_structure(file, model=1)", "bcif": "pdbx.get_structure(file, model=1)", "mol": "file.get_structure()", "sdf": "mol.get_structure(file)"}.get(fmt, "file.get_structure(model=1)")
    harness.code(f"file = {module}.read('input.{fmt}')", f"print({getter})",
                 imports=["import biotite.structure.io.pdb as pdb", "import biotite.structure.io.pdbx as pdbx", "import biotite.structure.io.mol as mol", "import biotite.structure.io.gro as gro",
                          "import biotite.structure.io.pdbqt as pdbqt"])
    with harness.rejects() as r:
        file = load(fmt, body)
        if fmt in ("cif", "bcif"):
            tables = content(file)
        atoms = structure(fmt, file)
    if fmt in ("cif", "bcif") and option % 3 == 0:
        extras(fmt, body)
    if not r.ok or atoms.array_length() == 0:
        return
    if fmt in ("cif", "bcif"):
        again = content(load(fmt, written(fmt, file)))
        harness.check(set(again) == set(tables) and all(same(again[k], tables[k]) for k in tables), f"The tables of an accepted {fmt} file change when it is written and read again", check=f"{fmt}: tables",
                      expected=sorted(tables)[:20], got=[k for k in tables if k not in again or not same(again[k], tables[k])][:5], why=WHY)
    models(fmt, file, atoms)
    if np.isfinite(atoms.coord).all() and np.abs(atoms.coord).max() < 900:
        rewrite(fmt, atoms)


def content(file):
    return {(b, c, k): column.as_array(str) for b, block in file.items() for c, category in block.items() for k, column in category.items()}


def same(a, b):
    return a.shape == b.shape and a.tolist() == b.tolist()


def extras(fmt, body):
    """Everything else that can be read from a PDBx file; an error on a damaged file is no finding."""
    for f in (pdbx.get_sequence, pdbx.list_assemblies, pdbx.get_assembly, pdbx.get_unit_cell, pdbx.get_component, pdbx.get_sse, pdbx.get_model_count):
        harness.note("function", f.__name__)
        with harness.rejects():
            f(load(fmt, body))


def models(fmt, file, atoms):
    if fmt in ("mol", "sdf", "pdbqt"):
        return
    count = pdbx.get_model_count(file) if fmt in ("cif", "bcif") else file.get_model_count()
    harness.check(count >= 1, f"A {fmt} file with a structure has no models", check=f"{fmt}: model count", expected=">= 1", got=count, why=WHY)
    if count <= 5:
        with harness.rejects() as r:  # a later model may be damaged
            last = structure(fmt, file, model=count)
            back = structure(fmt, file, model=-1)
        if r.ok:
            harness.check(np.array_equal(last.coord, back.coord, equal_nan=True), f"Model -1 of a {fmt} file is not its last model", check=f"{fmt}: last model", why=WHY)


def rewrite(fmt, atoms):
    """The structure alone, written in the same format."""
    with harness.rejects(struc.BadStructureError, ValueError) as r:  # for example a name that is too long for the format
        if fmt == "pdbqt":
            return
        file = READ[fmt]()
        if fmt in ("cif", "bcif"):
            pdbx.set_structure(file, atoms)
        elif fmt in ("mol", "sdf"):
            mol.set_structure(file, atoms)
        else:
            file.set_structure(atoms)
        body = written(fmt, file)
    if not r.ok:
        return
    harness.attach(f"again.{fmt}", readable(body))
    again = structure(fmt, load(fmt, body))
    tol = {"gro": 5.1e-3, "mol": 1.6e-4, "sdf": 1.6e-4}.get(fmt, 1.1e-3)
    skip = {"gro": ["chain_id", "ins_code", "hetero", "element"], "mol": btgen.ANNOTATIONS[:-1], "sdf": btgen.ANNOTATIONS[:-1]}.get(fmt, [])
    plain = all(str(v).isascii() and str(v).isprintable() and " " not in str(v) and "\t" not in str(v) for k in btgen.ANNOTATIONS for v in set(atoms.get_annotation(k).tolist()))
    if not plain or (np.abs(atoms.res_id) > 998).any() or (atoms.res_id == -1).any():
        return  # names with spaces and numbers that wrap are covered by the pdb and pdbx targets
    diff = btgen.differences(atoms, again, atol=tol, skip=skip)
    harness.check(not diff, f"The structure of an accepted {fmt} file changes when it is written and read again", check=f"{fmt}: structure round trip", expected="no difference", got=diff, why=WHY)


SEEDS = filefuzz.seeds(FORMATS, accepts, ("structure", "data"), SUFFIXES, most=8) if __name__ == "__main__" else []

if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=SEEDS, tokens=["ATOM  ", "HETATM", "MODEL ", "ENDMDL", "CONECT", "CRYST1", "TER", "REMARK 350", "loop_", "_atom_site.", "data_", "M  END", "V2000", "V3000", "M  V30", "M  CHG",
                                                                  "> <", "$$$$", "BRANCH", "ROOT", "A000", "?", "."])
