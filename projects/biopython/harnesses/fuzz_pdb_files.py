#!/usr/bin/env python3
"""Fuzz Biopython's 3-D structure readers (PDB, mmCIF, PQR, PDBML, PIC, DSSP and NACCESS output)
and structure analysis with file bytes, starting from its own test files.

A damaged file may be refused; for a structure that is accepted:

1. Written as PDB and read back, it has the same atoms at the same coordinates (to 0.001 A).
2. A copy that is rotated and shifted superimposes back onto the original with an RMSD of zero,
   and the SVD and quaternion (QCP) superimposers agree on that RMSD.
3. Every pair of atoms ``NeighborSearch`` reports is within the radius, and it reports every pair
   a direct distance computation finds.
4. The centre of mass of the structure is inside the bounding box of its atoms.
5. Peptide sequences, backbone angles (phi, psi, tau, theta), the number of CA atoms near a residue
   and its split into half spheres equal a direct computation from the atoms.

Polypeptide building, internal coordinates and back, solvent accessibility,
mmCIF writing and header parsing also run on every accepted structure, for
hangs and crashes of the interpreter.
"""

import io
import os
import tempfile

import filefuzz
from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio.PDB import (CaPPBuilder, FastMMCIFParser, MMCIFIO, MMCIFParser, NeighborSearch, PDBIO, PDBParser,
                         PPBuilder, Selection, Superimposer)
    from Bio.PDB.DSSP import make_dssp_dict
    from Bio.PDB.HSExposure import ExposureCN, HSExposureCA, HSExposureCB
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.PDB.NACCESS import process_asa_data, process_rsa_data
    from Bio.PDB.PDBMLParser import PDBMLParser
    from Bio.PDB.PICIO import read_PIC, write_PIC
    from Bio.PDB.SASA import ShrakeRupley
    from Bio.PDB.cealign import CEAligner
    from Bio.PDB.parse_pdb_header import parse_pdb_header
    from Bio.PDB.qcprot import QCPSuperimposer
    from Bio.Data import IUPACData
    from Bio.SVDSuperimposer import SVDSuperimposer

FORMATS = ["pdb", "mmcif", "fast-mmcif", "pqr", "pdbml", "pic", "mmcif-dict", "pdb-header", "dssp", "naccess-rsa", "naccess-asa"]
STRUCTURES = FORMATS[:6]
WHY = ("Coordinates are the data of structural biology. An atom that moves or disappears between reading and writing, or a "
       "neighbour that is missed, changes contacts, interfaces and every measurement made on the structure.")


def parse(fmt, body):
    text = filefuzz.text(body)
    if fmt == "pdb":
        return PDBParser(QUIET=True).get_structure("s", io.StringIO(text))
    if fmt == "pqr":
        return PDBParser(QUIET=True, is_pqr=True).get_structure("s", io.StringIO(text))
    if fmt == "mmcif":
        return MMCIFParser(QUIET=True).get_structure("s", io.StringIO(text))
    if fmt == "fast-mmcif":
        return FastMMCIFParser(QUIET=True).get_structure("s", io.StringIO(text))
    if fmt == "pdbml":
        return PDBMLParser().get_structure(io.StringIO(text))
    if fmt == "pic":
        return read_PIC(io.StringIO(text))
    if fmt == "mmcif-dict":
        return MMCIF2Dict(io.StringIO(text))
    if fmt == "pdb-header":
        return parse_pdb_header(io.StringIO(text))
    if fmt == "naccess-rsa":
        return process_rsa_data(text.splitlines(keepends=True))
    if fmt == "naccess-asa":
        return process_asa_data(text.splitlines(keepends=True))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "f.dssp")
        with open(path, "wb") as fh:
            fh.write(body)
        return make_dssp_dict(path)


def atom_table(structure):
    return [(a.get_full_id()[1:], tuple(round(float(x), 3) for x in a.coord)) for a in structure.get_atoms()]


def dihedral(a, b, c, d):
    """The torsion angle of four points in radians, or None where three of them are nearly on one line."""
    u, v, w = b - a, c - b, d - c
    x, y = np.cross(u, v), np.cross(v, w)
    if min(np.linalg.norm(x), np.linalg.norm(y)) < 0.1 or min(map(np.linalg.norm, (u, v, w))) < 0.1:
        return None
    return float(np.arctan2(np.dot(np.cross(x, y), v / np.linalg.norm(v)), np.dot(x, y)))


def check_peptides(structure, plain):
    """Sequence and backbone angles of the peptides that Biopython finds, against the atoms."""
    def place(residue, name):
        return residue[name].coord.astype(np.float64)

    def same(got, want):
        return want is None or got is not None and abs((got - want + np.pi) % (2 * np.pi) - np.pi) < 2e-2

    for pp in PPBuilder().build_peptides(structure):
        sequence, angles, tau = str(pp.get_sequence()), pp.get_phi_psi_list(), pp.get_tau_list()
        if not plain:
            continue
        want = "".join(IUPACData.protein_letters_3to1.get(r.get_resname().capitalize(), "?") for r in pp)
        harness.check(len(sequence) == len(pp) and all(a == b or b == "?" for a, b in zip(sequence, want)), "The sequence of a peptide differs from its residues",
                      check="peptide sequence", expected=want, got=sequence, why=WHY)
        if not all(r.has_id(name) for r in pp for name in ("N", "CA", "C")):
            continue
        for i, (phi, psi) in enumerate(angles):
            back = dihedral(place(pp[i - 1], "C"), *(place(pp[i], x) for x in ("N", "CA", "C"))) if i else None
            ahead = dihedral(*(place(pp[i], x) for x in ("N", "CA", "C")), place(pp[i + 1], "N")) if i + 1 < len(pp) else None
            harness.check(same(phi, back) and same(psi, ahead), "get_phi_psi_list gives other backbone angles than the coordinates of the atoms",
                          check="phi and psi from the atoms", expected=(back, ahead), got=(phi, psi), why="Ramachandran plots are drawn from these angles.")
        want = [dihedral(*(place(pp[i + k], "CA") for k in range(4))) for i in range(len(pp) - 3)]
        harness.check(len(tau) == len(want) and all(map(same, tau, want)), "get_tau_list gives other angles than the CA atoms", check="tau from the atoms",
                      expected=want, got=tau, why=WHY)
    for pp in CaPPBuilder().build_peptides(structure):
        theta = pp.get_theta_list()
        if plain:
            points = [a.coord.astype(np.float64) for a in pp.get_ca_list()]
            for i, got in enumerate(theta):
                u, v = points[i] - points[i + 1], points[i + 2] - points[i + 1]
                size = np.linalg.norm(u) * np.linalg.norm(v)
                if size > 0.1:
                    want = float(np.dot(u, v) / size)
                    harness.check(abs(np.cos(got) - want) < 1e-3, "get_theta_list gives other angles than the CA atoms", check="theta from the atoms",
                                  expected=float(np.arccos(np.clip(want, -1, 1))), got=got, why=WHY)


def check_exposure(structure, plain):
    """Residue exposure: the number of CA atoms within 12 angstroms, and its split into two half spheres."""
    near, half_ca, half_cb = ExposureCN(structure[0]), HSExposureCA(structure[0]), HSExposureCB(structure[0])
    if not plain:
        return
    chosen = [r for pp in CaPPBuilder().build_peptides(structure[0]) for r in pp if r.has_id("CA")]
    points = np.array([r["CA"].coord for r in chosen], dtype=np.float64).reshape(-1, 3)
    apart = np.linalg.norm(points[:, None] - points[None], axis=-1)
    np.fill_diagonal(apart, np.inf)
    for i, residue in enumerate(chosen):
        if (abs(apart[i] - 12.0) < 1e-3).any():
            continue  # rounding decides
        key, want = (residue.get_parent().id, residue.id), int((apart[i] < 12.0).sum())
        if key in near:
            harness.check(near[key] == want, "ExposureCN is not the number of CA atoms within 12 angstroms of the residue's CA atom", check="coordination number",
                          expected=want, got=near[key], why="Buried and exposed residues are told apart by this number.")
        for kind, half in (("HSExposureCA", half_ca), ("HSExposureCB", half_cb)):
            if key in half:
                harness.check(half[key][0] + half[key][1] == want, f"The two half spheres of {kind} do not hold all CA atoms within 12 angstroms",
                              check=f"half spheres of {kind}", expected=want, got=half[key][:2], why="Buried and exposed residues are told apart by this number.")


def use(structure, fmt, opt, body):
    atoms = list(structure.get_atoms())
    n = len(atoms)
    harness.feature("atoms", fmt, 0 if n == 0 else 1 if n < 4 else 2 if n < 40 else 3)
    if n == 0 or n > 400:
        return
    coords = np.array([a.coord for a in atoms], dtype=np.float64)
    sane = bool(np.isfinite(coords).all() and np.abs(coords).max() < 9000)
    # one model, no alternate locations, no two atoms under one id: the checks below compare atom by atom
    plain = (sane and len(structure) == 1 and not any(a.is_disordered() for a in atoms)
             and not any(r.is_disordered() for r in structure.get_residues()) and len({a.get_full_id() for a in atoms}) == n)
    for op in (lambda: structure.header, lambda: Selection.unfold_entities(structure, "R"), lambda: structure.copy(),
               lambda: [r.get_resname() for r in structure.get_residues()], lambda: [c.id for c in structure.get_chains()],
               lambda: [a.get_bfactor() + a.get_occupancy() for a in atoms], lambda: repr(structure),
               lambda: [a.element + str(a.mass) + str(a.get_fullname()) for a in atoms]):
        with harness.rejects():
            op()

    for op in (lambda: check_peptides(structure, plain), lambda: check_exposure(structure, plain)):
        with harness.rejects():
            op()

    if plain:
        with harness.rejects() as c:
            com = np.asarray(structure.center_of_mass(), dtype=np.float64)
        if c.ok and np.isfinite(com).all():
            lo, hi = coords.min(axis=0) - 1e-3, coords.max(axis=0) + 1e-3
            harness.check(bool(((com >= lo) & (com <= hi)).all()), "The centre of mass of a structure lies outside the box around its atoms",
                          check="centre of mass inside bounding box", expected=(lo.tolist(), hi.tolist()), got=com.tolist(), why=WHY)

    if plain and fmt in ("pdb", "mmcif", "fast-mmcif"):
        handle = io.StringIO()
        io_ = PDBIO()
        with harness.rejects() as w:
            io_.set_structure(structure)
            io_.save(handle)
        if w.ok:
            harness.code("io_ = PDBIO(); io_.set_structure(structure); io_.save('out.pdb')",
                         "back = PDBParser(QUIET=True).get_structure('s', 'out.pdb')")
            with harness.rejects() as rb:
                back = PDBParser(QUIET=True).get_structure("s", io.StringIO(handle.getvalue()))
            names_ok = all(len(a.get_id()) <= 4 and a.get_id().isascii() and a.get_id().strip() == a.get_id() and a.get_id().isalnum()
                           and len(a.get_parent().get_resname().strip()) == 3 and a.get_parent().get_resname().isalnum()
                           and -999 < a.get_parent().id[1] < 9999 and len(a.get_parent().get_parent().id) == 1
                           and a.get_parent().get_parent().id.isalnum() and a.element and a.get_serial_number() is not None
                           for a in atoms)
            if rb.ok and names_ok and fmt == "pdb":
                want, have = atom_table(structure), atom_table(back)
                harness.check(have == want, "A structure changes when it is written as PDB and read back", check="PDB write and read keeps atoms",
                              expected=want[:40], got=have[:40], why=WHY)
        handle = io.StringIO()
        with harness.rejects():
            cif = MMCIFIO()
            cif.set_structure(structure)
            cif.save(handle)
            MMCIFParser(QUIET=True).get_structure("s", io.StringIO(handle.getvalue()))

    if plain and n >= 2:
        radius = [1.0, 2.0, 4.5, 8.0][opt % 4]
        harness.note("neighbour radius", radius)
        pairs = NeighborSearch(atoms).search_all(radius)
        dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        index = {id(a): i for i, a in enumerate(atoms)}
        found = {tuple(sorted((index[id(a)], index[id(b)]))) for a, b in pairs}
        harness.check(all(dist[i, j] <= radius + 1e-3 for i, j in found), "NeighborSearch reports a pair of atoms farther apart than the radius",
                      check="neighbours are within the radius", expected=radius, got=max((float(dist[i, j]) for i, j in found), default=0.0), why=WHY)
        want = {(i, j) for i in range(n) for j in range(i + 1, n) if dist[i, j] <= radius - 1e-3}
        harness.check(want <= found, "NeighborSearch misses a pair of atoms that are within the radius", check="every neighbour found",
                      expected=sorted(want - found)[:10], got=len(found), why=WHY)

    spread = plain and n >= 4 and np.linalg.matrix_rank(coords - coords.mean(axis=0), tol=1e-3) == 3
    if spread:
        angle = 0.1 + (opt % 31) / 10.0
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        moved = structure.copy()
        moved.transform(rot.astype(np.float64), np.array([1.5, -2.0, 0.25]))
        if len(list(moved.get_atoms())) != n:
            return
        sup = Superimposer()
        sup.set_atoms(atoms, list(moved.get_atoms()))
        scale = float(np.abs(coords).max()) + 1.0
        harness.check(sup.rms <= 2e-3 * scale, "A rotated copy of a structure does not superimpose back onto the original",
                      check="superimpose a rotated copy", expected=0.0, got=float(sup.rms), why=WHY)
        other = np.array([a.coord for a in moved.get_atoms()], dtype=np.float64)
        svd = SVDSuperimposer()
        svd.set(coords, other)
        svd.run()
        qcp = QCPSuperimposer()
        qcp.set(coords, other)
        qcp.run()
        harness.check(abs(svd.get_rms() - qcp.get_rms()) <= 2e-3 * scale, "The SVD and QCP superimposers give different RMSDs for the same atoms",
                      check="SVD and QCP agree", expected=float(svd.get_rms()), got=float(qcp.get_rms()), why=WHY)

    if opt & 64 and n <= 150:
        with harness.rejects():
            ShrakeRupley(n_points=20).compute(structure[0], level="R")
        with harness.rejects():
            for chain in list(structure[0])[:2]:
                chain.atom_to_internal_coordinates()
                chain.internal_to_atom_coordinates()
            write_PIC(structure, io.StringIO())
        with harness.rejects():
            ce = CEAligner()
            ce.set_reference(structure)
            ce.align(structure.copy())


def test_one_input(data: bytes) -> None:
    got = filefuzz.split(data, FORMATS)
    if got is None:
        return
    fmt, opt, body = got
    harness.feature("format", fmt)
    harness.note("format", fmt)
    harness.note("file", body[:400])
    harness.attach("input.txt", filefuzz.text(body))
    if fmt == "pdb":
        harness.code("structure = PDBParser(QUIET=True).get_structure('s', 'input.txt')", imports=["from Bio.PDB import PDBIO, PDBParser"])
    with harness.rejects() as r:
        found = parse(fmt, body)
    if not r.ok:
        return
    if fmt in STRUCTURES:
        if found is not None:
            use(found, fmt, opt, body)
    else:
        with harness.rejects():
            repr(found), len(found)


def accepts(fmt, body):
    found = parse(fmt, body)
    if fmt in STRUCTURES:
        return found is not None and 0 < sum(1 for _ in found.get_atoms()) <= 400
    return bool(found) and (fmt != "pdb-header" or bool(found.get("name") or found.get("idcode")))


def seeds():
    return filefuzz.seeds(FORMATS, accepts, filefuzz.test_files("PDB", "PQR"), per_format=16)


def tokens():
    return harness.literals("Bio.PDB.PDBParser", "Bio.PDB.MMCIFParser", "Bio.PDB.MMCIF2Dict", "Bio.PDB.parse_pdb_header",
                            "Bio.PDB.PDBMLParser", "Bio.PDB.PICIO", "Bio.PDB.DSSP", "Bio.PDB.NACCESS", "Bio.PDB.Polypeptide", limit=1200)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, tokens=tokens, time_limit=5)
