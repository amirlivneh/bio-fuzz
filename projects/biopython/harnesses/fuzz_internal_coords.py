#!/usr/bin/env python3
"""Fuzz Biopython's internal coordinates of proteins (``Bio.PDB.internal_coords``) and its 3-D vector helpers.

A protein structure can be stored as atom positions (x, y, z), or as *internal coordinates*: bond
lengths, bond angles and dihedral (torsion) angles such as phi, psi, omega and the side-chain chi
angles. Biopython converts both ways, which is how a structure is edited ("turn psi of residue 3
to 60 degrees") and rebuilt. ``pdb_files`` only parses files; this target builds peptides from a
fuzzed sequence, edits them, and checks the conversions against each other. Modes:

1. ``peptide``: a peptide built from a sequence with default geometry (``read_PIC_seq``), then
   edited with ``set_angle``, ``bond_set``, ``bond_rotate`` and ``set_length``:
   every angle and length that was set is read back after atoms are rebuilt and measured again;
   bonded atoms are at the stored bond length; ``structure_rebuild_test`` passes; the structure
   survives a PIC file (over ``picFlags``, ``hCut``, ``pCut``), a PDB file, ``IC_duplicate`` and
   ``copy.deepcopy``; a distance matrix plus dihedral signs rebuilds the same shape; the OpenSCAD
   export runs.
2. ``vectors``: ``Bio.PDB.vectors`` vs NumPy: ``calc_angle`` and ``calc_dihedral`` vs their
   formulas; ``rotaxis`` and ``m2rotaxis`` are inverses; ``rotmat`` turns one vector onto another;
   ``refmat`` mirrors; ``coord_space`` moves three atoms to the documented frame and back; the
   homogeneous rotation and translation matrices; spherical coordinates.
3. ``settings``: a peptide read from a PDB file under class-level settings and less used calls: an
   atom filter (``accept_atoms``), ``gly_Cbeta``, ``make_extended``, serial assembly, a rebuild of a
   residue window, a longer ``MaxPeptideBond`` over a gap, the order of ``AtomKey`` objects,
   ``ic_rebuild.write_PDB`` with a header, and the PyMOL script of the half sphere exposure vectors.
"""

import contextlib
import copy
import io
import math
import os
import tempfile
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio.PDB import PDBIO, PDBParser, vectors
    from Bio.PDB.ic_rebuild import IC_duplicate, compare_residues, report_IC, structure_rebuild_test
    from Bio.PDB.internal_coords import IC_Residue
    from Bio.PDB.PICIO import read_PIC, read_PIC_seq, write_PIC
    from Bio.PDB.qcprot import QCPSuperimposer
    from Bio.PDB.SCADIO import write_SCAD
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord

warnings.filterwarnings("ignore")
AMINO = "ACDEFGHIKLMNPQRSTVWY"
DIHEDRALS = ["phi", "psi", "omega", "chi1", "chi2", "chi3", "chi4", "chi5", "N:CA:C:O"]
# Only values that fix the position of an atom by themselves are edited. A side chain stores more angles than
# it needs (N:CA:CB, the ring bonds), so setting one of those does not have to move the atoms.
BOND_ANGLES = ["tau"]
ANGLES = DIHEDRALS + BOND_ANGLES
LENGTHS = ["N:CA", "CA:C", "C:O"]
FLAGS = [IC_Residue.picFlagsDefault, 0, IC_Residue.pic_flags.all, IC_Residue.pic_flags.primary, IC_Residue.pic_flags.secondary,
         IC_Residue.pic_flags.hedra | IC_Residue.pic_flags.initAtoms, IC_Residue.pic_flags.classic, IC_Residue.pic_flags.classic_b,
         IC_Residue.pic_flags.psi | IC_Residue.pic_flags.omg | IC_Residue.pic_flags.phi]
WHY = ("Structures are edited and rebuilt through internal coordinates (loop modelling, side-chain packing, 3-D printing). "
       "An angle that is not the one that was set, or atoms that move in a file round trip, give a wrong model with no error.")
IMPORTS = ["import copy, io", "import numpy as np", "from Bio.PDB import PDBIO, PDBParser", "from Bio.PDB.PICIO import read_PIC, read_PIC_seq, write_PIC",
           "from Bio.PDB.ic_rebuild import IC_duplicate, compare_residues, structure_rebuild_test", "from Bio.Seq import Seq",
           "from Bio.SeqRecord import SeqRecord"]


def check(cond, summary, name, expected=None, got=None):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY)


def coords_of(structure):
    return np.array([atom.coord for atom in structure.get_atoms()], dtype=float)


def shape_distance(a, b):
    """RMSD of two atom sets after the best rigid superposition."""
    if a.shape != b.shape or len(a) < 3:
        return 0.0 if a.shape == b.shape else float("inf")
    sup = QCPSuperimposer()
    sup.set(a, b)
    sup.run()
    return float(sup.get_rms())


def angle_gap(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def mode_peptide(p):
    seq = "".join(p.pick(AMINO) for _ in range(p.int(2, 7)))
    harness.note("sequence", seq)
    lines = [f"structure = read_PIC_seq(SeqRecord(Seq({seq!r}), id='1abc', description='peptide'))", "structure.internal_to_atom_coordinates()",
             "residues = list(structure.get_residues())"]
    harness.code(*lines, imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        structure = read_PIC_seq(SeqRecord(Seq(seq), id="1abc", description="peptide"))
        structure.internal_to_atom_coordinates()
    if not r.ok:
        return
    residues = list(structure.get_residues())
    check(len(residues) == len(seq), "A peptide built from a sequence has another number of residues", "peptide: residues", len(seq), len(residues))
    edits = []
    for _ in range(p.int(0, 5)):
        ri = p.int(0, len(residues) - 1)
        ric = residues[ri].internal_coord
        how = p.pick(["set_angle", "set_angle", "bond_set", "bond_rotate", "set_length"])
        if how == "set_length":
            key, value = p.pick(LENGTHS), round(p.float(1.2, 1.8), 3)
            if ric.get_length(key) is None:
                continue
            line = f"residues[{ri}].internal_coord.set_length({key!r}, {value})"
            with harness.rejects(strict=True) as r:
                ric.set_length(key, value)
        else:
            key = p.pick(ANGLES if how == "set_angle" else DIHEDRALS)  # bond_set and bond_rotate turn a dihedral
            if key in BOND_ANGLES:
                value = float(p.pick([105, 108, 110, 112, 115, 120])) + round(p.float(-1, 1), 2) * p.int(0, 1)
            else:
                value = float(p.pick([-180, -150, -120, -60, -44, 0, 30, 60, 90, 120, 179, 180])) + round(p.float(-1, 1), 2) * p.int(0, 1)
            before = ric.get_angle(key)
            if before is None:
                continue
            line = f"residues[{ri}].internal_coord.{how}({key!r}, {value})"
            with harness.rejects(strict=True) as r:
                getattr(ric, how)(key, value)
            if how == "bond_rotate":
                value = before + value
        if not r.ok:
            return
        lines.append(line)
        edits = [e for e in edits if (e[0], e[2]) != (ri, key)] + [(ri, how, key, value)]
    lines += ["structure.internal_to_atom_coordinates()", "structure.atom_to_internal_coordinates()",
              "print([(r.get_resname(), r.internal_coord.get_angle('phi'), r.internal_coord.get_angle('psi'), r.internal_coord.get_angle('chi1')) for r in residues])",
              "print(structure_rebuild_test(structure)['report'])"]
    harness._CTX.code = []
    harness.code(*lines, imports=IMPORTS)
    harness.note("edits", [(i, how, key, value) for i, how, key, value in edits])
    with harness.rejects(strict=True) as r:
        structure.internal_to_atom_coordinates()
    if not r.ok:
        return
    built = coords_of(structure)
    check(np.isfinite(built).all(), "Rebuilding atoms from internal coordinates gives a position that is not a number", "peptide: finite atoms")
    # Angles of one residue share atoms: a second edit of the same residue can change the first angle, so only
    # residues with one edit are read back. chi angles and "tau" overlap with other keys in the same way.
    per_residue = {}
    for e in edits:
        per_residue.setdefault(e[0], []).append(e)
    single = [es[0] for es in per_residue.values() if len(es) == 1 and residues[es[0][0]].get_resname() != "PRO"]  # the proline ring closes on N and CA
    for ri, how, key, value in single:
        ric = residues[ri].internal_coord
        if how == "set_length":
            got = ric.get_length(key)
            check(got is not None and abs(got - value) < 1e-3, "A bond length read back differs from the length that was set", "peptide: length read back",
                  value, got)
        else:
            got = ric.get_angle(key)
            check(got is not None and angle_gap(got, value) < 1e-3, f"An angle read back differs from the angle that {how} set", f"peptide: angle read back after {how}",
                  value, got)
    with harness.rejects(strict=True) as r:
        structure.atom_to_internal_coordinates()
    if not r.ok:
        return
    for ri, how, key, value in single:
        ric = residues[ri].internal_coord
        if how == "set_length":
            got = ric.get_length(key)
            ok = got is not None and (abs(got - value) < 2e-3 or residues[ri].get_resname() == "PRO")
            a, b = key.split(":")
            res = residues[ri]
            if a in res and b in res and res.get_resname() != "PRO":  # the proline ring closes on N and CA
                dist = float(np.linalg.norm(res[a].coord - res[b].coord))
                check(abs(dist - value) < 2e-3, "Two bonded atoms are not at the bond length that was set", "peptide: atoms at the set length", value, dist)
        else:
            got = ric.get_angle(key)
            ok = got is not None and angle_gap(got, value) < 0.25  # the standard geometry that peptides are built from closes to about 0.2 degrees; measured structures are exact
        check(ok, f"An angle or length measured from the rebuilt atoms differs from the value that {how} set", f"peptide: measured after {how}", value, got)
    with harness.rejects(strict=True) as r:
        report = structure_rebuild_test(structure)
    if r.ok:
        check(report["pass"], "structure_rebuild_test fails for a peptide that Biopython built itself", "peptide: rebuild test", "ALL OK", report["report"])
    step = p.pick(["pic", "pic", "pdb", "duplicate", "deepcopy", "distances", "scad", "report"])
    harness.feature("peptide step", step)
    reference = coords_of(structure)
    if step == "pic":
        flags = harness.setting("picFlags", p.pick(FLAGS), IC_Residue.picFlagsDefault)
        hcut = harness.setting("hCut", p.pick([None, None, 5.0, 180.0]), None)
        pcut = harness.setting("pCut", p.pick([None, None, 5.0, 180.0]), None)
        defaults = harness.setting("defaults", p.bool(), False)
        harness.code("handle = io.StringIO()", f"write_PIC(structure, handle, picFlags={int(flags)}, hCut={hcut}, pCut={pcut})", "handle.seek(0)",
                     f"again = read_PIC(handle, defaults={defaults or not (int(flags) == int(IC_Residue.picFlagsDefault) and hcut is None and pcut is None)})", "again.internal_to_atom_coordinates()",
                     "print(compare_residues(structure, again)['report'])")
        handle = io.StringIO()
        complete = int(flags) == int(IC_Residue.picFlagsDefault) and hcut is None and pcut is None
        with harness.rejects(strict=True) as r:
            write_PIC(structure, handle, picFlags=flags, hCut=hcut, pCut=pcut)
            handle.seek(0)
            again = read_PIC(handle, defaults=defaults or not complete)  # a file that leaves values out needs the default values
        if not r.ok or again is None:
            check(r.ok is False or again is not None, "A PIC file written by Biopython is not read back", "peptide: PIC file is read")
            return
        check([x.get_resname() for x in again.get_residues()] == [x.get_resname() for x in residues], "The residues change when a structure is written as a PIC file and read back",
              "peptide: PIC keeps residues", [x.get_resname() for x in residues], [x.get_resname() for x in again.get_residues()])
        if complete or defaults:
            with harness.rejects(strict=True) as r:
                again.internal_to_atom_coordinates()
            if r.ok and complete:
                other = coords_of(again)
                gap = shape_distance(reference, other)
                check(gap < 0.01, "The atoms move when a structure is written as a PIC file and rebuilt from it", "peptide: PIC keeps the shape",
                      "RMSD below 0.01", gap)
    elif step == "pdb":
        harness.code("handle = io.StringIO()", "writer = PDBIO()", "writer.set_structure(structure)", "writer.save(handle)", "handle.seek(0)",
                     "again = PDBParser(QUIET=True).get_structure('again', handle)", "again.atom_to_internal_coordinates()",
                     "print(compare_residues(structure, again)['report'])")
        handle = io.StringIO()
        with harness.rejects(strict=True) as r:
            writer = PDBIO()
            writer.set_structure(structure)
            writer.save(handle)
            handle.seek(0)
            again = PDBParser(QUIET=True).get_structure("again", handle)
            again.atom_to_internal_coordinates()
        if not r.ok:
            return
        other = coords_of(again)
        check(other.shape == reference.shape and np.abs(other - reference).max() < 2e-3, "The atoms move when a rebuilt structure is written as a PDB file and read back",
              "peptide: PDB keeps atoms")
        for a, b in zip(residues, again.get_residues()):
            for key in ("phi", "psi", "omega", "chi1"):
                x, y = a.internal_coord.get_angle(key), b.internal_coord.get_angle(key)
                check((x is None) == (y is None) and (x is None or angle_gap(x, y) < 0.5), f"{key} changes when a structure is written as a PDB file and read back",
                      "peptide: PDB keeps angles", x, y)
    elif step in ("duplicate", "deepcopy"):
        harness.code("again = IC_duplicate(structure)" if step == "duplicate" else "again = copy.deepcopy(structure)",
                     "print(compare_residues(structure, again)['report'])")
        with harness.rejects(strict=True) as r:
            again = IC_duplicate(structure) if step == "duplicate" else copy.deepcopy(structure)
            if step == "duplicate":
                again.internal_to_atom_coordinates()
            report = compare_residues(structure, again)
        if r.ok:
            check(report["pass"], f"A copy of a structure made with {'IC_duplicate' if step == 'duplicate' else 'copy.deepcopy'} differs from the structure",
                  f"peptide: {step} equals the structure", "ALL OK", report["report"])
    elif step == "distances":
        harness.code("chain = next(structure.get_chains()).internal_coord", "plot, signs = chain.distance_plot(), chain.dihedral_signs()",
                     "before = np.array([a.coord for a in structure.get_atoms()])", "chain.distplot_to_dh_arrays(plot, signs)",
                     "chain.distance_to_internal_coordinates()", "chain.atomArrayValid[:] = False", "structure.internal_to_atom_coordinates()",
                     "print(np.abs(np.array([a.coord for a in structure.get_atoms()]) - before).max())")
        chain = next(structure.get_chains()).internal_coord
        with harness.rejects(strict=True) as r:
            plot, signs = chain.distance_plot(), chain.dihedral_signs()
            chain.distplot_to_dh_arrays(plot, signs)
            chain.distance_to_internal_coordinates()
            chain.atomArrayValid[:] = False
            structure.internal_to_atom_coordinates()
        if r.ok:
            check(np.allclose(plot, plot.T) and (np.diag(plot) == 0).all(), "The distance plot of a chain is not a symmetric matrix with a zero diagonal",
                  "peptide: distance plot")
            gap = shape_distance(reference, coords_of(structure))
            check(gap < 0.01, "A chain rebuilt from its own distance matrix and dihedral signs has another shape", "peptide: rebuilt from distances",
                  "RMSD below 0.01", gap)
    elif step == "scad":
        scale = harness.setting("scale", p.pick([10.0, 1.0, 2.5]), 10.0)
        harness.code("from Bio.PDB.SCADIO import write_SCAD", f"write_SCAD(structure, io.StringIO(), {scale})")
        handle = io.StringIO()
        with harness.rejects(strict=True) as r:
            write_SCAD(structure, handle, scale, pdbid="1abc" if p.bool() else None, backboneOnly=p.bool(), includeCode=p.bool(),
                       maxPeptideBond=p.pick([None, 1.4]), start=p.pick([None, 1]), fin=p.pick([None, 3]), handle=p.pick(["protein", "x"]))
        if r.ok:
            check(len(handle.getvalue()) > 0, "write_SCAD writes an empty file", "peptide: SCAD file is written")
    else:
        harness.code("print([r.internal_coord.pdb_residue_string() for r in residues])",
                     "print([sorted(r.internal_coord.dihedra.values()) for r in residues])")
        ric = residues[p.int(0, len(residues) - 1)].internal_coord
        for call in (lambda: report_IC(structure, verbose=True), lambda: (str(ric), repr(ric), ric.pretty_str()), lambda: ric.pdb_residue_string(),
                     lambda: [ric.pick_angle(key) for key in ANGLES], lambda: [ric.pick_length(key) for key in LENGTHS],
                     lambda: (ric.set_flexible(), ric.set_hbond()), lambda: sorted(ric.hedra.values()), lambda: sorted(ric.dihedra.values())):
            with harness.rejects(strict=True):
                call()


# --------------------------------------------------------------------------- vectors


def unit(v):
    return v / np.linalg.norm(v)


def frame_limit(a0, a1, a2):
    """The rounding error that ``coord_space`` may make for three atoms.

    It takes the angle to the Z axis from ``arccos(z / r)``. Close to the axis the quotient rounds to nearly 1, so the
    angle is off by up to 3e-8 radians. The error grows with the size of the coordinates, and again when the first atom
    is close to the line through the other two.
    """
    a0, a1, a2 = (np.ravel(a)[:3] for a in (a0, a1, a2))
    eps, line = np.finfo(float).eps, a2 - a1
    length = np.linalg.norm(line)
    angle = min(np.sqrt(6 * eps), 6 * eps / max(np.linalg.norm(line[:2]) / length, eps))
    height = np.linalg.norm(np.cross(a0 - a1, line)) / length
    return 1e-6 + 2 * angle * (length + np.linalg.norm(a1)) * (1 + np.linalg.norm(a0 - a1) / height)


def mode_vectors(p):
    pts = p.floats(12, -20, 20).reshape(4, 3)
    op = p.pick(["angle", "dihedral", "rotaxis", "rotmat", "refmat", "coord_space", "homog", "spherical", "vector"])
    harness.feature("vector op", op)
    harness.note("points", pts.tolist())
    V = [vectors.Vector(*row) for row in pts]
    harness.code(f"points = np.array({pts.tolist()!r})", "from Bio.PDB import vectors", "v = [vectors.Vector(*row) for row in points]", imports=["import numpy as np"])
    distinct = all(np.linalg.norm(pts[i] - pts[j]) > 1e-3 for i in range(4) for j in range(i))
    if op == "angle":
        a, b = pts[0] - pts[1], pts[2] - pts[1]
        if np.linalg.norm(a) < 1e-3 or np.linalg.norm(b) < 1e-3:
            return
        want = math.acos(max(-1.0, min(1.0, float(np.dot(unit(a), unit(b))))))
        harness.code("print(vectors.calc_angle(v[0], v[1], v[2]))")
        got = vectors.calc_angle(V[0], V[1], V[2])
        check(abs(got - want) < 1e-6, "calc_angle differs from the angle between the two bonds", "vectors: calc_angle", want, got)
    elif op == "dihedral":
        b0, b1, b2 = pts[0] - pts[1], pts[2] - pts[1], pts[3] - pts[2]
        n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
        if not distinct or np.linalg.norm(n1) < 1e-2 or np.linalg.norm(n2) < 1e-2:
            return
        b1u = unit(b1)
        v, w = b0 - np.dot(b0, b1u) * b1u, b2 - np.dot(b2, b1u) * b1u
        want = math.atan2(float(np.dot(np.cross(b1u, v), w)), float(np.dot(v, w)))
        harness.code("print(vectors.calc_dihedral(v[0], v[1], v[2], v[3]))")
        got = vectors.calc_dihedral(V[0], V[1], V[2], V[3])
        gap = abs((got - want + math.pi) % (2 * math.pi) - math.pi)
        check(gap < 1e-5, "calc_dihedral differs from the torsion angle of the four points", "vectors: calc_dihedral", want, got)
    elif op == "rotaxis":
        axis = pts[0]
        theta = p.float(-3.0, 3.0)
        if np.linalg.norm(axis) < 1e-2:
            return
        harness.code(f"m = vectors.rotaxis({theta!r}, v[0])", "print(m, vectors.m2rotaxis(m))")
        m = vectors.rotaxis(theta, V[0])
        check(np.allclose(m @ m.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(m) - 1) < 1e-9, "rotaxis does not return a rotation matrix", "vectors: rotaxis is a rotation")
        check(np.allclose(m @ unit(axis), unit(axis), atol=1e-9), "rotaxis does not leave its axis in place", "vectors: rotaxis keeps the axis")
        angle, back_axis = vectors.m2rotaxis(m)
        m2 = vectors.rotaxis(angle, back_axis)
        check(np.allclose(m, m2, atol=1e-6), "m2rotaxis does not return the angle and axis of the rotation matrix it is given", "vectors: m2rotaxis inverts rotaxis",
              m.tolist(), m2.tolist())
    elif op == "rotmat":
        a, b = pts[0], pts[1]
        if np.linalg.norm(a) < 1e-2 or np.linalg.norm(b) < 1e-2 or np.linalg.norm(unit(a) - unit(b)) < 1e-3 or np.linalg.norm(unit(a) + unit(b)) < 1e-3:
            return
        harness.code("m = vectors.rotmat(v[0], v[1])", "print(v[0].left_multiply(m).normalized(), v[1].normalized())")
        m = vectors.rotmat(V[0], V[1])
        got = unit(m @ a)
        check(np.allclose(got, unit(b), atol=1e-6), "rotmat(p, q) does not turn p onto q", "vectors: rotmat", unit(b).tolist(), got.tolist())
    elif op == "refmat":
        a, b = pts[0], pts[1]
        if np.linalg.norm(a) < 1e-2 or np.linalg.norm(b) < 1e-2 or np.linalg.norm(unit(a) - unit(b)) < 1e-3:
            return
        harness.code("m = vectors.refmat(v[0], v[1])", "print(v[0].left_multiply(m).normalized(), v[1].normalized())")
        m = vectors.refmat(V[0], V[1])
        got = unit(m @ a)
        check(np.allclose(got, unit(b), atol=1e-6) and np.allclose(m @ m, np.eye(3), atol=1e-6), "refmat(p, q) is not the mirror that takes p onto q",
              "vectors: refmat", unit(b).tolist(), got.tolist())
    elif op == "coord_space":
        a0, a1, a2 = pts[0], pts[1], pts[2]
        if not distinct or np.linalg.norm(np.cross(a0 - a1, a2 - a1)) < 1e-2:
            return
        # The documentation asks for column arrays; Biopython's own code and tests pass flat arrays of x, y, z, 1.
        shape = (3, 4, 1) if harness.setting("column arrays", p.int(0, 7) == 0, False) else (3, 4)
        acs = np.array([[*a0, 1.0], [*a1, 1.0], [*a2, 1.0]]).reshape(shape)
        harness.code(f"acs = np.array([[*points[0], 1.0], [*points[1], 1.0], [*points[2], 1.0]]).reshape({shape})",
                     "forward, back = vectors.coord_space(acs[0], acs[1], acs[2], True)", "print([forward @ a for a in acs])")
        with harness.rejects(strict=True) as r:
            forward, back = vectors.coord_space(acs[0], acs[1], acs[2], True)
        if not r.ok:
            return
        moved = [(forward @ a).ravel() for a in acs]
        check(np.allclose(moved[1][:3], 0, atol=1e-6), "coord_space does not move the middle atom to the origin", "vectors: coord_space origin",
              [0, 0, 0], moved[1][:3].tolist())
        limit = frame_limit(a0, a1, a2)
        check(abs(moved[2][0]) < limit and abs(moved[2][1]) < limit and moved[2][2] > 0, "coord_space does not put the third atom on the +Z axis",
              "vectors: coord_space Z axis", "(0, 0, positive)", moved[2][:3].tolist())
        check(abs(moved[0][1]) < 1e-6, "coord_space does not put the first atom in the XZ plane", "vectors: coord_space XZ plane", 0.0, float(moved[0][1]))
        check(np.allclose(back @ forward, np.eye(4), atol=1e-6), "The reverse matrix of coord_space does not undo the forward matrix", "vectors: coord_space reverse")
    elif op == "homog":
        theta = p.float(-3.0, 3.0)
        axis = p.pick(["x", "y", "z"])
        harness.code(f"print(vectors.homog_rot_mtx({theta!r}, {axis!r}))")
        m = vectors.homog_rot_mtx(theta, axis)
        want = vectors.rotaxis(theta, vectors.Vector(*{"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]))
        check(np.allclose(m[:3, :3], want, atol=1e-9) and np.allclose(m[3], [0, 0, 0, 1]) and np.allclose(m[:3, 3], 0),
              "homog_rot_mtx differs from the rotation about the same axis", "vectors: homog_rot_mtx", want.tolist(), m[:3, :3].tolist())
        t = vectors.homog_trans_mtx(*map(float, pts[0]))
        check(np.allclose(t @ np.array([*pts[1], 1.0]), [*(pts[0] + pts[1]), 1.0]), "homog_trans_mtx does not translate a point", "vectors: homog_trans_mtx")
        s = vectors.homog_scale_mtx(2.5)
        check(np.allclose((s @ np.array([*pts[1], 1.0]))[:3], 2.5 * pts[1]), "homog_scale_mtx does not scale a point", "vectors: homog_scale_mtx")
        buf = np.identity(4)
        {"x": vectors.set_X_homog_rot_mtx, "y": vectors.set_Y_homog_rot_mtx, "z": vectors.set_Z_homog_rot_mtx}[axis](theta, buf)
        check(np.allclose(buf, m, atol=1e-9), "The in-place rotation matrix setter differs from homog_rot_mtx", "vectors: in-place rotation matrix")
    elif op == "spherical":
        v = pts[0]
        if np.linalg.norm(v) < 1e-2:
            return
        harness.code("print(vectors.get_spherical_coordinates(points[0].reshape(3, 1)))")
        r_, azimuth, polar = (float(np.ravel(x)[0]) for x in vectors.get_spherical_coordinates(v.reshape(3, 1)))
        back = np.array([r_ * math.sin(polar) * math.cos(azimuth), r_ * math.sin(polar) * math.sin(azimuth), r_ * math.cos(polar)])
        check(np.allclose(back, v, atol=1e-6), "get_spherical_coordinates does not describe the point it is given", "vectors: spherical coordinates",
              v.tolist(), back.tolist())
    else:
        a, b = V[0], V[1]
        harness.code("print(v[0] + v[1], v[0] - v[1], v[0] * v[1], v[0] ** v[1], v[0].norm(), v[0].angle(v[1]))")
        check(np.allclose((a + b).get_array(), pts[0] + pts[1]) and np.allclose((a - b).get_array(), pts[0] - pts[1]), "Vector addition or subtraction is wrong",
              "vectors: add and subtract")
        check(abs(a * b - float(np.dot(pts[0], pts[1]))) < 1e-9, "Vector * Vector is not the dot product", "vectors: dot product")
        check(np.allclose((a ** b).get_array(), np.cross(pts[0], pts[1])), "Vector ** Vector is not the cross product", "vectors: cross product")
        check(abs(a.norm() - np.linalg.norm(pts[0])) < 1e-9 and abs(a.normsq() - np.dot(pts[0], pts[0])) < 1e-9, "Vector.norm is not the length", "vectors: norm")
        with harness.rejects():
            repr(a)
        check(np.allclose((-a).get_array(), -pts[0]) and np.allclose((a / 2.0).get_array(), pts[0] / 2) and np.allclose(a.copy().get_array(), pts[0]) and a[0] == pts[0][0],
              "Negating, dividing, copying or indexing a Vector gives other coordinates", "vectors: small operations")
        matrix = np.array([pts[1], pts[2], pts[3]])
        check(np.allclose(a.left_multiply(matrix).get_array(), matrix @ pts[0]) and np.allclose(a.right_multiply(matrix).get_array(), pts[0] @ matrix),
              "left_multiply or right_multiply is not the product of the Vector with the matrix", "vectors: matrix products", (matrix @ pts[0]).tolist(),
              a.left_multiply(matrix).get_array().tolist())
        if min(np.linalg.norm(pts[0]), np.linalg.norm(pts[1])) > 1e-2:
            check(np.allclose(a.normalized().get_array(), unit(pts[0])), "normalized() is not the Vector divided by its length", "vectors: normalized",
                  unit(pts[0]).tolist(), a.normalized().get_array().tolist())
            want = pts[1] - unit(pts[0]) * np.dot(unit(pts[0]), pts[1])
            got = vectors.vector_to_axis(a, b).get_array()
            check(np.allclose(got, want, atol=1e-5), "vector_to_axis is not the part of the point's Vector at a right angle to the line", "vectors: vector_to_axis",
                  want.tolist(), got.tolist())
        turns = np.array([0.1, -2.0])
        for name, axis in (("multi_rot_Z", "z"), ("multi_rot_Y", "y")):
            got = getattr(vectors, name)(turns)
            check(all(np.allclose(got[i], vectors.homog_rot_mtx(t, axis)) for i, t in enumerate(turns)), f"{name} gives other matrices than homog_rot_mtx",
                  f"vectors: {name}", vectors.homog_rot_mtx(turns[0], axis).tolist(), got[0].tolist())
        if distinct and np.linalg.norm(np.cross(pts[0] - pts[1], pts[2] - pts[1])) > 1e-2:
            sets = np.array([[[*pts[i], 1.0] for i in order] for order in ((0, 1, 2), (2, 1, 0))])
            forward, back = vectors.multi_coord_space(sets, 2, True)
            for k in range(2):
                want = vectors.coord_space(*sets[k], True)
                limit = frame_limit(*sets[k])
                check(np.allclose(forward[k], want[0], atol=limit) and np.allclose(back[k], want[1], atol=limit), "multi_coord_space gives other matrices than coord_space "
                      "for the same three atoms", "vectors: multi_coord_space", np.asarray(want[0]).tolist(), forward[k].tolist())
    if p.remaining() and p.int(0, 2) == 2:  # after all other draws, so that saved inputs decode as before
        half_turn(p)


def half_turn(p):
    """Rotations by 180 degrees: the symmetry of a protein made of two equal chains."""
    line = [p.int(-3, 3) for _ in range(3)] if p.bool() else p.floats(3, -20, 20).tolist()
    if np.linalg.norm(line) < 1e-2:
        return
    axis = unit(np.array(line, float))
    v = vectors.Vector(*line)
    harness.feature("half turn", sum(abs(x) > 1e-9 for x in line))
    start = [f"line = vectors.Vector({', '.join(map(repr, line))})"]
    imports = ["import numpy as np", "from Bio.PDB import vectors"]
    if p.bool():
        harness.code(*start, "m = vectors.rotaxis2m(np.pi, line)", "angle, axis = vectors.m2rotaxis(m)", "again = vectors.rotaxis2m(angle, axis)", imports=imports)
        m = vectors.rotaxis2m(np.pi, v)
        angle, back = vectors.m2rotaxis(m)
        again = vectors.rotaxis2m(angle, back)
        harness.check(np.allclose(m, again, atol=1e-4), "m2rotaxis returns a wrong axis for a rotation by 180 degrees", check="vectors: m2rotaxis of a half turn",
                      expected=m.round(4).tolist(), got=again.round(4).tolist(), why="A two-fold symmetry axis is the most common one in protein crystals. The axis that comes back points elsewhere.")
    else:
        harness.code(*start, "m = vectors.rotmat(line, -line)", "size = round(float(np.linalg.det(m)), 6)  # 1 for a rotation, -1 for a mirror", imports=imports)
        m = vectors.rotmat(v, -v)
        check(np.allclose(m @ axis, -axis, atol=1e-6), "rotmat(p, q) does not turn p onto q when they are opposite", "vectors: rotmat of opposite vectors",
              (-axis).tolist(), (m @ axis).tolist())
        size = round(float(np.linalg.det(m)), 6)
        harness.check(size == 1.0, "rotmat(p, q) returns a mirror, not a rotation, when p and q are opposite", check="vectors: rotmat is a rotation (opposite vectors)",
                      expected=1.0, got=size, why="A mirror turns every amino acid into its mirror image, which does not occur in proteins.")


def _parsed_peptide(seq):
    """A peptide with default geometry, written as a PDB file and read again: atoms first, internal coordinates not yet computed."""
    built = read_PIC_seq(SeqRecord(Seq(seq), id="1abc", description="peptide"))
    built.internal_to_atom_coordinates()
    text = io.StringIO()
    writer = PDBIO()
    writer.set_structure(built)
    writer.save(text)
    return PDBParser(QUIET=True).get_structure("pep", io.StringIO(text.getvalue()))


def _backbone_angles(chain):
    out = {}
    for res in chain:
        for key in ("phi", "psi", "omega"):
            value = res.internal_coord.get_angle(key) if res.internal_coord else None
            if value is not None:
                out[res.id[1], key] = float(value)
    return out


def _atom_map(chain):
    return {(atom.get_parent().id[1], atom.get_id()): np.array(atom.coord, dtype=float) for atom in chain.get_atoms()}


def mode_settings(p):
    """Class-level settings and less used calls: the atom filter, glycine C-beta, the extended chain, serial assembly, a residue window, a longer peptide bond limit, atom key order."""
    from Bio.PDB.internal_coords import AtomKey, IC_Chain

    seq = "".join(p.pick(AMINO + "GG") for _ in range(p.int(3, 7)))
    what = p.pick(["atom filter", "glycine C-beta", "extended", "serial", "window", "chain break", "atom keys", "file with header", "half sphere script"])
    harness.note("sequence", seq)
    harness.feature("setting", what)
    start = ["built = read_PIC_seq(SeqRecord(Seq(%r), id='1abc', description='peptide'))" % seq, "built.internal_to_atom_coordinates()",
             "text = io.StringIO(); writer = PDBIO(); writer.set_structure(built); writer.save(text)",
             "chain = PDBParser(QUIET=True).get_structure('pep', io.StringIO(text.getvalue()))[0]['A']"]
    with harness.rejects(strict=True) as r:
        structure = _parsed_peptide(seq)
        chain = structure[0]["A"]
        chain.atom_to_internal_coordinates()
        base_angles = _backbone_angles(chain)
        base_atoms = _atom_map(chain)
    if not r.ok:
        return
    n = len(seq)
    if what == "atom filter":
        kind = p.pick(["accept_backbone", "accept_mainchain"])
        accepted = set(getattr(IC_Residue, kind))
        harness.code(*start, f"IC_Residue.accept_atoms = IC_Residue.{kind}", "chain.atom_to_internal_coordinates()", "print(structure_rebuild_test(chain))", imports=IMPORTS)
        old = IC_Residue.accept_atoms
        IC_Residue.accept_atoms = getattr(IC_Residue, kind)
        try:
            with harness.rejects(strict=True) as r:
                other = _parsed_peptide(seq)[0]["A"]
                other.atom_to_internal_coordinates()
                angles = _backbone_angles(other)
                used = {ak.akl[3] for res in other for ak in (res.internal_coord.ak_set or ())}
                report = structure_rebuild_test(other)
        finally:
            IC_Residue.accept_atoms = old
        if not r.ok:
            return
        check(used <= accepted, "With an atom filter, internal coordinates still use atoms outside the filter", "settings: atom filter is applied", sorted(accepted), sorted(used - accepted))
        check(set(angles) == set(base_angles) and all(angle_gap(angles[k], base_angles[k]) < 1e-6 for k in angles), "The atom filter changes phi, psi or omega of the backbone",
              "settings: atom filter keeps the backbone angles", base_angles, angles)
        kept = sum(1 for (_, name) in base_atoms if name in accepted)
        check(report["aCoordMatchCount"] == kept, "A rebuild under an atom filter does not return every accepted atom at its place", "settings: atom filter rebuild", kept,
              {k: v for k, v in report.items() if k != "report"})
    elif what == "glycine C-beta":
        harness.code(*start, "IC_Residue.gly_Cbeta = True", "chain.atom_to_internal_coordinates()", imports=IMPORTS)
        IC_Residue.gly_Cbeta = True
        try:
            with harness.rejects(strict=True) as r:
                other = _parsed_peptide(seq)[0]["A"]
                other.atom_to_internal_coordinates()
                angles = _backbone_angles(other)
                with_cb = {res.id[1]: [d for d in res.internal_coord.dihedra.values() if any(ak.akl[3] == "CB" for ak in d.atomkeys)] for res in other if res.get_resname() == "GLY"}
                values = [float(d.angle) for ds in with_cb.values() for d in ds]
        finally:
            IC_Residue.gly_Cbeta = False
        if not r.ok:
            return
        check(all(len(ds) >= 1 for ds in with_cb.values()), "With gly_Cbeta on, a glycine gets no internal coordinates for a C-beta atom", "settings: glycine C-beta is added",
              "a dihedral angle with CB for each glycine", {k: len(v) for k, v in with_cb.items()})
        check(all(np.isfinite(v) and -180.0 <= v <= 180.0 for v in values), "The C-beta dihedral angle of a glycine is not an angle", "settings: glycine C-beta angle", "-180 to 180", values)
        check(set(angles) == set(base_angles) and all(angle_gap(angles[k], base_angles[k]) < 1e-6 for k in angles), "gly_Cbeta changes phi, psi or omega of the backbone",
              "settings: glycine C-beta keeps the backbone angles", base_angles, angles)
    elif what == "extended":
        harness.code(*start, "chain.atom_to_internal_coordinates()", "chain.internal_coord.make_extended()", "chain.internal_to_atom_coordinates()", "chain.atom_to_internal_coordinates()",
                     imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            lengths = {res.id[1]: [res.internal_coord.get_length(k) for k in LENGTHS] for res in chain}
            chain.internal_coord.make_extended()
            chain.internal_to_atom_coordinates()
            chain.atom_to_internal_coordinates()
            angles = _backbone_angles(chain)
            after = {res.id[1]: [res.internal_coord.get_length(k) for k in LENGTHS] for res in chain}
        if not r.ok:
            return
        wrong = {k: v for k, v in angles.items() if k[1] in ("phi", "psi") and angle_gap(v, 123.0 if k[1] == "psi" else -104.0) > 1e-2}
        check(not wrong and set(angles) == set(base_angles), "make_extended does not set every phi to -104 and every psi to 123 degrees", "settings: extended chain", "phi -104, psi 123", wrong)
        check(all(abs(a - b) < 1e-3 for k in lengths for a, b in zip(lengths[k], after[k]) if a is not None and b is not None), "make_extended changes bond lengths",
              "settings: extended chain keeps bond lengths", lengths, after)
    elif what == "serial":
        ri, key, value = p.int(1, n), p.pick(["psi", "phi", "omega", "chi1"]), float(p.int(-179, 180))
        harness.code(*start, "chain.atom_to_internal_coordinates()", f"chain[{ri}].internal_coord.set_angle({key!r}, {value})", "IC_Chain.ParallelAssembleResidues = False",
                     "chain.internal_to_atom_coordinates()", imports=IMPORTS + ["from Bio.PDB.internal_coords import IC_Chain"])
        with harness.rejects(strict=True) as r:
            if chain[ri].internal_coord.get_angle(key) is None:
                return
            chain[ri].internal_coord.set_angle(key, value)
            twin = copy.deepcopy(chain)
            chain.internal_to_atom_coordinates()
            IC_Chain.ParallelAssembleResidues = False
            try:
                twin.internal_to_atom_coordinates()
            finally:
                IC_Chain.ParallelAssembleResidues = True
            a, b = _atom_map(chain), _atom_map(twin)
        if not r.ok:
            return
        names = sorted(a)
        gap = shape_distance(np.array([a[k] for k in names]), np.array([b[k] for k in names])) if sorted(b) == names else float("inf")
        check(gap < 1e-2, "Serial assembly of the residues builds another shape than the default assembly", "settings: serial assembly", "RMSD under 0.01", gap)
    elif what == "window":
        first = p.int(1, n)
        last = p.int(first, n)
        harness.code(*start, "chain.atom_to_internal_coordinates()", f"chain.internal_to_atom_coordinates(start={first}, fin={last})", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            chain.internal_to_atom_coordinates(start=first, fin=last)
            got = _atom_map(chain)
        if not r.ok:
            return
        inside = sorted(k for k in base_atoms if first <= k[0] <= last)
        check(sorted(got) == inside, "A rebuild of a residue window does not leave exactly the atoms of the window (the other residues are cleared, as the code documents)",
              "settings: window atoms", [list(k) for k in inside][:40], [list(k) for k in sorted(got)][:40])
        if sorted(got) == inside and len(inside) >= 3:
            gap = shape_distance(np.array([got[k] for k in inside]), np.array([base_atoms[k] for k in inside]))
            check(gap < 1e-2, "A rebuild of a residue window changes the shape of the window", "settings: window shape", "RMSD under 0.01", gap)
    elif what == "chain break":
        cut = p.int(2, n)
        limit = p.pick([1.4, 100.0])
        harness.code(*start, f"for res in list(chain)[{cut - 1}:]:", "    for atom in res: atom.coord = atom.coord + np.array([9.0, 0.0, 0.0], dtype='float32')",
                     f"IC_Chain.MaxPeptideBond = {limit}", "chain.atom_to_internal_coordinates()", imports=IMPORTS + ["from Bio.PDB.internal_coords import IC_Chain"])
        old = IC_Chain.MaxPeptideBond
        IC_Chain.MaxPeptideBond = limit
        try:
            with harness.rejects(strict=True) as r:
                other = _parsed_peptide(seq)[0]["A"]
                for res in list(other)[cut - 1:]:
                    for atom in res:
                        atom.coord = atom.coord + np.array([9.0, 0.0, 0.0], dtype=np.float32)
                other.atom_to_internal_coordinates()
                links = {res.id[1]: len(res.internal_coord.rprev) for res in other}
                report = structure_rebuild_test(other)
        finally:
            IC_Chain.MaxPeptideBond = old
        if not r.ok:
            return
        want = {i: 0 if i == 1 or (i == cut and limit < 9.0) else 1 for i in range(1, n + 1)}
        check(links == want, "The peptide bond limit does not decide where a chain is split", "settings: peptide bond limit", want, links)
        check(report["pass"], "A chain with a gap does not survive the rebuild from internal coordinates", "settings: gap rebuild", "pass", {k: v for k, v in report.items() if k != "report"})
    elif what == "file with header":
        from Bio.PDB.ic_rebuild import write_PDB

        head = p.pick(["hydrolase", "transport protein", "de novo protein", ""])
        name = p.pick(["a small peptide", "crystal structure of a test peptide", ""])
        code = p.pick(["1ABC", "9XYZ", ""])  # as the PDB parser stores it
        date = p.pick(["2020-01-31", "1999-12-01", "2009-07-15"])  # a parsed header always holds a date
        structure.header = {k: v for k, v in dict(head=head, name=name, idcode=code, deposition_date=date).items() if v}
        harness.code(*start, f"structure.header = {structure.header!r}", "write_PDB(structure, out)", imports=IMPORTS + ["from Bio.PDB.ic_rebuild import write_PDB"])
        out = io.StringIO()
        with harness.rejects(strict=True) as r:
            write_PDB(structure, out)
            back = PDBParser(QUIET=True).get_structure("back", io.StringIO(out.getvalue()))
        if not r.ok:
            return
        text = out.getvalue().splitlines()
        if head:
            check(text[0].startswith("HEADER    " + head.upper()) and len(text[0]) <= 80 and (not code or text[0][62:66] == code),
                  "write_PDB does not write the HEADER line in the PDB layout (classification from column 11, entry code in columns 63 to 66)", "settings: header line",
                  f"HEADER    {head.upper()} ... {code}", text[0])
            if code:
                check(back.header.get("head") == head and back.header.get("idcode", "") == code, "The header that write_PDB wrote reads back with another classification or code",
                      "settings: header reads back", dict(head=head, idcode=code), {k: back.header.get(k) for k in ("head", "idcode", "deposition_date")})
            else:
                check(back.header.get("head") == head, "A HEADER line without an entry code reads back with the date inside the classification",
                      "settings: header without a code reads back", head, back.header.get("head"))
            if date:  # the parser reads the date only from a line that also holds a code
                check(not code or back.header.get("deposition_date") == date, "The deposition date that write_PDB wrote reads back as another date", "settings: header date", date,
                      back.header.get("deposition_date"))
        if name:
            check(any(line.startswith("TITLE     " + name.upper()) for line in text[:3]) and back.header.get("name") == name, "write_PDB does not write the TITLE line, or it reads back changed",
                  "settings: title line", name, [text[:3], back.header.get("name")])
        a, b = _atom_map(chain), _atom_map(back[0]["A"])
        check(sorted(a) == sorted(b) and all(np.abs(a[k] - b[k]).max() < 2e-3 for k in a), "The atoms that write_PDB wrote read back at other places", "settings: header file atoms",
              len(a), len(b))
    elif what == "half sphere script":
        from Bio.PDB.HSExposure import HSExposureCA

        path = os.path.join(tempfile.gettempdir(), f"biofuzz-hse-{os.getpid()}.py")
        harness.code(*start, "hse = HSExposureCA(chain.get_parent())", "hse.pcb_vectors_pymol('hs_exp.py')", imports=IMPORTS + ["from Bio.PDB.HSExposure import HSExposureCA"])
        try:
            with harness.rejects(strict=True) as r:
                hse = HSExposureCA(structure[0])
                pairs = list(hse.ca_cb_list)
                if os.path.exists(path):
                    os.remove(path)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    hse.pcb_vectors_pymol(path)
                written = open(path).read().splitlines() if os.path.exists(path) else None
        finally:
            if os.path.exists(path):
                os.remove(path)
        if not r.ok:
            return
        if not pairs:
            check(written is None, "pcb_vectors_pymol writes a script though there is nothing to draw", "settings: half sphere script without vectors", "no file", written)
            return
        want = [f"VERTEX, {x:.2f}, {y:.2f}, {z:.2f}," for ca, cb in pairs for x, y, z in (ca.get_array(), cb.get_array())]
        got = [line for line in (written or []) if line.startswith("VERTEX")]
        check(got == want and written[0] == "from pymol.cgo import *" and written[-1] == "cmd.load_cgo(obj, 'HS')", "The PyMOL script of the half sphere vectors does not hold one line pair per residue",
              "settings: half sphere script", want[:6], got[:6])
    else:
        keys = sorted(chain.internal_coord.atomArrayIndex)
        harness.code(*start, "chain.atom_to_internal_coordinates()", "keys = sorted(chain.internal_coord.atomArrayIndex)", imports=IMPORTS)
        order = {"N": 0, "CA": 1, "C": 2, "O": 3}
        positions = [int(k.akl[0]) for k in keys]
        check(positions == sorted(positions), "Sorted atom keys are not in residue order", "settings: atom keys by residue", sorted(positions), positions)
        for pos in set(positions):
            names = [k.akl[3] for k in keys if int(k.akl[0]) == pos]
            main = [nm for nm in names if nm in order]
            check(main == sorted(main, key=order.get) and names[: len(main)] == main, "Sorted atom keys of a residue do not start with N, CA, C, O", "settings: atom keys backbone first",
                  sorted(main, key=order.get), names)
        for _ in range(8):
            a, b = keys[p.int(0, len(keys) - 1)], keys[p.int(0, len(keys) - 1)]
            twin = AtomKey(str(a))
            check((a < b) + (a > b) + (a == b) == 1 and (a <= b) == (not a > b) and (a >= b) == (not a < b) and (a != b) == (not a == b),
                  "Two atom keys do not compare in exactly one way", "settings: atom key comparisons", "one of <, ==, >", [str(a), str(b), a < b, a == b, a > b])
            check(twin == a and hash(twin) == hash(a) and str(twin) == str(a), "An atom key built from its text is another key", "settings: atom key from text", str(a), str(twin))


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(["peptide", "peptide", "vectors", "settings"])
    harness.feature("mode", mode)
    with contextlib.redirect_stdout(io.StringIO()):  # the PIC reader and the reports print as they go
        {"vectors": mode_vectors, "peptide": mode_peptide, "settings": mode_settings}[mode](p)


def seeds():
    short = [bytes([j * 31 % 256] * (8 + 6 * j)) + bytes([j % 9]) for j in range(18)]
    # Long inputs with mixed bytes: every option of a mode gets a seed, not only its default.
    mixed = [bytes((j * 53 + k * (2 * j + 7) + (k * k) % 11) % 256 for k in range(60 + 30 * j)) + bytes([j % 9]) for j in range(9)]
    return [fill + bytes([i]) for i in range(4) for fill in short + mixed]


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=20)
