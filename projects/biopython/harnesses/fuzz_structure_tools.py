#!/usr/bin/env python3
"""Fuzz the parts of ``Bio.PDB`` that the structure-file target cannot reach.

These are the binary structure formats, and the wrappers around external programs. The harness
builds a small protein structure, so every expected value follows from the structure. The external
programs (MSMS, DSSP, NACCESS, P-SEA) are replaced by a stand-in that writes output in each
program's format with values that the harness chose; no real program runs. Modes:

1. ``bcif``: the structure written as BinaryCIF, with a fuzzed choice of the format's encodings
   for every column, reads back with the same chains, residues, atoms and coordinates.
2. ``mmtf``: the structure saved with ``MMTFIO`` and read with ``MMTFParser`` has the same atoms.
3. ``depth``: ``ResidueDepth`` returns, for every residue, the mean distance of its atoms to the
   surface that the stand-in for MSMS wrote, and uses the published radius for backbone atoms.
4. ``dssp``: ``DSSP`` returns the secondary structure, accessibility and angles of the DSSP output,
   from a file and from the stand-in program, old and new version.
5. ``naccess``: ``NACCESS`` and ``NACCESS_atomic`` return the values of the program's two files.
6. ``psea``: ``PSEA`` returns the secondary structure that the program wrote.
7. ``fragments``: ``FragmentMapper`` gives every inner residue of a peptide the library fragment
   with the lowest RMSD to its C-alpha neighbours.
8. ``align``: ``StructureAlignment`` pairs the residues of two models as the alignment says.
9. ``entity``: order and equality of atoms, residues and chains, renaming, ``PDBIO`` options.
10. ``radii``: the atom radius table behind ``ResidueDepth`` gives atoms of amino acids, nucleotides,
    cofactors and ions a radius from the table, and atoms of standard residues a radius of their element.
"""

import base64
import contextlib
import gzip
import io
import os
import shutil
import stat
import sys
import tempfile
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio.Align import MultipleSeqAlignment, PairwiseAligner
    from Bio.Data.PDBData import residue_sasa_scales
    import Bio.PDB.DSSP
    import Bio.PDB.NACCESS
    import Bio.PDB.PSEA
    import Bio.PDB.ResidueDepth
    from Bio.PDB import PDBIO, NeighborSearch, PDBParser, Select, Selection
    from Bio.PDB.FragmentMapper import FragmentMapper
    from Bio.PDB.MMCIFParser import FastMMCIFParser, MMCIFParser
    from Bio.PDB.PDBMLParser import PDBMLParser
    from Bio.PDB.PDBIO import StructureIO
    from Bio.PDB.qcprot import QCPSuperimposer
    from Bio.PDB.StructureAlignment import StructureAlignment
    from Bio.PDB.StructureBuilder import StructureBuilder
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord
    from Bio.SVDSuperimposer import SVDSuperimposer

try:
    import msgpack

    with harness.instrumented_imports("Bio"):
        from Bio.PDB.binary_cif import BinaryCIFParser
except ImportError:  # needs msgpack
    msgpack = BinaryCIFParser = None
try:
    with harness.instrumented_imports("Bio"):
        from Bio.PDB.mmtf import MMTFIO, MMTFParser
except ImportError:  # needs mmtf-python
    MMTFIO = MMTFParser = None

warnings.filterwarnings("ignore")

# ``Bio.PDB.DSSP`` is the class, not the module, once ``Bio.PDB`` is imported.
dssp_module, naccess_module = sys.modules["Bio.PDB.DSSP"], sys.modules["Bio.PDB.NACCESS"]
psea_module, depth_module = sys.modules["Bio.PDB.PSEA"], sys.modules["Bio.PDB.ResidueDepth"]

HIGH, MID, LOW = harness.HIGH, harness.MID, harness.LOW
WHY = "The harness built the structure, so the expected value follows from the structure alone."
WORK = tempfile.mkdtemp(prefix="fuzz_structure_tools_")
BIN = tempfile.mkdtemp(prefix="fuzz_structure_bin_")

# The stand-in for the external programs. It is one script under five names; what it writes comes
# from the files that the harness left in $FUZZ_TOOL_DIR.
TOOL = r'''
import os, sys
name = os.path.basename(sys.argv[0])
work = os.environ["FUZZ_TOOL_DIR"]
args = sys.argv[1:]
def text(file):
    with open(os.path.join(work, file)) as fh:
        return fh.read()
if name == "msms":
    xyzr, out = args[args.index("-if") + 1], args[args.index("-of") + 1]
    with open(xyzr) as fh, open(out + ".vert", "w") as vert:
        vert.write("# stand-in for MSMS\n")
        for line in fh:
            x, y, z, r = map(float, line.split())
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                vert.write("%9.3f %9.3f %9.3f %9.3f %9.3f %9.3f %7d %7d %2d\n" % (x + dx * r, y + dy * r, z + dz * r, dx, dy, dz, 0, 1, 2))
    open(out + ".face", "w").close()
elif name in ("dssp", "mkdssp"):
    if "--version" in args:
        sys.stdout.write(text("dssp.version"))
    else:
        with open(os.path.join(work, "dssp.args"), "w") as fh:
            fh.write(" ".join(args[:-1]))
        sys.stdout.write(text("dssp.out"))
elif name == "naccess":
    base = args[0][:-4]
    with open(os.path.join(work, "naccess.args"), "w") as fh:
        fh.write(" ".join(args[1:]))
    if os.path.exists(os.path.join(work, "naccess.rsa")):
        with open(base + ".rsa", "w") as fh:
            fh.write(text("naccess.rsa"))
        with open(base + ".asa", "w") as fh:
            fh.write(text("naccess.asa"))
elif name == "psea":
    base = os.path.splitext(os.path.basename(args[0]))[0]
    if os.path.exists(os.path.join(work, "psea.sea")):
        with open(base + ".sea", "w") as fh:
            fh.write(text("psea.sea"))
'''


def install_tools():
    script = os.path.join(BIN, "tool.py")
    with open(script, "w") as fh:
        fh.write(f"#!{sys.executable} -S\n" + TOOL)
    os.chmod(script, os.stat(script).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    for name in ("msms", "dssp", "mkdssp", "naccess", "psea", "writes-nothing"):
        link = os.path.join(BIN, name)
        if not os.path.exists(link):
            os.symlink(script, link)
    os.environ["PATH"] = BIN + os.pathsep + os.environ.get("PATH", "")
    os.environ["FUZZ_TOOL_DIR"] = WORK


install_tools()


def check(cond, summary, name, expected=None, got=None, priority=HIGH, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, priority=priority, why=why)


def fresh():
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    return WORK


def put(name, text):
    with open(os.path.join(WORK, name), "w") as fh:
        fh.write(text)


# --- the structure ----------------------------------------------------------------------------------------------------

SIDE = {
    "GLY": [], "ALA": ["CB"], "SER": ["CB", "OG"], "CYS": ["CB", "SG"], "ASP": ["CB", "CG", "OD1", "OD2"],
    "LYS": ["CB", "CG", "CD", "CE", "NZ"], "HIS": ["CB", "CG", "ND1", "CD2", "CE1", "NE2"], "MET": ["CB", "CG", "SD", "CE"],
    "PHE": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"], "THR": ["CB", "OG1", "CG2"], "GLU": ["CB", "CG", "CD", "OE1", "OE2"],
    "TRP": ["CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
}
NAMES3 = sorted(SIDE)
ONE = {"GLY": "G", "ALA": "A", "SER": "S", "CYS": "C", "ASP": "D", "LYS": "K", "HIS": "H", "MET": "M", "PHE": "F", "THR": "T", "GLU": "E", "TRP": "W"}
BACKBONE = [("N", 0.0, 0.0, 0.0), ("CA", 1.46, 0.0, 0.0), ("C", 2.0, 1.42, 0.0), ("O", 1.3, 2.4, 0.2)]  # the next N is 1.33 A from C
STEP = np.array([2.75, 2.22, 0.0])  # C of residue i to N of residue i + 1: 1.1 A, so that the small random shifts never break the chain
CHAINS = ["A", "B", "C"]


class Atom:
    __slots__ = ("model", "chain", "het", "resseq", "icode", "resname", "name", "coord", "bfactor", "occupancy", "element", "serial")


def build_atoms(p, max_residues=8, hetero=True, models=1, chains=None):
    """A list of atoms of a small protein: one or more chains, some waters and a metal ion."""
    atoms, serial = [], 1
    layout = []
    for chain in (chains if chains is not None else CHAINS[: p.int(1, 2)]):
        n = p.int(1, max_residues)
        start = p.pick([1, 1, 5, 98, -3])
        residues = [(" ", start + i, " ", p.pick(NAMES3)) for i in range(n)]
        if hetero and p.int(0, 2) == 2:
            residues.append(("W", start + n + 10, " ", "HOH"))
        if hetero and p.int(0, 3) == 3:
            residues.append(("H_ZN", start + n + 20, " ", "ZN"))
        layout.append((chain, residues))
    jitter = iter(np.asarray(p.floats(64, -0.05, 0.05)).tolist() * 64)
    for model in range(models):
        for ci, (chain, residues) in enumerate(layout):
            origin = np.array([0.0, 9.0 * ci, 6.0 * ci + 30.0 * model])
            for ri, (het, resseq, icode, resname) in enumerate(residues):
                base = origin + STEP * ri
                if het == " ":
                    names = [(n, x, y, z) for n, x, y, z in BACKBONE] + [(n, 1.5 + 0.9 * k, -1.2 - 0.7 * k, 1.1 + 0.5 * (k % 3)) for k, n in enumerate(SIDE[resname])]
                elif resname == "HOH":
                    names = [("O", 0.0, -4.0, 3.0)]
                else:
                    names = [("ZN", 0.0, -5.0, -3.0)]
                for name, x, y, z in names:
                    a = Atom()
                    a.model, a.chain, a.het, a.resseq, a.icode, a.resname, a.name = model, chain, het, resseq, icode, resname, name
                    a.coord = np.round(base + np.array([x, y, z]) + next(jitter), 3)
                    a.bfactor = float(p.pick([0.0, 10.0, 25.5, 99.99]))
                    a.occupancy = float(p.pick([1.0, 1.0, 0.5]))
                    a.element = "ZN" if name == "ZN" else "S" if name in ("SG", "SD") else name[0]
                    a.serial = serial
                    serial += 1
                    atoms.append(a)
    return atoms


def to_structure(atoms, sid="fuzz"):
    b = StructureBuilder()
    b.init_structure(sid)
    model = chain = residue = None
    for a in atoms:
        if a.model != model:
            b.init_model(a.model)
            model, chain, residue = a.model, None, None
        if a.chain != chain:
            b.init_chain(a.chain)
            b.init_seg("    ")
            chain, residue = a.chain, None
        if (a.het, a.resseq, a.icode) != residue:
            b.init_residue(a.resname, a.het, a.resseq, a.icode)
            residue = (a.het, a.resseq, a.icode)
        fullname = a.name.ljust(4) if len(a.element) == 2 else (" " + a.name).ljust(4)
        b.init_atom(a.name, a.coord.astype("f"), a.bfactor, a.occupancy, " ", fullname, a.serial, a.element)
    return b.get_structure()


def rows_of(structure):
    """Every atom of a structure as a plain tuple, for comparisons."""
    out = []
    for model in structure:
        for chain in model:
            for residue in chain:
                for atom in residue:
                    out.append((chain.id, residue.id, residue.resname, atom.get_id(), tuple(round(float(x), 2) for x in atom.coord)))
    return out


def rows_of_atoms(atoms):
    return [(a.chain, (a.het, a.resseq, a.icode), a.resname, a.name, tuple(round(float(x), 2) for x in a.coord)) for a in atoms]


def describe(atoms):
    residues = []
    for a in atoms:
        key = (a.model, a.chain, a.resname, a.resseq)
        if key not in residues:
            residues.append(key)
    harness.note("residues (model, chain, name, number)", residues)
    harness.attach("fuzz.pdb", pdb_text(to_structure(atoms)))
    harness.code("structure = PDBParser(QUIET=True).get_structure('fuzz', 'fuzz.pdb')", imports=["from Bio.PDB import PDBParser"])


def pdb_text(structure, select=None):
    io_ = PDBIO()
    io_.set_structure(structure)
    out = io.StringIO()
    io_.save(out, *([select] if select else []))
    return out.getvalue()


# --- bcif -------------------------------------------------------------------------------------------------------------

INT32, FLOAT32, FLOAT64 = 3, 32, 33
PACKED = {(1, False): (1, "<i1"), (2, False): (2, "<i2"), (1, True): (4, "<u1"), (2, True): (5, "<u2")}


def byte_array(values, code, dtype):
    return np.asarray(values, dtype=dtype).tobytes(), [{"kind": "ByteArray", "type": code}]


def encode_ints(p, values):
    """Encode integers with a fuzzed chain of the BinaryCIF integer encodings."""
    data = [int(v) for v in values]
    encodings = []
    if p.bool() and data:
        origin = p.pick([0, data[0], -5])
        data = [data[0] - origin] + [b - a for a, b in zip(data, data[1:])]
        encodings.append({"kind": "Delta", "origin": origin, "srcType": INT32})
    if p.bool() and data:
        runs = []
        for v in data:
            if runs and runs[-1][0] == v:
                runs[-1][1] += 1
            else:
                runs.append([v, 1])
        encodings.append({"kind": "RunLength", "srcType": INT32, "srcSize": len(data)})
        data = [x for run in runs for x in run]
    if p.bool():
        width, unsigned = p.pick([1, 2]), p.bool() and all(v >= 0 for v in data)
        code, dtype = PACKED[width, unsigned]
        info = np.iinfo(dtype)
        packed = []
        for v in data:
            if v >= 0:
                while v >= info.max:
                    packed.append(info.max)
                    v -= info.max
            else:
                while v <= info.min:
                    packed.append(info.min)
                    v -= info.min
            packed.append(v)
        encodings.append({"kind": "IntegerPacking", "byteCount": width, "isUnsigned": unsigned, "srcSize": len(data)})
        raw, last = byte_array(packed, code, dtype)
    else:
        raw, last = byte_array(data, INT32, "<i4")
    return raw, encodings + last


def encode_floats(p, values, exact):
    """Encode numbers; returns the bytes, the encodings and the largest error the encoding allows."""
    kind = p.pick(["float64", "float32", "fixed", "fixed", "interval"])
    values = [float(v) for v in values]
    if kind == "float64":
        raw, enc = byte_array(values, FLOAT64, "<f8")
        return raw, enc, 1e-9
    if kind == "float32":
        raw, enc = byte_array(values, FLOAT32, "<f4")
        return raw, enc, 1e-3
    if kind == "fixed" or exact or len(set(values)) < 2:
        factor = p.pick([1000, 100, 1000])
        raw, enc = encode_ints(p, [round(v * factor) for v in values])
        return raw, [{"kind": "FixedPoint", "factor": factor, "srcType": p.pick([FLOAT32, FLOAT64])}] + enc, 0.5 / factor + 1e-3
    lo, hi, steps = min(values), max(values), p.pick([1001, 10001, 257])
    width = (hi - lo) / (steps - 1)
    raw, enc = encode_ints(p, [round((v - lo) / width) for v in values])
    quantization = {"kind": "IntervalQuantization", "min": lo, "max": hi, "numSteps": steps, "srcType": p.pick([FLOAT32, FLOAT64])}
    if p.int(0, 3) != 3:
        quantization["num_steps"] = steps  # not in the BinaryCIF specification, which names the field numSteps; Biopython reads this name
    return raw, [quantization] + enc, width / 2 + 1e-3


def encode_strings(p, values):
    unique = []
    for v in values:
        if v not in unique:
            unique.append(v)
    offsets = [0]
    for v in unique:
        offsets.append(offsets[-1] + len(v))
    data, data_enc = encode_ints(p, [unique.index(v) for v in values])
    off, off_enc = encode_ints(p, offsets)
    return data, [{"kind": "StringArray", "dataEncoding": data_enc, "stringData": "".join(unique), "offsetEncoding": off_enc, "offsets": off}]


def mode_bcif(p):
    if BinaryCIFParser is None:
        return
    atoms = build_atoms(p, max_residues=5, models=p.pick([1, 1, 2]))
    describe(atoms)
    tolerance = {}
    columns = []

    def column(name, raw, encodings):
        columns.append({"name": name, "data": {"data": raw, "encoding": encodings}, "mask": None})

    def ints(name, values):
        column(name, *encode_ints(p, values))

    def strings(name, values):
        column(name, *encode_strings(p, values))

    def floats(name, values, exact=False):
        raw, enc, tol = encode_floats(p, values, exact)
        tolerance[name] = tol
        column(name, raw, enc)

    strings("group_PDB", ["ATOM" if a.het == " " else "HETATM" for a in atoms])
    ints("id", [a.serial for a in atoms])
    strings("type_symbol", [a.element for a in atoms])
    strings("label_atom_id", [a.name for a in atoms])
    strings("label_alt_id", ["" for a in atoms])
    strings("label_comp_id", [a.resname for a in atoms])
    strings("label_asym_id", [a.chain for a in atoms])
    strings("pdbx_PDB_ins_code", ["" for a in atoms])
    ints("auth_seq_id", [a.resseq for a in atoms])
    for k, axis in enumerate("xyz"):
        floats(f"Cartn_{axis}", [a.coord[k] for a in atoms])
    floats("occupancy", [a.occupancy for a in atoms], exact=True)
    floats("B_iso_or_equiv", [a.bfactor for a in atoms], exact=True)
    ints("pdbx_PDB_model_num", [a.model + 1 for a in atoms])
    order = list(range(len(columns)))
    if p.bool():
        order.reverse()
    entry_raw, entry_enc = encode_strings(p, ["FUZZ"])
    document = {"version": "0.3.0", "encoder": "bio-fuzz", "dataBlocks": [{"header": "FUZZ", "categories": [
        {"name": "_entry", "rowCount": 1, "columns": [{"name": "id", "data": {"data": entry_raw, "encoding": entry_enc}, "mask": None}]},
        {"name": "_atom_site", "rowCount": len(atoms), "columns": [columns[i] for i in order]}]}]}
    kinds = sorted({e["kind"] for c in columns for e in c["data"]["encoding"]} | {e["kind"] for c in columns for x in c["data"]["encoding"] if x["kind"] == "StringArray"
                                                                                 for e in x["dataEncoding"] + x["offsetEncoding"]})
    harness.note("encodings used", kinds)
    harness.note("coordinate encodings", {k: [e["kind"] for e in c["data"]["encoding"]] for c in columns for k in [c["name"]] if k.startswith("Cartn")})
    fresh()
    zipped = p.int(0, 3) == 3
    path = os.path.join(WORK, "fuzz.bcif" + (".gz" if zipped else ""))
    packed = msgpack.packb(document, use_bin_type=True)
    with (gzip.open if zipped else open)(path, "wb") as fh:
        fh.write(packed)
    harness.code(f"# A BinaryCIF file of the {len(atoms)} atoms of fuzz.pdb, columns encoded with {kinds}", "import base64",
                 f"open('fuzz.bcif', 'wb').write(base64.b64decode({base64.b64encode(packed).decode()!r}))", "back = BinaryCIFParser().get_structure(None, 'fuzz.bcif')",
                 "print([(a.get_parent().id, a.get_id(), a.coord) for a in back.get_atoms()])", imports=["from Bio.PDB.binary_cif import BinaryCIFParser"])
    sid = p.pick([None, "mine"])
    structure = BinaryCIFParser().get_structure(sid, path)
    check(structure.id == (sid or "FUZZ"), "BinaryCIFParser gives the structure another id than the one passed, or the entry id of the file", "bcif: structure id", sid or "FUZZ", structure.id, MID)
    got = [(m.id, c.id, r.id, r.resname, a.get_id(), a.element, a.serial_number) for m in structure for c in m for r in c for a in r]
    want = [(a.model, a.chain, (a.het if a.het in (" ", "W") else "H", a.resseq, " "), a.resname, a.name, a.element, a.serial) for a in atoms]
    got = [(m, c, (h[0], int(n), i), rn, an, el, int(s)) for m, c, (h, n, i), rn, an, el, s in got]
    check(got == want, "A BinaryCIF file reads back with other models, chains, residues or atoms than were written", "bcif: atoms",
          [w for w in want if w not in got][:6], [g for g in got if g not in want][:6])
    parsed = [a for m in structure for c in m for r in c for a in r]
    for k, axis in enumerate("xyz"):
        tol = tolerance[f"Cartn_{axis}"]
        worst = max(abs(float(b.coord[k]) - a.coord[k]) for a, b in zip(atoms, parsed))
        check(worst <= tol + 1e-3, f"A coordinate read from a BinaryCIF file is further from the written value than the encoding allows", "bcif: coordinates",
              f"within {tol:.4f}", f"off by {worst:.4f} on {axis}", why="Every distance, angle and contact computed from the structure is then wrong.")
    worst = max(max(abs(float(b.bfactor) - a.bfactor), abs(float(b.occupancy) - a.occupancy)) for a, b in zip(atoms, parsed))
    check(worst <= 0.011, "A B-factor or an occupancy read from a BinaryCIF file is not the written value", "bcif: b-factor and occupancy", "within 0.01", f"off by {worst:.4f}")


# --- mmtf -------------------------------------------------------------------------------------------------------------


class Skip(Select):
    def __init__(self, chain=None, resseq=None, name=None):
        self.chain, self.resseq, self.name = chain, resseq, name

    def accept_chain(self, chain):
        return chain.id != self.chain

    def accept_residue(self, residue):
        return residue.id[1] != self.resseq

    def accept_atom(self, atom):
        return atom.get_id() != self.name


def mode_mmtf(p):
    if MMTFIO is None:
        return
    atoms = build_atoms(p, max_residues=5, models=p.pick([1, 1, 2]))
    describe(atoms)
    structure = to_structure(atoms)
    if p.int(0, 7) != 7:
        structure.header = {}  # a parser sets it; MMTFIO fails on a structure from StructureBuilder, which has none
    else:
        harness.note("header", "the structure has no header attribute, as StructureBuilder leaves it")
    skip = Skip(*p.pick([(None, None, None), (None, None, None), ("B", None, None), (None, atoms[0].resseq + 1, None), (None, None, "O"), (None, None, "CB")]))
    harness.note("left out when writing (chain, residue number, atom name)", (skip.chain, skip.resseq, skip.name))
    fresh()
    path = os.path.join(WORK, "fuzz.mmtf")
    writer = MMTFIO()
    with harness.rejects(ValueError) as r:
        writer.save(path)
    check(not r.ok, "MMTFIO.save writes a file before a structure was set", "mmtf: save without a structure", "ValueError", "a file", LOW)
    level = p.pick(["structure", "structure", "model", "chain"])
    entity = structure if level == "structure" else structure[0] if level == "model" else structure[0][atoms[0].chain]
    harness.note("written entity", level)
    if not hasattr(structure, "header"):
        harness.code("del structure.header  # a structure from StructureBuilder has none")
    source = {"structure": "structure", "model": "structure[0]", "chain": f"structure[0][{atoms[0].chain!r}]"}[level]
    harness.code("io = MMTFIO()", f"io.set_structure({source})", "io.save('fuzz.mmtf')", "back = MMTFParser.get_structure('fuzz.mmtf')",
                 imports=["from Bio.PDB.mmtf import MMTFIO, MMTFParser"])
    writer.set_structure(entity)
    with harness.rejects(strict=True) as r:
        writer.save(path, skip)
    if not r.ok:
        return
    back = MMTFParser.get_structure(path)

    def kept(a):
        return (level == "structure" or a.model == 0) and (level != "chain" or a.chain == atoms[0].chain) and a.chain != skip.chain and a.resseq != skip.resseq and a.name != skip.name

    want = [(a.model, a.chain, a.resseq, a.resname, a.name, tuple(round(float(x), 1) for x in a.coord + 0.0004)) for a in atoms if kept(a)]
    got = [(m.id, c.id, int(r.id[1]), r.resname, a.get_id(), tuple(round(float(x), 1) for x in a.coord + 0.0004)) for m in back for c in m for r in c for a in r]
    check(sorted(got) == sorted(want), "A structure saved as MMTF reads back with other atoms than were written", "mmtf: atoms",
          [w for w in want if w not in got][:6], [g for g in got if g not in want][:6])
    hetero = {(a.chain, a.resseq): a.het for a in atoms if kept(a)}
    got_het = {(c.id, int(r.id[1])): r.id[0] for m in back for c in m for r in c}
    check(all((got_het[k] == " ") == (hetero[k] == " ") for k in got_het if k in hetero), "A structure saved as MMTF reads back with waters or ligands as polymer residues, or the reverse",
          "mmtf: hetero flags", hetero, got_het, MID)
    props = [(a.get_id(), round(float(a.bfactor), 2), round(float(a.occupancy), 2), a.element) for m in back for c in m for r in c for a in r]
    wanted = [(a.name, round(a.bfactor, 2), round(a.occupancy, 2), a.element) for a in atoms if kept(a)]
    check(sorted(props) == sorted(wanted), "A structure saved as MMTF reads back with other B-factors, occupancies or elements", "mmtf: atom properties",
          [w for w in wanted if w not in props][:6], [g for g in props if g not in wanted][:6], MID)


# --- depth ------------------------------------------------------------------------------------------------------------

def mode_depth(p):
    atoms = build_atoms(p, max_residues=5)
    describe(atoms)
    structure = to_structure(atoms)
    model = structure[0]
    harness.code("depth = ResidueDepth(structure[0])  # with a stand-in for msms that puts six surface points around every atom", imports=["from Bio.PDB.ResidueDepth import ResidueDepth"])
    surface = depth_module.get_surface(model)
    check(surface.shape == (6 * len(atoms), 3), "get_surface does not return every vertex that the surface program wrote", "depth: vertices", (6 * len(atoms), 3), surface.shape)
    centres = surface.reshape(len(atoms), 6, 3).mean(axis=1)
    radii = np.abs(surface.reshape(len(atoms), 6, 3)[:, 0, 0] - centres[:, 0])
    worst = float(np.abs(centres - np.array([a.coord for a in atoms])).max())
    check(worst < 2e-3, "get_surface passes other atom positions to the surface program than the model has", "depth: positions passed on", "within 0.002", worst)
    by_atom = {}
    for a, radius, atom in zip(atoms, radii, Selection.unfold_entities(model, "A")):
        if a.het != " ":
            continue
        check(0.9 <= radius <= 2.3, "get_surface gives an atom of a standard amino acid a radius outside 0.9 to 2.3 A", "depth: radius known", "0.9 to 2.3", (a.resname, a.name, float(radius)), MID,
              "The molecular surface, and every residue depth, is computed from these radii.")
        explicit = depth_module._get_atom_radius(atom, rtype="explicit")
        check(0.9 <= explicit <= 2.3, "The explicit-hydrogen radius of an atom of a standard amino acid is outside 0.9 to 2.3 A", "depth: explicit radius known", "0.9 to 2.3",
              (a.resname, a.name, float(explicit)), MID)
        same = by_atom.setdefault((a.resname, a.name), float(radius))
        check(abs(same - radius) < 0.006, "The same atom of the same amino acid gets two different radii", "depth: radius repeatable", same, float(radius), MID)
    depth = depth_module.ResidueDepth(model)
    amino = {}
    for a in atoms:
        if a.het == " ":
            amino.setdefault((a.chain, (a.het, a.resseq, a.icode)), []).append(a)
    check(list(depth.keys()) == list(amino), "ResidueDepth does not have one entry for every amino acid, in order", "depth: keys", list(amino), list(depth.keys()))

    def dist(coord):
        return float(np.sqrt(((surface - np.asarray(coord, dtype="f")) ** 2).sum(axis=1).min()))

    for key, members in amino.items():
        want = sum(dist(a.coord) for a in members) / len(members)
        want_ca = dist(next(a.coord for a in members if a.name == "CA"))
        got, got_ca = depth[key]
        check(abs(got - want) < 1e-3 and abs(got_ca - want_ca) < 1e-3, "ResidueDepth is not the mean distance of the residue's atoms to the nearest surface point", "depth: values",
              (want, want_ca), (float(got), float(got_ca)))
        residue = model[key[0]][key[1]]
        check(residue.xtra.get("EXP_RD") == got and residue.xtra.get("EXP_RD_CA") == got_ca, "ResidueDepth does not store its values on the residue", "depth: stored on the residue", priority=MID)
    check(len(depth) == len(amino) and all(k in depth for k in amino), "len() or 'in' of ResidueDepth disagrees with its keys", "depth: container", priority=MID)
    listed = [(res.get_parent().id, res.id) for res, _ in depth]
    check(listed == list(amino), "Iterating over ResidueDepth gives other residues than its keys", "depth: iteration", list(amino), listed, MID)
    with harness.rejects(RuntimeError) as r:
        depth_module.get_surface(model, MSMS=os.path.join(BIN, "writes-nothing"))
    check(not r.ok, "get_surface returns a surface although the surface program does not exist", "depth: missing program", "RuntimeError", "a surface", MID)


# --- dssp -------------------------------------------------------------------------------------------------------------

SS_CODES = "HBEGITS-P"


def dssp_line(index, resseq, icode, chain, aa, ss, acc, phi, psi, bonds, wide=False):
    line = [" "] * 136

    def at(start, end, text):
        text = str(text).rjust(end - start)
        line[start:end] = list(text[-(end - start):])

    at(0, 5, index)
    at(5, 10, resseq)
    line[10], line[11], line[13], line[16] = icode, chain, aa, ss
    at(34, 38, acc)
    shift = 0
    for k, (rel, energy) in enumerate(bonds):
        start = 38 + 11 * k + (1 if k else 0) - (1 if k else 0)
        base = [38, 50, 61, 72][k]
        width = [7, 6, 6, 6][k]
        at(base, base + width, rel)
        at(base + width + 1, base + width + 5, f"{energy:.1f}")
        line[base + width] = ","
    at(103, 109, f"{phi:.1f}")
    at(109, 115, f"{psi:.1f}")
    return "".join(line).rstrip() + "\n"


def mode_dssp(p):
    atoms = build_atoms(p, max_residues=6, hetero=p.bool())
    describe(atoms)
    structure = to_structure(atoms)
    model = structure[0]
    residues = []
    for a in atoms:
        key = (a.chain, (a.het, a.resseq, a.icode), a.resname)
        if a.het == " " and key not in residues:
            residues.append(key)
    acc_array = harness.setting("acc_array", p.pick(["Sander", "Wilke", "Miller", "Ahmad"]), "Sander")
    scale = residue_sasa_scales[acc_array]
    lines = ["==== Secondary Structure Definition by the program DSSP, stand-in ==== \n",
             "  #  RESIDUE AA STRUCTURE BP1 BP2  ACC     N-H-->O    O-->H-N    N-H-->O    O-->H-N    TCO  KAPPA ALPHA  PHI   PSI    X-CA   Y-CA   Z-CA\n"]
    want = {}
    previous = None
    lower = iter("abcdef")
    for index, (chain, res_id, resname) in enumerate(residues, 1):
        if previous is not None and previous != chain:
            lines.append(f"{index:5d}        !*             0   0    0      0, 0.0     0, 0.0     0, 0.0     0, 0.0   0.000 360.0 360.0 360.0 360.0    0.0    0.0    0.0\n")
        previous = chain
        ss = p.pick(SS_CODES)
        acc = p.pick([0, 1, 37, 120, 250, 999])
        phi, psi = p.pick([360.0, -57.0, -119.5, 64.3]), p.pick([360.0, -47.0, 113.2, 0.0])
        bonds = [(p.pick([0, -4, 3, -120]), p.pick([0.0, -2.3, -0.4])) for _ in range(4)]
        aa = ONE[resname]
        if resname == "CYS" and p.bool():
            aa = next(lower)  # DSSP marks the two halves of a disulphide bridge with the same lower-case letter
        lines.append(dssp_line(index, res_id[1], res_id[2], chain, aa, " " if ss == "-" and p.bool() else ss, acc, phi, psi, bonds))
        rel = min(acc / scale[resname], 1.0)
        want[chain, res_id] = (index, ONE[resname], ss, rel, phi, psi) + tuple(x for bond in bonds for x in bond)
    text = "".join(lines)
    fresh()
    put("dssp.out", text)
    harness.attach("fuzz.dssp", text)
    source = p.pick(["file", "file", "program", "old program", "mmcif"])
    harness.note("DSSP output read from", source)
    if source == "file":
        path = os.path.join(WORK, "dssp.out")
        harness.code(f"dssp = DSSP(structure[0], 'fuzz.dssp', acc_array={acc_array!r}, file_type='DSSP')", imports=["from Bio.PDB.DSSP import DSSP"])
        result = dssp_module.DSSP(model, path, acc_array=acc_array, file_type="DSSP")
    else:
        version = "3.0.0" if source == "old program" else "4.4.1"
        put("dssp.version", f"mkdssp version {version}\n" if p.bool() else f"{version}\n")
        program = p.pick(["dssp", "mkdssp", os.path.join(BIN, "not-installed")])
        path = os.path.join(WORK, "fuzz.cif" if source == "mmcif" else "fuzz.pdb")
        if source == "mmcif":
            from Bio.PDB.mmcifio import MMCIFIO

            writer = MMCIFIO()
            writer.set_structure(structure)
            writer.save(path)
        else:
            with open(path, "w") as fh:
                fh.write(pdb_text(structure))
        harness.code(f"dssp = DSSP(structure[0], {os.path.basename(path)!r}, dssp={os.path.basename(program)!r}, acc_array={acc_array!r})  # a stand-in program, version {version}",
                     imports=["from Bio.PDB.DSSP import DSSP"])
        with harness.rejects(strict=True) as r:
            result = dssp_module.DSSP(model, path, dssp=program, acc_array=acc_array)
        if not r.ok:
            check("not-installed" in program, "DSSP refuses the output of a DSSP program that it accepts from a file", "dssp: program output refused", "a result", f"refused: {r.error}", MID)
            return
        with open(os.path.join(WORK, "dssp.args")) as fh:
            passed = fh.read()
        check((passed == "--output-format=dssp") == (version >= "4"), "DSSP calls the program with the wrong output option for its version", "dssp: command line",
              "--output-format=dssp" if version >= "4" else "", passed, MID)
    check(list(result.keys()) == list(want), "DSSP does not have one entry for every residue of the DSSP output, in order", "dssp: keys", list(want), list(result.keys()))
    for key, expected in want.items():
        got = tuple(result[key])
        check(got[:3] == expected[:3] and all(abs(float(g) - float(e)) < 1e-6 for g, e in zip(got[3:], expected[3:])) and len(got) == len(expected),
              "DSSP returns other values for a residue than its line of the DSSP output holds", "dssp: values", expected, got,
              why="Secondary structure and accessibility from DSSP are the input of most structure analyses.")
        xtra = model[key[0]][key[1]].xtra
        check(xtra.get("SS_DSSP") == expected[2] and xtra.get("EXP_DSSP_ASA") is not None and abs(xtra["EXP_DSSP_RASA"] - expected[3]) < 1e-9 and xtra.get("DSSP_INDEX") == expected[0],
              "DSSP stores other values on the residue than it returns", "dssp: stored on the residue", expected[:4], {k: xtra.get(k) for k in ("DSSP_INDEX", "SS_DSSP", "EXP_DSSP_RASA")}, MID)
    made, keys = dssp_module.make_dssp_dict(os.path.join(WORK, "dssp.out"))
    check(keys == list(want) and all(made[k][1] == want[k][2] for k in want), "make_dssp_dict returns other residues or secondary structure than the file holds", "dssp: make_dssp_dict", priority=MID)
    for ss, index in (("H", 0), ("E", 1), ("C", 2)):
        check(dssp_module.ss_to_index(ss) == index, "ss_to_index gives a wrong index", "dssp: ss_to_index", index, dssp_module.ss_to_index(ss), LOW)


# --- naccess ----------------------------------------------------------------------------------------------------------


def mode_naccess(p):
    atoms = build_atoms(p, max_residues=5, hetero=False)
    describe(atoms)
    structure = to_structure(atoms)
    model = structure[0]
    residues = {}
    for a in atoms:
        residues.setdefault((a.chain, (a.het, a.resseq, a.icode), a.resname), []).append(a)
    rsa = ["REM  Relative accessibilites read from external file \"standard.data\"\n", "REM RES _ NUM      All-atoms   Total-Side   Main-Chain    Non-polar    All polar\n"]
    want = {}
    fields = ["all_atoms_abs", "all_atoms_rel", "side_chain_abs", "side_chain_rel", "main_chain_abs", "main_chain_rel", "non_polar_abs", "non_polar_rel", "all_polar_abs", "all_polar_rel"]
    for (chain, res_id, resname) in residues:
        if p.int(0, 7) == 7:
            continue  # NACCESS has no line for this residue
        values = [p.pick([0.0, 1.5, 12.34, 107.2, 250.75]) if k % 2 == 0 else p.pick([0.0, 3.3, 45.0, 100.0, -99.9]) for k in range(10)]
        rsa.append(f"RES {resname} {chain}{res_id[1]:4d}{res_id[2]} " + "".join(f"{v:7.2f}" if k % 2 == 0 else f"{v:6.1f}" for k, v in enumerate(values)) + "\n")
        want[chain, res_id] = dict(zip(fields, values), res_name=resname)
    rsa.append("END  Absolute sums over single chains surface\n")
    asa, want_atoms = [], {}
    for a in atoms:
        value = p.pick([0.0, 0.25, 13.5, 48.125])
        fullname = a.name.ljust(4) if len(a.element) == 2 else (" " + a.name).ljust(4)
        asa.append(f"ATOM  {a.serial:5d} {fullname} {a.resname} {a.chain}{a.resseq:4d}{a.icode}   {a.coord[0]:8.3f}{a.coord[1]:8.3f}{a.coord[2]:8.3f}{value:8.3f}  1.87\n")
        want_atoms[a.chain, (a.het, a.resseq, a.icode), a.name] = value
    fresh()
    put("naccess.rsa", "".join(rsa))
    put("naccess.asa", "".join(asa))
    harness.attach("fuzz.rsa", "".join(rsa))
    harness.attach("fuzz.asa", "".join(asa))
    tmp = os.path.join(WORK, "tmp")
    os.makedirs(tmp)
    from_file = p.bool()
    pdb_file = None
    if from_file:
        pdb_file = os.path.join(WORK, "input.pdb")
        with open(pdb_file, "w") as fh:
            fh.write(pdb_text(structure))
    harness.code("naccess = NACCESS(structure[0])  # with a stand-in for naccess that writes fuzz.rsa and fuzz.asa", imports=["from Bio.PDB.NACCESS import NACCESS, NACCESS_atomic"])
    cwd = os.getcwd()
    result = naccess_module.NACCESS(model, pdb_file=pdb_file, tmp_directory=tmp)
    check(os.getcwd() == cwd, "NACCESS leaves the process in another working directory", "naccess: working directory", cwd, os.getcwd(), MID)
    check(list(result.keys()) == list(want), "NACCESS does not have one entry for every residue of the .rsa file, in order", "naccess: keys", list(want), list(result.keys()))
    for key, expected in want.items():
        got = result[key]
        check(got["res_name"] == expected["res_name"] and all(abs(got[f] - expected[f]) < 0.006 for f in fields), "NACCESS returns other values for a residue than its line of the .rsa file holds",
              "naccess: residue values", expected, got, why="Relative solvent accessibility decides which residues count as buried or exposed.")
        check(model[key[0]][key[1]].xtra.get("EXP_NACCESS") == got, "NACCESS does not store its values on the residue", "naccess: stored on the residue", priority=MID)
    atomic = naccess_module.NACCESS_atomic(model, tmp_directory=tmp)
    got_atoms = {k: float(atomic[k]) for k in atomic.keys()}
    check(got_atoms == want_atoms, "NACCESS_atomic returns other values than the .asa file holds", "naccess: atom values",
          {k: v for k, v in want_atoms.items() if got_atoms.get(k) != v}, {k: v for k, v in got_atoms.items() if want_atoms.get(k) != v})
    one = model[atoms[0].chain][(atoms[0].het, atoms[0].resseq, atoms[0].icode)][atoms[0].name]
    check(float(one.xtra.get("EXP_NACCESS", -1)) == want_atoms[atoms[0].chain, (atoms[0].het, atoms[0].resseq, atoms[0].icode), atoms[0].name], "NACCESS_atomic does not store its value on the atom",
          "naccess: stored on the atom", priority=MID)
    probe = p.pick([None, "1.20"])
    z_slice = p.pick([None, "0.10"])
    naccess_module.run_naccess(model, pdb_file, probe_size=probe, z_slice=z_slice, temp_path=tmp)
    with open(os.path.join(WORK, "naccess.args")) as fh:
        passed = fh.read().split()
    expected = (["-p", probe] if probe else []) + (["-z", z_slice] if z_slice else [])
    check(passed == expected, "run_naccess passes other options to the program than it was given", "naccess: command line", expected, passed, MID)
    os.remove(os.path.join(WORK, "naccess.rsa"))
    with harness.rejects() as r:
        naccess_module.run_naccess(model, pdb_file, temp_path=tmp)
    check(not r.ok, "run_naccess returns data although the program wrote no output", "naccess: no output", "an error", "data", MID)


# --- psea -------------------------------------------------------------------------------------------------------------


def mode_psea(p):
    atoms = build_atoms(p, max_residues=8, hetero=p.bool(), chains=["A"])
    describe(atoms)
    structure = to_structure(atoms)
    model = structure[0]
    count = len({(a.resseq, a.icode) for a in atoms if a.het == " "})
    ss = "".join(p.pick("abc") for _ in range(count))
    wrong_length = p.int(0, 7) == 7
    written = ss[:-1] if wrong_length else ss
    text = "# stand-in for P-SEA\n>p-sea output for fuzz\n" + "".join(written[i: i + 5] + "\n" for i in range(0, len(written), 5)) + "\nnot part of the sequence\n"
    fresh()
    put("psea.sea", text)
    harness.attach("fuzz.sea", text)
    pdb = os.path.join(WORK, "fuzz.pdb")
    with open(pdb, "w") as fh:
        fh.write(pdb_text(structure))
    harness.code("psea = PSEA(structure[0], 'fuzz.pdb')  # with a stand-in for psea that writes fuzz.sea", imports=["from Bio.PDB.PSEA import PSEA"])
    start = os.getcwd()
    cwd = os.path.join(WORK, "cwd")  # P-SEA's output is moved to the working directory, which the fuzzing processes would share
    os.makedirs(cwd)
    os.chdir(cwd)
    made = []
    try:
        with harness.rejects(ValueError) as r:
            result = psea_module.PSEA(model, pdb)
        made.append(os.path.join(cwd, "fuzz.sea"))
        check(os.getcwd() == cwd, "PSEA leaves the process in another working directory", "psea: working directory", cwd, os.getcwd(), MID)
        check(r.ok != wrong_length, "PSEA accepts a secondary structure of another length than the chain, or refuses one of the right length", "psea: length", priority=MID)
        if not r.ok:
            return
        want = ["HEC"["abc".index(c)] for c in ss]
        check(result.get_seq() == want, "PSEA returns another secondary structure than the program wrote", "psea: sequence", want, result.get_seq())
        stored = [res.xtra.get("SS_PSEA") for res in model["A"] if res.id[0] == " "]
        check(stored == want, "PSEA stores another secondary structure on the residues than it returns", "psea: stored on the residues", want, stored)
        check(psea_module.psea(pdb) == ss, "psea() returns another string than the program wrote", "psea: raw string", ss, psea_module.psea(pdb), MID)
        os.remove(os.path.join(WORK, "psea.sea"))
        with harness.rejects(RuntimeError) as r:
            psea_module.run_psea(pdb)
        check(not r.ok, "run_psea returns a file name although the program wrote no output", "psea: no output", "RuntimeError", "a file name", MID)
        check(os.getcwd() == cwd, "run_psea leaves the process in another working directory after a failure", "psea: working directory after a failure", cwd, os.getcwd(), MID)
    finally:
        os.chdir(start)
        for path in made:
            with contextlib.suppress(OSError):
                os.remove(path)


# --- fragments --------------------------------------------------------------------------------------------------------


def mode_fragments(p):
    length = harness.setting("flength", p.pick([5, 7]), 5)
    size = p.int(1, 6)
    atoms = build_atoms(p, max_residues=12, hetero=p.bool())
    describe(atoms)
    library = []
    lines = ["* stand-in fragment library\n", "\n"]
    twins = p.int(0, 7) == 7  # two equal fragments: both are equally close to every residue
    for number in range(size):
        lines.append("------ ------\n")
        bend, rise = p.pick([0.0, 0.6, 1.5, 3.0]) + (0.0 if twins else 0.13 * number), p.pick([3.8, 3.3, 1.5])
        coords = [np.array([rise * k, bend * (k % 2), 0.4 * bend * k]) for k in range(length)]
        library.append(np.array(coords))
        lines += [f"{c[0]:9.3f} {c[1]:9.3f} {c[2]:9.3f}\n" for c in coords]
    fresh()
    put(f"lib_{size}_z_{length}.txt", "".join(lines))
    harness.attach(f"lib_{size}_z_{length}.txt", "".join(lines))
    no_ca = p.int(0, 5) == 5
    if no_ca:
        victim = next(a for a in atoms if a.name == "CA")
        atoms = [a for a in atoms if a is not victim]
        harness.note("residue without a C-alpha atom", (victim.chain, victim.resseq))
        harness.code(f"structure[{victim.model}][{victim.chain!r}][{(victim.het, victim.resseq, victim.icode)!r}].detach_child('CA')")
    structure = to_structure(atoms)
    model = structure[0]
    harness.code(f"mapper = FragmentMapper(structure[0], lsize={size}, flength={length}, fdir='.')", imports=["from Bio.PDB.FragmentMapper import FragmentMapper"])
    try:
        mapper = FragmentMapper(model, lsize=size, flength=length, fdir=WORK)
    except Exception as exc:  # noqa: BLE001 - classified below
        check(not (no_ca and "CHAINBREAK" in str(exc)), "FragmentMapper fails on a peptide with a residue that has no C-alpha atom; its code means to skip such a peptide",
              "fragments: residue without C-alpha", "the other peptides mapped", f"{type(exc).__name__}: {exc}", MID,
              "The mapper compares the error with a text, which is never equal, so the documented skip does not happen.")
        raise
    edge = length // 2
    for chain in model:
        peptide = [res for res in chain if res.id[0] == " "]
        if no_ca and any("CA" not in res for res in peptide):
            continue
        for i, res in enumerate(peptide):
            inner = edge <= i < len(peptide) - edge
            check((res in mapper) == inner, "FragmentMapper maps a residue at the end of a peptide, or leaves out an inner residue", "fragments: mapped residues",
                  inner, res in mapper)
            if not inner:
                continue
            cas = np.array([r["CA"].coord for r in peptide[i - edge: i + edge + 1]], dtype=float)
            rms = []
            for ref in library:
                sup = SVDSuperimposer()
                sup.set(ref, cas)
                sup.run()
                rms.append(sup.get_rms())
            fragment = mapper[res]
            best = min(rms)
            check(rms[fragment.get_id()] <= best + 1e-6, "FragmentMapper does not give a residue the library fragment with the lowest RMSD", "fragments: closest fragment",
                  (rms.index(best), best), (fragment.get_id(), rms[fragment.get_id()]))
            check(len(fragment) == length and fragment.get_coords().shape == (length, 3) and len(fragment.get_resname_list()) == length and "Fragment" in repr(fragment),
                  "A library fragment does not have the length of the library", "fragments: fragment length", priority=MID)


# --- align ------------------------------------------------------------------------------------------------------------


def mode_align(p):
    first = build_atoms(p, max_residues=8, hetero=p.bool(), chains=["A"])
    second = build_atoms(p, max_residues=8, hetero=p.bool(), chains=["B"])
    m1, m2 = to_structure(first, "one")[0], to_structure(second, "two")[0]
    r1 = [res for res in m1["A"] if res.id[0] == " "]
    r2 = [res for res in m2["B"] if res.id[0] == " "]
    s1, s2 = "".join(ONE[r.resname] for r in r1), "".join(ONE[r.resname] for r in r2)
    harness.note("sequences of the two models", (s1, s2))
    harness.code(*[f"{var} = PDBParser(QUIET=True).get_structure('{var}', io.StringIO(\"\"\"\\\n{pdb_text(model)}\"\"\"))[0]" for var, model in (("m1", m1), ("m2", m2))],
                 imports=["import io", "from Bio.PDB import PDBParser"])
    kind = p.pick(["rows", "rows", "alignment", "automatic", "aligner"])
    harness.note("alignment given as", kind)
    imports = ["from Bio.PDB.StructureAlignment import StructureAlignment", "from Bio.Align import MultipleSeqAlignment, PairwiseAligner"]
    if kind in ("rows", "alignment"):
        rows, i, j = ["", ""], 0, 0
        while i < len(s1) or j < len(s2):
            op = p.int(0, 3)
            if (op == 1 or j >= len(s2)) and i < len(s1):
                rows[0] += s1[i]
                rows[1] += "-"
                i += 1
            elif (op == 2 or i >= len(s1)) and j < len(s2):
                rows[0] += "-"
                rows[1] += s2[j]
                j += 1
            else:
                rows[0] += s1[i]
                rows[1] += s2[j]
                i, j = i + 1, j + 1
        extra = "".join(p.pick("ACDG-") for _ in rows[0])
        swap = p.bool()
        msa = MultipleSeqAlignment([SeqRecord(Seq(r), id=f"s{k}") for k, r in enumerate([extra, rows[0], rows[1]] if not swap else [rows[1], extra, rows[0]])])
        si, sj = (1, 2) if not swap else (2, 0)
        given = msa if kind == "rows" else msa.alignment
        harness.code(f"rows = {[str(r.seq) for r in msa]!r}", "msa = MultipleSeqAlignment([SeqRecord(Seq(row), id=f's{k}') for k, row in enumerate(rows)])",
                     f"sa = StructureAlignment(msa{'' if kind == 'rows' else '.alignment'}, m1, m2, si={si}, sj={sj})",
                     imports=imports + ["from Bio.Seq import Seq", "from Bio.SeqRecord import SeqRecord"])
        with harness.rejects(strict=True) as r:
            sa = StructureAlignment(given, m1, m2, si=si, sj=sj)
        if not r.ok:
            return
    else:
        aligner = PairwiseAligner(scoring="blastp") if kind == "aligner" else None
        harness.code("sa = StructureAlignment(m1=m1, m2=m2" + (", aligner=PairwiseAligner(scoring='blastp'))" if aligner is not None else ")"), imports=imports)
        with harness.rejects(strict=True) as r:
            sa = StructureAlignment(m1=m1, m2=m2, aligner=aligner)
        if not r.ok:
            return
        best = PairwiseAligner(scoring="blastp").align(s1, s2)[0]
        rows = [best[0], best[1]]
    map12, map21 = sa.get_maps()
    want, i, j = [], 0, 0
    for a, b in zip(*rows):
        x = y = None
        if a != "-":
            x, i = r1[i], i + 1
        if b != "-":
            y, j = r2[j], j + 1
        want.append((x, y))
    got = list(sa.get_iterator())
    check(got == want, "StructureAlignment pairs other residues than the columns of the alignment do", "align: pairs", [(x and x.id[1], y and y.id[1]) for x, y in want],
          [(x and x.id[1], y and y.id[1]) for x, y in got], why="Superposition and comparison of two structures use these residue pairs.")
    check(map12 == {x: y for x, y in want if x is not None} and map21 == {y: x for x, y in want if y is not None}, "The two maps of StructureAlignment disagree with its residue pairs",
          "align: maps", priority=MID)


# --- entity -----------------------------------------------------------------------------------------------------------


def mode_entity(p):
    atoms = build_atoms(p, max_residues=5, models=p.pick([1, 2]))
    describe(atoms)
    structure, twin = to_structure(atoms), to_structure(atoms)
    model = structure[0]
    # Order: entities compare by their ids, atoms by residue and then by backbone-first atom order.
    residues = Selection.unfold_entities(model, "R")
    a, b = residues[p.int(0, len(residues) - 1)], residues[p.int(0, len(residues) - 1)]
    same_chain = a.get_parent() is b.get_parent()
    if same_chain:
        check((a < b) == (a.id < b.id) and (a <= b) == (a.id <= b.id) and (a > b) == (a.id > b.id) and (a >= b) == (a.id >= b.id) and (a == b) == (a.id == b.id) and (a != b) == (a.id != b.id),
              "Two residues of one chain do not compare as their ids do", "entity: residue order", (a.id, b.id), (a < b, a == b, a > b), MID)
    chains = model.get_list()
    check(sorted(chains) == sorted(chains, key=lambda c: c.id) and all(c <= c and c >= c and not c < c and not c != c for c in chains), "Chains do not compare as their ids do", "entity: chain order", priority=MID)
    all_atoms = Selection.unfold_entities(model, "A")
    x, y = all_atoms[p.int(0, len(all_atoms) - 1)], all_atoms[p.int(0, len(all_atoms) - 1)]
    check((x == y) == (x.full_id[1:] == y.full_id[1:]) and (x != y) == (not x == y) and (x <= y) == (x < y or x == y) and (x >= y) == (x > y or x == y) and not (x < y and x > y),
          "The comparison operators of two atoms contradict each other", "entity: atom order", (x.full_id, y.full_id), (x < y, x == y, x > y), MID)
    check(structure.strictly_equals(twin, compare_coordinates=True) and structure == twin, "Two structures built from the same atoms are not equal", "entity: equal twins")
    # A change in the twin must show.
    change = p.pick(["coordinate", "b-factor", "name", "remove", "renumber", "none"])
    harness.note("change in the copy", change)
    t_res = Selection.unfold_entities(twin[0], "R")[p.int(0, len(residues) - 1)]
    t_atom = t_res.get_list()[0]
    if change == "coordinate":
        t_atom.set_coord(t_atom.coord + np.array([0.5, 0.0, 0.0], dtype="f"))
    elif change == "b-factor":
        t_atom.set_bfactor(t_atom.bfactor + 1.0)
    elif change == "name":
        t_res.resname = "XXX"
    elif change == "remove":
        t_res.detach_child(t_atom.get_id())
    elif change == "renumber":
        new_id = (t_res.id[0], t_res.id[1] + 500, t_res.id[2])
        chain = t_res.get_parent()
        t_res.id = new_id
        check(chain.has_id(new_id) and chain[new_id] is t_res and t_res.id == new_id, "A residue cannot be found under its new id after its id was changed", "entity: renumber", priority=MID)
    strict = structure.strictly_equals(twin, compare_coordinates=True)
    check(strict == (change == "none"), "strictly_equals misses a change between two structures, or reports one where there is none", "entity: strictly_equals",
          change == "none", strict, why="Tests of structure code rely on this comparison to see every difference.")
    if change in ("coordinate", "b-factor"):
        check(structure.strictly_equals(twin) == (change == "coordinate"), "strictly_equals without compare_coordinates looks at coordinates, or ignores another atom property",
              "entity: strictly_equals without coordinates", change == "coordinate", structure.strictly_equals(twin), MID)
    # PDBIO: options and what it writes for part of a structure.
    level = p.pick(["S", "M", "C", "R", "A"])
    entity = {"S": structure, "M": model, "C": chains[0], "R": residues[0], "A": all_atoms[0]}[level]
    writer = PDBIO(use_model_flag=p.pick([0, 1]))
    writer.set_structure(entity)
    out = io.StringIO()
    charges = p.bool()
    if charges:
        for atom in entity.get_atoms() if level != "A" else [entity]:
            atom.set_charge(p.pick([None, 1, -1, 2]))
    harness.code(f"io = PDBIO(); io.set_structure(<entity of level {level}>); io.save('out.pdb', preserve_atom_numbering={level == 'S'}, write_end=True)", imports=["from Bio.PDB import PDBIO"])
    keep_numbers = p.bool()
    with harness.rejects(strict=True) as r:
        writer.save(out, preserve_atom_numbering=keep_numbers, write_end=p.bool())
    if not r.ok:
        return
    text = out.getvalue()
    expected = len(list(entity.get_atoms())) if level != "A" else 1
    written = [line for line in text.splitlines() if line.startswith(("ATOM", "HETATM"))]
    check(len(written) == expected, "PDBIO writes another number of atoms than the entity has", "entity: atoms written", expected, len(written))
    back = PDBParser(QUIET=True).get_structure("back", io.StringIO(text))
    coords = sorted(tuple(round(float(v), 2) for v in atom.coord) for atom in back.get_atoms())
    want = sorted(tuple(round(float(v), 2) for v in atom.coord) for atom in (entity.get_atoms() if level != "A" else [entity]))
    check(coords == want, "A part of a structure written by PDBIO reads back with other coordinates", "entity: written coordinates", want[:5], coords[:5])
    if keep_numbers and level == "S":
        serials = [int(line[6:11]) for line in written]
        check(serials == [atom.serial_number for atom in structure.get_atoms()], "PDBIO does not keep the atom numbers with preserve_atom_numbering=True", "entity: atom numbers", priority=MID)
    # The quaternion superimposer on the same atoms, moved.
    coords = np.array([atom.coord for atom in all_atoms], dtype=float)
    if len(coords) >= 3:
        angle = p.float(-3.0, 3.0)
        rot = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        moved = coords @ rot + np.array([p.float(-20, 20), p.float(-20, 20), 3.0])
        sup = QCPSuperimposer()
        sup.set(coords, moved)
        sup.run()
        check(sup.get_rms() < 1e-3 and abs(sup.get_init_rms() - np.sqrt(((coords - moved) ** 2).sum() / len(coords))) < 1e-6, "QCPSuperimposer does not bring a rotated copy back onto the original",
              "entity: superimposer", "RMSD 0", float(sup.get_rms()))
        worst = float(np.abs(sup.get_transformed() - coords).max())
        rot_got, tran_got = sup.get_rotran()
        check(worst < 1e-2 and np.abs(moved @ rot_got + tran_got - coords).max() < 1e-2, "The transformed coordinates of QCPSuperimposer are not the reference coordinates", "entity: transformed", "0", worst)
        pairs = NeighborSearch(all_atoms).search_all(2.0)
        close = sum(1 for i in range(len(coords)) for j in range(i) if np.linalg.norm(coords[i] - coords[j]) <= 2.0)
        check(abs(len(pairs) - close) <= sum(1 for i in range(len(coords)) for j in range(i) if abs(np.linalg.norm(coords[i] - coords[j]) - 2.0) < 1e-3),
              "NeighborSearch.search_all finds another number of atom pairs within 2 A than a direct count", "entity: neighbour pairs", close, len(pairs))
    wrapped = StructureIO()
    for part in (structure, model, chains[0], residues[0], all_atoms[0]):
        wrapped.set_structure(part)
        check(len(list(wrapped.structure.get_atoms())) == (len(list(part.get_atoms())) if part is not all_atoms[0] else 1), "StructureIO.set_structure wraps a part of a structure with other atoms",
              "entity: wrapped part", priority=MID)
        check(part.get_parent() is not None or part is structure, "StructureIO.set_structure leaves a part of a structure without its parent", "entity: parent kept",
              priority=MID, why="Writing one chain or residue must not cut it out of the structure it belongs to.")


def mode_mmcif(p):
    """An mmCIF file written from known atoms is read back with either set of ids and with its anisotropic records."""
    atoms = build_atoms(p, max_residues=4, models=p.pick([1, 1, 2]))
    fast = p.bool()
    auth_chains, auth_residues = p.bool(), p.bool()
    model_column, element_column = p.int(0, 3) != 0, p.int(0, 3) != 0
    aniso = p.pick(["none", "none", "all", "some"])
    if not model_column:
        atoms = [a for a in atoms if a.model == 0]
    label_chain = {c: "LMNO"[i] for i, c in enumerate(dict.fromkeys(a.chain for a in atoms))}
    label_seq, rows, counters = {}, [], {}
    fields = ["group_PDB", "id"] + (["type_symbol"] if element_column else []) + [
        "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z",
        "occupancy", "B_iso_or_equiv", "auth_seq_id", "auth_asym_id"] + (["pdbx_PDB_model_num"] if model_column else [])
    for a in atoms:
        key = (a.model, a.chain, a.het, a.resseq)
        if key not in label_seq:
            if a.het == " ":
                counters[(a.model, a.chain)] = counters.get((a.model, a.chain), 0) + 1
                label_seq[key] = str(counters[(a.model, a.chain)])
            else:
                label_seq[key] = "."
        row = ["ATOM" if a.het == " " else "HETATM", str(a.serial)] + ([a.element] if element_column else []) + [
            a.name, ".", a.resname, label_chain[a.chain], label_seq[key], "?", f"{a.coord[0]:.3f}", f"{a.coord[1]:.3f}", f"{a.coord[2]:.3f}",
            f"{a.occupancy:.2f}", f"{a.bfactor:.2f}", str(a.resseq), a.chain] + ([str(a.model + 1)] if model_column else [])
        rows.append(" ".join(row))
    listed = {}
    if aniso != "none":
        for a in atoms:
            if aniso == "all" or p.bool():
                listed[a.serial] = [round(0.01 * ((a.serial * (k + 3)) % 90 + 1), 2) for k in range(6)]
    text = "data_fuzz\n#\nloop_\n" + "".join(f"_atom_site.{name}\n" for name in fields) + "\n".join(rows) + "\n#\n"
    if listed:
        text += ("loop_\n_atom_site_anisotrop.id\n" + "".join(f"_atom_site_anisotrop.U[{i}][{j}]\n" for i, j in ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)))
                 + "\n".join(f"{serial} " + " ".join(f"{v:.2f}" for v in values) for serial, values in listed.items()) + "\n#\n")
    cls = FastMMCIFParser if fast else MMCIFParser
    harness.note("mmcif", dict(parser=cls.__name__, auth_chains=auth_chains, auth_residues=auth_residues, model_column=model_column, element_column=element_column,
                               anisotropic=aniso, atoms=len(atoms)))
    harness.attach("fuzz.cif", text)
    harness.code(f"structure = {cls.__name__}(auth_chains={auth_chains}, auth_residues={auth_residues}, QUIET=True).get_structure('fuzz', 'fuzz.cif')",
                 "for atom in structure.get_atoms():", "    print(atom.full_id, atom.coord, atom.get_anisou())", imports=["from Bio.PDB.MMCIFParser import FastMMCIFParser, MMCIFParser"])
    with harness.rejects(strict=True) as r:
        structure = cls(auth_chains=auth_chains, auth_residues=auth_residues, QUIET=True).get_structure("fuzz", io.StringIO(text))
    if not r.ok:
        return
    why = ("The parser turns the file into the atoms that every later analysis uses. An atom under another chain, residue or model, "
           "or with the values of another atom, gives wrong distances and wrong statistics with no error.")
    want, places = [], {}
    for a in atoms:
        key = (a.model, a.chain, a.het, a.resseq)
        if not auth_residues and label_seq[key] == ".":
            continue  # documented: an atom without a label residue number is skipped with a warning
        number = a.resseq if auth_residues else int(label_seq[key])
        het = " " if a.het == " " else "W" if a.resname == "HOH" else "H_" + a.resname
        want.append((a.model, a.chain if auth_chains else label_chain[a.chain], (het, number, " "), a.resname, a.name,
                     round(a.bfactor, 2), round(a.occupancy, 2), a.serial))
        places[a.serial] = a.coord
    got = [(model.id, chain.id, residue.id, residue.resname, atom.get_id(), round(float(atom.bfactor), 2),
            round(float(atom.occupancy), 2), atom.serial_number)
           for model in structure for chain in model for residue in chain for atom in residue]
    numbers = [row[-1] for row in got]
    check(all(isinstance(n, int) for n in numbers), "The atoms read from an mmCIF file carry their serial numbers as text", "mmcif: serial numbers",
          "whole numbers, as the other parsers give", numbers[:5], LOW,
          why="MMCIFParser and PDBParser give whole numbers. Code that sorts or compares serial numbers gets another order from text.")
    got = [row[:-1] + (int(row[-1]),) for row in got]
    check(sorted(got) == sorted(want), "The atoms read from an mmCIF file differ from the atoms the file holds", "mmcif: atoms",
          sorted(set(want) - set(got))[:6], sorted(set(got) - set(want))[:6], why=why)
    if sorted(got) != sorted(want):
        return
    moved = [(int(atom.serial_number), atom.coord.tolist(), places[int(atom.serial_number)].tolist()) for atom in structure.get_atoms()
             if not np.allclose(atom.coord, places[int(atom.serial_number)], atol=2e-3)]
    check(not moved, "An atom read from an mmCIF file has other coordinates than the file gives", "mmcif: coordinates", [m[2] for m in moved[:3]], [m[1] for m in moved[:3]], why=why)
    if element_column:
        elements = sorted((int(atom.serial_number), atom.element) for atom in structure.get_atoms())
        kept = {row[-1] for row in want}
        check(elements == sorted((a.serial, a.element.upper()) for a in atoms if a.serial in kept), "An atom read from an mmCIF file has another element than the file gives",
              "mmcif: elements", None, elements[:8], why=why)
    if listed:
        seen = {int(atom.serial_number): (None if atom.get_anisou() is None else [round(float(v), 2) for v in atom.get_anisou()]) for atom in structure.get_atoms()}
        expected = {serial: listed.get(serial) for serial in seen}
        wrong = {serial: (expected[serial], seen[serial]) for serial in seen if seen[serial] != expected[serial]}
        check(not wrong, "An atom gets the anisotropic temperature factors that the file lists for another atom", "mmcif: anisotropic records",
              {k: v[0] for k, v in list(wrong.items())[:4]}, {k: v[1] for k, v in list(wrong.items())[:4]},
              why="Each anisotropic record names its atom by id. Values on another atom describe a wrong thermal motion for both atoms.")


def mode_pdbml(p):
    """A PDBML (PDB XML) file written from known atoms is read back as the same atoms."""
    atoms = build_atoms(p, max_residues=3, models=p.pick([1, 1, 2]))
    ins_code = p.pick(["absent", "absent", "letter"])  # the wwPDB files leave the element out when a residue has no insertion code
    resolution = p.pick([None, "1.80", "2.5"])
    title = p.pick(["A SMALL PROTEIN", "kinase domain"])
    ns = "http://pdbml.pdb.org/schema/pdbx-v50.xsd"
    parts = [f'<?xml version="1.0" encoding="UTF-8" ?>\n<PDBx:datablock datablockName="FUZZ" xmlns:PDBx="{ns}" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">',
             "<PDBx:atom_siteCategory>"]
    for a in atoms:
        if ins_code == "letter":
            icode = "<PDBx:pdbx_PDB_ins_code>A</PDBx:pdbx_PDB_ins_code>"
        else:
            icode = ""
        parts.append(
            f'<PDBx:atom_site id="{a.serial}"><PDBx:B_iso_or_equiv>{a.bfactor:.2f}</PDBx:B_iso_or_equiv><PDBx:Cartn_x>{a.coord[0]:.3f}</PDBx:Cartn_x>'
            f"<PDBx:Cartn_y>{a.coord[1]:.3f}</PDBx:Cartn_y><PDBx:Cartn_z>{a.coord[2]:.3f}</PDBx:Cartn_z><PDBx:auth_asym_id>{a.chain}</PDBx:auth_asym_id>"
            f"<PDBx:auth_seq_id>{a.resseq}</PDBx:auth_seq_id><PDBx:group_PDB>{'ATOM' if a.het == ' ' else 'HETATM'}</PDBx:group_PDB>"
            f'<PDBx:label_alt_id xsi:nil="true" /><PDBx:label_atom_id>{a.name}</PDBx:label_atom_id><PDBx:label_comp_id>{a.resname}</PDBx:label_comp_id>'
            f"<PDBx:occupancy>{a.occupancy:.2f}</PDBx:occupancy>{icode}<PDBx:pdbx_PDB_model_num>{a.model + 1}</PDBx:pdbx_PDB_model_num>"
            f"<PDBx:type_symbol>{a.element}</PDBx:type_symbol></PDBx:atom_site>")
    parts.append("</PDBx:atom_siteCategory>")
    parts.append('<PDBx:entryCategory><PDBx:entry id="FUZZ"></PDBx:entry></PDBx:entryCategory>')
    parts.append('<PDBx:exptlCategory><PDBx:exptl entry_id="FUZZ" method="X-RAY DIFFRACTION"></PDBx:exptl></PDBx:exptlCategory>')
    parts.append('<PDBx:pdbx_database_statusCategory><PDBx:pdbx_database_status entry_id="FUZZ"><PDBx:recvd_initial_deposition_date>2020-01-02'
                 "</PDBx:recvd_initial_deposition_date></PDBx:pdbx_database_status></PDBx:pdbx_database_statusCategory>")
    if resolution:
        parts.append(f'<PDBx:refineCategory><PDBx:refine entry_id="FUZZ" pdbx_refine_id="X-RAY DIFFRACTION"><PDBx:ls_d_res_high>{resolution}</PDBx:ls_d_res_high>'
                     "</PDBx:refine></PDBx:refineCategory>")
    parts.append(f'<PDBx:structCategory><PDBx:struct entry_id="FUZZ"><PDBx:title>{title}</PDBx:title></PDBx:struct></PDBx:structCategory>')
    parts.append('<PDBx:struct_keywordsCategory><PDBx:struct_keywords entry_id="FUZZ"><PDBx:text>TRANSFERASE</PDBx:text></PDBx:struct_keywords></PDBx:struct_keywordsCategory>')
    parts.append("</PDBx:datablock>")
    text = "\n".join(parts) + "\n"
    harness.note("pdbml", dict(insertion_code=ins_code, resolution=resolution, atoms=len(atoms), models=len({a.model for a in atoms})))
    harness.attach("fuzz.xml", text)
    harness.code("structure = PDBMLParser().get_structure('fuzz.xml')", "print(structure.header)", "for atom in structure.get_atoms():", "    print(atom.full_id, atom.coord)",
                 imports=["from Bio.PDB.PDBMLParser import PDBMLParser"])
    with harness.rejects(strict=True) as r:
        structure = PDBMLParser().get_structure(io.StringIO(text))
    if not r.ok:
        return
    why = ("PDBML is the XML form of a PDB entry, and the parser documents that it returns the same structure as the mmCIF parser. "
           "A residue under another id cannot be found by code that works with the mmCIF or PDB form of the same entry.")
    icode = "A" if ins_code == "letter" else " "
    want = [(a.model, a.chain, (" " if a.het == " " else "W" if a.resname == "HOH" else "H_" + a.resname, a.resseq, icode), a.resname, a.name,
             round(a.bfactor, 2), round(a.occupancy, 2), a.serial, a.element) for a in atoms]
    got = [(model.id, chain.id, residue.id, residue.resname, atom.get_id(), round(float(atom.bfactor), 2), round(float(atom.occupancy), 2), atom.serial_number, atom.element)
           for model in structure for chain in model for residue in chain for atom in residue]
    check(sorted(got, key=repr) == sorted(want, key=repr), "The atoms read from a PDBML file differ from the atoms the file holds", "pdbml: atoms",
          sorted(set(want) - set(got), key=repr)[:4], sorted(set(got) - set(want), key=repr)[:4], why=why)
    places = {a.serial: a.coord for a in atoms}
    moved = [(atom.serial_number, atom.coord.tolist()) for atom in structure.get_atoms() if not np.allclose(atom.coord, places[atom.serial_number], atol=2e-3)]
    check(not moved, "An atom read from a PDBML file has other coordinates than the file gives", "pdbml: coordinates", None, moved[:3], why=why)
    header = structure.header
    expected = {"name": title, "head": "TRANSFERASE", "idcode": "FUZZ", "deposition_date": "2020-01-02", "structure_method": "X-RAY DIFFRACTION",
                "resolution": None if resolution is None else float(resolution)}
    check({k: header.get(k) for k in expected} == expected, "The header read from a PDBML file differs from the file", "pdbml: header", expected,
          {k: header.get(k) for k in expected}, MID, why=why)


RADII_ATOMS = {  # residue name -> [(atom name, element)], real names from the Protein Data Bank
    "ALA": [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C"), ("OXT", "O"), ("H", "H")],
    "ARG": [("CB", "C"), ("CG", "C"), ("CD", "C"), ("NE", "N"), ("CZ", "C"), ("NH1", "N"), ("NH2", "N")],
    "ASN": [("CG", "C"), ("OD1", "O"), ("ND2", "N")], "ASP": [("CG", "C"), ("OD1", "O"), ("OD2", "O")],
    "CYS": [("CB", "C"), ("SG", "S")], "GLN": [("CG", "C"), ("CD", "C"), ("OE1", "O"), ("NE2", "N")],
    "GLU": [("CG", "C"), ("CD", "C"), ("OE1", "O"), ("OE2", "O")], "GLY": [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")],
    "HIS": [("CG", "C"), ("ND1", "N"), ("CD2", "C"), ("CE1", "C"), ("NE2", "N")], "ILE": [("CB", "C"), ("CG1", "C"), ("CG2", "C"), ("CD1", "C")],
    "LEU": [("CB", "C"), ("CG", "C"), ("CD1", "C"), ("CD2", "C")], "LYS": [("CG", "C"), ("CD", "C"), ("CE", "C"), ("NZ", "N")],
    "MET": [("CG", "C"), ("SD", "S"), ("CE", "C")], "PHE": [("CG", "C"), ("CD1", "C"), ("CE2", "C"), ("CZ", "C")],
    "PRO": [("CB", "C"), ("CG", "C"), ("CD", "C")], "SER": [("CB", "C"), ("OG", "O")], "THR": [("CB", "C"), ("OG1", "O"), ("CG2", "C")],
    "TRP": [("CG", "C"), ("CD1", "C"), ("CD2", "C"), ("NE1", "N"), ("CE2", "C"), ("CE3", "C"), ("CZ2", "C"), ("CZ3", "C"), ("CH2", "C")],
    "TYR": [("CG", "C"), ("CD1", "C"), ("CE2", "C"), ("CZ", "C"), ("OH", "O")], "VAL": [("CB", "C"), ("CG1", "C"), ("CG2", "C")],
    "A": [("P", "P"), ("OP1", "O"), ("O5'", "O"), ("C5'", "C"), ("N9", "N"), ("C8", "C"), ("N6", "N")], "DT": [("P", "P"), ("O4", "O"), ("C7", "C"), ("N3", "N")],
}
RADII_OTHER = [  # (hetero flag, residue name, atom name, element): cofactors, ions, old names and unknown atoms
    ("W", "HOH", "O", "O"), ("H_CA", "CA", "CA", "CA"), ("H_CD", "CD", "CD", "CD"), ("H_ZN", "ZN", "ZN", "ZN"), ("H_CU", "CU", "CU", "CU"), ("H_MN", "MN", "MN", "MN"),
    ("H_FE", "FE", "FE", "FE"), ("H_MG", "MG", "MG", "MG"), ("H_CO", "CO", "CO", "CO"), ("H_MSE", "MSE", "SE", "SE"), ("H_YB", "YB", "YB", "YB"),
    ("H_HEM", "HEM", "FE", "FE"), ("H_HEM", "HEM", "NA", "N"), ("H_HEM", "HEM", "CHA", "C"), ("H_HEM", "HEM", "C1A", "C"), ("H_HEM", "HEM", "CMA", "C"), ("H_HEM", "HEM", "O1", "O"),
    ("H_HEM", "HEM", "OH2", "O"), ("H_FS4", "FS4", "FE1", "FE"), ("H_FS4", "FS4", "S1", "S"), ("H_FS3", "FS3", "OXO", "O"), ("H_FEO", "FEO", "FE1", "FE"),
    ("H_AZI", "AZI", "N1", "N"), ("H_MPD", "MPD", "C1", "C"), ("H_MPD", "MPD", "C2", "C"), ("H_MPD", "MPD", "C3", "C"), ("H_MPD", "MPD", "C4", "C"), ("H_MPD", "MPD", "O7", "O"),
    ("H_SO4", "SO4", "S", "S"), ("H_SO4", "SO4", "O1", "O"), ("H_PO4", "PO4", "O2", "O"), ("H_PC", "PC ", "O1", "O"), ("H_PC", "PC ", "P1", "P"), ("H_PC", "PC ", "C1", "C"),
    ("H_PC", "PC ", "C3", "C"), ("H_PC", "PC ", "N1", "N"), ("H_BIG", "BIG", "BAL", "X"), ("H_DOT", "DOT", "DOT", "X"), ("H_FMN", "FMN", "N1", "N"), ("H_FMN", "FMN", "C2", "C"),
    ("H_FMN", "FMN", "O2", "O"), ("H_FMN", "FMN", "N3", "N"), ("H_FMN", "FMN", "C6", "C"), ("H_FMN", "FMN", "C7M", "C"), ("H_FMN", "FMN", "C1'", "C"), ("H_FMN", "FMN", "O2'", "O"),
    ("H_FMN", "FMN", "O5'", "O"), ("H_FMN", "FMN", "OP1", "O"), ("H_MYR", "MYR", "OT1", "O"), ("H_MYR", "MYR", "C01", "C"), ("H_MYR", "MYR", "C14", "C"), ("H_ALK", "ALK", "C16", "C"),
    ("H_ALK", "ALK", "C05", "C"), ("H_FAD", "FAD", "O1A", "O"), ("H_NAD", "NAD", "N7N", "N"), ("H_FAD", "FAD", "C2A", "C"), ("H_NAD", "NAD", "PA", "P"), ("H_ACE", "ACE", "CH3", "C"),
    (" ", "ACE", "CA", "C"), (" ", "ACE", "CH3", "C"), (" ", "CUH", "SG", "S"), (" ", "CYX", "SG", "S"), (" ", "CYS", "LP1", "X"), (" ", "ASX", "OD1", "O"), (" ", "ASX", "ND2", "N"),
    (" ", "ASX", "AD1", "X"), (" ", "ASN", "AD1", "X"), (" ", "ASP", "ED1", "X"), (" ", "GLX", "CD", "C"), (" ", "GLX", "AE1", "X"), (" ", "GLU", "EE1", "X"), (" ", "ARG", "RE", "N"),
    (" ", "ARG", "RH1", "N"), (" ", "HID", "ND1", "N"), (" ", "HIE", "ND1", "N"), (" ", "HIP", "NE2", "N"), (" ", "HISL", "NE2", "N"), (" ", "HIS", "AD1", "X"), (" ", "HIP", "CE1", "C"),
    (" ", "ILE", "CD", "C"), (" ", "LYS", "KZ", "N"), (" ", "CSO", "SEG", "S"), (" ", "CSO", "OD", "O"), (" ", "UNK", "SEG", "S"), (" ", "UNK", "OT1", "O"), (" ", "UNK", "SX", "S"),
    (" ", "UNK", "AX", "X"), (" ", "UNK", "KX", "X"), (" ", "UNK", "PA", "P"), (" ", "UNK", "PX", "P"), (" ", "UNK", "RX", "N"), (" ", "UNK", "XX", "X"), (" ", "UNK", "D1", "D"),
]
ELEMENT_RADII = {"O": {1.40, 1.60}, "N": {1.54, 1.70, 1.80, 2.00}, "C": {1.74, 1.86, 2.00}, "S": {1.80, 1.85}, "P": {1.80}, "H": {1.20}}


def mode_radii(p):
    """The table of atom radii behind every molecular surface: each atom gets a radius of its own element."""
    from Bio import BiopythonWarning
    from Bio.PDB.Atom import Atom
    from Bio.PDB.Residue import Residue

    table = {r[2] for r in depth_module._atomic_radii.values()}, {r[1] for r in depth_module._atomic_radii.values()}
    why = "The molecular surface, and every residue depth, is computed from these radii."
    for _ in range(p.int(1, 6)):
        if p.bool():
            resname = p.pick(sorted(RADII_ATOMS))
            name, element = p.pick(RADII_ATOMS[resname])
            het, standard = " ", True
        else:
            het, resname, name, element = p.pick(RADII_OTHER)
            standard = False
        residue = Residue((het, 1, " "), resname, " ")
        atom = Atom(name, np.zeros(3, dtype="f"), 0.0, 1.0, " ", f" {name:<3}", 1, element=element)
        residue.add(atom)
        harness.feature("radius", resname.strip(), name)
        harness.code("from Bio.PDB.ResidueDepth import _get_atom_radius", "from Bio.PDB.Atom import Atom", "from Bio.PDB.Residue import Residue",
                     f"residue = Residue(({het!r}, 1, ' '), {resname!r}, ' ')", f"atom = Atom({name!r}, np.zeros(3), 0.0, 1.0, ' ', {name!r}, 1, element={element!r})", "residue.add(atom)",
                     "print(_get_atom_radius(atom, 'united'), _get_atom_radius(atom, 'explicit'))")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with harness.rejects(strict=True) as r:
                united = depth_module._get_atom_radius(atom, rtype="united")
                explicit = depth_module._get_atom_radius(atom, rtype="explicit")
        if not r.ok:
            return
        unknown = any(issubclass(w.category, BiopythonWarning) for w in caught)
        if unknown:
            check(united == explicit == 0.01 and not standard, "An atom of a standard residue is not in the radius table", "radii: standard atoms known", "a radius", (resname, name), MID, why)
            continue
        check(united in table[0] and explicit in table[1], "An atom gets a radius that is not in the radius table for the asked type", "radii: from the table", None, (united, explicit), MID, why)
        check(united >= explicit, "The radius of an atom that stands for its hydrogens too is smaller than the radius without them", "radii: united not smaller", explicit, united, MID, why)
        if standard and element in ELEMENT_RADII:
            check(round(united, 2) in ELEMENT_RADII[element], "An atom of a standard residue gets the radius of another element", "radii: element", sorted(ELEMENT_RADII[element]),
                  (resname, name, element, united), MID, why)
    with harness.rejects(ValueError) as refusal:
        depth_module._get_atom_radius(atom, rtype="other")
    check(not refusal.ok, "The radius table accepts a radius type that does not exist", "radii: type refused", "ValueError", "a radius", LOW)


# --- symmetry copies and PQR files, after every mode ---------------------------------------------------------------------


def trace(p):
    """C-alpha positions of a protein chain of ordinary size: steps of 3.8 Angstrom that wind and turn, three decimals as in a PDB file."""
    n, seed = p.int(20, 150), p.int(0, 65535)
    steps = np.random.default_rng(seed).normal(size=(n, 3))
    steps = 3.8 * steps / np.linalg.norm(steps, axis=1)[:, None]
    return np.round(np.cumsum(steps, axis=0) + [10.0, 20.0, 5.0], 3), n, seed


def symmetry_copy(p):
    """A chain and its copy from a crystal symmetry operation: superposition must bring every atom back, and the RMSD must be the one of the moved atoms."""
    coords, n, seed = trace(p)
    axis, degrees = p.pick(["x", "y", "z"]), p.pick([180, 180, 90, 120, 60])
    shift = [p.int(-60000, 60000) / 1000 for _ in range(3)]
    noise = p.pick([0.0, 0.0, 0.5])
    name = p.pick(["QCPSuperimposer", "QCPSuperimposer", "SVDSuperimposer"])
    c, s = {180: (-1.0, 0.0), 90: (0.0, 1.0), 120: (-0.5, 3**0.5 / 2), 60: (0.5, 3**0.5 / 2)}[degrees]
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    turn = np.eye(3)
    turn[i, i], turn[i, j], turn[j, i], turn[j, j] = c, -s, s, c
    moved = np.round(coords @ turn.T + shift + noise * np.random.default_rng(seed + 1).normal(size=(n, 3)), 3)
    harness.feature("symmetry copy", name, axis, degrees, noise)
    harness.note("symmetry copy", dict(atoms=n, axis=axis, degrees=degrees, shift=shift, noise=noise, method=name))
    module = "Bio.PDB.qcprot" if name == "QCPSuperimposer" else "Bio.SVDSuperimposer"
    harness.code(f"steps = np.random.default_rng({seed}).normal(size=({n}, 3))", "steps = 3.8 * steps / np.linalg.norm(steps, axis=1)[:, None]",
                 "chain = np.round(np.cumsum(steps, axis=0) + [10.0, 20.0, 5.0], 3)", f"turn = np.array({turn.tolist()!r})  # {degrees} degrees about {axis}",
                 f"copy = np.round(chain @ turn.T + {shift!r} + {noise} * np.random.default_rng({seed + 1}).normal(size=({n}, 3)), 3)", f"sup = {name}()", "sup.set(chain, copy)", "sup.run()",
                 "rotation, translation = sup.get_rotran()", "moved_back = copy @ rotation + translation", "distance = float(np.sqrt(((moved_back - chain) ** 2).sum(axis=1).mean()))",
                 f"allowed = 0.01 + float(np.sqrt((((copy - {shift!r}) @ turn - chain) ** 2).sum(axis=1).mean()))  # the distance after the turn and the shift are undone",
                 "print('reported RMSD', sup.get_rms(), 'RMSD of the moved atoms', distance)", imports=["import numpy as np", f"from {module} import {name}"])
    sup = {"QCPSuperimposer": QCPSuperimposer, "SVDSuperimposer": SVDSuperimposer}[name]()
    with harness.rejects(strict=True) as r:
        sup.set(coords, moved)
        sup.run()
        rotation, translation = sup.get_rotran()
        reported = float(sup.get_rms())
    if not r.ok:
        return
    distance = float(np.sqrt(((moved @ rotation + translation - coords) ** 2).sum(axis=1).mean()))
    # A superposition has the smallest distance of all rotations and shifts, so it is never worse than the true ones. The noise decides how large that distance is.
    allowed = 0.01 + float(np.sqrt((((moved - shift) @ turn - coords) ** 2).sum(axis=1).mean()))
    check(distance <= allowed, f"{name} does not bring a rotated copy of a chain back onto the chain", f"symmetry copy: {name} moves the atoms back", f"at most {allowed:.3f}", distance,
          why="Superposition compares structures and builds models from templates. With the wrong rotation the atoms land far away, though the reported RMSD is small.")
    check(abs(distance - reported) <= 0.01, f"{name} reports another RMSD than the atoms have after its own rotation", f"symmetry copy: {name} RMSD fits its rotation", distance, reported)


def pqr_file(p):
    """A structure with charges and radii, written as PQR for an electrostatics program and read back."""
    atoms = build_atoms(p, max_residues=6, hetero=p.bool())
    structure = to_structure(atoms, "pqr")
    want = []
    for k, atom in enumerate(structure.get_atoms()):
        atom.pqr_charge, atom.radius = p.int(-9999, 9999) / 10000, p.int(5000, 25000) / 10000
        want.append((atom.get_full_id()[2:], atom.pqr_charge, atom.radius, [round(float(x), 3) for x in atom.coord]))
    harness.feature("pqr", len(want) > 20)
    harness.note("PQR atoms", len(want))
    harness.code("# structure: a small protein whose atoms have the attributes pqr_charge and radius", "io_ = PDBIO(is_pqr=True)", "io_.set_structure(structure)", "handle = io.StringIO()", "io_.save(handle)",
                 "back = PDBParser(is_pqr=True, QUIET=True).get_structure('pqr', io.StringIO(handle.getvalue()))", "print([(a.id, a.pqr_charge, a.radius, a.coord) for a in back.get_atoms()])",
                 imports=["import io", "from Bio.PDB import PDBIO, PDBParser"])
    handle = io.StringIO()
    with harness.rejects(strict=True) as r:
        writer = PDBIO(is_pqr=True)
        writer.set_structure(structure)
        writer.save(handle)
        back = PDBParser(is_pqr=True, QUIET=True).get_structure("pqr", io.StringIO(handle.getvalue()))
    if not r.ok:
        return
    got = [(a.get_full_id()[2:], a.pqr_charge, a.radius, [round(float(x), 3) for x in a.coord]) for a in back.get_atoms()]
    check(got == want, "An atom, a charge or a radius changes when a structure is written as PQR and read back", "pqr: round trip", [w for w, g in zip(want, got) if w != g][:3] or len(want),
          [g for w, g in zip(want, got) if w != g][:3] or len(got), why="Electrostatics programs compute with the charges and radii in this file.", priority=MID)


MODES = [mode_bcif, mode_mmtf, mode_depth, mode_dssp, mode_naccess, mode_psea, mode_fragments, mode_align, mode_entity, mode_mmcif, mode_pdbml, mode_radii]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = MODES[p.int(0, len(MODES) - 1)]
    harness.feature("mode", mode.__name__[5:])
    harness.note("mode", mode.__name__[5:])
    mode(p)
    if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        p.pick([symmetry_copy, pqr_file])(p)


def seeds():
    out = []
    for mode in range(len(MODES)):
        for k in range(10):
            out.append(bytes([(7 * k + 13 * j + 5 * k * j + mode) % 256 for j in range(200)]) + bytes([mode]))  # Params reads integers from the end
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=30)
