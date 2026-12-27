#!/usr/bin/env python3
"""Fuzz two Biopython readers with the files that public archives offer for download.

1. BinaryCIF files as RCSB writes them: the index -1 stands for a missing text, such as the insertion code of most
   residues. ``BinaryCIFParser`` must give the atoms of the file.
2. Stockholm files as Pfam writes them: lines ``#=GR name AS`` and ``pAS`` mark the active sites with ``*`` and every other
   column with a point. ``Bio.Align`` must read the rows, and give each marked residue its mark.
"""

import io
import os
import shutil
import tempfile
import warnings

from biofuzz import harness
import msgpack
import numpy as np

with harness.instrumented_imports("Bio"):
    from Bio import Align
    from Bio.PDB.binary_cif import BinaryCIFParser

warnings.filterwarnings("ignore")
TMP = tempfile.mkdtemp(prefix="biopython-archive-")
MODES = ["RCSB", "Pfam"]
BUILD = '''
def numbers(values, kind):  # 3 is int32, 33 is float64
    return np.array(values, {3: "<i4", 33: "<f8"}[kind]).tobytes(), {"kind": "ByteArray", "type": kind}

def column(name, values):
    if not isinstance(values[0], (str, type(None))):
        data, encoding = numbers(values, 3 if isinstance(values[0], int) else 33)
        return {"name": name, "data": {"data": data, "encoding": [encoding]}, "mask": None}
    texts = sorted({v for v in values if v is not None})
    data, encoding = numbers([-1 if v is None else texts.index(v) for v in values], 3)  # -1: no value
    offsets, places = numbers([len("".join(texts[:i])) for i in range(len(texts) + 1)], 3)
    text = {"kind": "StringArray", "dataEncoding": [encoding], "stringData": "".join(texts), "offsetEncoding": [places], "offsets": offsets}
    missing = numbers([2 if v is None else 0 for v in values], 3)
    return {"name": name, "data": {"data": data, "encoding": [text]}, "mask": {"data": missing[0], "encoding": [missing[1]]} if None in values else None}
'''


def rcsb(p):
    residues, first = p.int(1, 5), p.int(1, 200)
    inserted, other = p.pick([None, None, "A"]), p.pick([None, None, "B"])
    atoms = [(first + r, None, name, None) for r in range(residues) for name in ("N", "CA", "C")]
    if inserted:
        atoms += [(first + residues - 1, inserted, name, None) for name in ("N", "CA", "C")]
    if other:
        atoms += [(first + residues, None, "CA", "A"), (first + residues, None, "CA", other)]
    n = len(atoms)
    where = [[round(1.5 * i + k, 3) for i in range(n)] for k in range(3)]
    table = {
        "group_PDB": ["ATOM"] * n, "id": list(range(1, n + 1)), "type_symbol": [a[2][0] for a in atoms], "label_atom_id": [a[2] for a in atoms], "label_alt_id": [a[3] for a in atoms],
        "label_comp_id": ["GLY"] * n, "label_asym_id": ["A"] * n, "pdbx_PDB_ins_code": [a[1] for a in atoms], "auth_seq_id": [a[0] for a in atoms], "Cartn_x": where[0], "Cartn_y": where[1], "Cartn_z": where[2],
        "occupancy": [1.0] * n, "B_iso_or_equiv": [20.0] * n, "pdbx_PDB_model_num": [1] * n,
    }
    lines = [
        BUILD, f"atoms = {table!r}", "columns = [column(name, values) for name, values in atoms.items()]",
        'categories = [{"name": "_entry", "rowCount": 1, "columns": [column("id", ["1ABC"])]}, {"name": "_atom_site", "rowCount": ' + str(n) + ', "columns": columns}]',
        'document = {"version": "0.3.0", "encoder": "python-mmcif library", "dataBlocks": [{"header": "1ABC", "categories": categories}]}',
        "with open('1ABC.bcif', 'wb') as file:\n    file.write(msgpack.packb(document))",
        "structure = BinaryCIFParser().get_structure('1ABC', '1ABC.bcif')",
        "found = sorted({(int(residue.id[1]), residue.id[2].strip()) for residue in structure.get_residues()})",
    ]
    want = sorted({(a[0], a[1] or "") for a in atoms})
    return lines, want, "BinaryCIFParser cannot read the missing values of an RCSB file", "archive files: RCSB BinaryCIF", "RCSB offers BinaryCIF files for every entry of the Protein Data Bank."


def pfam(p):
    rows, columns = p.int(2, 5), p.int(12, 60)
    names = [f"GLB{i}_HUMAN/{10 * i + 1}-{10 * i + 90}" for i in range(rows)]
    sequences = ["A" + "".join(p.pick("ACDEFGHIKLMNPQRSTVWY......") for _ in range(columns - 2)) + "C" for _ in range(rows)]
    sequences[0] = sequences[0].replace(".", "G")  # no column has only gaps
    mark, marks = p.pick(["AS", "pAS", "none"]), {}
    if mark != "none":
        for i in dict.fromkeys(p.int(0, rows - 1) for _ in range(p.int(1, 2))):
            place = p.pick([k for k, letter in enumerate(sequences[i]) if letter != "."])
            marks[i] = "." * place + "*" + "." * (columns - place - 1)
    body = "".join(f"{n:<30}{s}\n" + (f"#=GR {n:<20} {mark:<4}{marks[i]}\n" if i in marks else "") for i, (n, s) in enumerate(zip(names, sequences)))
    text = f"# STOCKHOLM 1.0\n#=GF ID   Globin\n#=GF AC   PF00042.29\n#=GF SQ   {rows}\n{body}//\n"
    lines = [f"text = {text!r}", "alignment = Align.read(io.StringIO(text), 'stockholm')", "found = [alignment[i].replace('-', '.') for i in range(len(alignment))]"]
    check = "archive files: Pfam active sites" if marks else "archive files: Pfam rows"
    return lines, sequences, "Bio.Align cannot read a Pfam alignment with active sites" if marks else "Bio.Align reads other rows than a Pfam alignment holds", check, "Six of ten Pfam seed alignments that were tried, such as PF00069 (protein kinases), mark active sites."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    lines, want, summary, check, why = (rcsb if mode == "RCSB" else pfam)(p)
    lines.append(f"expected = {want!r}")
    harness.feature("archive files", check)
    harness.code(*lines, imports=["import io", "import msgpack", "import numpy as np", "from Bio import Align", "from Bio.PDB.binary_cif import BinaryCIFParser"])
    space = {"io": io, "msgpack": msgpack, "np": np, "Align": Align, "BinaryCIFParser": BinaryCIFParser}
    work = os.path.join(TMP, "work")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    here = os.getcwd()
    os.chdir(work)
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except Exception as e:  # noqa: BLE001 -- the file is valid, so any error is a finding
        harness.check(False, summary, check=check, expected=want, got=repr(e)[:200], why=why, priority=harness.HIGH)
    finally:
        os.chdir(here)
    harness.check(space["found"] == want, summary, check=check, expected=want, got=space["found"], why=why, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=16))
