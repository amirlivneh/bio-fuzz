#!/usr/bin/env python3
"""Fuzz the structure readers of ESM with modified residues inside a protein chain.

Many crystal structures have selenomethionine (MSE) in place of methionine, and others have phosphoserine (SEP) and similar
residues. The Protein Data Bank lists their atoms as HETATM. ``ProteinChain.from_mmcif`` and ``ProteinChain.from_pdb`` have
code that puts the selenium atom in the place of the sulfur atom. Every residue of the chain with atoms must keep them.
"""

import io
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("esm.utils"):
    from esm.utils.structure.protein_chain import ProteinChain

warnings.filterwarnings("ignore")
READERS = ["from_mmcif", "from_pdb"]
THREE = {"A": "ALA", "D": "ASP", "F": "PHE", "G": "GLY", "K": "LYS", "L": "LEU", "S": "SER", "T": "THR", "V": "VAL", "Y": "TYR"}
MODIFIED = [("MSE", "M", "SE"), ("MSE", "M", "SE"), ("MSE", "M", "SE"), ("SEP", "S", "O"), ("TPO", "T", "O"), ("PTR", "Y", "O")]
SUMMARY = {
    "from_mmcif": "from_mmcif loses the coordinates of modified residues such as selenomethionine",
    "from_pdb": "from_pdb removes modified residues such as selenomethionine from the chain",
}
WHY = {
    "from_mmcif": "Crystallographers often replace methionine with selenomethionine, so many entries have it (1A8O, for example). ESM has code that puts the selenium atom in the place of the sulfur atom, but a filter removes HETATM atoms first. The mapping looks for "
                  "a column `hetflag` that mmCIF files do not have. There is no warning.",
    "from_pdb": "Crystallographers often replace methionine with selenomethionine, so many entries have it (1A8O, for example). ESM has code that puts the selenium atom in the place of the sulfur atom, but a filter removes HETATM atoms first. The sequence "
                "then lacks these residues, and their neighbors become neighbors of each other. There is no warning.",
}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    reader = p.pick(READERS)
    modified = p.int(0, 4) > 0
    size = p.int(4, 14)
    places = {p.int(0, size - 1) for _ in range(p.int(1, 3))} if modified else set()
    residues = []  # name, letter, atom of its own, kind of record
    for k in range(size):
        letter = p.pick(sorted(THREE))
        residues.append((*p.pick(MODIFIED), "HETATM") if k in places else (THREE[letter], letter, "", "ATOM"))
    start = p.pick([1, 17, 151])
    letters = "".join(r[1] for r in residues)
    atoms, want = [], []
    for k, (name, letter, extra, record) in enumerate(residues):
        x, y, z = round(3.8 * k, 3), round(p.float(-3, 3), 3), round(p.float(-3, 3), 3)
        rows = [("N", "N", x - 1.4), ("CA", "C", x), ("C", "C", x + 1.4)] + ([("SE", "SE", x + 0.7)] if extra == "SE" else [])
        for atom, element, place in rows:
            atoms.append((record, len(atoms) + 1, element, atom, name, k, place, y, z))
        want.append([letter, [x, y, z], [round(x + 0.7, 3), y, z] if extra == "SE" else None])
    if reader == "from_mmcif":
        scheme = [f"A 1 {k + 1} {name} {start + k} {start + k} A . n" for k, (name, *_) in enumerate(residues)]
        text = "\n".join([
            "data_TEST", "_entry.id TEST", "_entity.id 1", "_entity.type polymer", "_entity_poly.entity_id 1", "_entity_poly.pdbx_strand_id A", f"_entity_poly.pdbx_seq_one_letter_code_can {letters}",
            "_struct_asym.id A", "_struct_asym.entity_id 1", "loop_",
            *(f"_pdbx_poly_seq_scheme.{name}" for name in ("asym_id", "entity_id", "seq_id", "mon_id", "pdb_seq_num", "auth_seq_num", "pdb_strand_id", "pdb_ins_code", "hetero")), *scheme, "loop_",
            *(f"_atom_site.{name}" for name in ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y",
                                                "Cartn_z", "occupancy", "B_iso_or_equiv", "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num")),
            *(f"{record} {number} {element} {atom} . {name} A 1 {k + 1} ? {x:.3f} {y:.3f} {z:.3f} 1.00 20.00 {start + k} A 1" for record, number, element, atom, name, k, x, y, z in atoms), "#", ""])
    else:
        text = "".join(
            f"{record:<6}{number:5d} {atom if len(element) == 2 else ' ' + atom:<4} {name} A{start + k:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2}\n"
            for record, number, element, atom, name, k, x, y, z in atoms) + "END\n"
    lines = [
        f"text = {text!r}",
        f"chain = ProteinChain.{reader}(io.StringIO(text), chain_id='A')",
        "found = [position[1].round(2).tolist() for mask, position in zip(chain.atom37_mask, chain.atom37_positions) if mask[1]]",
        f"expected = {[[round(v, 2) for v in row[1]] for row in want]!r}  # the alpha carbons of {'-'.join(r[0] for r in residues)}",
    ]
    harness.feature("modified residues", reader, len(places), start)
    harness.attach("input.cif" if reader == "from_mmcif" else "input.pdb", text)
    harness.code(*lines, imports=["import io", "from esm.utils.structure.protein_chain import ProteinChain"])
    chain = ProteinChain.from_mmcif(io.StringIO(text), chain_id="A") if reader == "from_mmcif" else ProteinChain.from_pdb(io.StringIO(text), chain_id="A")
    alpha = [None if not mask[1] else np.asarray(position[1], dtype=float) for mask, position in zip(chain.atom37_mask, chain.atom37_positions)]
    same = len(alpha) == size and all(a is not None and np.allclose(a, row[1], atol=2e-3) for a, row in zip(alpha, want))
    got = [(letter, None if a is None else a.round(3).tolist()) for letter, a in zip(chain.sequence, alpha)]
    harness.check(same, SUMMARY[reader] if places else f"{reader} gives other alpha carbons than the file", check=f"modified residues: {reader}" if places else f"modified residues: plain {reader}", expected=[(row[0], row[1]) for row in want], got=got,
                  why=WHY[reader] if places else "Every use of the structure starts from these coordinates.", priority=harness.HIGH)
    for k, row in enumerate(want):
        if row[2]:
            harness.check(bool(chain.atom37_mask[k, 18]) and np.allclose(np.asarray(chain.atom37_positions[k, 18], dtype=float), row[2], atol=2e-3), "The selenium atom is not in the place of the sulfur atom", check="modified residues: selenium", expected=row[2],
                          got=np.asarray(chain.atom37_positions[k, 18]).tolist(), priority=harness.MID)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(READERS), per=12))
