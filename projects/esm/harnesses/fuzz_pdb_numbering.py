#!/usr/bin/env python3
"""Fuzz ``ProteinChain.from_mmcif`` with the residue numbers of real Protein Data Bank entries.

Antibodies and proteases have insertion codes, so residues 52, 52A and 52B follow each other (12E8, 1HZH, 1PPB). In some
entries the authors used other numbers than the final file, and the file lists both (2BEG). The atoms carry the final
number and the insertion code. Every residue with atoms must get its coordinates, its number and its insertion code.
"""

import io
import warnings

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("esm.utils"):
    from esm.utils.structure.protein_chain import ProteinChain

warnings.filterwarnings("ignore")
LAYOUTS = ["plain", "insertion codes", "numbers of the authors"]
THREE = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR",
         "W": "TRP", "Y": "TYR", "V": "VAL"}
SUMMARY = {
    "plain": "from_mmcif gives a residue other coordinates than the file",
    "insertion codes": "from_mmcif loses the coordinates of residues with insertion codes, or gives a residue the atoms of its neighbor",
    "numbers of the authors": "from_mmcif loses all coordinates when the authors used other residue numbers",
}
WHY = {
    "plain": "Every use of the structure starts from these coordinates.",
    "insertion codes": "The binding loops of antibodies have insertion codes in the usual numbering. ESM gets a structure without these residues, and there is no warning. In trypsin (2PTC), tyrosine 184 gets the number and the atoms of leucine 185. from_pdb reads both correctly.",
    "numbers of the authors": "ESM gets a chain without a structure, and there is no warning. PDB entry 2BEG is an example. The atoms use pdb_seq_num, not auth_seq_num.",
}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    layout = p.pick(LAYOUTS)
    sequence = "".join(p.pick(sorted(THREE)) for _ in range(p.int(4, 14)))
    number, shift = p.pick([1, 17, 50, 95]), p.pick([100, 1000, -10]) if layout == "numbers of the authors" else 0
    residues, code = [], ""
    inserted = p.int(1, len(sequence) - 2) if layout == "insertion codes" else -1
    count = p.int(1, min(3, len(sequence) - 1 - inserted)) if inserted > 0 else 0
    first = inserted > 0 and p.bool()  # trypsin (2PTC) has 184A before 184
    for k in range(len(sequence)):
        if k:
            if first and k in (inserted, inserted + 1):
                number, code = number + (k == inserted), "A" if k == inserted else ""
            elif not first and inserted <= k < inserted + count:
                code = "ABC"[k - inserted]  # the same number as the residue before, with the next letter
            else:
                number, code = number + 1, ""
        residues.append((number, code))
    missing = p.int(1, len(sequence) - 1) if p.int(0, 3) == 0 else -1  # a residue without atoms
    scheme = [f"A 1 {k + 1} {THREE[c]} {n} {'?' if k == missing else n + shift} A {code or '.'} n" for k, (c, (n, code)) in enumerate(zip(sequence, residues))]
    atoms, want = [], []
    for k, (letter, (n, code)) in enumerate(zip(sequence, residues)):
        if k == missing:
            continue
        place = [round(3.8 * k, 3), round(p.float(-3, 3), 3), round(p.float(-3, 3), 3)]
        for name, move in (("N", -1.4), ("CA", 0.0), ("C", 1.4)):
            atoms.append(f"ATOM {len(atoms) + 1} {name[0]} {name} . {THREE[letter]} A 1 {k + 1} {code or '?'} {place[0] + move:.3f} {place[1]:.3f} {place[2]:.3f} 1.00 20.00 {n} A 1")
        want.append((k, n, code, place))
    text = "\n".join([
        "data_TEST", "_entry.id TEST", "_entity.id 1", "_entity.type polymer", "_entity_poly.entity_id 1", "_entity_poly.pdbx_strand_id A", f"_entity_poly.pdbx_seq_one_letter_code_can {sequence}",
        "_struct_asym.id A", "_struct_asym.entity_id 1", "loop_",
        *(f"_pdbx_poly_seq_scheme.{name}" for name in ("asym_id", "entity_id", "seq_id", "mon_id", "pdb_seq_num", "auth_seq_num", "pdb_strand_id", "pdb_ins_code", "hetero")), *scheme, "loop_",
        *(f"_atom_site.{name}" for name in ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y",
                                            "Cartn_z", "occupancy", "B_iso_or_equiv", "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num")), *atoms, "#", ""])
    harness.feature("pdb numbering", layout, missing >= 0)
    harness.attach("input.cif", text)
    harness.code(
        f"text = {text!r}", "chain = ProteinChain.from_mmcif(io.StringIO(text), chain_id='A')", "alpha = chain.atom37_positions[:, 1]  # the alpha carbon of each residue",
        "found = {k: (int(chain.residue_index[k]), str(chain.insertion_code[k]), alpha[k].round(3).tolist()) for k in range(len(chain)) if chain.atom37_mask[k, 1]}",
        f"expected = {({k: (n, code, place) for k, n, code, place in want})!r}  # place in the sequence: number, insertion code, position", imports=["import io", "from esm.utils.structure.protein_chain import ProteinChain"])
    chain = ProteinChain.from_mmcif(io.StringIO(text), chain_id="A")
    found = {k: (int(chain.residue_index[k]), str(chain.insertion_code[k]), np.asarray(chain.atom37_positions[k, 1], dtype=float).round(3).tolist()) for k in range(len(chain)) if chain.atom37_mask[k, 1]}
    expected = {k: (n, code, place) for k, n, code, place in want}
    same = list(found) == list(expected) and all(found[k][:2] == expected[k][:2] and np.allclose(found[k][2], expected[k][2], atol=2e-3) for k in expected)
    harness.check(same, SUMMARY[layout], check=f"pdb numbering: {layout}", expected=expected, got=found, why=WHY[layout], priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(LAYOUTS), per=12))
