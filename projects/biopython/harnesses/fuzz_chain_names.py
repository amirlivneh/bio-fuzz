#!/usr/bin/env python3
"""Fuzz the ``cif-seqres`` reader of ``Bio.SeqIO`` with entries whose authors chose their own chain names.

An mmCIF file has two names for each chain. PDB gives the letters A, B, C in order, and the authors choose a second name, such
as H and L for the chains of an antibody. The reader must give each sequence the database references of its own protein.
"""

import io
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import SeqIO

warnings.filterwarnings("ignore")
IMPORTS = ["import io", "from Bio import SeqIO"]
WHY = "`_pdbx_poly_seq_scheme.asym_id` is the name from PDB and `_struct_ref_seq.pdbx_strand_id` is the name from the authors, so the two columns cannot be matched. `_pdbx_poly_seq_scheme.pdb_strand_id` holds the name from the authors. The format pdb-seqres gives the right references for the same entries."
MODES = ["the same names", "other names", "names in another order"]
RESIDUES = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
LETTERS = dict(zip(RESIDUES, "ARNDCQEGHILKMFPSTWYV"))
PROTEINS = [("UNP", "THRB_HUMAN", "P00734"), ("UNP", "ACE2_HUMAN", "Q9BYF1"), ("UNP", "SPIKE_SARS2", "P0DTC2"), ("UNP", "BPT1_BOVIN", "P00974")]


def table(name, columns, rows):
    """One mmCIF table with a row per line."""
    return "\n".join(["loop_", *(f"_{name}.{column}" for column in columns), *(" ".join(map(str, row)) for row in rows), "#"]) + "\n"


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    count = p.int(2, 4)
    given = list("ABCD"[:count])
    if mode == "the same names":
        authors = given
    elif mode == "other names":
        authors = list(p.pick(["LHPQ", "HLYZ", "EIFJ"])[:count])
    else:
        shift = p.int(1, count - 1)
        authors = given[shift:] + given[:shift]
    # The first residue differs, so every chain has its own sequence.
    chains = [[RESIDUES[k], *(p.pick(RESIDUES) for _ in range(p.int(2, 12)))] for k in range(count)]
    scheme = [(given[k], k + 1, i, name, i, i, i, name, name, authors[k], ".", "n") for k, names in enumerate(chains) for i, name in enumerate(names, 1)]
    text = "data_1ABC\n#\n_entry.id 1ABC\n#\n"
    text += table("struct_ref", ["id", "db_name", "db_code", "pdbx_db_accession", "entity_id"], [(k + 1, *PROTEINS[k], k + 1) for k in range(count)])
    text += table("struct_ref_seq", ["align_id", "ref_id", "pdbx_PDB_id_code", "pdbx_strand_id"], [(k + 1, k + 1, "1ABC", authors[k]) for k in range(count)])
    text += table("pdbx_poly_seq_scheme", ["asym_id", "entity_id", "seq_id", "mon_id", "ndb_seq_num", "pdb_seq_num", "auth_seq_num", "pdb_mon_id", "auth_mon_id", "pdb_strand_id", "pdb_ins_code", "hetero"], scheme)
    want = {"".join(LETTERS[name] for name in names): [f"UNP:{PROTEINS[k][2]}", f"UNP:{PROTEINS[k][1]}"] for k, names in enumerate(chains)}
    lines = [
        f"text = {text!r}",
        f"expected = {want!r}",
        "found = {str(record.seq): record.dbxrefs for record in SeqIO.parse(io.StringIO(text), 'cif-seqres')}",
    ]
    harness.feature("chain names", mode, count)
    harness.attach("1abc.cif", text)
    harness.code(*lines, imports=IMPORTS)
    space = {"io": io, "SeqIO": SeqIO}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    found = space["found"]
    harness.check(sorted(found) == sorted(want), "Bio.SeqIO reads other sequences than an mmCIF file has", check="chain names: sequences", expected=sorted(want), got=sorted(found), priority=harness.HIGH)
    harness.check(found == want, "The cif-seqres reader gives a chain no database references, or those of another protein, when the authors chose the chain names", check="chain names: references", expected=want, got=found, why=WHY, priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
