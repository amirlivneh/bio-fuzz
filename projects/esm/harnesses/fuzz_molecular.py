#!/usr/bin/env python3
"""Fuzz the all-atom complex: fold output, mmCIF reading and writing, storage, scores.

An ESMFold2 result is a ``MolecularComplex``: proteins, RNA, DNA and ligands as one flat
list of atoms, with a table that says which atoms belong to which residue and chain. It
is written to mmCIF for every other tool, stored as a compact blob, and scored against a
reference. An atom filed under the wrong residue or chain is still a valid file, so no
reader complains, and the structure that is analysed is not the one that was predicted.

Each input draws a complex of protein, RNA, DNA and ligand chains, builds it the way a
fold does (``build_molecular_complex_from_features`` on the features of the input
builder, with drawn coordinates and confidences), and checks one property:

1. The complex has the atoms, residues and chains of the input, in the input's order.
2. ``to_mmcif`` then ``from_mmcif`` returns the same residues, chains, elements and
   coordinates, and writing the result again gives the same text.
3. ``to_blob`` then ``from_blob`` returns the same complex (coordinates at the stored
   half precision), and ``state_dict`` does not change the complex it is taken from.
4. A complex scored against itself has RMSD 0 and LDDT 1, and a rigid motion changes
   neither.
5. Indexing returns each residue with its own atoms, and the residues cover every atom
   exactly once.
6. A protein-only complex survives ``to_protein_complex`` and ``from_protein_complex``.
7. ``MmcifWrapper`` reads the written mmCIF and finds the same chains and sequences.
8. A damaged mmCIF text is either refused or read into a complex that can be written
   and read again with the same atoms.
9. ``from_atomarray`` rebuilds the complex from the atoms of its own file, and ``dockq`` of a
   protein complex against itself gives a score between 0 and 1.
10. The experimental model turns coordinates into the same complex as the release model.
"""

import io
import re

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import esm.sdk.api  # noqa: F401 - first, to avoid the import cycle with esm.utils.decoding
    from esm.models.esmfold2.constants import ELEMENT_TO_ATOMIC_NUM
    from esm.models.esmfold2.output import build_molecular_complex, build_molecular_complex_from_features
    from esm.models.esmfold2.processor import ESMFold2InputBuilder
    from esm.utils.structure.input_builder import (
        DNAInput,
        LigandInput,
        ProteinInput,
        RNAInput,
        StructurePredictionInput,
    )
    from esm.utils.structure.mmcif_parsing import MmcifWrapper
    from esm.utils.structure.molecular_complex import MolecularComplex

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = [
    "import numpy as np",
    "import torch",
    "from esm.models.esmfold2.output import build_molecular_complex_from_features",
    "from esm.models.esmfold2.processor import ESMFold2InputBuilder",
    "from esm.utils.structure.input_builder import ProteinInput, RNAInput, DNAInput, LigandInput, "
    "StructurePredictionInput",
    "from esm.utils.structure.molecular_complex import MolecularComplex",
]

SMILES = ["CCO", "C", "c1ccccc1", "CC(=O)O"]
CCD = ["ATP", "HEM", "ZN", "NAG"]

WHY = (
    "The complex is what a fold returns and what every later tool reads. An atom under the "
    "wrong residue or chain is still a valid file, so the error is carried into the analysis."
)

_BUILDER = None


def builder():
    global _BUILDER
    if _BUILDER is None:
        _BUILDER = ESMFold2InputBuilder()
    return _BUILDER


def chains(p, protein_only: bool = False):
    items, lines = [], []
    names = iter("ABCDEF")
    for index in range(p.int(1, 4)):
        kind = "protein" if protein_only else p.pick(["protein", "protein", "rna", "dna", "ligand", "ccd"])
        harness.feature("chain", kind)
        chain_id = next(names)
        if kind == "protein":
            sequence = esmgen.sequence(p, p.pick([3, 3, 2, 4, 6]))
            items.append(ProteinInput(id=chain_id, sequence=sequence))
            lines.append(f"ProteinInput(id={chain_id!r}, sequence={sequence!r})")
        elif kind in ("rna", "dna"):
            alphabet = "ACGU" if kind == "rna" else "ACGT"
            sequence = "".join(p.pick(alphabet) for _ in range(p.pick([2, 1, 3, 4])))
            cls = RNAInput if kind == "rna" else DNAInput
            items.append(cls(id=chain_id, sequence=sequence))
            lines.append(f"{cls.__name__}(id={chain_id!r}, sequence={sequence!r})")
        elif kind == "ligand":
            smiles = p.pick(SMILES)
            items.append(LigandInput(id=chain_id, smiles=smiles))
            lines.append(f"LigandInput(id={chain_id!r}, smiles={smiles!r})")
        else:
            code = p.pick(CCD)
            items.append(LigandInput(id=chain_id, ccd=[code]))
            lines.append(f"LigandInput(id={chain_id!r}, ccd=[{code!r}])")
    harness.note("chains", lines)
    return items, lines


def complex_(p, protein_only: bool = False):
    """A complex built the way a fold builds it, or ``None`` when the input is refused."""
    items, lines = chains(p, protein_only)
    with harness.rejects(strict=True) as r:
        features, infos = builder().prepare_input(StructurePredictionInput(sequences=items), seed=0)
    if not r.ok:
        return None
    atoms = features["atom_attention_mask"].shape[1]
    # Atoms spread over a box, with every chain in its own corner: a file keeps three
    # decimals, and readers tell residues apart by where their atoms are.
    scale = harness.setting("coordinate scale", p.pick([20.0, 5.0, 200.0]), 20.0)
    coords = torch.tensor(np.asarray(p.floats(atoms * 3, -scale, scale), dtype=np.float32).reshape(atoms, 3))
    coords = coords + 0.01 * torch.arange(atoms, dtype=torch.float32)[:, None]
    plddt = torch.tensor(np.asarray(p.floats(atoms, 0.0, 1.0), dtype=np.float32))
    harness.code(
        f"prediction_input = StructurePredictionInput(sequences=[{', '.join(lines)}])",
        "features, chain_infos = ESMFold2InputBuilder().prepare_input(prediction_input, seed=0)",
        f"coords = torch.tensor({np.round(coords.numpy(), 3).tolist()!r})",
        f"plddt = torch.tensor({np.round(plddt.numpy(), 3).tolist()!r})",
        "mc = build_molecular_complex_from_features(coords=coords, plddt=plddt, "
        "atom_mask=features['atom_attention_mask'][0], ref_element=features['ref_element'][0], "
        "ref_atom_name_chars=features['ref_atom_name_chars'][0], chain_infos=chain_infos, complex_id='pred')",
        imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        mc = build_molecular_complex_from_features(
            coords=coords, plddt=plddt, atom_mask=features["atom_attention_mask"][0],
            ref_element=features["ref_element"][0], ref_atom_name_chars=features["ref_atom_name_chars"][0],
            chain_infos=infos, complex_id="pred")
    if not r.ok:
        return None
    return mc, items, features, infos, coords


def chain_runs(values) -> list[int]:
    """Lengths of the runs of equal neighbours: the partition into chains, whatever the labels."""
    runs, last = [], object()
    for value in values:
        if value != last:
            runs.append(0)
            last = value
        runs[-1] += 1
    return runs


def building(p):
    """The complex has the atoms, residues and chains of the input."""
    drawn = complex_(p)
    if drawn is None:
        return
    mc, items, features, infos, coords = drawn
    mask = features["atom_attention_mask"][0].numpy()
    harness.check(len(mc.atom_positions) == int(mask.sum()),
                  "the complex has a different number of atoms from the input", check="built atom count",
                  expected=int(mask.sum()), got=len(mc.atom_positions), why=WHY)
    harness.check(esmgen.close(mc.atom_positions, coords.numpy()[mask], atol=1e-4),
                  "the complex holds different coordinates from the ones it was built from",
                  check="built coordinates", expected=coords.numpy()[mask], got=mc.atom_positions, why=WHY)
    harness.check(len(chain_runs(mc.chain_id.tolist())) == len(items),
                  "the complex has a different number of chains from the input", check="built chain count",
                  expected=len(items), got=len(chain_runs(mc.chain_id.tolist())), why=WHY)
    lengths = [len(item.sequence) for item in items if not isinstance(item, LigandInput)]
    polymer = [n for n, item in zip(chain_runs(mc.chain_id.tolist()), items)
               if not isinstance(item, LigandInput)]
    harness.check(polymer == lengths, "a chain of the complex has a different number of residues from its sequence",
                  check="built chain lengths", expected=lengths, got=polymer, why=WHY)
    names = [mc.metadata.chain_lookup[i] for i in dict.fromkeys(mc.chain_id.tolist())]
    harness.check(names == [item.id for item in items], "the chains of the complex are named or ordered differently",
                  check="built chain names", expected=[item.id for item in items], got=names, why=WHY)
    harness.check(bool(np.all((mc.plddt >= -1e-6) & (mc.plddt <= 1 + 1e-6))),
                  "the residue confidence is outside the range of the atom confidences it averages",
                  check="built plddt range", expected="0 <= pLDDT <= 1", got=mc.plddt, why=WHY)


def mmcif(p):
    """Writing mmCIF and reading it back returns the same complex."""
    drawn = complex_(p)
    if drawn is None:
        return
    mc = drawn[0]
    named = harness.setting("name_null_chains", p.bool(), False)
    harness.code(f"text = mc.to_mmcif(name_null_chains={named})", "back = MolecularComplex.from_mmcif(text)")
    with harness.rejects(strict=True) as r:
        text = mc.to_mmcif(name_null_chains=named)
        back = MolecularComplex.from_mmcif(text)
        again = back.to_mmcif(name_null_chains=named)
    if not r.ok:
        return
    harness.check(list(back.sequence) == list(mc.sequence), "the mmCIF round trip changes the residues",
                  check="mmcif residues", expected=list(mc.sequence), got=list(back.sequence), why=WHY)
    harness.check(len(back.atom_positions) == len(mc.atom_positions),
                  "the mmCIF round trip changes the number of atoms", check="mmcif atom count",
                  expected=len(mc.atom_positions), got=len(back.atom_positions), why=WHY)
    harness.check(esmgen.close(back.atom_positions, mc.atom_positions, rtol=0, atol=2e-3),
                  "the mmCIF round trip moves an atom", check="mmcif coordinates", expected=mc.atom_positions,
                  got=back.atom_positions, why=WHY)
    harness.check([str(e).upper() for e in back.atom_elements] == [str(e).upper() for e in mc.atom_elements],
                  "the mmCIF round trip changes an element", check="mmcif elements",
                  expected=list(mc.atom_elements), got=list(back.atom_elements), why=WHY)
    harness.check(chain_runs(back.chain_id.tolist()) == chain_runs(mc.chain_id.tolist()),
                  "the mmCIF round trip moves a residue to another chain", check="mmcif chains",
                  expected=chain_runs(mc.chain_id.tolist()), got=chain_runs(back.chain_id.tolist()), why=WHY)
    harness.check(np.array_equal(back.token_to_atoms, mc.token_to_atoms),
                  "the mmCIF round trip files an atom under another residue", check="mmcif atom table",
                  expected=mc.token_to_atoms, got=back.token_to_atoms, why=WHY)
    back2 = None
    with harness.rejects(strict=True) as r:
        back2 = MolecularComplex.from_mmcif(again)
    if r.ok:
        harness.check(list(back2.sequence) == list(back.sequence)
                      and esmgen.close(back2.atom_positions, back.atom_positions, rtol=0, atol=2e-3),
                      "writing and reading the complex a second time changes it", check="mmcif second round trip",
                      expected=list(back.sequence), got=list(back2.sequence), why=WHY)


def storage(p):
    """``to_blob`` then ``from_blob`` returns the same complex."""
    drawn = complex_(p)
    if drawn is None:
        return
    mc = drawn[0]
    before = (mc.atom_positions.copy(), mc.plddt.copy(), mc.token_to_atoms.copy(), mc.chain_id.copy())
    harness.code("back = MolecularComplex.from_blob(mc.to_blob())")
    with harness.rejects(strict=True) as r:
        blob = mc.to_blob()
        back = MolecularComplex.from_blob(blob if p.bool() else io.BytesIO(blob))
    if not r.ok:
        return
    harness.check(np.array_equal(mc.atom_positions, before[0]) and np.array_equal(mc.plddt, before[1])
                  and np.array_equal(mc.token_to_atoms, before[2]) and np.array_equal(mc.chain_id, before[3])
                  and isinstance(mc.atom_positions, np.ndarray),
                  "to_blob changes the complex it stores", check="blob leaves the complex alone", why=WHY)
    harness.check(list(back.sequence) == list(mc.sequence), "the stored complex has different residues",
                  check="blob residues", expected=list(mc.sequence), got=list(back.sequence), why=WHY)
    harness.check(np.array_equal(back.token_to_atoms, mc.token_to_atoms)
                  and np.array_equal(back.chain_id, mc.chain_id),
                  "the stored complex has a different atom table or chains", check="blob tables",
                  expected=mc.token_to_atoms, got=back.token_to_atoms, why=WHY)
    half = mc.atom_positions.astype(np.float16).astype(np.float32)
    harness.check(np.array_equal(back.atom_positions, half),
                  "the stored complex has different coordinates from the half precision ones that were stored",
                  check="blob coordinates", expected=half, got=back.atom_positions, why=WHY)
    harness.check(list(back.atom_elements) == list(mc.atom_elements)
                  and list(back.atom_names) == list(mc.atom_names),
                  "the stored complex has different elements or atom names", check="blob atoms",
                  expected=list(mc.atom_names), got=list(back.atom_names), why=WHY)
    harness.check(back.metadata.chain_lookup == mc.metadata.chain_lookup
                  and back.metadata.entity_lookup == mc.metadata.entity_lookup,
                  "the stored complex has different chain or entity names", check="blob metadata",
                  expected=mc.metadata.chain_lookup, got=back.metadata.chain_lookup, why=WHY)


def scores(p):
    """A complex against itself scores perfectly, also after a rigid motion."""
    import dataclasses

    drawn = complex_(p)
    if drawn is None:
        return
    mc = drawn[0]
    r_, t_ = esmgen.rotation(p)
    moved = dataclasses.replace(mc, atom_positions=esmgen.apply_rigid(mc.atom_positions, r_, t_))
    harness.code(f"rotation = np.array({np.round(r_, 6).tolist()!r})",
                 f"translation = np.array({np.round(t_, 4).tolist()!r})",
                 "moved = dataclasses.replace(mc, atom_positions=(mc.atom_positions @ rotation.T + translation)"
                 ".astype(np.float32))",
                 "print(mc.rmsd(mc), mc.lddt_ca(mc), moved.rmsd(mc), moved.lddt_ca(mc))",
                 imports=["import dataclasses"])
    with harness.rejects(strict=True) as r:
        same_rmsd = mc.rmsd(mc)
        same_lddt = mc.lddt_ca(mc)
    if not r.ok:
        return
    size = float(np.abs(mc.atom_positions).max()) if len(mc.atom_positions) else 1.0
    harness.check(np.isfinite(same_rmsd) and abs(same_rmsd) <= 1e-3 * max(1.0, size),
                  "the RMSD of a complex against itself is not 0", check="self rmsd", expected=0.0, got=same_rmsd,
                  why=WHY)
    if len(mc) > 1:
        harness.check(np.isfinite(same_lddt) and abs(same_lddt - 1.0) <= 1e-4,
                      "the LDDT of a complex against itself is not 1", check="self lddt", expected=1.0,
                      got=same_lddt, why=WHY)
    with harness.rejects(strict=True) as r:
        moved_rmsd = moved.rmsd(mc)
        moved_lddt = moved.lddt_ca(mc)
    if not r.ok:
        return
    if len(mc) >= 4:  # fewer points do not fix a rotation
        harness.check(abs(moved_rmsd) <= 2e-3 * max(1.0, size) + 1e-3,
                      "a rigid motion changes the RMSD of a complex against itself", check="rigid rmsd",
                      expected=0.0, got=moved_rmsd, why=WHY)
    if len(mc) > 1:
        harness.check(abs(moved_lddt - same_lddt) <= 1e-3, "a rigid motion changes the LDDT", check="rigid lddt",
                      expected=same_lddt, got=moved_lddt, why=WHY)


def indexing(p):
    """Indexing returns each residue with its own atoms, and the residues cover every atom once."""
    drawn = complex_(p)
    if drawn is None:
        return
    mc = drawn[0]
    harness.code("molecules = [mc[i] for i in range(len(mc))]")
    with harness.rejects(strict=True) as r:
        molecules = [mc[i] for i in range(len(mc))]
    if not r.ok:
        return
    total = sum(len(m.atom_positions) for m in molecules)
    harness.check(total == len(mc.atom_positions), "the residues of the complex do not cover every atom exactly once",
                  check="residues cover the atoms", expected=len(mc.atom_positions), got=total, why=WHY)
    starts = mc.token_to_atoms[:, 0].tolist()
    ends = mc.token_to_atoms[:, 1].tolist()
    harness.check(starts[:1] == [0] and starts[1:] == ends[:-1] and ends[-1:] == [len(mc.atom_positions)],
                  "the atom table of the complex has a gap or an overlap", check="atom table is contiguous",
                  expected="each residue starts where the one before it ends", got=mc.token_to_atoms, why=WHY)
    for i, molecule in enumerate(molecules):
        harness.check(molecule.token == mc.sequence[i] and molecule.token_idx == i
                      and np.array_equal(molecule.atom_positions, mc.atom_positions[starts[i]:ends[i]]),
                      "indexing the complex returns another residue", check="complex indexing",
                      expected=mc.sequence[i], got=molecule.token, why=WHY)
    for bad in (len(mc), -1):
        try:
            mc[bad]
        except IndexError:
            continue
        harness.check(False, "indexing the complex past its end returns a residue", check="complex index bounds",
                      expected="IndexError", got=bad, why=WHY)


def proteins(p):
    """A protein-only complex survives the conversion to a protein complex and back."""
    drawn = complex_(p, protein_only=True)
    if drawn is None:
        return
    mc, items = drawn[0], drawn[1]
    harness.code("pc = mc.to_protein_complex()", "back = MolecularComplex.from_protein_complex(pc)")
    with harness.rejects(strict=True) as r:
        pc = mc.to_protein_complex()
        back = MolecularComplex.from_protein_complex(pc)
    if not r.ok:
        return
    sequences = [item.sequence for item in items]
    got = pc.sequence.split("|")
    harness.check(got == sequences, "to_protein_complex changes the sequences of the chains",
                  check="protein complex sequences", expected=sequences, got=got, why=WHY)
    harness.check(pc.num_chains == len(items), "to_protein_complex changes the number of chains",
                  check="protein complex chains", expected=len(items), got=pc.num_chains, why=WHY)
    residues = sum(len(s) for s in sequences)
    kept = [t for t in back.sequence if t not in ("|",)]
    harness.check(len(kept) >= residues, "from_protein_complex drops residues", check="molecular residues",
                  expected=residues, got=len(kept), why=WHY)


def wrapper(p):
    """``MmcifWrapper`` reads the written mmCIF and finds the same chains and sequences."""
    drawn = complex_(p, protein_only=p.bool())
    if drawn is None:
        return
    mc, items = drawn[0], drawn[1]
    harness.code("parsed = MmcifWrapper.read(io.StringIO(mc.to_mmcif()))",
                 imports=["import io", "from esm.utils.structure.mmcif_parsing import MmcifWrapper"])
    with harness.rejects(strict=True) as r:
        text = mc.to_mmcif()
    if not r.ok:
        return
    with harness.rejects() as r:  # the wrapper refuses files with no protein, among others
        parsed = MmcifWrapper.read(io.StringIO(text))
        ligands = parsed.non_polymer_coords
    if not r.ok:
        return
    harness.check(len(parsed.structure) == len(mc.atom_positions),
                  "MmcifWrapper reads a different number of atoms from the ones written",
                  check="wrapper atom count", expected=len(mc.atom_positions), got=len(parsed.structure), why=WHY)
    polymers = {item.id: item.sequence for item in items if isinstance(item, ProteinInput)}
    for chain_id, sequence in parsed.chain_to_seqres.items():
        if chain_id in polymers and set(polymers[chain_id]) <= set(esmgen.AMINO_ACIDS):
            harness.check(sequence == polymers[chain_id], "MmcifWrapper reads a different sequence for a chain",
                          check="wrapper sequence", expected=polymers[chain_id], got=sequence, why=WHY)
    harness.profile("ligands", [len(ligands)])


# Words of an mmCIF file that a damaged file can lose, repeat or swap.
WORDS = ["ATOM", "HETATM", "loop_", "_atom_site.", "label_asym_id", "auth_asym_id", "label_seq_id", "?", ".",
         "1", "0", "-1", "A", "B", "ALA", "GLY", "HOH", "N", "CA", "C", "O", "\n", " ", "#", "data_", "'", '"',
         "_entity.", "_entity_poly.", "_struct_asym.", "polymer", "non-polymer", "label_alt_id", "pdbx_PDB_model_num"]


def damaged(p):
    """A damaged mmCIF text is refused, or read into a complex that survives a round trip."""
    drawn = complex_(p)
    if drawn is None:
        return
    mc = drawn[0]
    with harness.rejects(strict=True) as r:
        text = mc.to_mmcif()
    if not r.ok:
        return
    lines = text.split("\n")
    for _ in range(p.int(1, 4)):
        action = p.int(0, 4)
        at = p.int(1, max(1, len(lines) - 1))  # the first line names the data block
        if action == 0 and lines:
            del lines[at]
        elif action == 1 and lines:
            lines.insert(at, lines[p.int(0, len(lines) - 1)])
        elif action == 2 and lines:
            words = lines[at].split(" ")
            words[p.int(0, len(words) - 1)] = p.pick(WORDS)
            lines[at] = " ".join(words)
        elif action == 3 and lines:
            other = p.int(0, len(lines) - 1)
            lines[at], lines[other] = lines[other], lines[at]
        else:
            lines.insert(at, p.text(24))
    broken = "\n".join(lines)
    harness.attach("damaged.cif", broken)
    harness.code("mc = MolecularComplex.from_mmcif(open('damaged.cif').read())",
                 "back = MolecularComplex.from_mmcif(mc.to_mmcif())", imports=IMPORTS)
    with harness.rejects() as r:  # an error on a damaged file is the right answer
        read = MolecularComplex.from_mmcif(broken)
    if not r.ok:
        return
    harness.feature("damaged", "accepted")
    with harness.rejects() as r:
        MmcifWrapper.read(io.StringIO(broken))
    with harness.rejects(strict=True) as r:
        back = MolecularComplex.from_mmcif(read.to_mmcif())
    if not r.ok:
        return
    plain = all(re.fullmatch(r"[A-Z0-9]{1,5}", str(name)) for name in read.sequence)
    if not plain:
        return  # the damage made up a residue name that no file holds
    harness.check(len(back.atom_positions) == len(read.atom_positions) and list(back.sequence) == list(read.sequence),
                  "a complex read from an accepted file changes when it is written and read again",
                  check="accepted file round trip", expected=list(read.sequence), got=list(back.sequence), why=WHY)


def atom_arrays(p):
    """A complex read back from the atoms of its own file, and the docking score against itself."""
    import logging

    import biotite.structure.io.pdbx as pdbx

    protein_only = p.bool()
    drawn = complex_(p, protein_only)
    if drawn is None:
        return
    mc = drawn[0]
    harness.code("import biotite.structure.io.pdbx as pdbx",
                 "atoms = pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(mc.to_mmcif())), model=1, extra_fields=['b_factor'], use_author_fields=False)",
                 "back = MolecularComplex.from_atomarray(atoms)")
    with harness.rejects(strict=True) as r:
        text = mc.to_mmcif()
    if not r.ok:
        return
    atoms = pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(text)), model=1, extra_fields=["b_factor"], use_author_fields=False)
    with harness.rejects(strict=True) as r:
        back = MolecularComplex.from_atomarray(atoms, id="back")
    if not r.ok:
        return
    harness.check(list(back.sequence) == list(mc.sequence), "from_atomarray groups the atoms of a file into other residues than the complex has", check="atom array residues",
                  expected=list(mc.sequence), got=list(back.sequence), why=WHY)
    harness.check(len(back.atom_positions) == len(mc.atom_positions) and np.allclose(back.atom_positions, mc.atom_positions, atol=2e-3),
                  "from_atomarray loses atoms or moves them", check="atom array positions", expected=len(mc.atom_positions), got=len(back.atom_positions), why=WHY)
    if list(back.sequence) == list(mc.sequence):
        harness.check(chain_runs(back.chain_id) == chain_runs(mc.chain_id), "from_atomarray splits the residues into other chains", check="atom array chains",
                      expected=chain_runs(mc.chain_id), got=chain_runs(back.chain_id), why=WHY)
        harness.check(np.array_equal(back.token_to_atoms, mc.token_to_atoms), "from_atomarray gives residues other atom ranges", check="atom array atom ranges",
                      expected=mc.token_to_atoms.tolist()[:8], got=back.token_to_atoms.tolist()[:8], why=WHY)
        harness.check(np.allclose(back.plddt, mc.plddt, atol=2e-3), "The confidence of a residue changes when the complex is rebuilt from its atoms", check="atom array confidence",
                      expected=np.round(mc.plddt, 3).tolist()[:8], got=np.round(back.plddt, 3).tolist()[:8], why=WHY)
    if list(back.atom_elements) and len(back.atom_elements) == len(mc.atom_elements):
        harness.check([str(e).upper() for e in back.atom_elements] == [str(e).upper() for e in mc.atom_elements], "from_atomarray changes the element of an atom", check="atom array elements",
                      expected=list(mc.atom_elements)[:8], got=list(back.atom_elements)[:8], why=WHY)
    if not protein_only:
        return
    chains_ = len(chain_runs(mc.chain_id))
    harness.code("print(mc.dockq(mc))")
    logging.disable(logging.WARNING)  # DockQ reports near-equal chains on the root logger
    try:
        with harness.rejects(RuntimeError, ValueError) as r:
            result = mc.dockq(mc)
    finally:
        logging.disable(logging.NOTSET)
    if chains_ < 2 or not r.ok:
        return
    total = result["total_dockq"] if isinstance(result, dict) else result.total_dockq
    harness.check(np.isfinite(total) and 0.0 <= total <= 1.0 + 1e-6, "The docking score of a complex against itself is outside 0 to 1", check="molecular docking score range", expected="0 to 1",
                  got=total, why=WHY)


def outputs(p):
    """The experimental model turns its output into the same complex as the release model."""
    from esm.models.esmfold2.experimental import EsmFold2ExperimentalModel

    drawn = complex_(p)
    if drawn is None:
        return
    mc, _, features, infos, coords = drawn
    tokens = int(features["atom_to_token"].max()) + 1 if features["atom_to_token"].numel() else 0
    confidence = torch.tensor(np.asarray(p.floats(max(tokens, 1), 0.0, 1.0), dtype=np.float32))[None]
    samples = p.bool()
    output = {"sample_atom_coords": coords[None, None] if samples else coords[None], "plddt": confidence}
    harness.note("output", dict(sample_axis=samples, tokens=tokens))
    harness.code("from esm.models.esmfold2.experimental import EsmFold2ExperimentalModel",
                 "other = EsmFold2ExperimentalModel._output_to_molecular_complex({'sample_atom_coords': coords[None], 'plddt': confidence}, features, chain_infos)")
    with harness.rejects(strict=True) as r:
        other = EsmFold2ExperimentalModel._output_to_molecular_complex(output, features, infos)
    if not r.ok:
        return
    why = "Both models describe the same atoms. A complex with other residues, atoms or chains is a wrong structure file."
    ligands = any(chain.mol_type == 3 for chain in infos)  # the experimental model lists a ligand atom by atom, the release model as one residue
    if not ligands:
        harness.check(list(other.sequence) == list(mc.sequence), "The experimental model names other residues than the release model for the same input", check="output residues",
                      expected=list(mc.sequence), got=list(other.sequence), why=why)
    harness.check(other.atom_positions.shape == mc.atom_positions.shape and np.allclose(other.atom_positions, mc.atom_positions, atol=1e-4),
                  "The experimental model places other atoms than the release model for the same coordinates", check="output positions", expected=mc.atom_positions.shape,
                  got=other.atom_positions.shape, why=why)
    if other.atom_positions.shape != mc.atom_positions.shape:
        return
    if not ligands:
        harness.check(np.array_equal(other.token_to_atoms, mc.token_to_atoms) and np.array_equal(other.chain_id, mc.chain_id), "The experimental model gives residues other atoms or chains",
                      check="output atom ranges and chains", expected=mc.token_to_atoms.tolist()[:8], got=other.token_to_atoms.tolist()[:8], why=why)
    harness.check(chain_runs(other.chain_id[np.repeat(np.arange(len(other.chain_id)), np.diff(other.token_to_atoms, axis=1)[:, 0])])
                  == chain_runs(mc.chain_id[np.repeat(np.arange(len(mc.chain_id)), np.diff(mc.token_to_atoms, axis=1)[:, 0])]),
                  "The experimental model splits the atoms into other chains than the release model", check="output atoms per chain", why=why)
    harness.check([str(e).upper() for e in other.atom_elements] == [str(e).upper() for e in mc.atom_elements] and list(other.atom_names) == list(mc.atom_names),
                  "The experimental model gives atoms other elements or names", check="output elements and names", expected=list(mc.atom_names)[:8], got=list(other.atom_names)[:8], why=why)
    harness.check(len(other.plddt) == len(other.sequence) and np.allclose(other.plddt, confidence[0, : len(other.plddt)].numpy(), atol=1e-6),
                  "The confidence of a residue is not the value that the model gave for its token", check="output confidence",
                  expected=np.round(confidence[0].numpy(), 3).tolist()[:8], got=np.round(other.plddt, 3).tolist()[:8], why=why)
    with harness.rejects(strict=True) as r:
        text = other.to_mmcif()
        back = MolecularComplex.from_mmcif(text)
    if r.ok:
        harness.check(list(back.sequence) == list(other.sequence), "The complex of the experimental model does not survive a file round trip", check="output file round trip",
                      expected=list(other.sequence), got=list(back.sequence), why=why)


def records(p):
    """build_molecular_complex turns record tables of chains, residues and atoms into the same complex."""
    import types

    drawn = complex_(p)
    if drawn is None:
        return
    mc = drawn[0]
    spans = mc.token_to_atoms
    if len(mc.sequence) == 0 or len(mc.atom_names) == 0 or any(str(e).upper() not in ELEMENT_TO_ATOMIC_NUM and str(e) not in ELEMENT_TO_ATOMIC_NUM for e in mc.atom_elements):
        return
    atoms = np.zeros(len(mc.atom_names), dtype=[("is_present", bool), ("element", np.int64), ("name", np.int64, (4,))])
    for i, (name, element) in enumerate(zip(mc.atom_names, mc.atom_elements)):
        atoms["is_present"][i] = True
        atoms["element"][i] = ELEMENT_TO_ATOMIC_NUM.get(str(element), ELEMENT_TO_ATOMIC_NUM.get(str(element).upper()))
        atoms["name"][i] = [ord(c) - 32 for c in str(name)[:4]] + [0] * (4 - len(str(name)[:4]))
    residues = np.zeros(len(mc.sequence), dtype=[("name", "U8"), ("atom_idx", np.int64), ("atom_num", np.int64)])
    for i, name in enumerate(mc.sequence):
        residues[i] = (str(name), int(spans[i][0]), int(spans[i][1] - spans[i][0]))
    runs, start = [], 0
    for i in range(1, len(mc.chain_id) + 1):
        if i == len(mc.chain_id) or mc.chain_id[i] != mc.chain_id[start]:
            runs.append((int(mc.chain_id[start]), start, i - start))
            start = i
    hetero = {int(mc.chain_id[i]): bool(mc.atom_hetero[spans[i][0]]) for i in range(len(mc.sequence)) if spans[i][1] > spans[i][0]}
    chains_table = np.zeros(len(runs), dtype=[("asym_id", np.int64), ("name", "U4"), ("mol_type", np.int64), ("entity_id", np.int64), ("res_idx", np.int64), ("res_num", np.int64)])
    for i, (asym, first, count) in enumerate(runs):
        chains_table[i] = (asym, mc.metadata.chain_lookup[asym], 3 if hetero.get(asym) else 0, i, first, count)
    structure = types.SimpleNamespace(chains=chains_table, residues=residues, atoms=atoms)
    coords = torch.tensor(mc.atom_positions)
    plddt = torch.tensor(np.asarray(mc.plddt, dtype=np.float32))
    harness.note("record tables", dict(chains=len(chains_table), residues=len(residues), atoms=len(atoms)))
    harness.code("from esm.models.esmfold2.output import build_molecular_complex",
                 "# structure: an object with the record tables .chains, .residues and .atoms of the complex above",
                 "other = build_molecular_complex(structure, torch.tensor(mc.atom_positions), torch.tensor(mc.plddt), 'pred')")
    with harness.rejects(strict=True) as r:
        other = build_molecular_complex(structure, coords, plddt, "pred")
    if not r.ok:
        return
    why = "Both builders describe the same atoms. A complex with other residues, atoms or chains is a wrong structure file."
    harness.check(list(other.sequence) == [str(x) for x in mc.sequence] and np.array_equal(other.chain_id, mc.chain_id) and np.array_equal(other.token_to_atoms, mc.token_to_atoms),
                  "build_molecular_complex gives other residues, chains or atom ranges than its record tables", check="records residues",
                  expected=[str(x) for x in mc.sequence][:8], got=list(other.sequence)[:8], why=why)
    harness.check(other.atom_positions.shape == mc.atom_positions.shape and np.allclose(other.atom_positions, mc.atom_positions, atol=1e-5),
                  "build_molecular_complex places an atom at the coordinates of another atom", check="records positions", expected=mc.atom_positions.shape,
                  got=other.atom_positions.shape, why=why)
    harness.check([str(e).upper() for e in other.atom_elements] == [str(e).upper() for e in mc.atom_elements] and [str(n) for n in other.atom_names] == [str(n) for n in mc.atom_names],
                  "build_molecular_complex gives atoms other elements or names than its record tables", check="records elements and names",
                  expected=[str(n) for n in mc.atom_names][:8], got=[str(n) for n in other.atom_names][:8], why=why)
    harness.check(np.allclose(other.plddt, mc.plddt, atol=1e-6) and np.array_equal(other.atom_hetero, mc.atom_hetero) and other.metadata.chain_lookup == mc.metadata.chain_lookup,
                  "build_molecular_complex gives other confidences, ligand flags or chain names than its record tables", check="records confidence and chains",
                  expected=mc.metadata.chain_lookup, got=other.metadata.chain_lookup, why=why)


def unnamed(p):
    """A complex without atom names, elements or hetero flags still writes every atom at its place"""
    drawn = complex_(p)
    if drawn is None:
        return
    import dataclasses

    mc = drawn[0]
    left_out = [k for k in ("atom_names", "atom_elements", "atom_hetero") if p.bool()] or ["atom_names"]
    harness.note("left out", left_out)
    bare = dataclasses.replace(mc, **{k: None for k in left_out})
    harness.code(f"import dataclasses\nbare = dataclasses.replace(mc, **{{k: None for k in {left_out!r}}})", "back = MolecularComplex.from_mmcif(bare.to_mmcif())")
    with harness.rejects(strict=True) as r:
        text = bare.to_mmcif()
        back = MolecularComplex.from_mmcif(text)
    if not r.ok:
        return
    harness.check(list(back.sequence) == list(mc.sequence), "A complex without atom names is written with other residues", check="unnamed: residues", expected=list(mc.sequence), got=list(back.sequence), why=WHY)
    want, got = np.sort(mc.atom_positions, axis=0), np.sort(back.atom_positions, axis=0)
    harness.check(want.shape == got.shape and esmgen.close(got, want, rtol=0, atol=2e-3), "A complex without atom names is written with other atoms", check="unnamed: atoms", expected=want, got=got, why=WHY)


FUNCTIONS = [building, mmcif, storage, scores, indexing, proteins, wrapper, damaged, atom_arrays, outputs, records, unnamed]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    fn(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=60)
