#!/usr/bin/env python3
"""Fuzz how ESM reads protein chains and assemblies from an mmCIF file that the harness writes.

The other targets read mmCIF text that ESM wrote itself. A file from the Protein Data Bank has more:
a sequence that is longer than the residues with coordinates, author numbering, entities that several
chains share, ligands, and assemblies that are built with symmetry operations. This harness writes
such a file from drawn values, so it knows what every reader must return. The last byte of the input
picks the mode:

1. ``chain``: ``ProteinChain.from_mmcif`` by chain, by entity and by default. Checks: the full
   sequence; the coordinates of every written atom, in the right residue and atom slot; no atoms for
   residues without coordinates; author residue numbers; the entity; the header fields.
2. ``chains``: ``chain_iterable_from_mmcif`` returns every protein chain once, in file order, and each
   equals the chain that ``from_mmcif`` returns.
3. ``predicted``: with ``is_predicted`` the confidence of a residue is the B-factor of its CA atom
   divided by 100.
4. ``assembly``: ``ProteinComplex.from_mmcif`` with symmetry operations: the number of chains, and the
   coordinates of each copy against the rotation and translation applied directly; an unknown
   assembly is refused.
5. ``ligands``: ``find_nonpolymer_contacts`` lists the residues within 5 Å of a ligand.
"""

import io

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import esm.sdk.api  # noqa: F401 - first, to avoid the import cycle with esm.utils.decoding
    from esm.utils import residue_constants
    from esm.utils.structure.mmcif_parsing import MmcifWrapper
    from esm.utils.structure.protein_chain import ProteinChain
    from esm.utils.structure.protein_complex import ProteinComplex

MODES = ["chain", "chains", "predicted", "assembly", "ligands"]
WHY = "Structures from the Protein Data Bank are the training and evaluation data of the models. A residue or an atom that is read into the wrong place corrupts them silently."
THREE = residue_constants.restype_1to3
LETTERS = "ACDEFGHIKLMNPQRSTVWY"
BACKBONE = ["N", "CA", "C", "O"]


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def draw(p, ligand=False):
    """A small structure: chains with a sequence, the residues that have coordinates, and their atoms."""
    rng = np.random.default_rng(p.int(0, 255))
    count = p.int(1, 3)
    shared = count > 1 and p.bool()  # the first two chains are copies of one entity
    auth_names = p.pick([["A", "B", "C"], ["H", "L", "X"], ["B", "A", "C"]])
    chains, entities = [], []
    for i in range(count):
        if shared and i == 1:
            sequence, entity = chains[0]["sequence"], chains[0]["entity"]
        else:
            sequence = "".join(p.pick(LETTERS) for _ in range(p.int(2, 7)))
            entities.append(sequence)
            entity = len(entities)
        first = p.pick([1, 1, 5, 101, -2])
        observed = [p.int(0, 5) != 0 for _ in sequence]
        if not any(observed):
            observed[0] = True
        atoms = {}
        for k, letter in enumerate(sequence):
            if not observed[k]:
                continue
            names = BACKBONE + ([] if letter == "G" else ["CB"])
            if p.int(0, 7) == 0:
                names = names[:2]  # a residue with only N and CA
            center = np.array([4.0 * k, 12.0 * i, 0.0])
            atoms[k] = {name: np.round(center + rng.uniform(-1.5, 1.5, 3), 3) for name in names}
        b_factors = {k: float(p.int(0, 100)) for k in atoms}
        chains.append(dict(label="ABC"[i], auth=auth_names[i], entity=entity, sequence=sequence, first=first, atoms=atoms, b=b_factors))
    ligands = []
    if ligand:
        for i in range(p.int(1, 2)):
            near = p.bool()
            chain = chains[p.int(0, count - 1)]
            k = sorted(chain["atoms"])[0]
            position = chain["atoms"][k]["CA"] + (np.array([0.0, 0.0, 2.5]) if near else np.array([0.0, 0.0, 60.0 + 20 * i]))
            own = p.bool()  # the ligand has its own author chain name, or the name of its protein chain
            ligands.append(dict(label="DE"[i], auth="DE"[i] if own else chain["auth"], comp=["ZN", "MG"][i], position=np.round(position, 3), near=near, entity=len(entities) + 1 + i))
    return dict(chains=chains, entities=entities, ligands=ligands)


def write(structure, operations=None, assemblies=None, header=True, b_as_confidence=False):
    """The mmCIF text of a structure."""
    chains, ligands = structure["chains"], structure["ligands"]
    lines = ["data_TEST", "_entry.id TEST"]
    if header:
        lines += ["_pdbx_database_status.recvd_initial_deposition_date 2020-01-02", "_refine.ls_d_res_high 1.80", "_exptl.method 'X-ray diffraction'"]
    lines += ["loop_", "_entity.id", "_entity.type"]
    lines += [f"{i + 1} polymer" for i in range(len(structure["entities"]))] + [f"{ligand['entity']} non-polymer" for ligand in ligands]
    lines += ["loop_", "_entity_poly.entity_id", "_entity_poly.pdbx_strand_id", "_entity_poly.pdbx_seq_one_letter_code_can"]
    for i, sequence in enumerate(structure["entities"]):
        strands = ",".join(c["auth"] for c in chains if c["entity"] == i + 1)
        lines.append(f"{i + 1} {strands} {sequence}")
    lines += ["loop_", "_struct_asym.id", "_struct_asym.entity_id"]
    lines += [f"{c['label']} {c['entity']}" for c in chains] + [f"{ligand['label']} {ligand['entity']}" for ligand in ligands]
    if ligands:
        lines += ["loop_", "_pdbx_entity_nonpoly.entity_id", "_pdbx_entity_nonpoly.name", "_pdbx_entity_nonpoly.comp_id"]
        lines += [f"{ligand['entity']} 'metal ion' {ligand['comp']}" for ligand in ligands]
    lines += ["loop_"] + [f"_pdbx_poly_seq_scheme.{name}" for name in ("asym_id", "entity_id", "seq_id", "mon_id", "auth_seq_num", "pdb_strand_id", "pdb_ins_code", "hetero")]
    for c in chains:
        for k, letter in enumerate(c["sequence"]):
            number = c["first"] + k if k in c["atoms"] else "?"
            lines.append(f"{c['label']} {c['entity']} {k + 1} {THREE[letter]} {number} {c['auth']} . n")
    if operations is not None:
        lines += ["loop_", "_pdbx_struct_assembly_gen.assembly_id", "_pdbx_struct_assembly_gen.oper_expression", "_pdbx_struct_assembly_gen.asym_id_list"]
        lines += [f"{name} {expression} {','.join(asyms)}" for name, expression, asyms in assemblies]
        lines += ["loop_", "_pdbx_struct_oper_list.id", "_pdbx_struct_oper_list.type"]
        lines += [f"_pdbx_struct_oper_list.matrix[{i}][{j}]" for i in (1, 2, 3) for j in (1, 2, 3)] + [f"_pdbx_struct_oper_list.vector[{i}]" for i in (1, 2, 3)]
        for name, (rotation, shift) in operations.items():
            lines.append(f"{name} 'point symmetry operation' " + " ".join(f"{v:.5f}" for v in rotation.reshape(-1)) + " " + " ".join(f"{v:.3f}" for v in shift))
    columns = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code",
               "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num"]
    lines += ["loop_"] + [f"_atom_site.{name}" for name in columns]
    serial = 0
    for c in chains:
        for k in sorted(c["atoms"]):
            for name, xyz in c["atoms"][k].items():
                serial += 1
                lines.append(f"ATOM {serial} {name[0]} {name} . {THREE[c['sequence'][k]]} {c['label']} {c['entity']} {k + 1} ? {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 "
                             f"{c['b'][k]:.2f} {c['first'] + k} {c['auth']} 1")
    for ligand in ligands:
        serial += 1
        xyz = ligand["position"]
        lines.append(f"HETATM {serial} {ligand['comp']} {ligand['comp']} . {ligand['comp']} {ligand['label']} {ligand['entity']} . ? {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 "
                     f"10.00 {900 + serial} {ligand['auth']} 1")
    return "\n".join(lines) + "\n#\n"


def describe(structure):
    harness.note("chains", [dict(label=c["label"], author_name=c["auth"], entity=c["entity"], sequence=c["sequence"], first_number=c["first"],
                                 residues_with_atoms=sorted(c["atoms"])) for c in structure["chains"]])


def wrong_atoms(chain, c, moved=None):
    """A text for the first difference between a chain that was read and the chain that was written, or None."""
    if chain.sequence != c["sequence"]:
        return f"sequence {chain.sequence!r}, written {c['sequence']!r}"
    for k in range(len(c["sequence"])):
        want_number = c["first"] + k if k in c["atoms"] else -1
        if int(chain.residue_index[k]) != want_number:
            return f"residue {k} has number {int(chain.residue_index[k])}, written {want_number}"
        for name, slot in residue_constants.atom_order.items():
            written = c["atoms"].get(k, {}).get(name)
            present = bool(chain.atom37_mask[k, slot])
            if present != (written is not None):
                return f"residue {k} atom {name}: present is {present}, written is {written is not None}"
            if written is not None:
                target = written if moved is None else moved(written)
                if not np.allclose(chain.atom37_positions[k, slot], target, atol=2e-3):
                    return f"residue {k} atom {name} at {chain.atom37_positions[k, slot].tolist()}, expected {np.round(target, 3).tolist()}"
    return None


def mode_chain(p):
    structure = draw(p)
    header = p.int(0, 3) != 0
    text = write(structure, header=header)
    describe(structure)
    harness.attach("input.cif", text)
    chains = structure["chains"]
    how = p.pick(["chain", "chain", "entity", "default", "unknown entity", "wrapper"])
    harness.feature("chain", how)
    harness.note("selection", how)
    if how == "unknown entity":
        with harness.rejects(ValueError) as r:
            ProteinChain.from_mmcif(io.StringIO(text), entity_id=9)
        check(not r.ok, "from_mmcif returns a chain for an entity that the file does not have", "chain: unknown entity is refused", "ValueError", "a chain")
        return
    if how == "wrapper":
        with harness.rejects(strict=True) as r:
            parsed = MmcifWrapper.read(io.StringIO(text), id="mine")
        if r.ok:
            want = ("X-RAY DIFFRACTION", 1.8, "2020-01-02") if header else ("UNKNOWN", None, None)
            date = parsed.header.release_date.strftime("%Y-%m-%d") if parsed.header.release_date else None
            got = (parsed.header.structure_method, parsed.header.resolution, date)
            check(got == want, "The header of the mmCIF file is read with other values than the file holds", "chain: header", want, got)
            want = {c["auth"]: c["sequence"] for c in chains}
            check(parsed.chain_to_seqres == want and parsed.id == "mine", "The sequences per chain differ from the file", "chain: sequences per chain", want, parsed.chain_to_seqres)
            want = {i + 1: [c["auth"] for c in chains if c["entity"] == i + 1] for i in range(len(structure["entities"]))}
            check(parsed.entities == want, "The chains per entity differ from the file", "chain: chains per entity", want, parsed.entities)
        return
    if how == "chain":
        c = chains[p.int(0, len(chains) - 1)]
        arguments = dict(chain_id=c["auth"])
    elif how == "entity":
        entity = p.int(1, len(structure["entities"]))
        members = [c for c in chains if c["entity"] == entity]
        c = max(members, key=lambda x: len(x["atoms"]))  # the chain of the entity with the most residues that have coordinates
        arguments = dict(entity_id=entity)
    else:
        members = [c for c in chains if c["entity"] == 1]
        c = max(members, key=lambda x: len(x["atoms"]))
        arguments = {}
    harness.note("arguments", arguments)
    with harness.rejects(strict=True) as r:
        chain = ProteinChain.from_mmcif(io.StringIO(text), **arguments)
    if not r.ok:
        return
    tie = how != "chain" and sum(len(x["atoms"]) == len(c["atoms"]) for x in members) > 1
    if tie:
        c = next(x for x in members if x["auth"] == chain.chain_id)
    check(chain.chain_id == c["auth"] and chain.entity_id == c["entity"], "from_mmcif returns another chain or entity than the one asked for", "chain: chain and entity",
          (c["auth"], c["entity"]), (chain.chain_id, chain.entity_id))
    problem = wrong_atoms(chain, c)
    check(problem is None, "A chain that is read from mmCIF differs from the file", "chain: residues and atoms", None, problem)
    check(np.all(chain.confidence == 1.0), "A chain from an experiment has a confidence other than 1", "chain: confidence of experiments", 1.0, chain.confidence.tolist())


def mode_chains(p):
    structure = draw(p, ligand=p.bool())
    text = write(structure)
    describe(structure)
    harness.attach("input.cif", text)
    with harness.rejects(strict=True) as r:
        found = list(ProteinChain.chain_iterable_from_mmcif(io.StringIO(text), id="TEST"))
    if not r.ok:
        return
    want = [c["auth"] for c in structure["chains"]]
    check([chain.chain_id for chain in found] == want, "chain_iterable_from_mmcif does not return every protein chain once, in file order", "chains: every chain once", want,
          [chain.chain_id for chain in found])
    for chain, c in zip(found, structure["chains"]):
        problem = wrong_atoms(chain, c)
        check(problem is None and chain.entity_id == c["entity"], "A chain from chain_iterable_from_mmcif differs from the file", "chains: residues and atoms", None, problem)
        alone = ProteinChain.from_mmcif(io.StringIO(text), chain_id=c["auth"], id="TEST")
        same = alone.sequence == chain.sequence and np.array_equal(alone.atom37_mask, chain.atom37_mask) and np.allclose(alone.atom37_positions, chain.atom37_positions, equal_nan=True)
        check(same, "chain_iterable_from_mmcif and from_mmcif return different chains for one chain name", "chains: same as from_mmcif", None, c["auth"])


def mode_predicted(p):
    structure = draw(p)
    text = write(structure)
    describe(structure)
    harness.attach("input.cif", text)
    c = structure["chains"][p.int(0, len(structure["chains"]) - 1)]
    with harness.rejects(ValueError) as r:  # an error from inside Biotite is a finding here: the file is valid
        chain = ProteinChain.from_mmcif(io.StringIO(text), chain_id=c["auth"], is_predicted=True)
    if not r.ok:
        return
    want = [c["b"][k] / 100 if k in c["atoms"] else 1.0 for k in range(len(c["sequence"]))]
    check(np.allclose(chain.confidence, want, atol=1e-6), "The confidence of a predicted chain differs from the B-factors of its CA atoms divided by 100", "predicted: confidence", want,
          chain.confidence.tolist(), "The confidence filters predicted structures. A wrong value keeps bad predictions or drops good ones.")


def rotation(p):
    kind = p.pick(["identity", "z half turn", "x half turn", "z quarter turn"])
    if kind == "identity":
        return np.eye(3)
    if kind == "z half turn":
        return np.diag([-1.0, -1.0, 1.0])
    if kind == "x half turn":
        return np.diag([1.0, -1.0, -1.0])
    return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def mode_assembly(p):
    structure = draw(p)
    chains = structure["chains"]
    operations = {str(i + 1): (rotation(p), np.array([float(p.int(-20, 20)), float(p.int(-20, 20)), float(p.int(0, 30))])) for i in range(3)}
    expression, steps = p.pick([("1", [("1",)]), ("2", [("2",)]), ("1,2", [("1",), ("2",)]), ("(1-3)", [("1",), ("2",), ("3",)]), ("(1,2)(3)", [("3", "1"), ("3", "2")]),
                                ("(3)(1-2)", [("1", "3"), ("2", "3")])])
    members = [c for c in chains if p.int(0, 3) != 0] or chains[:1]
    assemblies = [("1", expression, [c["label"] for c in members])]
    if p.bool():
        assemblies.append(("2", "1", [chains[0]["label"]]))
    wanted = p.pick([None, None, "1", "2", "7"])
    text = write(structure, operations, assemblies)
    describe(structure)
    harness.note("assembly", dict(expression=expression, chains=[c["label"] for c in members], asked=wanted, assemblies=len(assemblies),
                                  operations={k: (r.tolist(), s.tolist()) for k, (r, s) in operations.items()}))
    harness.attach("input.cif", text)
    known = wanted is None or wanted in [a[0] for a in assemblies]
    with harness.rejects(KeyError) as r:
        found = ProteinComplex.from_mmcif(io.StringIO(text), assembly_id=wanted)
    check(r.ok == known, "from_mmcif builds an assembly that the file does not define, or refuses one that it defines", "assembly: unknown assembly is refused", known, r.ok)
    if not r.ok:
        return
    if wanted == "2":
        members, steps = [chains[0]], [("1",)]
    copies = list(found.chain_iter())
    check(len(copies) == len(members) * len(steps), "An assembly has another number of chains than chains times operations", "assembly: number of chains", len(members) * len(steps),
          len(copies))
    if len(copies) != len(members) * len(steps):
        return
    index = 0
    for c in members:
        for step in steps:
            def moved(xyz, step=step):
                for name in step:
                    turn, shift = operations[name]
                    xyz = turn @ xyz + shift
                return xyz

            problem = wrong_atoms(copies[index], c, moved)
            check(problem is None, "A chain of an assembly is not the chain of the file with the symmetry operation applied", "assembly: coordinates of the copies", None,
                  f"chain {c['label']} operation {step}: {problem}", "An assembly with a misplaced copy has wrong interfaces between its chains.")
            index += 1


def mode_ligands(p):
    structure = draw(p, ligand=True)
    text = write(structure)
    describe(structure)
    harness.note("ligands", [dict(name=ligand["comp"], chain=ligand["auth"], near=ligand["near"], position=ligand["position"].tolist()) for ligand in structure["ligands"]])
    harness.attach("input.cif", text)
    c = structure["chains"][p.int(0, len(structure["chains"]) - 1)]
    with harness.rejects(strict=True) as r:
        chain = ProteinChain.from_mmcif(io.StringIO(text), chain_id=c["auth"], keep_source=True)
    if not r.ok:
        return
    problem = wrong_atoms(chain, c)
    check(problem is None, "A ligand in the file changes the protein chain that is read", "ligands: chain is unchanged", None, problem)
    with harness.rejects(ValueError) as r:
        contacts = chain.find_nonpolymer_contacts()
    if not r.ok:
        return
    want = []
    for ligand in structure["ligands"]:
        residues = sorted(k for k, atoms in c["atoms"].items() if any(np.linalg.norm(xyz - ligand["position"]) < 5 for xyz in atoms.values()))
        if residues:
            want.append((ligand["comp"], residues))
    got = [(item["ligand_id"], item["contacting_residues"]) for item in contacts]
    check(sorted(got) == sorted(want), "find_nonpolymer_contacts lists other residues than the ones within 5 Å of a ligand", "ligands: contacts", want, got,
          "Ligand contacts mark binding sites. Wrong contacts mark the wrong residues.")


RUN = {"chain": mode_chain, "chains": mode_chains, "predicted": mode_predicted, "assembly": mode_assembly, "ligands": mode_ligands}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    RUN[mode](p)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes(60)] + [bytes((17 * j + 43 * k + j * k) % 256 for j in range(80 + 30 * (k % 4))) for k in range(14)]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
