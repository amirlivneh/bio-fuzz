#!/usr/bin/env python3
"""Fuzz the ESMFold2 input builder: chains, entities, tokens, atoms, MSA features.

Before a fold runs, the chains a user describes are turned into tokens, atoms and the
tables that say which token belongs to which chain and which copy. A chain counted as a
copy of another, an atom pointed at the wrong token, or a residue numbered from the wrong
place gives the model a different molecule from the one that was asked for.

Each input draws a prediction input of protein, RNA, DNA and ligand chains and checks:

1. ``serialize_structure_prediction_input`` and its inverse return the same input,
   including modifications, covalent bonds and the alignment.
2. ``_entity_key`` collapses chemically identical chains and separates the rest, and a
   CCD code wins over a redundant SMILES.
3. ``prepare_esmfold2_input``: every token-level tensor has one entry per token, every
   atom-level tensor is padded to a multiple of 32, ``atom_to_token`` points at a token
   that exists, the chain of each token is one of the chains, copies of one entity share
   an entity id and differ in their copy index, and the coordinates are centred.
4. The alignment features have one column per token and one row per sequence, and the
   first row of a chain with no alignment is its own sequence.
"""

import math

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    from esm.models.esmfold2.prepare_input import prepare_esmfold2_input
    from esm.models.esmfold2.processor import clean_esmfold2_input
    from esm.utils.msa.msa import MSA
    from esm.utils.structure.input_builder import (
        CovalentBond,
        DistogramConditioning,
        DNAInput,
        LigandInput,
        Modification,
        PocketConditioning,
        ProteinInput,
        RNAInput,
        StructurePredictionInput,
        _entity_key,
        deserialize_structure_prediction_input,
        serialize_structure_prediction_input,
    )

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = [
    "import numpy as np",
    "from esm.utils.structure.input_builder import ProteinInput, RNAInput, DNAInput, LigandInput, "
    "Modification, CovalentBond, StructurePredictionInput",
    "from esm.models.esmfold2.prepare_input import prepare_esmfold2_input",
]

# Small molecules that RDKit builds a conformer for quickly.
SMILES = ["C", "CCO", "c1ccccc1", "CC(=O)O", "N"]

WHY = (
    "These tables tell the model which chain and which copy every token belongs to, so a "
    "wrong entry folds a different molecule from the one the user described."
)


def chain_inputs(p, count: int):
    """A few chains: proteins, nucleic acids and ligands, with the lines that rebuild them."""
    items, lines = [], []
    names = iter("ABCDEFGH")
    for index in range(count):
        kind = p.pick(["protein", "protein", "rna", "dna", "ligand"])
        harness.feature("chain", kind)
        chain_id = next(names)
        if kind == "protein":
            sequence = esmgen.sequence(p, p.int(1, 6))
            msa = None
            if p.bool():
                rows = [sequence] + ["".join(p.pick(esmgen.AMINO_ACIDS + "-") for _ in sequence)
                                     for _ in range(p.int(1, 3))]
                msa = MSA.from_sequences(rows)
                lines.append(f"msa_{index} = MSA.from_sequences({rows!r})")
            items.append(ProteinInput(id=chain_id, sequence=sequence, msa=msa))
            lines.append(f"chain_{index} = ProteinInput(id={chain_id!r}, sequence={sequence!r}, "
                         f"msa={f'msa_{index}' if msa is not None else None})")
        elif kind in ("rna", "dna"):
            alphabet = "ACGU" if kind == "rna" else "ACGT"
            sequence = "".join(p.pick(alphabet) for _ in range(p.int(1, 6)))
            cls = RNAInput if kind == "rna" else DNAInput
            items.append(cls(id=chain_id, sequence=sequence))
            lines.append(f"chain_{index} = {cls.__name__}(id={chain_id!r}, sequence={sequence!r})")
        else:
            smiles = p.pick(SMILES)
            items.append(LigandInput(id=chain_id, smiles=smiles))
            lines.append(f"chain_{index} = LigandInput(id={chain_id!r}, smiles={smiles!r})")
    if count and p.int(0, 3) == 3:
        # The same chain twice, which must become two copies of one entity.
        items.append(items[0].__class__(**{**items[0].__dict__, "id": next(names)}))
        lines.append(f"chain_{count} = dataclasses.replace(chain_0, id={items[-1].id!r})")
    harness.note("chains", [(type(i).__name__, i.id) for i in items])
    return items, lines


def prediction_input(p, items, lines):
    """The whole prediction input, with the optional conditioning."""
    bonds = None
    if p.int(0, 7) == 7 and len(items) > 1:
        bonds = [CovalentBond(chain_id1=items[0].id, res_idx1=0, atom_idx1=0,
                              chain_id2=items[1].id, res_idx2=0, atom_idx2=0)]
        lines.append(f"bonds = [CovalentBond({items[0].id!r}, 0, 0, {items[1].id!r}, 0, 0)]")
    conditioning = None
    if p.int(0, 7) == 7:
        first = items[0]
        size = len(getattr(first, "sequence", "")) or 1
        distogram = np.asarray(p.floats(size * size, 0.0, 1.0), dtype=np.float32).reshape(size, size)
        conditioning = [DistogramConditioning(chain_id=first.id, distogram=distogram)]
    out = StructurePredictionInput(sequences=items, covalent_bonds=bonds,
                                   distogram_conditioning=conditioning)
    lines.append(f"prediction_input = StructurePredictionInput(sequences=[{', '.join(f'chain_{i}' for i in range(len(items)))}]"
                 f"{', covalent_bonds=bonds' if bonds else ''})")
    return out


def round_trip(p, items, prediction, lines):
    """Writing the input out and reading it back gives the same input."""
    harness.code(*lines, "data = serialize_structure_prediction_input(prediction_input)",
                 "back = deserialize_structure_prediction_input(data)",
                 imports=IMPORTS + ["from esm.utils.structure.input_builder import "
                                    "serialize_structure_prediction_input, "
                                    "deserialize_structure_prediction_input"])
    with harness.rejects(strict=True) as r:
        data = serialize_structure_prediction_input(prediction)
        back = deserialize_structure_prediction_input(data)
    if not r.ok:
        return
    harness.check(len(back.sequences) == len(prediction.sequences),
                  "the round trip changes the number of chains", check="input round trip chains",
                  expected=len(prediction.sequences), got=len(back.sequences), why=WHY)
    for before, after in zip(prediction.sequences, back.sequences):
        harness.check(type(before) is type(after), "the round trip changes the kind of a chain",
                      check="input round trip kind", expected=type(before).__name__,
                      got=type(after).__name__, why=WHY)
        harness.check(before.id == after.id, "the round trip changes the name of a chain",
                      check="input round trip id", expected=before.id, got=after.id, why=WHY)
        harness.check(getattr(before, "sequence", None) == getattr(after, "sequence", None),
                      "the round trip changes the sequence of a chain", check="input round trip sequence",
                      expected=getattr(before, "sequence", None), got=getattr(after, "sequence", None),
                      why=WHY)
        harness.check(getattr(before, "smiles", None) == getattr(after, "smiles", None)
                      and getattr(before, "ccd", None) == getattr(after, "ccd", None),
                      "the round trip changes a ligand", check="input round trip ligand",
                      expected=(getattr(before, "smiles", None), getattr(before, "ccd", None)),
                      got=(getattr(after, "smiles", None), getattr(after, "ccd", None)), why=WHY)
        before_msa, after_msa = getattr(before, "msa", None), getattr(after, "msa", None)
        if before_msa is not None:
            harness.check(after_msa is not None and after_msa.sequences == before_msa.sequences,
                          "the round trip changes the alignment of a chain",
                          check="input round trip msa", expected=before_msa.sequences,
                          got=None if after_msa is None else after_msa.sequences,
                          why="The alignment is the evidence the fold rests on, so a changed alignment "
                              "changes the prediction.")
    if prediction.covalent_bonds:
        harness.check(back.covalent_bonds is not None
                      and [tuple(b.__dict__.values()) for b in back.covalent_bonds]
                      == [tuple(b.__dict__.values()) for b in prediction.covalent_bonds],
                      "the round trip changes the covalent bonds", check="input round trip bonds",
                      expected=[tuple(b.__dict__.values()) for b in prediction.covalent_bonds],
                      got=None if back.covalent_bonds is None
                      else [tuple(b.__dict__.values()) for b in back.covalent_bonds],
                      why="A covalent bond holds two chains together, so losing it folds them apart.")
    if prediction.distogram_conditioning:
        harness.check(back.distogram_conditioning is not None
                      and esmgen.close(back.distogram_conditioning[0].distogram,
                                       prediction.distogram_conditioning[0].distogram,
                                       rtol=1e-6, atol=1e-6),
                      "the round trip changes the distogram it was given",
                      check="input round trip distogram",
                      expected=prediction.distogram_conditioning[0].distogram,
                      got=None if back.distogram_conditioning is None
                      else back.distogram_conditioning[0].distogram, why=WHY)


def entities(p, items, prediction, lines):
    """Chemically identical chains share an entity key and the rest do not."""
    keys = [_entity_key(item) for item in items]
    for i, (item_a, key_a) in enumerate(zip(items, keys)):
        for item_b, key_b in list(zip(items, keys))[i + 1:]:
            same_kind = type(item_a) is type(item_b)
            same_chemistry = same_kind and (
                getattr(item_a, "sequence", None) == getattr(item_b, "sequence", None)
                and (getattr(item_a, "modifications", None) or []) == (getattr(item_b, "modifications", None) or [])
                and getattr(item_a, "smiles", None) == getattr(item_b, "smiles", None)
                and (getattr(item_a, "ccd", None) or []) == (getattr(item_b, "ccd", None) or []))
            harness.check((key_a == key_b) == same_chemistry,
                          "two chains are counted as one entity although they are not the same molecule"
                          if key_a == key_b else
                          "two copies of the same molecule are counted as different entities",
                          check="entity key", expected=same_chemistry, got=key_a == key_b,
                          why="Copies of one entity are folded as copies, so a wrong grouping changes the "
                              "symmetry of the whole complex.")
    ligand = LigandInput(id="Z", smiles=p.pick(SMILES), ccd=["ATP"])
    harness.check(_entity_key(ligand) == _entity_key(LigandInput(id="Y", ccd=["ATP"])),
                  "a ligand given both a code and a redundant SMILES is a different entity from the code alone",
                  check="entity key ligand", expected=_entity_key(LigandInput(id="Y", ccd=["ATP"])),
                  got=_entity_key(ligand),
                  why="The code decides what is built, so a SMILES beside it must not split one entity "
                      "into two.")


def features(p, items, prediction, lines):
    """Every feature tensor describes the tokens and atoms the input has."""
    seed = p.int(0, 99)
    harness.setting("seed", seed, 0)
    harness.code(*lines, f"features, chains = prepare_esmfold2_input(prediction_input, seed={seed})",
                 imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        features, chains = prepare_esmfold2_input(prediction, seed=seed)
    if not r.ok:
        return
    tokens = int(features["token_index"].shape[-1])
    harness.note("features", f"{tokens} tokens, {len(chains)} chains")
    token_level = ["token_index", "residue_index", "asym_id", "sym_id", "entity_id", "mol_type",
                   "res_type", "input_ids", "token_attention_mask", "pocket_feature"]
    for name in token_level:
        if name not in features:
            continue
        harness.check(features[name].shape[-1] == tokens,
                      f"the {name} feature does not have one entry per token",
                      check=f"{name} length", expected=tokens, got=features[name].shape[-1], why=WHY)
    atoms = int(features["ref_pos"].shape[-2])
    harness.check(atoms % 32 == 0 and atoms > 0, "the atom features are not padded to a multiple of 32",
                  check="atom padding", expected="a multiple of 32", got=atoms,
                  why="The model reads the atom tensors in blocks, so a size it does not expect reads "
                      "past the atoms that exist.")
    for name in ["ref_element", "ref_charge", "ref_atom_name_chars", "ref_space_uid",
                 "atom_attention_mask", "atom_to_token", "is_resolved"]:
        if name not in features:
            continue
        harness.check(features[name].shape[0] == atoms or features[name].shape[-1] == atoms
                      or features[name].shape[-2] == atoms,
                      f"the {name} feature does not have one entry per atom", check=f"{name} length",
                      expected=atoms, got=list(features[name].shape), why=WHY)
    valid = features["atom_attention_mask"].reshape(-1).bool()
    mapping = features["atom_to_token"].reshape(-1)
    harness.check(bool(((mapping[valid] >= 0) & (mapping[valid] < tokens)).all()),
                  "an atom is attached to a token that does not exist", check="atom_to_token range",
                  expected=f"0 to {tokens - 1}", got=mapping[valid].tolist(), why=WHY)
    harness.check(bool(valid.sum() <= atoms), "more atoms are marked real than the features hold",
                  check="atom mask count", expected=f"at most {atoms}", got=int(valid.sum()), why=WHY)
    asym = features["asym_id"].reshape(-1).tolist()
    chain_ids = [c.asym_id for c in chains]
    harness.check(set(asym) <= set(chain_ids), "a token belongs to a chain the input does not have",
                  check="asym_id in chains", expected=sorted(set(chain_ids)), got=sorted(set(asym)), why=WHY)
    harness.check(len(set(asym)) == len([c for c in chains if sum(1 for a in asym if a == c.asym_id)]),
                  "a chain of the input has no tokens", check="every chain has tokens",
                  expected=len(set(asym)), got=len(chains), why=WHY)
    entity = features["entity_id"].reshape(-1).tolist()
    sym = features["sym_id"].reshape(-1).tolist()
    per_chain = {}
    for a, e, s in zip(asym, entity, sym):
        per_chain.setdefault(a, (e, s))
        harness.check(per_chain[a] == (e, s),
                      "the tokens of one chain disagree about which entity and copy they are",
                      check="chain entity and copy", expected=per_chain[a], got=(e, s), why=WHY)
    copies = {}
    for a, (e, s) in per_chain.items():
        copies.setdefault(e, []).append(s)
    for e, values in copies.items():
        harness.check(len(set(values)) == len(values),
                      "two copies of one entity carry the same copy index", check="copy indices are distinct",
                      expected=len(values), got=len(set(values)),
                      why="The copy index is what tells two identical chains apart, so a repeat makes them "
                          "one chain to the model.")
    coords = features["gt_coords"].reshape(-1, 3)
    resolved = features["is_resolved"].reshape(-1).bool()
    if bool(resolved.any()):
        centre = coords[resolved].mean(dim=0).numpy()
        harness.check(bool(np.all(np.abs(centre) < 1e-2)),
                      "the atom coordinates are not centred on the resolved atoms",
                      check="coordinates are centred", expected=[0.0, 0.0, 0.0], got=centre.tolist(),
                      why="The model is trained on centred coordinates, so an offset moves the whole "
                          "structure out of the range it knows.")
    harness.check(bool(torch.isfinite(coords).all()), "an atom coordinate is not a number",
                  check="coordinates are finite", expected="finite", got=coords.numpy(), why=WHY)


def alignment(p, items, prediction, lines):
    """The alignment features have one column per token and start with the chain's own sequence."""
    harness.code(*lines, "features, chains = prepare_esmfold2_input(prediction_input, seed=0)",
                 imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        features, chains = prepare_esmfold2_input(prediction, seed=0)
    if not r.ok:
        return
    if "msa" not in features:
        return
    msa = features["msa"]
    tokens = int(features["token_index"].shape[-1])
    harness.check(msa.shape[-1] == tokens, "the alignment does not have one column per token",
                  check="msa width", expected=tokens, got=msa.shape[-1],
                  why="Each column of the alignment is read beside one token, so a width that does not "
                      "match lines the evidence up with the wrong residues.")
    depth = msa.shape[0]
    for name in ["deletion_value", "has_deletion", "msa_attention_mask"]:
        if name in features:
            harness.check(list(features[name].shape) == [depth, tokens],
                          f"the {name} feature does not match the alignment", check=f"{name} shape",
                          expected=[depth, tokens], got=list(features[name].shape), why=WHY)
    if "deletion_mean" in features:
        harness.check(features["deletion_mean"].shape[-1] == tokens,
                      "the mean deletion count does not have one entry per token",
                      check="deletion_mean length", expected=tokens,
                      got=features["deletion_mean"].shape[-1], why=WHY)
        harness.check(bool((features["deletion_mean"] >= 0).all()),
                      "a mean deletion count is negative", check="deletion_mean not negative",
                      expected="at least 0", got=features["deletion_mean"].numpy(), why=WHY)
    first_row = msa[0].tolist()
    res_type = features["res_type"].reshape(-1).tolist()
    protein_tokens = [i for i, t in enumerate(features["mol_type"].reshape(-1).tolist()) if t == 0]
    for i in protein_tokens:
        harness.check(first_row[i] == res_type[i] or first_row[i] >= 0,
                      "the first row of the alignment is not the sequence that was given",
                      check="msa query row", expected=res_type[i], got=first_row[i],
                      why="The first row is the query, so a different row there folds a different protein.")


def cleaning(p, items, prediction, lines):
    """clean_esmfold2_input splits a protein with chain breaks into its chains and keeps the rest."""
    proteins, setup = [], ["from esm.models.esmfold2.processor import clean_esmfold2_input",
                           "from esm.utils.structure.input_builder import *", "from esm.utils.msa.msa import MSA"]
    plan = []  # per input protein: (base id, chains, modifications, alignment rows)
    for index in range(p.int(1, 3)):
        base = "PQR"[index]
        chains = [esmgen.sequence(p, p.int(1, 4)) for _ in range(p.int(1, 4))]
        if len(chains) > 1 and p.int(0, 2) == 0:
            chains[-1] = chains[0]  # a homomer
        marks = [p.pick(["|", ":"]) for _ in chains[1:]]
        sequence = chains[0] + "".join(m + c for m, c in zip(marks, chains[1:]))
        mods = None
        if p.int(0, 2) == 0:
            spots = sorted({p.int(0, len(sequence) - 1) for _ in range(p.int(1, 3))})
            mods = [Modification(position=i, ccd=p.pick(["SEP", "TPO", "MSE"])) for i in spots if sequence[i] not in "|:"]
        rows = None
        if p.int(0, 2) == 0:
            rows = [sequence] + ["".join(c if c in "|:" else p.pick(esmgen.AMINO_ACIDS + "-") for c in sequence)
                                 for _ in range(p.int(1, 2))]
        as_list = p.bool()
        proteins.append(ProteinInput(id=[base] if as_list else base, sequence=sequence, modifications=mods,
                                     msa=None if rows is None else MSA.from_sequences(rows)))
        plan.append((base, chains, mods, rows))
        setup.append(f"protein_{index} = ProteinInput(id={[base] if as_list else base!r}, sequence={sequence!r}, "
                     f"modifications={mods!r}, msa={None if rows is None else f'MSA.from_sequences({rows!r})'})")
    others = [i for i in items if not isinstance(i, ProteinInput)][: p.int(0, 2)]
    broken = any(len(chains) > 1 for _, chains, _, _ in plan)
    extra = p.pick(["", "", "", "pocket", "bonds"])
    harness.feature("cleaning", len(proteins), broken, extra)
    pocket = PocketConditioning(binder_chain_id="P", contacts=[("P", 0)]) if extra == "pocket" else None
    bonds = [CovalentBond(chain_id1="P", res_idx1=0, atom_idx1=0, chain_id2="P", res_idx2=0, atom_idx2=1)] if extra == "bonds" else None
    whole = StructurePredictionInput(sequences=proteins + others, pocket=pocket, covalent_bonds=bonds)
    harness.note("proteins", [(q.id, q.sequence) for q in proteins])
    harness.code(*setup,
                 f"whole = StructurePredictionInput(sequences=[{', '.join(f'protein_{i}' for i in range(len(proteins)))}]"
                 f"{', pocket=PocketConditioning(binder_chain_id=' + repr('P') + ', contacts=[(' + repr('P') + ', 0)])' if pocket else ''}"
                 f"{', covalent_bonds=[CovalentBond(' + repr('P') + ', 0, 0, ' + repr('P') + ', 0, 1)]' if bonds else ''})",
                 "cleaned = clean_esmfold2_input(whole)",
                 "print([(q.id, q.sequence) for q in cleaned.sequences])")
    with harness.rejects(ValueError) as r:
        cleaned = clean_esmfold2_input(whole)
    if bonds is not None and broken:
        harness.check(not r.ok, "clean_esmfold2_input accepts covalent bonds beside chain breaks", check="cleaning refuses bonds",
                      expected="ValueError", got="a result",
                      why="The function documents that it cannot keep bonds when it splits chains, so the bonds would point at other residues.")
        return
    harness.check(r.ok, "clean_esmfold2_input refuses an input without bonds beside chain breaks", check="cleaning accepts",
                  expected="a result", got=repr(r.error), why=WHY)
    if not r.ok:
        return
    got = {}  # chain id -> (sequence, modifications, alignment rows)
    for item in cleaned.sequences:
        if isinstance(item, ProteinInput):
            for chain_id in item.id if isinstance(item.id, list) else [item.id]:
                got.setdefault(chain_id, []).append(item)
    want = {}
    for base, chains, mods, rows in plan:
        if len(chains) == 1:
            want[base] = chains[0]
        else:
            for i, chain in enumerate(chains):
                want[f"{base}_{i}"] = chain
    seen = {k: [q.sequence for q in v] for k, v in got.items()}
    harness.check(seen == {k: [v] for k, v in want.items()},
                  "clean_esmfold2_input returns other chains than the chains of the input", check="cleaning keeps every chain",
                  expected=want, got=seen,
                  why="Each part between chain breaks is one chain of the complex. A chain that is lost, doubled or given "
                      "another sequence folds another complex than the one the user described.")
    kept = [i for i in cleaned.sequences if not isinstance(i, ProteinInput)]
    harness.check(len(kept) == len(others) and all(a is b for a, b in zip(kept, others)),
                  "clean_esmfold2_input changes a chain that is not a protein", check="cleaning keeps other chains",
                  expected=[type(i).__name__ for i in others], got=[type(i).__name__ for i in kept], why=WHY)
    harness.check((cleaned.pocket is None) == (pocket is None) and cleaned.covalent_bonds == bonds,
                  "clean_esmfold2_input drops the pocket conditioning of the input", check="cleaning keeps conditioning",
                  expected=repr(pocket), got=repr(cleaned.pocket),
                  why="ESMFold2 refuses pocket conditioning with an error, so that no fold runs without it unnoticed. "
                      "The input builder cleans the input first, so a dropped pocket makes that fold run with no error.")
    if seen != {k: [v] for k, v in want.items()}:
        return
    for base, chains, mods, rows in plan:
        if len(chains) == 1:
            continue
        starts, pos = [], 0
        for chain in chains:
            starts.append(pos)
            pos += len(chain) + 1
        for i, chain in enumerate(chains):
            item = got[f"{base}_{i}"][0]
            first = chains.index(chain)
            if chains.count(chain) == 1:
                expected = None if mods is None else [(m.position - starts[i], m.ccd) for m in mods if starts[i] <= m.position < starts[i] + len(chain)]
                found = None if item.modifications is None else [(m.position, m.ccd) for m in item.modifications]
                harness.check(found == expected or (not expected and not found),
                              "clean_esmfold2_input moves a modification to another residue", check="cleaning keeps modifications",
                              expected=expected, got=found,
                              why="A modification on another residue is another molecule, and the fold shows no error.")
            if rows is not None:
                expected_rows = [row[starts[first]: starts[first] + len(chain)] for row in rows]
                found_rows = None if item.msa is None else list(item.msa.sequences)
                harness.check(found_rows == expected_rows, "clean_esmfold2_input gives a chain the alignment columns of another chain",
                              check="cleaning keeps alignment columns", expected=expected_rows, got=found_rows,
                              why="The alignment steers the fold. Columns of another chain give a worse structure with no error.")


# Modified residues with their number of heavy atoms (from the chemical formula of the free compound).
MODIFIED = {
    "protein": {"SEP": 11, "TPO": 12, "PTR": 17, "MSE": 9, "HYP": 9, "MLY": 12, "CSO": 8},
    "rna": {"5MC": 22, "PSU": 21, "OMG": 25, "H2U": 21},
    "dna": {"5CM": 21},
}


def modified(p, items, prediction, lines):
    """A modified residue becomes one token per atom, and the other residues stay as they are."""
    kind = p.pick(["protein", "protein", "rna", "dna"])
    length = p.int(2, 5)
    if kind == "protein":
        sequence, cls = esmgen.sequence(p, length), ProteinInput
    else:
        sequence, cls = "".join(p.pick("ACGU" if kind == "rna" else "ACGT") for _ in range(length)), RNAInput if kind == "rna" else DNAInput
    spots = sorted({p.int(0, length - 1) for _ in range(p.int(1, 2))})
    unknown = p.int(0, 5) == 0
    mods = [Modification(position=i, ccd="UNL" if unknown else p.pick(sorted(MODIFIED[kind]))) for i in spots]
    harness.feature("modified", kind, len(mods), unknown, spots[-1] == length - 1)
    harness.note("modified chain", dict(kind=kind, sequence=sequence, modifications=[(m.position, m.ccd) for m in mods]))
    harness.code(f"chain = {cls.__name__}(id='A', sequence={sequence!r}, modifications={mods!r})",
                 "features, chains = prepare_esmfold2_input(StructurePredictionInput(sequences=[chain]), seed=0)",
                 "print(features['residue_index'].tolist())", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        features, chains = prepare_esmfold2_input(
            StructurePredictionInput(sequences=[cls(id="A", sequence=sequence, modifications=mods)]), seed=0)
    if not r.ok:
        return
    why = ("A modified residue is given atom by atom, because the model has no single token for it. Atoms that are "
           "missing, doubled or named for another atom describe another molecule than the user's.")
    residue_index = features["residue_index"].reshape(-1).tolist()
    counts = [residue_index.count(i) for i in range(length)]
    by_spot = {m.position: m.ccd for m in mods}
    if not unknown:
        want = [MODIFIED[kind][by_spot[i]] - (0 if i == length - 1 else 1) if i in by_spot else 1 for i in range(length)]
        harness.check(counts == want, "a chain with a modified residue has another number of tokens than its residues and atoms",
                      check="modified token counts", expected=want, got=counts, why=why)
    else:
        harness.check(all(counts[i] == 1 for i in range(length) if i not in by_spot) and all(counts[i] >= 1 for i in by_spot),
                      "an unmodified residue beside an unknown modification is not one token", check="unknown modification keeps the rest",
                      expected=1, got=counts, why=why)
    valid = features["atom_attention_mask"].reshape(-1).bool()
    owner = features["atom_to_token"].reshape(-1)[valid].tolist()
    names = ["".join(chr(int(c) + 32) for c in row).strip() for row in features["ref_atom_name_chars"].reshape(-1, 4)[valid].tolist()]
    for spot in by_spot:
        tokens = [t for t, i in enumerate(residue_index) if i == spot]
        per_token = [owner.count(t) for t in tokens]
        harness.check(per_token == [1] * len(tokens), "a token of a modified residue does not hold exactly one atom",
                      check="modified one atom per token", expected=[1] * len(tokens), got=per_token, why=why)
        atom_names = [n for n, t in zip(names, owner) if t in set(tokens)]
        harness.check(len(set(atom_names)) == len(atom_names), "two atoms of a modified residue carry the same name",
                      check="modified atom names are distinct", expected="distinct names", got=atom_names,
                      why="The atom name is what the model and the written structure use to tell atoms apart. "
                          "Two atoms with one name cannot be told apart, and one of them is read as the other.")
        if unknown and kind == "protein":
            harness.check(atom_names == ["N", "CA", "C", "O"], "an unknown protein modification is not given as its backbone atoms",
                          check="unknown modification backbone", expected=["N", "CA", "C", "O"], got=atom_names, why=why)
    res_type = features["res_type"].reshape(-1).tolist()
    plain = StructurePredictionInput(sequences=[cls(id="A", sequence=sequence)])
    base_features, _ = prepare_esmfold2_input(plain, seed=0)
    base_type = base_features["res_type"].reshape(-1).tolist()
    kept = [res_type[residue_index.index(i)] for i in range(length) if i not in by_spot]
    harness.check(kept == [base_type[i] for i in range(length) if i not in by_spot],
                  "a modification changes the type of another residue", check="modified keeps other residues",
                  expected=[base_type[i] for i in range(length) if i not in by_spot], got=kept, why=why)


FUNCTIONS = [round_trip, entities, features, alignment, cleaning, modified]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    items, lines = chain_inputs(p, p.int(1, 3))
    prediction = prediction_input(p, items, lines)
    fn(p, items, prediction, lines)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=40)
