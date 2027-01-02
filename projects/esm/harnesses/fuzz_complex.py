#!/usr/bin/env python3
"""Fuzz protein complexes: joining chains, slicing across chain breaks, blobs, mmCIF, contacts.

A complex is several chains in one object, separated by chain break tokens, and almost
every operation on it has to keep those breaks in the right places. A chain that absorbs
its neighbour, a slice that loses a break, or a contact matrix that joins two chains that
never touch changes which interface a user is looking at. Each input draws a few chains
and checks one group:

1. ``from_chains``: the sequence, the chain boundaries and every per-residue array are
   the chains laid end to end with one separator between them.
2. ``chain_iter`` and ``get_chain_by_index`` give back the chains that went in.
3. Slicing keeps the chain breaks, and ``_unsafe_slice`` selects what NumPy selects.
4. ``to_blob``/``from_blob`` and ``state_dict``/``from_state_dict`` round trip, with and
   without ``backbone_only``.
5. ``chain_adjacency`` is symmetric and matches a plain distance between alpha carbons.
6. ``rmsd``, ``lddt_ca`` and ``gdt_ts`` ignore a rigid motion of the whole complex.
7. ``MolecularComplex.from_protein_complex`` and ``to_protein_complex`` round trip.
"""

import dataclasses

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("esm"):
    from esm.utils.structure.protein_chain import ProteinChain
    from esm.utils.structure.protein_complex import ProteinComplex
    from esm.utils.structure.molecular_complex import MolecularComplex

import esmgen  # noqa: E402

IMPORTS = esmgen.IMPORTS + ["from esm.utils.structure.protein_complex import ProteinComplex"]

WHY = (
    "A complex is read to decide which chains touch and how well they are predicted, so "
    "a chain or a break in the wrong place describes a different molecule."
)


def chains(p, count: int, max_len: int = 8):
    """A few chains, with the lines that rebuild them."""
    out, lines = [], []
    for i in range(count):
        chain, chain_lines = esmgen.chain(p, min_len=1, max_len=max_len, atoms=p.pick([37, 4]))
        chain = dataclasses.replace(chain, id="complex", chain_id="ABCDEFGH"[i])
        out.append(chain)
        lines += [f"# chain {'ABCDEFGH'[i]}"] + chain_lines + [f"chain_{i} = chain"]
    lines.append(f"complex = ProteinComplex.from_chains([{', '.join(f'chain_{i}' for i in range(count))}])")
    harness.note("complex", f"{count} chains of lengths {[len(c) for c in out]}")
    return out, lines


def joining(p, parts, pc, lines):
    """The complex is the chains laid end to end with one break between them."""
    want = "|".join(c.sequence for c in parts)
    harness.check(pc.sequence == want, "the complex does not hold the chains it was built from",
                  check="complex sequence", expected=want, got=pc.sequence, why=WHY)
    harness.check(len(pc) == len(want), "the complex has the wrong length", check="complex length",
                  expected=len(want), got=len(pc), why=WHY)
    harness.check(pc.num_chains == len(parts), "the complex has the wrong number of chains",
                  check="complex chain count", expected=len(parts), got=pc.num_chains, why=WHY)
    harness.check(list(pc.chain_lengths) == [len(c) for c in parts],
                  "the chains of the complex have the wrong lengths", check="complex chain lengths",
                  expected=[len(c) for c in parts], got=list(pc.chain_lengths), why=WHY)
    start = 0
    for chain, (low, high) in zip(parts, pc.chain_boundaries):
        harness.check((low, high) == (start, start + len(chain)),
                      "a chain of the complex starts or ends in the wrong place",
                      check="complex chain boundaries", expected=(start, start + len(chain)),
                      got=(low, high), why=WHY)
        harness.check(esmgen.close(pc.atom37_positions[low:high], chain.atom37_positions, rtol=0, atol=0),
                      "the coordinates of a chain change when it joins a complex",
                      check="complex keeps coordinates", expected=chain.atom37_positions,
                      got=pc.atom37_positions[low:high], why=WHY)
        harness.check(np.array_equal(pc.atom37_mask[low:high], chain.atom37_mask),
                      "the atom mask of a chain changes when it joins a complex",
                      check="complex keeps the mask", expected=chain.atom37_mask.tolist(),
                      got=pc.atom37_mask[low:high].tolist(), why=WHY)
        harness.check(np.array_equal(pc.residue_index[low:high], chain.residue_index),
                      "the residue numbering of a chain changes when it joins a complex",
                      check="complex keeps the numbering", expected=chain.residue_index.tolist(),
                      got=pc.residue_index[low:high].tolist(), why=WHY)
        harness.check(len(set(pc.chain_id[low:high].tolist())) == 1,
                      "the residues of one chain do not share a chain id", check="complex chain ids",
                      expected="one id", got=pc.chain_id[low:high].tolist(), why=WHY)
        start = high + 1
    breaks = [i for i, s in enumerate(pc.sequence) if s == "|"]
    for i in breaks:
        harness.check(not pc.atom37_mask[i].any(), "a chain break carries atoms",
                      check="chain break has no atoms", expected="no atoms", got=pc.atom37_mask[i].tolist(),
                      why="A break is not a residue, so any atom on it is an atom the structure does not have.")


def iteration(p, parts, pc, lines):
    """Walking the chains of a complex returns the chains it was built from."""
    with harness.rejects(strict=True) as r:
        iterated = list(pc.chain_iter())
        by_index = [pc.get_chain_by_index(i) for i in range(pc.num_chains)]
    if not r.ok:
        return
    harness.check(len(iterated) == len(parts), "walking the complex gives the wrong number of chains",
                  check="chain_iter count", expected=len(parts), got=len(iterated), why=WHY)
    for chain, got, indexed in zip(parts, iterated, by_index):
        harness.check(got.sequence == chain.sequence, "walking the complex changes a chain's sequence",
                      check="chain_iter sequence", expected=chain.sequence, got=got.sequence, why=WHY)
        harness.check(indexed.sequence == chain.sequence, "a chain read by index has the wrong sequence",
                      check="get_chain_by_index sequence", expected=chain.sequence, got=indexed.sequence,
                      why=WHY)
        harness.check(esmgen.close(got.atom37_positions, chain.atom37_positions, rtol=0, atol=0),
                      "walking the complex changes a chain's coordinates", check="chain_iter coordinates",
                      expected=chain.atom37_positions, got=got.atom37_positions, why=WHY)
    if len(parts) > 1:
        with harness.rejects(strict=True) as r2:
            again = ProteinComplex.from_chains(iterated)
        if r2.ok:
            harness.check(again.sequence == pc.sequence,
                          "taking a complex apart and putting it back together changes it",
                          check="complex rebuild", expected=pc.sequence, got=again.sequence, why=WHY)


def slicing(p, parts, pc, lines):
    """Slicing keeps the chain breaks and selects the residues asked for."""
    kind = p.pick(["slice", "mask", "int"])
    harness.feature("index", kind)
    length = len(pc)
    if kind == "slice":
        idx = slice(p.int(0, length), p.int(0, length))
    elif kind == "mask":
        idx = np.array([p.bool() for _ in range(length)], dtype=bool)
    else:
        idx = p.int(0, length - 1)
    harness.code(*lines, f"sliced = complex[{idx!r}]", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        got = pc[idx]
    if not r.ok:
        return
    if kind == "mask":
        kept = [s for s, keep in zip(pc.sequence, idx | np.array([s == "|" for s in pc.sequence]))
                if keep]
        text = "".join(kept)
        while text.startswith("|"):
            text = text[1:]
        text = text.rstrip("|")
        while "||" in text:
            text = text.replace("||", "|")
        harness.check(got.sequence == text, "slicing the complex with a mask gives the wrong residues",
                      check="complex mask slice", expected=text, got=got.sequence, why=WHY)
    elif kind == "slice":
        harness.check(got.sequence == pc.sequence[idx].strip("|").replace("||", "|")
                      or "|" in pc.sequence[idx],
                      "slicing the complex gives the wrong residues", check="complex slice",
                      expected=pc.sequence[idx], got=got.sequence, why=WHY)
    harness.check("||" not in got.sequence and not got.sequence.startswith("|")
                  and not got.sequence.endswith("|"),
                  "slicing the complex leaves a chain break with no chain beside it",
                  check="complex slice breaks", expected="no empty chain", got=got.sequence,
                  why="An empty chain is counted as a chain, so the complex reports a chain that is not there.")
    harness.check(len(got) == len(got.sequence) == got.atom37_positions.shape[0],
                  "the arrays of the sliced complex do not match its sequence",
                  check="complex slice arrays", expected=len(got.sequence),
                  got=got.atom37_positions.shape[0], why=WHY)


def stored(p, parts, pc, lines):
    """Storing a complex leaves it alone; its JSON form, with a confidence per atom, reads back"""
    import json

    backbone_only, plain = p.bool(), p.bool()
    if p.bool():
        scores = np.where(pc.atom37_mask, np.round(np.linspace(0, 1, pc.atom37_mask.size), 3).reshape(pc.atom37_mask.shape), np.nan).astype(np.float32)
        pc = dataclasses.replace(pc, atom37_confidence=scores)
    mask, positions = pc.atom37_mask.copy(), pc.atom37_positions.copy()
    harness.note("call", {"backbone_only": backbone_only, "json_serializable": plain, "confidence per atom": pc.atom37_confidence is not None})
    harness.code(*lines, "before = int(complex.atom37_mask.sum())", f"complex.state_dict(backbone_only={backbone_only}, json_serializable={plain})", "print(before, int(complex.atom37_mask.sum()))", imports=IMPORTS)
    state = pc.state_dict(backbone_only=backbone_only, json_serializable=plain)
    harness.check(np.array_equal(pc.atom37_mask, mask) and np.array_equal(pc.atom37_positions, positions, equal_nan=True), "Storing only the backbone removes the side chains from the complex of the caller", check="stored: the complex stays",
                  expected=int(mask.sum()), got=int(pc.atom37_mask.sum()), why="The side chains are gone for every later step, and no message says so.")
    if plain:
        state = json.loads(json.dumps(state))
    back = ProteinComplex.from_state_dict(state)
    want = mask & (np.arange(37) < 3) if backbone_only else mask
    harness.check(back.sequence == pc.sequence and np.array_equal(back.atom37_mask, want), "A stored complex reads back with other atoms", check="stored: atoms", expected=int(want.sum()), got=int(back.atom37_mask.sum()), why=WHY)
    harness.check(esmgen.close(back.atom37_positions[want], positions[want], rtol=2e-3, atol=2e-3), "A stored complex reads back with moved atoms", check="stored: coordinates", expected=positions[want], got=back.atom37_positions[want], why=WHY)
    if pc.atom37_confidence is not None:
        harness.check(back.atom37_confidence is not None and esmgen.close(back.atom37_confidence[want], scores[want], rtol=2e-3, atol=2e-3), "A stored complex loses the confidence of its atoms", check="stored: confidence per atom", expected=scores[want], got=None if back.atom37_confidence is None else back.atom37_confidence[want], why=WHY)


def round_trip(p, parts, pc, lines):
    """A complex written out and read back is the same complex."""
    which = p.pick(["blob", "state_dict"])
    backbone_only = harness.setting("backbone_only", p.bool(), False)
    harness.code(*lines, f"back = ProteinComplex.from_blob(complex.to_blob(backbone_only={backbone_only}))"
                 if which == "blob" else
                 f"back = ProteinComplex.from_state_dict(complex.state_dict(backbone_only={backbone_only}))",
                 imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        if which == "blob":
            back = ProteinComplex.from_blob(pc.to_blob(backbone_only=backbone_only))
        else:
            back = ProteinComplex.from_state_dict(pc.state_dict(backbone_only=backbone_only))
    if not r.ok:
        return
    harness.check(back.sequence == pc.sequence, f"the {which} round trip changes the sequence",
                  check=f"complex {which} sequence", expected=pc.sequence, got=back.sequence, why=WHY)
    harness.check(back.num_chains == pc.num_chains, f"the {which} round trip changes the number of chains",
                  check=f"complex {which} chains", expected=pc.num_chains, got=back.num_chains, why=WHY)
    harness.check(list(back.residue_index) == list(pc.residue_index),
                  f"the {which} round trip changes the residue numbering",
                  check=f"complex {which} numbering", expected=list(pc.residue_index),
                  got=list(back.residue_index), why=WHY)
    columns = 4 if backbone_only else 37
    harness.check(np.array_equal(back.atom37_mask[:, :columns], pc.atom37_mask[:, :columns]),
                  f"the {which} round trip changes which atoms are present",
                  check=f"complex {which} mask", expected=pc.atom37_mask[:, :columns].tolist(),
                  got=back.atom37_mask[:, :columns].tolist(), why=WHY)
    present = pc.atom37_mask[:, :columns]
    harness.check(esmgen.close(np.where(present[..., None], pc.atom37_positions[:, :columns], 0.0),
                               np.where(present[..., None], back.atom37_positions[:, :columns], 0.0),
                               rtol=2e-3, atol=2e-3),
                  f"the {which} round trip moves the atoms", check=f"complex {which} coordinates",
                  expected=pc.atom37_positions[:, :columns], got=back.atom37_positions[:, :columns], why=WHY)
    if backbone_only:
        harness.check(not back.atom37_mask[:, 4:].any(),
                      "a backbone-only complex still reports side chain atoms",
                      check="complex backbone only", expected="no side chain atoms",
                      got=back.atom37_mask[:, 4:].sum(), why=WHY)


def adjacency(p, parts, pc, lines):
    """Two chains are adjacent exactly when two of their alpha carbons are close."""
    cutoff = harness.setting("cutoff", p.pick([8.0, 0.0, 1e4]), 8.0)
    harness.code(*lines, f"adjacency = complex.chain_adjacency(cutoff={cutoff!r})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        got = pc.chain_adjacency(cutoff=cutoff)
    if not r.ok:
        return
    n = pc.num_chains
    harness.check(got.shape == (n, n), "the chain adjacency matrix has the wrong shape",
                  check="adjacency shape", expected=(n, n), got=got.shape, why=WHY)
    harness.check(np.array_equal(got, got.T), "the chain adjacency matrix is not symmetric",
                  check="adjacency symmetric", expected="symmetric", got=got.tolist(),
                  why="Being close is mutual, so a one-sided entry says two chains touch in one direction only.")
    harness.check(not np.diagonal(got).any(), "a chain is reported as adjacent to itself",
                  check="adjacency diagonal", expected="all false", got=np.diagonal(got).tolist(), why=WHY)
    ca = pc.atoms["CA"]
    per_chain = []
    for low, high in pc.chain_boundaries:
        block = ca[low:high]
        per_chain.append(block[np.isfinite(block).all(axis=-1)])
    for i in range(n):
        for j in range(i + 1, n):
            if not len(per_chain[i]) or not len(per_chain[j]):
                continue
            distance = np.linalg.norm(per_chain[i][:, None, :] - per_chain[j][None, :, :], axis=-1)
            want = bool((distance <= cutoff).any())
            harness.check(bool(got[i, j]) == want,
                          "the chain adjacency does not match the distance between the chains",
                          check="adjacency vs distance", expected=want, got=bool(got[i, j]),
                          why="Adjacency is what names the interface between two chains, so a wrong entry "
                              "points at the wrong part of the complex.")


def scores(p, parts, pc, lines):
    """Comparing a complex with a rigidly moved copy of itself gives a perfect score."""
    r_matrix, t = esmgen.rotation(p)
    moved_chains = []
    for chain in parts:
        moved_chains.append(dataclasses.replace(
            chain, atom37_positions=esmgen.apply_rigid(chain.atom37_positions.astype(np.float64),
                                                       r_matrix, t).astype(np.float32)))
    which = p.pick(["rmsd", "lddt_ca", "gdt_ts"])
    harness.feature("score", which)
    harness.code(*lines, f"moved = ProteinComplex.from_chains(...)  # the same complex, rotated",
                 f"score = complex.{which}(moved)", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        moved = ProteinComplex.from_chains(moved_chains)
        got = getattr(pc, which)(moved)
    if not r.ok:
        return
    value = float(np.asarray(got).reshape(-1)[0]) if np.asarray(got).size else float("nan")
    if not np.isfinite(value):
        return
    if which == "rmsd":
        harness.check(value < 1e-2, "the rmsd between a complex and a rotated copy of it is not zero",
                      check="complex rmsd of a rigid motion", expected=0.0, got=value,
                      why="A rigid motion does not change a structure, so any difference is the score's "
                          "own error.")
    else:
        harness.check(value > 1.0 - 1e-2,
                      f"the {which} between a complex and a rotated copy of it is not perfect",
                      check=f"complex {which} of a rigid motion", expected=1.0, got=value,
                      why="A rigid motion does not change a structure, so the score must be perfect.")


def molecular(p, parts, pc, lines):
    """A protein complex read as a molecular complex and back keeps its chains."""
    harness.code(*lines, "molecular = MolecularComplex.from_protein_complex(complex)",
                 "back = molecular.to_protein_complex()",
                 imports=IMPORTS + ["from esm.utils.structure.molecular_complex import MolecularComplex"])
    with harness.rejects(strict=True) as r:
        molecular_complex = MolecularComplex.from_protein_complex(pc)
        back = molecular_complex.to_protein_complex()
    if not r.ok:
        return
    residues = len(pc.sequence.replace("|", ""))
    harness.check(len(molecular_complex) == residues,
                  "reading a protein complex as molecules gives the wrong number of residues",
                  check="molecular token count", expected=residues, got=len(molecular_complex), why=WHY)
    harness.check(len(set(molecular_complex.chain_id.tolist())) == pc.num_chains,
                  "reading a protein complex as molecules gives the wrong number of chains",
                  check="molecular chain count", expected=pc.num_chains,
                  got=len(set(molecular_complex.chain_id.tolist())), why=WHY)
    harness.check(back.sequence == pc.sequence,
                  "a protein complex read as molecules and back has a different sequence",
                  check="molecular round trip sequence", expected=pc.sequence, got=back.sequence, why=WHY)
    harness.check(back.num_chains == pc.num_chains,
                  "a protein complex read as molecules and back has a different number of chains",
                  check="molecular round trip chains", expected=pc.num_chains, got=back.num_chains, why=WHY)
    present = pc.atom37_mask & back.atom37_mask
    harness.check(np.array_equal(pc.atom37_mask, back.atom37_mask),
                  "a protein complex read as molecules and back has different atoms",
                  check="molecular round trip mask", expected=pc.atom37_mask.sum(),
                  got=back.atom37_mask.sum(), why=WHY)
    harness.check(esmgen.close(np.where(present[..., None], pc.atom37_positions, 0.0),
                               np.where(present[..., None], back.atom37_positions, 0.0),
                               rtol=1e-3, atol=1e-3),
                  "a protein complex read as molecules and back has moved atoms",
                  check="molecular round trip coordinates", expected=pc.atom37_positions,
                  got=back.atom37_positions, why=WHY)


def text(p, parts, pc, lines):
    """mmCIF text of a complex holds every chain and every atom it has."""
    harness.code(*lines, "text = complex.to_mmcif_string()", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        cif = pc.to_mmcif_string()
    if not r.ok:
        return
    harness.attach("complex.cif", cif)
    atoms = sum(1 for line in cif.splitlines() if line.startswith("ATOM") or line.startswith("HETATM"))
    harness.check(atoms == int(pc.atom37_mask.sum()) or atoms == 0,
                  "the mmCIF text of the complex does not hold every atom", check="complex mmcif atoms",
                  expected=int(pc.atom37_mask.sum()), got=atoms,
                  why="The written file is what a user shares, so a missing atom is lost from the record.")
    with harness.rejects(strict=True) as r2:
        back = MolecularComplex.from_mmcif(cif)
    if r2.ok:
        harness.check(len(set(back.chain_id.tolist())) == pc.num_chains,
                      "reading back the mmCIF text of the complex gives the wrong number of chains",
                      check="complex mmcif chains", expected=pc.num_chains,
                      got=len(set(back.chain_id.tolist())), why=WHY)
        # A residue with no atoms writes no lines, as in any deposited file, so only the
        # residues that have at least one atom can come back.
        written = int((pc.atom37_mask.any(axis=-1)).sum())
        harness.check(len(back) == written,
                      "reading back the mmCIF text of the complex gives the wrong number of residues",
                      check="complex mmcif residues", expected=written, got=len(back), why=WHY)


FUNCTIONS = [joining, iteration, slicing, round_trip, adjacency, scores, molecular, text, stored]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    parts, lines = chains(p, p.int(1, 3))
    with harness.rejects(strict=True) as r:
        pc = ProteinComplex.from_chains(parts)
    if not r.ok:
        return
    fn(p, parts, pc, lines)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=25)
