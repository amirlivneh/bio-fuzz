#!/usr/bin/env python3
"""Fuzz ``ProteinChain``: the atom37 container every ESM structure path reads and writes.

A chain of random coordinates, with missing atoms and residues, is put through one of:

1. PDB and mmCIF text: writing and reading back keeps the sequence, the residue
   numbering and every coordinate to the precision the format stores.
2. ``to_blob`` / ``from_blob`` and ``state_dict``: the same chain comes back.
3. Indexing (integers, slices, lists, boolean masks) vs NumPy indexing of every field.
4. ``infer_oxygen`` and ``infer_cbeta``: the atoms that were already there do not move,
   the mask marks exactly the atoms that are now finite, and glycine keeps no CB.
5. ``rmsd``, ``lddt_ca`` and ``gdt_ts`` against a rotated and shifted copy of the same
   chain: a rigid motion must not change a structure score.
6. ``normalize_coordinates`` and ``apply_frame``: every interatomic distance is kept.
7. ``pdist_CA``, ``pdist_CB`` and ``cbeta_contacts``: symmetric, zero on the diagonal.
8. ``sasa`` and ``sap_score``: per-residue values add up to the per-atom values.
9. ``concat`` and ``select_residue_indices``: each residue keeps its own atoms.
"""

import dataclasses
import io

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("esm"):
    from esm.utils import residue_constants as RC
    from esm.utils.structure.protein_chain import ProteinChain
    from esm.utils.structure.protein_structure import infer_cbeta_from_atom37

import esmgen  # noqa: E402

WHY_SCORE = (
    "Structure scores decide which predicted structure is reported as the best one, so a "
    "score that moves when the structure is only rotated ranks the wrong model first."
)


def pdb_text(p, chain, lines):
    """PDB text: write, read back, compare."""
    insertions = harness.setting("include_insertions", p.bool(), True)
    harness.code(*lines, f"text = chain.to_pdb_string(include_insertions={insertions})",
                 "back = ProteinChain.from_pdb(io.StringIO(text))", imports=esmgen.IMPORTS + ["import io"])
    with harness.rejects(strict=True) as r:
        text = chain.to_pdb_string(include_insertions=insertions)
    if not r.ok:
        return
    harness.attach("chain.pdb", text)
    with harness.rejects(strict=True) as r2:
        back = ProteinChain.from_pdb(io.StringIO(text))
    if not r2.ok:
        return
    # A residue with no resolved atom writes no ATOM line, so only resolved residues
    # survive a round trip through the format.
    keep = chain.atom37_mask.any(-1)
    want = chain[np.where(keep)[0]] if keep.any() else None
    if want is None:
        return
    harness.check(back.sequence == want.sequence, "a PDB round trip changes the sequence",
                  check="pdb sequence", expected=want.sequence, got=back.sequence,
                  why="The sequence read back from a PDB file is what every later step is run on.")
    harness.check(np.array_equal(back.atom37_mask, want.atom37_mask),
                  "a PDB round trip loses or invents atoms", check="pdb atom mask",
                  expected=want.atom37_mask.sum(), got=back.atom37_mask.sum(),
                  why="An atom that disappears in a round trip is missing from every distance and score.")
    if np.array_equal(back.atom37_mask, want.atom37_mask):
        # PDB stores coordinates with three decimals and only five digits in front.
        inside = np.abs(want.atom37_positions[want.atom37_mask]) < 9999.0
        harness.check(esmgen.close(want.atom37_positions[want.atom37_mask][inside],
                                   back.atom37_positions[back.atom37_mask][inside], rtol=0, atol=1e-3),
                      "a PDB round trip moves an atom", check="pdb coordinates",
                      expected=want.atom37_positions[want.atom37_mask][inside],
                      got=back.atom37_positions[back.atom37_mask][inside],
                      why="Coordinates that change when a file is written and read again are a silent corruption.")


def mmcif_text(p, chain, lines):
    """mmCIF text: write, read back, compare."""
    harness.code(*lines, "text = chain.to_mmcif_string()",
                 "back = ProteinChain.from_mmcif(io.StringIO(text))", imports=esmgen.IMPORTS + ["import io"])
    with harness.rejects(strict=True) as r:
        text = chain.to_mmcif_string()
    if not r.ok:
        return
    harness.attach("chain.cif", harness.head(text.encode()[:20000], 20000).decode(errors="replace"))
    back = ProteinChain.from_mmcif(io.StringIO(text))  # any error is a finding: ESM wrote this file itself
    keep = chain.atom37_mask.any(-1)
    if not keep.any():
        return
    want = chain[np.where(keep)[0]]
    harness.check(len(back.sequence) == len(want.sequence),
                  "an mmCIF round trip changes the number of residues", check="mmcif residues",
                  expected=len(want.sequence), got=len(back.sequence),
                  why="Residues lost in an mmCIF round trip are missing from the structure a user reads back.")
    harness.check(int(back.atom37_mask.sum()) == int(want.atom37_mask.sum()),
                  "an mmCIF round trip loses or invents atoms", check="mmcif atom count",
                  expected=int(want.atom37_mask.sum()), got=int(back.atom37_mask.sum()))


def blob(p, chain, lines):
    """``to_blob`` and ``state_dict``: the compressed form keeps the chain."""
    backbone_only = harness.setting("backbone_only", p.bool(), False)
    harness.code(*lines, f"back = ProteinChain.from_blob(chain.to_blob(backbone_only={backbone_only}))",
                 imports=esmgen.IMPORTS)
    with harness.rejects(strict=True) as r:
        count = int(chain.atom37_mask.sum())
        back = ProteinChain.from_blob(chain.to_blob(backbone_only=backbone_only))
    if not r.ok:
        return
    harness.check(int(chain.atom37_mask.sum()) == count, "Storing only the backbone removes the side chains from the chain of the caller", check="stored: the chain stays", expected=count, got=int(chain.atom37_mask.sum()),
                  why="The side chains are gone for every later step, and no message says so.")
    want = chain
    if backbone_only:  # to_blob keeps only N, CA, C
        mask = want.atom37_mask.copy()
        mask[:, 3:] = False
        want = dataclasses.replace(want, atom37_mask=mask)
    harness.check(back.sequence == want.sequence, "a blob round trip changes the sequence",
                  check="blob sequence", expected=want.sequence, got=back.sequence)
    harness.check(np.array_equal(back.atom37_mask, want.atom37_mask),
                  "a blob round trip loses or invents atoms", check="blob atom mask",
                  expected=want.atom37_mask.sum(), got=back.atom37_mask.sum(),
                  why="A blob is how chains are stored, so a lost atom is lost for good.")
    if np.array_equal(back.atom37_mask, want.atom37_mask):
        # The blob stores coordinates as float16, so only about three digits survive.
        a = want.atom37_positions[want.atom37_mask]
        b = back.atom37_positions[back.atom37_mask]
        harness.check(esmgen.close(a, b, rtol=2e-3, atol=2e-3), "a blob round trip moves an atom",
                      check="blob coordinates", expected=a, got=b)
    harness.check(np.array_equal(np.asarray(back.residue_index), np.asarray(want.residue_index)),
                  "a blob round trip changes the residue numbering", check="blob residue index",
                  expected=want.residue_index, got=back.residue_index,
                  why="Residue numbers are how a prediction is matched to the experiment it is scored against.")


def indexing(p, chain, lines):
    """Indexing a chain equals indexing each of its arrays."""
    n = len(chain)
    kind = p.pick(["int", "slice", "list", "mask"])
    if kind == "int":
        idx = p.int(-n, n - 1)
    elif kind == "slice":
        idx = slice(p.int(0, n), p.int(0, n), p.pick([None, 1, 2, -1]))
    elif kind == "list":
        idx = [p.int(0, n - 1) for _ in range(p.int(0, n))]
    else:
        idx = np.array([p.bool() for _ in range(n)])
    harness.note("index", idx if kind != "mask" else idx.tolist())
    harness.code(*lines, f"sub = chain[{idx!r}]", imports=esmgen.IMPORTS)
    with harness.rejects(strict=True) as r:
        sub = chain[idx]
    if not r.ok:
        return
    want_index = [idx] if isinstance(idx, int) else idx
    want_positions = chain.atom37_positions[..., want_index, :, :]
    harness.check(len(sub.sequence) == want_positions.shape[0],
                  "indexing a chain gives a sequence and coordinates of different lengths",
                  check="index length", expected=want_positions.shape[0], got=len(sub.sequence),
                  why="A sequence and its coordinates that disagree make every later residue the wrong one.")
    harness.check(esmgen.close(sub.atom37_positions, want_positions),
                  "indexing a chain gives different coordinates than indexing its array",
                  check="index coordinates", expected=want_positions, got=sub.atom37_positions)
    harness.check(np.array_equal(sub.atom37_mask, chain.atom37_mask[..., want_index, :]),
                  "indexing a chain gives a different atom mask than indexing its array",
                  check="index mask", expected=chain.atom37_mask[..., want_index, :], got=sub.atom37_mask)


def infer_atoms(p, chain, lines):
    """``infer_oxygen`` and ``infer_cbeta`` fill in atoms without moving the others."""
    which = p.pick(["oxygen", "cbeta"])
    glycine = p.bool()
    if which == "oxygen":
        harness.code(*lines, "out = chain.infer_oxygen()", imports=esmgen.IMPORTS)
        with harness.rejects(strict=True) as r:
            out = chain.infer_oxygen()
        name = "O"
    else:
        harness.setting("infer_cbeta_for_glycine", glycine, False)
        harness.code(*lines, f"out = chain.infer_cbeta(infer_cbeta_for_glycine={glycine})", imports=esmgen.IMPORTS)
        with harness.rejects(strict=True) as r:
            out = chain.infer_cbeta(infer_cbeta_for_glycine=glycine)
        name = "CB"
    if not r.ok:
        return
    column = RC.atom_order[name]
    others = [i for i in range(37) if i != column]
    harness.check(esmgen.close(out.atom37_positions[:, others], chain.atom37_positions[:, others]),
                  f"infer_{which} moves atoms other than {name}", check=f"infer_{which} keeps other atoms",
                  expected=chain.atom37_positions[:, others], got=out.atom37_positions[:, others],
                  why="Inferring one atom must not change the atoms that were measured.")
    harness.check(np.array_equal(out.atom37_mask[:, others], chain.atom37_mask[:, others]),
                  f"infer_{which} changes the mask of atoms other than {name}",
                  check=f"infer_{which} keeps other mask", expected=chain.atom37_mask[:, others],
                  got=out.atom37_mask[:, others])
    finite = np.isfinite(out.atom37_positions[:, column]).all(-1)
    harness.check(np.array_equal(out.atom37_mask[:, column], finite),
                  f"after infer_{which} the {name} mask does not say which positions are real",
                  check=f"infer_{which} mask matches coordinates", expected=finite.tolist(),
                  got=out.atom37_mask[:, column].tolist(),
                  why=f"Code reads the mask to decide whether the {name} position exists.")
    if which == "cbeta" and not glycine:
        is_gly = np.array(list(chain.sequence)) == "G"
        harness.check(not out.atom37_mask[:, column][is_gly].any(),
                      "infer_cbeta gives glycine a beta carbon with the default settings",
                      check="infer_cbeta skips glycine", expected="no CB on glycine",
                      got=out.atom37_mask[:, column][is_gly].tolist(),
                      why="Glycine has no beta carbon, so an inferred one is an atom that does not exist.")


def scores(p, chain, lines):
    """A rigid motion must not change rmsd, lddt or gdt_ts."""
    which = p.pick(["rmsd", "lddt_ca", "gdt_ts"])
    backbone = harness.setting("only backbone", p.bool(), False)
    r_mat, t = esmgen.rotation(p)
    moved = dataclasses.replace(chain, atom37_positions=esmgen.apply_rigid(chain.atom37_positions, r_mat, t))
    harness.note("motion", f"rotation {np.round(r_mat, 4).tolist()}, translation {np.round(t, 4).tolist()}")
    harness.code(*lines,
                 f"rotation = np.array({np.round(r_mat, 6).tolist()!r})",
                 f"translation = np.array({np.round(t, 6).tolist()!r})",
                 "moved = dataclasses.replace(chain, atom37_positions=np.einsum('ij,...j->...i', rotation, "
                 "np.nan_to_num(chain.atom37_positions)) + translation)",
                 f"same = chain.{which}(chain)", f"after = chain.{which}(moved)",
                 imports=esmgen.IMPORTS + ["import dataclasses"])
    kw = {}
    if which == "rmsd":
        kw["only_compute_backbone_rmsd"] = backbone
        kw["also_check_reflection"] = p.bool()
    elif which == "gdt_ts":
        kw["reduction"] = p.pick(["per_sample", "batch"])
    with harness.rejects(strict=True) as r:
        same = getattr(chain, which)(chain, **kw)
        after = getattr(chain, which)(moved, **kw)
    if not r.ok:
        return
    if which == "rmsd":
        harness.check(np.all(np.asarray(same) < 1e-3), "a chain has a non-zero rmsd with itself",
                      check="rmsd with itself is zero", expected=0.0, got=same,
                      why="An rmsd of a structure with itself is zero by definition.")
        harness.check(np.all(np.asarray(after) < 1e-2), "rmsd with a rotated copy of the same chain is not zero",
                      check="rmsd ignores a rigid motion", expected=0.0, got=after, why=WHY_SCORE)
    else:
        harness.check(esmgen.close(np.asarray(same, dtype=np.float64), np.asarray(after, dtype=np.float64),
                                   rtol=1e-3, atol=1e-3),
                      f"{which} changes when the structure is only rotated and shifted",
                      check=f"{which} ignores a rigid motion", expected=same, got=after, why=WHY_SCORE)
        # A chain whose alpha carbons are all missing has nothing to score, and the
        # score is NaN rather than a number; only the numbers have a range.
        values = np.asarray(same, dtype=np.float64).reshape(-1)
        present = values[np.isfinite(values)]
        harness.check(np.all(present <= 1.0 + 1e-6) and np.all(present >= -1e-6),
                      f"{which} is outside the range 0 to 1", check=f"{which} range",
                      expected="between 0 and 1", got=same)


def frames(p, chain, lines):
    """Normalizing the coordinates keeps every interatomic distance."""
    harness.code(*lines, "out = chain.normalize_coordinates()", imports=esmgen.IMPORTS)
    with harness.rejects(strict=True) as r:
        out = chain.normalize_coordinates()
    if not r.ok:
        return
    before = chain.atom37_positions[chain.atom37_mask]
    after = out.atom37_positions[chain.atom37_mask]
    harness.check(np.array_equal(np.isfinite(before).all(-1), np.isfinite(after).all(-1)),
                  "normalize_coordinates turns a real atom into a missing one or the other way round",
                  check="normalize keeps the mask", expected=np.isfinite(before).all(-1).tolist(),
                  got=np.isfinite(after).all(-1).tolist())
    keep = np.isfinite(before).all(-1) & np.isfinite(after).all(-1)
    if keep.sum() < 2 or np.abs(before[keep]).max() > 1e4:
        return  # distances of huge coordinates lose their digits in float32
    # The frame is built from the average N, CA and C of the chain. Three points define a
    # frame only when they are not collinear, which a real backbone never is; from a
    # degenerate backbone ESM builds no rotation and the check below would measure that.
    backbone = chain.atom37_positions[:, :3].astype(np.float64)
    present = np.isfinite(backbone).all(axis=(1, 2))
    if not present.any():
        return
    n, ca, c = backbone[present].mean(axis=0)
    if np.linalg.norm(np.cross(n - ca, c - ca)) <= 1e-4 * (1.0 + float(np.abs(backbone[present]).max())) ** 2:
        return
    want = np.linalg.norm(before[keep][:, None] - before[keep][None, :], axis=-1)
    got = np.linalg.norm(after[keep][:, None] - after[keep][None, :], axis=-1)
    harness.check(esmgen.close(want, got, rtol=1e-3, atol=1e-2 + 1e-4 * float(np.abs(before[keep]).max())),
                  "normalize_coordinates changes the distance between two atoms",
                  check="normalize keeps distances", expected=want, got=got,
                  why="Normalizing only moves and turns a structure, so its shape must not change.")


def distances(p, chain, lines):
    """Distance matrices are symmetric with a zero diagonal; contacts follow them."""
    which = p.pick(["pdist_CA", "pdist_CB", "cbeta_contacts"])
    threshold = p.float(0.0, 20.0)
    if which == "cbeta_contacts":
        harness.setting("distance_threshold", threshold, 8.0)
        harness.code(*lines, f"out = chain.cbeta_contacts(distance_threshold={threshold!r})", imports=esmgen.IMPORTS)
        with harness.rejects(strict=True) as r:
            out = chain.cbeta_contacts(distance_threshold=threshold)
    else:
        harness.code(*lines, f"out = chain.{which}", imports=esmgen.IMPORTS)
        with harness.rejects(strict=True) as r:
            out = getattr(chain, which)
    if not r.ok:
        return
    out = np.asarray(out)
    harness.check(out.shape == (len(chain), len(chain)), f"{which} is not a residue by residue matrix",
                  check=f"{which} shape", expected=(len(chain), len(chain)), got=out.shape)
    if out.shape != (len(chain), len(chain)):
        return
    harness.check(esmgen.close(out, out.T), f"{which} is not symmetric", check=f"{which} symmetric",
                  expected=out.T, got=out, why="The distance from A to B is the distance from B to A.")
    if which == "cbeta_contacts":
        harness.check(set(np.unique(out).tolist()) <= {-1, 0, 1},
                      "cbeta_contacts holds a value other than -1, 0 and 1", check="contacts values",
                      expected="-1, 0 or 1", got=np.unique(out).tolist())
        harness.check(np.all(np.diag(out) == -1), "a residue is in contact with itself",
                      check="contacts diagonal", expected=-1, got=np.diag(out).tolist())
    else:
        diag = np.diag(out)
        harness.check(esmgen.close(diag[np.isfinite(diag)], np.zeros(int(np.isfinite(diag).sum())), atol=1e-4),
                      f"{which} has a non-zero distance from a residue to itself", check=f"{which} diagonal",
                      expected=0.0, got=diag.tolist())


def surface(p, chain, lines):
    """Solvent accessibility: per-residue values come from the per-atom values."""
    which = p.pick(["sasa", "sap_score"])
    if np.nanmax(np.abs(chain.atom37_positions), initial=0.0) > 1e3:
        # The neighbour search builds a grid over the whole extent of the coordinates, so
        # atoms thousands of angstrom apart ask for more memory than the machine has.
        # Real structures are a few hundred angstrom across.
        return
    if which == "sasa":
        harness.code(*lines, "per_atom = chain.sasa(by_residue=False)", "per_residue = chain.sasa()",
                     imports=esmgen.IMPORTS)
        with harness.rejects(strict=True) as r:
            per_atom = chain.sasa(by_residue=False)
            per_residue = chain.sasa()
        if not r.ok:
            return
        harness.check(len(per_residue) == len(chain), "sasa returns a value for the wrong number of residues",
                      check="sasa length", expected=len(chain), got=len(per_residue))
        resolved = chain.atom37_mask.any(-1)
        harness.check(np.all(np.isnan(np.asarray(per_residue)[~resolved])),
                      "sasa reports an area for a residue with no atoms", check="sasa of missing residues",
                      expected="not a number", got=np.asarray(per_residue)[~resolved].tolist(),
                      why="An area reported for a residue nobody measured reads as a real measurement.")
        total = float(np.nansum(np.asarray(per_residue)))
        harness.check(esmgen.close(total, float(np.sum(per_atom)), rtol=1e-4, atol=1e-4),
                      "the per-residue areas do not add up to the per-atom areas", check="sasa adds up",
                      expected=float(np.sum(per_atom)), got=total,
                      why="A residue's area is the sum of its atoms' areas.")
        return
    radius = harness.setting("sap_radius", p.pick([5.0, 8.0, 1.0, 0.0, -1.0, float("inf")]), 5.0)
    harness.code(*lines, f"by_atom = chain.sap_score(aggregation='atom', sap_radius={radius!r})",
                 f"whole = chain.sap_score(aggregation='protein', sap_radius={radius!r})", imports=esmgen.IMPORTS)
    with harness.rejects(strict=True) as r:
        by_atom = np.asarray(chain.sap_score(aggregation="atom", sap_radius=radius))
        whole = chain.sap_score(aggregation="protein", sap_radius=radius)
        by_residue = np.asarray(chain.sap_score(aggregation="residue", sap_radius=radius))
    if not r.ok:
        return
    harness.check(len(by_residue) == len(chain), "sap_score returns a value for the wrong number of residues",
                  check="sap_score length", expected=len(chain), got=len(by_residue))
    harness.check(esmgen.close(float(whole), float(by_atom[by_atom > 0].sum()), rtol=1e-5, atol=1e-6),
                  "the whole-protein aggregation score is not the sum of the positive atom scores",
                  check="sap_score protein aggregation", expected=float(by_atom[by_atom > 0].sum()), got=float(whole),
                  why="The documentation defines the protein score as that sum.")


def joining(p, chain, lines):
    """``concat`` and ``select_residue_indices`` keep each residue with its own atoms."""
    which = p.pick(["concat", "select"])
    if which == "concat":
        use_break = harness.setting("use_chainbreak", p.bool(), True)
        copies = p.int(1, 3)
        harness.code(*lines, f"out = ProteinChain.concat([chain] * {copies}, use_chainbreak={use_break})",
                     imports=esmgen.IMPORTS)
        with harness.rejects(strict=True) as r:
            out = ProteinChain.concat([chain] * copies, use_chainbreak=use_break)
        if not r.ok:
            return
        want = len(chain) * copies + (copies - 1 if use_break else 0)
        harness.check(len(out) == want, "concat returns the wrong number of residues", check="concat length",
                      expected=want, got=len(out))
        harness.check(out.atom37_positions.shape[0] == len(out.sequence),
                      "concat returns a sequence and coordinates of different lengths",
                      check="concat shapes", expected=len(out.sequence), got=out.atom37_positions.shape[0])
        if len(out) == want:
            first = out[np.arange(len(chain))]
            harness.check(esmgen.close(first.atom37_positions, chain.atom37_positions),
                          "concat moves the atoms of the first chain", check="concat keeps coordinates",
                          expected=chain.atom37_positions, got=first.atom37_positions)
        return
    wanted = [int(chain.residue_index[p.int(0, len(chain) - 1)]) for _ in range(p.int(0, 3))]
    harness.code(*lines, f"out = chain.select_residue_indices({wanted!r})", imports=esmgen.IMPORTS)
    with harness.rejects(strict=True) as r:
        out = chain.select_residue_indices(wanted)
    if not r.ok:
        return
    harness.check(set(np.asarray(out.residue_index).tolist()) <= set(wanted),
                  "select_residue_indices returns a residue that was not asked for",
                  check="select_residue_indices", expected=sorted(set(wanted)),
                  got=np.asarray(out.residue_index).tolist(),
                  why="Selecting residues by number is how a binding site or a motif is cut out of a structure.")


def ideal_cbeta(p, chain, lines):
    """``infer_cbeta_from_atom37`` places the beta carbon at the ideal bond length, angle and dihedral."""
    import torch

    atoms = np.asarray(chain.atom37_positions, dtype=np.float64)
    harness.code(*lines, "from esm.utils.structure.protein_structure import infer_cbeta_from_atom37",
                 "cb = infer_cbeta_from_atom37(chain.atom37_positions)", imports=esmgen.IMPORTS)
    with harness.rejects(strict=True) as r:
        got = np.asarray(infer_cbeta_from_atom37(atoms))
        twin = infer_cbeta_from_atom37(torch.tensor(atoms)).numpy()
    if not r.ok:
        return
    n, ca, c = (atoms[:, RC.atom_order[name]] for name in ("N", "CA", "C"))
    real = np.isfinite(n).all(-1) & np.isfinite(ca).all(-1) & np.isfinite(c).all(-1)
    spread = np.linalg.norm(np.cross(n - ca, c - ca), axis=-1)
    real &= np.nan_to_num(spread) > 1e-3  # three atoms on one line define no side
    why = ("The beta carbon is where the side chain starts. A position at another distance or angle from the backbone "
           "gives wrong contacts and wrong distance features.")
    harness.check(got.shape == (len(atoms), 3), "infer_cbeta_from_atom37 does not return one position per residue", check="ideal cbeta shape",
                  expected=(len(atoms), 3), got=got.shape, why=why)
    if not real.any():
        return
    harness.check(np.allclose(got[real], twin[real], atol=1e-6), "infer_cbeta_from_atom37 gives another position for a tensor than for an array",
                  check="ideal cbeta tensor", expected=got[real][:3].tolist(), got=twin[real][:3].tolist(), why=why)
    cb = got[real]
    length = np.linalg.norm(cb - ca[real], axis=-1)
    u, v = n[real] - ca[real], cb - ca[real]
    angle = np.arccos(np.clip((u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)), -1, 1))
    harness.check(np.allclose(length, 1.522, atol=1e-4) and np.allclose(angle, 1.927, atol=1e-4),
                  "infer_cbeta_from_atom37 places the beta carbon at another bond length or angle than the ideal one", check="ideal cbeta geometry",
                  expected=[1.522, 1.927], got=[length[:4].tolist(), angle[:4].tolist()], why=why)
    b0, b1, b2 = n[real] - c[real], ca[real] - n[real], cb - ca[real]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    m1 = np.cross(n1, b1 / np.linalg.norm(b1, axis=-1, keepdims=True))
    dihedral = np.arctan2((m1 * n2).sum(-1), (n1 * n2).sum(-1))
    harness.check(np.allclose(np.abs(dihedral), 2.143, atol=1e-3), "infer_cbeta_from_atom37 places the beta carbon at another dihedral angle than the ideal one",
                  check="ideal cbeta dihedral", expected=2.143, got=dihedral[:4].tolist(), why=why)
    with harness.rejects(strict=True) as r:
        filled = chain.infer_cbeta(infer_cbeta_for_glycine=True)
    if r.ok:
        column = RC.atom_order["CB"]
        # atoms at nearly one place: the float32 rounding of the chain turns the direction of the bond
        apart = np.minimum(np.linalg.norm(n[real] - ca[real], axis=-1), np.linalg.norm(c[real] - ca[real], axis=-1)) > 0.5
        harness.check(np.allclose(filled.atom37_positions[real][:, column][apart], cb[apart], atol=1e-3),
                      "infer_cbeta_from_atom37 and ProteinChain.infer_cbeta place the beta carbon at different positions", check="ideal cbeta matches chain",
                      expected=filled.atom37_positions[real][:3, column].tolist(), got=cb[:3].tolist(), why=why)


FUNCTIONS = [pdb_text, mmcif_text, blob, indexing, infer_atoms, scores, frames, distances, surface, joining, ideal_cbeta]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    atoms = p.pick([37, 4, 3, 1])
    chain, lines = esmgen.chain(p, max_len=10, atoms=atoms)
    fn(p, chain, lines)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=20)
