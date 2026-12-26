"""Random proteins, coordinates and sequences shared by the ESM harnesses.

Every builder returns the object together with the lines that rebuild it from literals,
so each finding carries a standalone reproducer.
"""

import numpy as np

from biofuzz import harness

IMPORTS = [
    "import numpy as np",
    "import torch",
    "from esm.utils.structure.protein_chain import ProteinChain",
]

# The 20 canonical residues. X stands for anything else and has no side chain table.
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Backbone atoms come first in the atom37 layout, so a chain with only these is a
# backbone-only structure, which much of the structure code treats as its own case.
BACKBONE = ["N", "CA", "C", "O"]


def seeds(functions: int, per_function: int = 4):
    """Starting inputs: a few of each size for every function of a harness.

    The fuzzer starts from short inputs and grows them slowly. A harness that builds a
    model or a complex needs a few hundred bytes before it draws anything but defaults,
    so these inputs put every function on its interesting paths in the first minute. The
    function is the first value drawn, which the input holds in its last byte.
    """
    import random

    out = []
    for function in range(functions):
        for index in range(per_function):
            rng = random.Random(function * 1000 + index)
            size = (24, 96, 256, 600)[index % 4]
            out.append(bytes(rng.randrange(256) for _ in range(size)) + bytes([function]))
    return out


def sequence(p, length: int) -> str:
    """A protein sequence: one repeated residue, the canonical set, or free letters."""
    style = p.int(0, 2)
    harness.feature("sequence", "style", style)
    if style == 0:
        return p.pick(AMINO_ACIDS) * length
    if style == 1:
        return "".join(p.pick(AMINO_ACIDS) for _ in range(length))
    return "".join(p.pick(AMINO_ACIDS + "XG") for _ in range(length))


def _layout(length: int, atoms: int) -> np.ndarray:
    """A fixed place for every atom, so that a short input does not put all atoms on one point.

    The residues follow a helix with 3.8 Angstrom between neighbors, and the atoms of a residue lie around its CA.
    """
    around = np.random.default_rng(0).normal(scale=1.5, size=(37, 3))[:atoms]
    around[:4] = [[-0.5, 1.4, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.1, -1.0, 0.3]][:atoms]  # N, CA, C, O
    i = np.arange(length)[:, None]
    trace = np.concatenate([2.3 * np.cos(1.745 * i), 2.3 * np.sin(1.745 * i), 1.5 * i], axis=1)
    return (trace[:, None] + around).astype(np.float32)


def coordinates(p, length: int, atoms: int = 37):
    """``[length, atoms, 3]`` coordinates, with missing atoms as NaN.

    Real structures have gaps: residues no experiment resolved, side chains that were
    not modelled, and whole atoms at infinity where a chain breaks. A structure tool
    must give the same answer for the atoms that are there whatever is missing, so the
    mask is drawn as part of the input.
    """
    scale = p.pick([10.0, 1.0, 30.0, 0.1, 100.0])
    coords = np.asarray(p.floats(length * atoms * 3, -scale, scale), dtype=np.float32)
    coords = coords.reshape(length, atoms, 3) + _layout(length, atoms)
    missing = p.int(0, 3)
    harness.feature("coords", "missing", missing, "atoms", atoms)
    if missing == 1:  # only the backbone is resolved
        coords[:, len(BACKBONE):] = np.nan
    elif missing == 2:  # whole residues are missing
        for i in range(length):
            if p.bool():
                coords[i] = np.nan
    elif missing == 3:  # single atoms are missing
        for i in range(length):
            for j in range(atoms):
                if p.int(0, 7) == 7:
                    coords[i, j] = np.nan
    if not np.isfinite(coords).any():  # a structure without any atom is not a structure
        coords[0] = _layout(length, atoms)[0]
    harness.setting("coordinate scale", scale, 10.0)
    harness.profile("coords", coords[np.isfinite(coords)])
    return coords


def chain(p, min_len: int = 1, max_len: int = 12, atoms: int = 37):
    """A :class:`ProteinChain` and the lines that rebuild it."""
    from esm.utils.structure.protein_chain import ProteinChain

    length = max(p.int(min_len, max_len), min(3, max_len))
    seq = sequence(p, length)
    coords = coordinates(p, length, atoms)
    if atoms < 37:
        full = np.full((length, 37, 3), np.nan, dtype=np.float32)
        full[:, :atoms] = coords
        coords = full
    residue_index = np.arange(1, length + 1)
    if p.bool():  # gaps and repeats in the residue numbering, as deposited files have
        residue_index = np.cumsum(np.array([p.int(1, 3) for _ in range(length)]))
    insertion_code = np.array([""] * length, dtype="<U4")
    if p.int(0, 3) == 3:
        insertion_code = np.array([p.pick(["", "A", "B"]) for _ in range(length)], dtype="<U4")
    confidence = np.asarray(p.floats(length, 0.0, 1.0), dtype=np.float32)
    lines = [
        f"sequence = {seq!r}",
        f"positions = np.array({np.round(coords, 4).tolist()!r}, dtype=np.float32)",
        f"chain = ProteinChain.from_atom37(positions, sequence=sequence, "
        f"residue_index=np.array({residue_index.tolist()!r}), "
        f"confidence=np.array({np.round(confidence, 4).tolist()!r}, dtype=np.float32))",
    ]
    out = ProteinChain.from_atom37(
        coords,
        id=p.pick(["", "test", "1abc"]),
        sequence=seq,
        chain_id=p.pick(["A", "B", "AA"]),
        residue_index=residue_index,
        insertion_code=insertion_code,
        confidence=confidence,
    )
    if not np.array_equal(out.insertion_code, insertion_code):
        lines.append(f"chain = dataclasses.replace(chain, insertion_code=np.array({insertion_code.tolist()!r}))")
    harness.note("chain", f"{length} residues, {int(out.atom37_mask.sum())} atoms, sequence {seq}")
    return out, lines


def rotation(p):
    """A rotation matrix and a translation: a rigid motion every score must ignore."""
    angles = p.floats(3, -np.pi, np.pi)
    t = np.asarray(p.floats(3, -50.0, 50.0), dtype=np.float64)
    out = np.eye(3)
    for axis, angle in enumerate(angles):
        c, s = np.cos(angle), np.sin(angle)
        r = np.eye(3)
        i, j = [k for k in range(3) if k != axis]
        r[i, i] = r[j, j] = c
        r[i, j], r[j, i] = -s, s
        out = out @ r
    return out, t


def apply_rigid(coords, r, t):
    """``coords`` rotated and translated, keeping NaN and infinity where they are."""
    out = np.einsum("ij,...j->...i", r, np.nan_to_num(coords, nan=0.0)) + t
    return np.where(np.isfinite(coords), out, coords).astype(coords.dtype)


def close(a, b, rtol: float = 1e-4, atol: float = 1e-5) -> bool:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
