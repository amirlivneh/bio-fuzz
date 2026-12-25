"""Shared by the Biotite harnesses: random sequences and structures with the source code that builds them.

Structures come in two kinds. ``atoms`` draws small free-form atom arrays (at most a dozen atoms) that
reach the corner cases of the annotations. ``residues`` joins real residues of the Chemical Component
Dictionary, so functions that need chemistry (bonds, rings, dihedral angles) have something to find.

Coordinates stay within 1000 angstrom: the grid of ``CellList`` needs memory for the whole volume
between the atoms, so two atoms that are far apart ask for tens of gigabytes.
"""

from __future__ import annotations

import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")  # Biotite warns about unusual structures, which most inputs are

NUC = "ACGT"
NUC_AMBIGUOUS = "ACGTRYWSMKHBVDN"
PROT = "ACDEFGHIKLMNPQRSTVWY"
PROT_ALL = "ACDEFGHIKLMNPQRSTVWYBZX*"
RESIDUES = ["ALA", "GLY", "SER", "CYS", "LYS", "PHE", "TRP", "PRO", "HIS", "ASP", "MSE", "HOH", "NA", "A", "G", "DC", "DT", "U", "NAG", "HEM", "ATP"]
AMINO = RESIDUES[:11]
NUCLEOTIDES = ["A", "G", "DC", "DT", "U"]
ELEMENTS = ["C", "N", "O", "H", "S", "P", "CL", "FE", "ZN", "SE"]
IMPORTS = ["import numpy as np", "import biotite.structure as struc"]


def use_ccd() -> None:
    """Point Biotite at the installed copy of the Chemical Component Dictionary (see project.yaml)."""
    path = Path(sys.prefix, "share", "biotite-ccd", "components.bcif")
    if path.exists():
        import biotite.structure.info as info

        if hasattr(info, "set_ccd_path"):
            info.set_ccd_path(path)
        else:  # older versions, replayed by `biofuzz bisect`, read it from their own folder only
            own = Path(info.__file__).with_name(path.name)
            if not own.exists():
                shutil.copy(path, own)


def mode_seeds(modes: int, each: int = 8, size: int = 400) -> list[bytes]:
    """Starting inputs for a harness whose first draw picks one of ``modes`` modes.

    ``Params`` reads integers from the end of the input, and an input that runs out of bytes gives the
    lowest value of every later draw. Without long inputs to start from, the fuzzer spends a short run
    on inputs of a few bytes, which decode to the smallest case of the first mode.
    """
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, size // (1 + k % 3), dtype=np.uint8).tobytes() + bytes([mode]) for mode in range(modes) for k in range(each)]


def letters(p, alphabet: str, lo: int, hi: int) -> str:
    n = p.int(lo, hi)
    style = p.int(0, 3)
    if style == 0:  # two letters only: many ties and repeats
        alphabet = alphabet[:2]
    elif style == 1 and n > 3:  # a repeated unit
        unit = "".join(p.pick(alphabet) for _ in range(p.int(1, 4)))
        return (unit * n)[:n]
    return "".join(p.pick(alphabet) for _ in range(n))


def related(p, text: str, alphabet: str, hi: int) -> str:
    """``text`` with a few edits, so that an alignment of the two has something to find."""
    s = list(text)
    for _ in range(p.int(0, 5)):
        kind, i = p.int(0, 2), p.int(0, len(s))
        if kind == 0 and i < len(s):
            s[i] = p.pick(alphabet)
        elif kind == 1 and i < len(s) and len(s) > 1:
            del s[i]
        elif kind == 2 and len(s) < hi:
            s.insert(i, p.pick(alphabet))
    return "".join(s)


def lit(a) -> str:
    """Source code of an array. ``float`` values are written in full, so the array is the same."""
    a = np.asarray(a)
    dtype = f"'{a.dtype.str}'" if a.dtype.kind in "US" else f"np.{a.dtype.name}" if a.dtype != bool else "bool"
    if a.size == 0:
        return f"np.zeros({a.shape}, dtype={dtype})"
    text = repr(a.tolist()).replace("nan", "np.nan").replace("inf", "np.inf") if a.dtype.kind == "f" else repr(a.tolist())
    return f"np.array({text}, dtype={dtype})"


def coords(p, n: int, limit: float = 100.0, decimals: int | None = None) -> np.ndarray:
    """``n`` positions: spread out, on a grid (equal distances), on a line, or in one tight cluster."""
    style = p.int(0, 3)
    if style == 0:
        out = np.array([[p.float(-limit, limit) for _ in range(3)] for _ in range(n)])
    elif style == 1:
        out = np.array([[float(p.int(-4, 4)) for _ in range(3)] for _ in range(n)])
    elif style == 2:
        out = np.array([[1.5 * i, float(p.int(0, 2)), 0.0] for i in range(n)])
    else:
        rng = np.random.default_rng(p.int(0, 65535))
        out = rng.normal(0, min(3.0, limit / 6), (n, 3))
    out = out.reshape(n, 3)
    if decimals is not None:
        out = np.round(out, decimals) + 0.0
    return out.astype(np.float32)


def rotation(p) -> np.ndarray:
    """A random rotation matrix, sometimes the identity or a quarter turn."""
    kind = p.int(0, 5)
    if kind == 0:
        return np.eye(3)
    if kind == 1:
        return np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    q = np.random.default_rng(p.int(0, 65535)).normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


BOND_NAMES = ["ANY", "SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE", "AROMATIC_SINGLE", "AROMATIC_DOUBLE", "AROMATIC_TRIPLE", "COORDINATION", "AROMATIC"]


def bonds(p, n: int, most: int = 12, types=tuple(BOND_NAMES)) -> list[tuple[int, int, str]]:
    """Distinct bonds (i < j, type name) between ``n`` atoms."""
    out: dict[tuple[int, int], str] = {}
    if n > 1:
        for _ in range(p.int(0, most)):
            i, j = p.int(0, n - 1), p.int(0, n - 1)
            if i != j:
                out.setdefault((min(i, j), max(i, j)), p.pick(types))
    return [(i, j, t) for (i, j), t in out.items()]


def bond_code(n: int, drawn) -> str:
    return f"struc.BondList({n}, np.array([{', '.join(f'({i}, {j}, struc.BondType.{t})' for i, j, t in drawn)}]))" if drawn else f"struc.BondList({n})"


def bond_list(n: int, drawn):
    import biotite.structure as struc

    return struc.BondList(n, np.array([(i, j, int(struc.BondType[t])) for i, j, t in drawn])) if drawn else struc.BondList(n)


def atoms(p, lo: int = 1, hi: int = 10, *, with_bonds: bool = False, sorted_chains: bool = True, names: str = "pdb", limit: float = 100.0,
          decimals: int | None = 3, bond_types=tuple(BOND_NAMES)):
    """(AtomArray, source code): atoms grouped into residues and chains, with free-form annotations."""
    import biotite.structure as struc

    n = p.int(lo, hi)
    chain, res, ins, resn, het, name, elem = [], [], [], [], [], [], []
    c, r, i_code, rn, h = "A", p.pick([1, 1, 5, -3, 998, 0]), "", p.pick(RESIDUES), False
    counter = 0
    for i in range(n):
        step = p.int(0, 5) if i else 5
        if step == 1:  # next residue
            r += p.pick([1, 1, 1, 2, 7])
            i_code = ""
        elif step == 2:  # insertion code
            i_code = chr(ord(i_code or "@") + 1) if i_code != "Z" else ""
        elif step == 3:
            c = p.pick("ABCab1") if not sorted_chains else chr(min(ord(c) + 1, 90))
            r, i_code = p.pick([1, r]), ""
        if step in (1, 2, 3):
            rn, h, counter = p.pick(RESIDUES), p.int(0, 3) == 3, 0
        e = p.pick(ELEMENTS)
        counter += 1
        chain.append(c), res.append(r), ins.append(i_code), resn.append(rn), het.append(h), elem.append(e)
        name.append(p.pick(["CA", "N", "C", "O", "P", "CB"]) if p.int(0, 3) == 3 else f"{e}{counter}")
    xyz = coords(p, n, limit, decimals)
    a = struc.AtomArray(n)
    a.coord = xyz
    a.chain_id = np.array(chain, dtype="U4")
    a.res_id = np.array(res, dtype=int)
    a.ins_code = np.array(ins, dtype="U1")
    a.res_name = np.array(resn, dtype="U5")
    a.hetero = np.array(het, dtype=bool)
    a.atom_name = np.array(name, dtype="U6")
    a.element = np.array(elem, dtype="U2")
    src = [f"atoms = struc.AtomArray({n})", f"atoms.coord = {lit(xyz)}", f"atoms.chain_id = np.array({chain!r}, dtype='U4')",
           f"atoms.res_id = np.array({res!r})", f"atoms.ins_code = np.array({ins!r}, dtype='U1')", f"atoms.res_name = np.array({resn!r}, dtype='U5')",
           f"atoms.hetero = np.array({het!r})", f"atoms.atom_name = np.array({name!r}, dtype='U6')", f"atoms.element = np.array({elem!r}, dtype='U2')"]
    if with_bonds:
        drawn = bonds(p, n, types=bond_types)
        a.bonds = bond_list(n, drawn)
        src.append(f"atoms.bonds = {bond_code(n, drawn)}")
    return a, src


def residues(p, pool=tuple(RESIDUES), lo: int = 1, hi: int = 4, hydrogens: bool | None = None):
    """(AtomArray with bonds, source code): real residues side by side in one or two chains."""
    import biotite.structure as struc
    import biotite.structure.info as info

    names = [p.pick(pool) for _ in range(p.int(lo, hi))]
    keep_h = p.bool() if hydrogens is None else hydrogens
    split = p.int(0, len(names))
    step = p.pick([4.0, 6.0, 12.0, 3.0])
    parts = []
    for i, name in enumerate(names):
        r = info.residue(name)
        r.res_id[:] = i + 1
        r.chain_id[:] = "A" if i >= split else "B"
        r.coord = r.coord + np.array([step * i, 0, 0], dtype=np.float32)
        parts.append(r)
    a = struc.concatenate(parts)
    if not keep_h:
        a = a[~np.isin(a.element, ["H", "D"])]
    src = ["parts = []", f"for i, name in enumerate({names!r}):", "    r = info.residue(name)", "    r.res_id[:] = i + 1",
           f"    r.chain_id[:] = 'A' if i >= {split} else 'B'", f"    r.coord = r.coord + np.array([{step} * i, 0, 0], dtype=np.float32)",
           "    parts.append(r)", "atoms = struc.concatenate(parts)"]
    if not keep_h:
        src.append("atoms = atoms[~np.isin(atoms.element, ['H', 'D'])]")
    return a, src


def test_structures(limit: int = 40, size: int = 400_000):
    """Paths of the small structures in Biotite's test data, smallest first."""
    from biofuzz import harness

    root = harness.upstream("tests", "structure", "data")
    if root is None:
        return []
    return sorted((f for f in root.rglob("*.bcif") if f.stat().st_size < size), key=lambda f: (f.stat().st_size, f.name))[:limit]


ANNOTATIONS = ["chain_id", "res_id", "ins_code", "res_name", "hetero", "atom_name", "element"]


def differences(a, b, atol: float = 0.0, skip=(), extra=(), with_bonds: bool = False) -> list[str]:
    """How two atom arrays (or stacks) differ, without Biotite's own ``==``."""
    out = []
    if a.coord.shape != b.coord.shape:
        return [f"coord has shape {a.coord.shape} in one and {b.coord.shape} in the other"]
    if not np.allclose(a.coord, b.coord, rtol=0, atol=atol, equal_nan=True):
        i = int(np.nanargmax(np.abs(a.coord - b.coord).reshape(-1)))
        out.append(f"coord value {i}: {a.coord.reshape(-1)[i]!r} and {b.coord.reshape(-1)[i]!r}")
    for name in [x for x in ANNOTATIONS if x not in skip] + list(extra):
        x, y = a.get_annotation(name).tolist(), b.get_annotation(name).tolist()
        if x != y:
            i = next(i for i in range(len(x)) if x[i] != y[i])
            out.append(f"{name} of atom {i}: {x[i]!r} and {y[i]!r}")
    if with_bonds:
        x = set(a.bonds.as_set()) if a.bonds is not None else None
        y = set(b.bonds.as_set()) if b.bonds is not None else None
        if x != y:
            out.append(f"bonds: {sorted(x or [])[:8]} and {sorted(y or [])[:8]}" if None not in (x, y) else f"bonds: {x} and {y}")
    return out
