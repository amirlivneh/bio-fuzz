#!/usr/bin/env python3
"""Fuzz Biotite's trajectory files (XTC, TRR, DCD, NetCDF) against plain NumPy slicing.

Each input is a short trajectory, a format and a way to read it. Checks:

1. Coordinates, box and time are the same after writing and reading, up to the precision of the format.
2. Reading with ``start``, ``stop``, ``step``, ``chunk_size`` and ``atom_i`` equals slicing the whole trajectory.
3. Reading and writing frame by frame gives the same as the whole file at once.
"""

import functools
import os
import subprocess
import sys
import tempfile

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc
    import biotite.structure.io.dcd as dcd
    import biotite.structure.io.netcdf as netcdf
    import biotite.structure.io.trr as trr
    import biotite.structure.io.xtc as xtc

KINDS = {"xtc": xtc.XTCFile, "trr": trr.TRRFile, "dcd": dcd.DCDFile, "netcdf": netcdf.NetCDFFile}
IMPORTS = [*btgen.IMPORTS, "import biotite.structure.io.xtc as xtc", "import biotite.structure.io.trr as trr", "import biotite.structure.io.dcd as dcd", "import biotite.structure.io.netcdf as netcdf"]
WHY = "An analysis of a simulation reads part of a trajectory; a shifted or repeated frame gives wrong results without an error."
PATH = os.path.join(tempfile.mkdtemp(prefix="biotite-traj-"), "t")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    kind = harness.setting("format", p.pick(list(KINDS)), "xtc")
    cls = KINDS[kind]
    if kind == "trr" and p.int(0, 30) == 30:
        return trr_subset()
    frames, n = p.int(1, 12), p.pick([1, 3, 9, 10, 25])
    rng = np.random.default_rng(p.int(0, 65535))
    coord = (np.round(rng.normal(0, p.pick([1.0, 20.0]), (frames, n, 3)), 2) + np.arange(frames)[:, None, None]).astype(np.float32)
    box = np.repeat((np.diag([30.0, 40.0, 50.0]) if p.bool() else np.array([[50.0, 0, 0], [10.0, 40, 0], [5.0, 6, 30]]))[None], frames, axis=0).astype(np.float32) if p.bool() else None
    time = np.arange(frames, dtype=np.float32) * p.pick([1.0, 0.5, 10.0]) if p.bool() and kind != "dcd" else None  # DCD files have no time
    path = f"{PATH}.{kind}"
    name = f"{kind}.{cls.__name__}"
    harness.code(f"coord = {btgen.lit(coord)}", f"box = {None if box is None else btgen.lit(box)}", f"time = {None if time is None else btgen.lit(time)}", f"file = {name}()", "file.set_coord(coord)", "file.set_box(box)",
                 "file.set_time(time)", f"file.write('out.{kind}')", imports=IMPORTS)
    if p.bool():
        file = cls()
        file.set_coord(coord), file.set_box(box), file.set_time(time)
        file.write(path)
    else:
        harness.code(f"{name}.write_iter('out.{kind}', coord, box, time)")
        cls.write_iter(path, list(coord), None if box is None else list(box), None if time is None else list(time))
    tol = 6e-3 if kind == "xtc" else 1e-4
    whole = cls.read(path)
    compare(kind, "read", tol, coord, box, time, whole.get_coord(), whole.get_box(), whole.get_time())
    start, stop = p.pick([None, 0, p.int(0, frames - 1)]), None
    if p.bool():
        stop = p.int((start or 0) + 1, frames + 1)
    step, chunk = p.pick([None, 1, 2, 3, 5]), p.pick([None, 1, 2, 3, 100])
    atom_i = np.array(sorted({p.int(0, n - 1) for _ in range(3)})) if p.int(0, 2) == 2 else None
    for key, value in (("start", start), ("stop", stop), ("step", step), ("chunk_size", chunk), ("atom_i", None if atom_i is None else atom_i.tolist())):
        harness.setting(key, value, None)
    harness.code(f"options = dict(start={start}, stop={stop}, step={step}, atom_i={None if atom_i is None else btgen.lit(atom_i)})", f"part = {name}.read('out.{kind}', chunk_size={chunk}, **options)",
                 "print(part.get_coord()[:, 0])", f"print([c[0] for c, _, _ in {name}.read_iter('out.{kind}', **options)])")
    if kind == "trr" and step not in (None, 1) and atom_i is not None:
        return  # see trr_subset
    options = dict(start=start, stop=stop, step=step, atom_i=atom_i)
    cut = slice(start, stop, step)
    want = whole.get_coord()[cut] if atom_i is None else whole.get_coord()[cut][:, atom_i]
    some = lambda a: None if a is None else a[cut]  # noqa: E731
    boxes, times = some(whole.get_box()), some(whole.get_time())
    part = cls.read(path, chunk_size=chunk, **options)
    compare(kind, "read with options", 1e-6, want, boxes, times, part.get_coord(), part.get_box(), part.get_time())
    single = list(cls.read_iter(path, **options))
    glue = lambda k: None if not single or single[0][k] is None else np.stack([s[k] for s in single])  # noqa: E731
    compare(kind, "read_iter", 1e-6, want, boxes, times, glue(0), glue(1), glue(2))
    size = p.int(1, 4)
    harness.code(f"print([c[:, 0] for c, _, _ in {name}.read_iter('out.{kind}', stack_size={size}, **options)])")
    stacks = list(cls.read_iter(path, stack_size=size, **options))
    join = lambda k: None if not stacks or stacks[0][k] is None else np.concatenate([s[k] for s in stacks])  # noqa: E731
    compare(kind, "read_iter with stack_size", 1e-6, want, boxes, times, join(0), join(1), join(2))
    harness.check(all(len(s[0]) == size for s in stacks[:-1]), "read_iter gives stacks of another size", check=f"{kind}: stack size", expected=size, got=[len(s[0]) for s in stacks], why=WHY)
    template = struc.AtomArray(n)
    a = whole.get_structure(template)
    harness.check(a.coord.shape == coord.shape and np.array_equal(a.coord, whole.get_coord()), "get_structure gives other coordinates than get_coord", check=f"{kind}: get_structure", why=WHY)


TRR_SUBSET = """\
import tempfile
import numpy as np
from biotite.structure.io.trr import TRRFile
file = TRRFile()
file.set_coord(np.zeros((7, 25, 3), dtype=np.float32))
path = tempfile.mkdtemp() + "/out.trr"
file.write(path)
for _ in range(20):
    TRRFile.read(path, step=3, atom_i=np.array([0]))
"""


@functools.lru_cache(maxsize=None)
def run_trr_subset():
    env = {**os.environ, "GLIBC_TUNABLES": "glibc.malloc.check=3"}  # stop at the first damaged block
    return subprocess.run([sys.executable, "-c", TRR_SUBSET], env=env, capture_output=True).returncode


def trr_subset():
    """Reading some atoms of every n-th TRR frame writes outside of its memory, so another process tries it."""
    harness.code(TRR_SUBSET)
    code = run_trr_subset()
    harness.check(code == 0, "Reading selected atoms of every n-th frame of a TRR file corrupts memory", check="trr: step with atom_i", expected="exit code 0", got=f"exit code {code}",
                  why="The process crashes at this call or at any later one, or continues with damaged data.")


def compare(kind, what, tol, coord, box, time, c, b, t):
    ok = c is not None and c.shape == coord.shape and np.allclose(c, coord, atol=tol + 4e-7 * float(np.abs(coord).max(initial=0)))
    harness.check(ok, f"{what} gives other coordinates ({kind})", check=f"{kind}: {what}", expected=coord[:, 0].tolist(), got=None if c is None else c[:, 0].tolist(), why=WHY)
    if box is not None:
        ok = b is not None and b.shape == box.shape and np.allclose(b, box, atol=2e-3)
        harness.check(ok, f"{what} gives another box ({kind})", check=f"{kind}: {what} box", expected=box[0].tolist(), got=None if b is None else b[0].tolist(), why=WHY)
    if time is not None:
        ok = t is not None and len(t) == len(time) and np.allclose(t, time, atol=1e-3)
        harness.check(ok, f"{what} gives other times ({kind})", check=f"{kind}: {what} time", expected=time.tolist(), got=None if t is None else np.asarray(t).tolist(), why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(len(KINDS)))
