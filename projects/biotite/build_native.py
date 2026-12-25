#!/usr/bin/env python3
"""Compile Biotite's extension modules in place, in a checkout of any version (for `biofuzz bisect`).

Biotite was built with setuptools, then Hatch, then setuptools again, and its modules moved from Cython
to Rust one by one. The build scripts of the old versions compile only into a wheel, and some need tools
that are gone. This script finds the sources instead. Most commits change one module or none, so every
Cython module is compiled once and kept for the other versions that have the same source.
"""

import hashlib
import os
import re
import shutil
import sys
from pathlib import Path

import Cython
import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

SRC, JOBS = Path("src"), os.cpu_count() or 1
CACHE = Path(os.environ.get("BIOFUZZ_NATIVE_CACHE") or Path.home() / ".cache" / "biofuzz" / "biotite-modules")


def main() -> None:
    asks = "".join(Path(f).read_text() for f in ("setup.py", "pyproject.toml") if Path(f).exists())
    old = not re.search(r"cython *>= *3", asks, re.I)
    rules = {"language_level": "2", "cpow": True} if old else {"language_level": "3"}  # Cython 3 changed integer division and powers
    Path("pyproject.toml").unlink(missing_ok=True)  # setuptools would read settings that were written for other tools
    shared = [p.read_bytes() for p in sorted(SRC.rglob("*.pxd"))]
    todo, cached = [], {}
    for pyx in sorted(SRC.rglob("*.pyx")):
        parts = [sys.version, np.__version__, Cython.__version__, str(rules), str(pyx)]
        key = hashlib.sha1("\n".join(parts).encode() + pyx.read_bytes() + b"".join(shared)).hexdigest()
        cached[pyx] = CACHE / key
        built = list(cached[pyx].glob("*.so"))
        if built:
            shutil.copy2(built[0], pyx.parent)
        else:
            todo.append(pyx)
    options = {"package_dir": {"": "src"}, "packages": ["biotite"]}
    if todo:
        modules = [Extension(".".join(p.relative_to(SRC).with_suffix("").parts), [str(p)], include_dirs=[np.get_include()],
                             extra_compile_args=["-O1", "-g0", "-w"]) for p in todo]
        options["ext_modules"] = cythonize(modules, compiler_directives=rules, nthreads=JOBS, quiet=True)
    if Path("Cargo.toml").exists():
        from setuptools_rust import RustExtension

        options["rust_extensions"] = [RustExtension("biotite.rust", "Cargo.toml", debug=False)]
    if len(options) > 2:
        setup(name="biotite", script_args=["--quiet", "build_ext", "--inplace", f"--parallel={JOBS}"], **options)
    for pyx in todo:
        cached[pyx].mkdir(parents=True, exist_ok=True)
        shutil.copy2(next(pyx.parent.glob(f"{pyx.stem}.*.so")), cached[pyx])


if __name__ == "__main__":  # Cython compiles in worker processes, which import this file
    main()
