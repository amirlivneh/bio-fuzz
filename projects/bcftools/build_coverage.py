"""Build bcftools once more with programs that record which of their lines run.

Usage: python projects/bcftools/build_coverage.py COMMIT FOLDER     (biofuzz/programs.py describes the folder)
       python projects/bcftools/build_coverage.py COMMIT --version  (the name of the build for the cache)

It needs clang, the LLVM tools and clang's profile library of one version (LLVM below). On Ubuntu:
clang-18 llvm-18 libclang-rt-18-dev. The build takes about a minute.
"""

import shutil
import sys
import tempfile
from pathlib import Path

from install import build

LLVM = "18"
RECORD = "-fprofile-instr-generate -fcoverage-mapping"


def main() -> None:
    commit, target = sys.argv[1:3]
    if target == "--version":
        print(commit[:12])
        return
    out = Path(target).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        # only bcftools records its lines, not HTSlib
        source = build(commit, Path(tmp).resolve(), f"CC=clang-{LLVM}", f"CFLAGS=-g -O1 -w {RECORD}", f"LDFLAGS={RECORD}")
        shutil.rmtree(out, ignore_errors=True)
        plugins = out / "bin" / "bcftools-plugins"
        plugins.mkdir(parents=True)
        shutil.copy2(source / "bcftools", out / "bin")
        for plugin in (source / "plugins").glob("*.so"):
            shutil.copy2(plugin, plugins)
        for folder in ("", "plugins"):
            (out / "source" / folder).mkdir(parents=True, exist_ok=True)
            for file in [*(source / folder).glob("*.c"), *(source / folder).glob("*.h")]:
                shutil.copy2(file, out / "source" / folder)
        (out / "root").write_text(str(source))
        (out / "llvm").write_text(LLVM)
    print(f"built bcftools at {commit[:10]} in {out}")


if __name__ == "__main__":
    main()
