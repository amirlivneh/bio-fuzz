"""Build the newest BLAST+ release from source with programs that record which of their lines run.

Usage: python projects/blast/build_coverage.py FOLDER     (biofuzz/programs.py describes the folder)
       python projects/blast/build_coverage.py --version  (the release that it would build)

It needs clang, the LLVM tools and clang's profile library of one version (LLVM below). On Ubuntu:
clang-18 llvm-18 libclang-rt-18-dev. A machine with 4 CPUs needs 30 to 60 minutes for the build.
"""

import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from install import PROGRAMS, download, newest

LLVM = "18"
# GitHub keeps the finished build until the release or the text of this file changes. After a change of PROGRAMS, change this date: 2027-01-02.
# BLAST's own code. The rest of NCBI's C++ toolkit (files, networks, data types) is neither recorded nor counted.
OWN = ["algo/blast", "app/blast", "app/blastdb", "objtools/blast", "objtools/align_format"]
SOURCES = {".c", ".cpp", ".h", ".hpp", ".inl"}
OPTIONS = ["--without-debug", "--without-optimization", "--without-openmp", "--without-vdb", "--without-ngs", "--without-gnutls",
           "--without-boost", "--without-pcre", "--with-static", "--without-dll"]


def main() -> None:
    name = newest(r"src\.tar\.gz")
    if sys.argv[1] == "--version":
        print(re.search(r"[\d.]+\d", name).group())
        return
    out = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s).resolve()
        with tarfile.open(download(name, tmp)) as tar:
            tar.extractall(tmp / "source", filter="data")
        root = next((tmp / "source").iterdir()) / "c++"
        own = tmp / "own.list"
        own.write_text("[clang]\ndefault:skip\n" + "".join(f"source:*/{folder}/*=allow\n" for folder in OWN))
        flags = f"-fprofile-instr-generate -fcoverage-mapping -fprofile-list={own} -Wno-everything"
        env = {**os.environ, "CC": f"clang-{LLVM}", "CXX": f"clang++-{LLVM}", "CFLAGS": flags, "CXXFLAGS": flags,
               "LDFLAGS": "-fprofile-instr-generate", "LLVM_PROFILE_FILE": os.devnull}  # the build starts some of its own programs
        subprocess.run(["./configure", *OPTIONS], cwd=root, env=env, check=True)
        build = root / "ReleaseMT" / "build"
        settings = build / "Makefile.mk"
        settings.write_text(re.sub(r"(?<=\s)-nopie\b", "-no-pie", settings.read_text()))  # clang does not know GCC's old spelling
        subprocess.run(["make", f"-j{(os.cpu_count() or 1) + 1}", "all_r"], cwd=build, env=env, check=True)

        shutil.rmtree(out, ignore_errors=True)
        (out / "bin").mkdir(parents=True)
        for program in sorted(PROGRAMS):
            shutil.copy2(root / "ReleaseMT" / "bin" / program, out / "bin" / program)  # not stripped: that removes the map of the lines
        for top in ("src", "include"):
            for folder in OWN:
                if (root / top / folder).is_dir():
                    shutil.copytree(root / top / folder, out / "source" / top / folder, dirs_exist_ok=True,
                                    ignore=lambda at, names: [n for n in names if not Path(at, n).is_dir() and Path(n).suffix not in SOURCES])
        (out / "root").write_text(str(root))
        (out / "llvm").write_text(LLVM)
    print(f"built {name} in {out}")


if __name__ == "__main__":
    main()
