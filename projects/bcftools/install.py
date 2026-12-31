"""Build bcftools from its development branch and install it next to this Python. Usage: python projects/bcftools/install.py COMMIT

bcftools is compiled together with HTSlib, its library for reading files. Both come from their development branches, as in the
project's own CI. ``build_coverage.py`` builds the same commit once more, to measure which lines the tests reach.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPOS = "https://github.com/samtools/"
WITHOUT = ["--disable-libcurl", "--disable-lzma", "--disable-bz2"]  # for the network and CRAM files, which no test needs


def run(*command, cwd: Path, **more) -> str:
    return subprocess.run([str(x) for x in command], cwd=cwd, check=True, text=True, **more).stdout or ""


def checkout(name: str, commit: str, folder: Path) -> Path:
    path = folder / name
    path.mkdir(parents=True)
    run("git", "init", "-q", cwd=path)
    run("git", "fetch", "-q", "--depth", "1", REPOS + name, commit, cwd=path)
    run("git", "checkout", "-q", "FETCH_HEAD", cwd=path)
    return path


def build(commit: str, folder: Path, *make) -> Path:
    """The source folder of bcftools with the compiled program and its plugins."""
    if not Path("/usr/include/zlib.h").exists() and shutil.which("apt-get"):
        run("sudo", "apt-get", "install", "-y", "-q", "zlib1g-dev", "autoconf", cwd=folder)
    htslib = checkout("htslib", "develop", folder)
    run("git", "submodule", "update", "-q", "--init", "--depth", "1", cwd=htslib)
    run("autoreconf", "-i", cwd=htslib, stderr=subprocess.DEVNULL)
    jobs = f"-j{os.cpu_count() or 1}"
    run("./configure", *WITHOUT, cwd=htslib, stdout=subprocess.DEVNULL)
    run("make", jobs, "lib-static", "bgzip", "tabix", cwd=htslib, stdout=subprocess.DEVNULL)
    source = checkout("bcftools", commit, folder)
    run("make", jobs, *make, "bcftools", "plugins", cwd=source, stdout=subprocess.DEVNULL)
    return source


def copy(source: Path, to: Path) -> None:
    to.mkdir(parents=True, exist_ok=True)
    program = to / "bcftools"
    program.unlink(missing_ok=True)
    shutil.copy2(source / "bcftools", program)
    for tool in ("bgzip", "tabix"):
        shutil.copy2(source.parent / "htslib" / tool, to / tool)
    plugins = to / "bcftools-plugins"
    shutil.rmtree(plugins, ignore_errors=True)
    plugins.mkdir()
    for plugin in (source / "plugins").glob("*.so"):
        shutil.copy2(plugin, plugins)


def main() -> None:
    commit = sys.argv[1] if len(sys.argv) > 1 else "develop"
    with tempfile.TemporaryDirectory() as tmp:
        copy(build(commit, Path(tmp)), Path(sys.executable).parent)
    print(f"installed bcftools at {commit[:10]} in {Path(sys.executable).parent}")


if __name__ == "__main__":
    main()
