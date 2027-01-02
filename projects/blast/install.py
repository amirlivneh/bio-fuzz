"""Install the programs of the newest BLAST+ release next to this Python. Usage: python projects/blast/install.py

``build_coverage.py`` builds the same release from source, to measure which lines the searches reach.
"""

import hashlib
import os
import platform
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

LATEST = "https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/LATEST/"
PROGRAMS = {"blastn", "blastp", "blastx", "tblastn", "tblastx", "psiblast", "makeblastdb", "blastdbcmd", "blastdb_aliastool", "blast_formatter"}


def newest(ending: str) -> str:
    """The file of the newest release on NCBI's server whose name ends this way, for example ``ncbi-blast-2.17.0+-src.tar.gz``."""
    page = urllib.request.urlopen(LATEST, timeout=60).read().decode()
    return re.search(rf'"(ncbi-blast-[\d.]+\+-{ending})"', page).group(1)


def download(name: str, folder: Path) -> Path:
    archive, digest = folder / name, hashlib.md5()
    with urllib.request.urlopen(LATEST + name, timeout=60) as src, open(archive, "wb") as dst:
        while block := src.read(1 << 20):
            digest.update(block)
            dst.write(block)
    wanted = urllib.request.urlopen(LATEST + name + ".md5", timeout=60).read().decode().split()[0]
    if digest.hexdigest() != wanted:
        raise SystemExit(f"{name}: the download is damaged")
    return archive


def main() -> None:
    system = {"Linux": "linux", "Darwin": "macosx"}[platform.system()]
    machine = {"x86_64": "x64", "arm64": "aarch64"}.get(platform.machine(), platform.machine())
    name = newest(rf"{machine}-{system}\.tar\.gz")
    bin_dir = Path(sys.executable).parent
    with tempfile.TemporaryDirectory() as tmp:
        archive = download(name, Path(tmp))
        with tarfile.open(archive) as tar:
            for member in tar:
                program = os.path.basename(member.name)
                if member.isfile() and program in PROGRAMS:
                    with tar.extractfile(member) as src, open(bin_dir / program, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    (bin_dir / program).chmod(0o755)
    print(f"installed {name} in {bin_dir}")


if __name__ == "__main__":
    main()
