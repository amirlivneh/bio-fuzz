"""Install the programs of the newest BLAST+ release next to this Python. Usage: python projects/blast/install.py"""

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
PROGRAMS = {"blastn", "blastp", "blastx", "tblastn", "tblastx", "makeblastdb", "blastdbcmd", "blastdb_aliastool", "blast_formatter"}


def main() -> None:
    system = {"Linux": "linux", "Darwin": "macosx"}[platform.system()]
    machine = {"x86_64": "x64", "arm64": "aarch64"}.get(platform.machine(), platform.machine())
    page = urllib.request.urlopen(LATEST, timeout=60).read().decode()
    name = re.search(rf'"(ncbi-blast-[\d.]+\+-{machine}-{system}\.tar\.gz)"', page).group(1)
    bin_dir = Path(sys.executable).parent
    with tempfile.TemporaryDirectory() as tmp:
        archive, digest = Path(tmp, name), hashlib.md5()
        with urllib.request.urlopen(LATEST + name, timeout=60) as src, open(archive, "wb") as dst:
            while block := src.read(1 << 20):
                digest.update(block)
                dst.write(block)
        wanted = urllib.request.urlopen(LATEST + name + ".md5", timeout=60).read().decode().split()[0]
        if digest.hexdigest() != wanted:
            raise SystemExit(f"{name}: the download is damaged")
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
