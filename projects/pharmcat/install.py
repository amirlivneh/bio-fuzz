"""Build PharmCAT and the test server next to this Python. Usage: python projects/pharmcat/install.py COMMIT

It needs a JDK, version 17 or newer. The result is the folder ``pharmcat`` in the environment of this Python: ``pharmcat.jar``,
``server/`` (Server.java, compiled), ``sources/`` (for the coverage report) and ``version``.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = "https://github.com/PharmGKB/PharmCAT"
HERE = Path(__file__).resolve().parent


def run(*command, cwd=None, tries: int = 1) -> str:
    for left in range(tries - 1, -1, -1):
        done = subprocess.run([str(x) for x in command], cwd=cwd, stdout=subprocess.PIPE, text=True, check=False)
        if done.returncode == 0:
            return done.stdout.strip()
        if left:
            time.sleep(20)  # Maven Central sometimes answers "too many requests"
    raise SystemExit(f"{command[0]} failed with code {done.returncode}")


def main() -> None:
    home = Path(sys.prefix) / "pharmcat"
    with tempfile.TemporaryDirectory() as tmp_s:
        source = Path(tmp_s) / "PharmCAT"
        run("git", "clone", "-q", "--filter=blob:none", "--no-checkout", REPO, source, tries=3)
        run("git", "checkout", "-q", sys.argv[1], cwd=source, tries=3)
        version = run("git", "describe", "--tags", cwd=source)
        # The repository's own Gradle wrapper names the version of Gradle.
        run("./gradlew", "-q", "--no-daemon", "shadowJar", cwd=source, tries=4)
        shutil.rmtree(home, ignore_errors=True)
        (home / "server").mkdir(parents=True)
        jar, = (source / "build" / "libs").glob("*-all.jar")
        shutil.copy2(jar, home / "pharmcat.jar")
        shutil.copytree(source / "src" / "main" / "java", home / "sources")
        (home / "version").write_text(version + "\n")
    run("javac", "-cp", home / "pharmcat.jar", "-d", home / "server", HERE / "Server.java")
    script = Path(sys.executable).parent / "pharmcat-version"
    script.write_text(f"#!/bin/sh\ncat '{home}/version'\n")
    os.chmod(script, 0o755)
    print(f"installed PharmCAT {version} in {home}")


if __name__ == "__main__":
    main()
