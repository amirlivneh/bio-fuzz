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
            time.sleep(20)
    raise SystemExit(f"{command[0]} failed with code {done.returncode}")


def build_jar(source: Path) -> None:
    """Build the jar with the copy of Maven Central that mirror.gradle names. The second try does without the copy."""
    gradle = ["./gradlew", "-q", "--no-daemon", "shadowJar"]  # the repository's wrapper names the version of Gradle
    for options in (["-I", HERE / "mirror.gradle"], []):
        try:
            run(*gradle, *options, cwd=source)
            return
        except SystemExit:
            time.sleep(20)
    run(*gradle, "-I", HERE / "mirror.gradle", cwd=source, tries=2)


def main() -> None:
    home = Path(sys.prefix) / "pharmcat"
    with tempfile.TemporaryDirectory() as tmp_s:
        source = Path(tmp_s) / "PharmCAT"
        run("git", "clone", "-q", "--filter=blob:none", "--no-checkout", REPO, source, tries=3)
        run("git", "checkout", "-q", sys.argv[1], cwd=source, tries=3)
        version = run("git", "describe", "--tags", cwd=source)
        build_jar(source)
        shutil.rmtree(home, ignore_errors=True)
        (home / "server").mkdir(parents=True)
        jar, = (source / "build" / "libs").glob("*-all.jar")
        shutil.copy2(jar, home / "pharmcat.jar")
        shutil.copytree(source / "src" / "main" / "java", home / "sources")
        (home / "version").write_text(version + "\n")
    run("javac", "-cp", home / "pharmcat.jar", "-d", home / "server", HERE / "TestUtils.java", HERE / "Server.java")
    script = Path(sys.executable).parent / "pharmcat-version"
    script.write_text(f"#!/bin/sh\ncat '{home}/version'\n")
    os.chmod(script, 0o755)
    print(f"installed PharmCAT {version} in {home}")


if __name__ == "__main__":
    main()
