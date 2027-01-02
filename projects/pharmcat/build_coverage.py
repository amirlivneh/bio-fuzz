"""Build PharmCAT once more, next to the JaCoCo agent that records which of its lines run.

Usage: python projects/pharmcat/build_coverage.py FOLDER     (biofuzz/programs.py describes the folder)
       python projects/pharmcat/build_coverage.py --version  (the commit that it would build)

It needs a JDK, version 17 or newer, and takes a few minutes. The fuzzing harness starts the programs of this
build during the coverage replay, so the folder holds the same jar and server as a normal installation.
"""

import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from install import REPO, build_jar, run

HERE = Path(__file__).resolve().parent
BRANCH = "development"
JACOCO = "0.8.13"
# Google's copy of Maven Central, because Maven Central often answers "too many requests" (see mirror.gradle).
MAVEN = "https://maven-central.storage-download.googleapis.com/maven2/org/jacoco"
AGENTS = {"jacocoagent.jar": f"{MAVEN}/org.jacoco.agent/{JACOCO}/org.jacoco.agent-{JACOCO}-runtime.jar",
          "jacococli.jar": f"{MAVEN}/org.jacoco.cli/{JACOCO}/org.jacoco.cli-{JACOCO}-nodeps.jar"}
# The agent reads only PharmCAT's own classes. The libraries in the same jar are neither recorded nor counted.
OPTIONS = "includes=org.pharmgkb.*"
START = ('java $BIOFUZZ_JAVA -cp "$BIOFUZZ_PROGRAMS/server:$BIOFUZZ_PROGRAMS/pharmcat.jar" Server < /dev/null\n')


def head() -> str:
    """The commit that the branch points at. The build is cached under this name until the branch moves."""
    answer = run("git", "ls-remote", REPO, f"refs/heads/{BRANCH}", tries=3)
    return answer.split()[0][:12]


def fetch(url: str, out: Path) -> None:
    for left in range(3, -1, -1):
        try:
            with urllib.request.urlopen(url, timeout=120) as answer:  # a fixed https address
                out.write_bytes(answer.read())
            return
        except OSError as e:
            if not left:
                raise SystemExit(f"cannot download {url}: {e}") from e
            time.sleep(20)


def main() -> None:
    if sys.argv[1] == "--version":
        print(head())
        return
    out = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp_s:
        source = Path(tmp_s) / "PharmCAT"
        run("git", "clone", "-q", "--filter=blob:none", "--no-checkout", REPO, source, tries=3)
        run("git", "checkout", "-q", head(), cwd=source, tries=3)
        build_jar(source)
        shutil.rmtree(out, ignore_errors=True)
        (out / "bin" / "server").mkdir(parents=True)
        (out / "jacoco").mkdir()
        jar, = (source / "build" / "libs").glob("*-all.jar")
        shutil.copy2(jar, out / "bin" / "pharmcat.jar")
        shutil.copytree(source / "build" / "classes" / "java" / "main", out / "classes")
        shutil.copytree(source / "src" / "main" / "java", out / "source",
                        ignore=lambda at, names: [n for n in names if not Path(at, n).is_dir() and not n.endswith(".java")])
    subprocess.run(["javac", "-cp", str(out / "bin" / "pharmcat.jar"), "-d", str(out / "bin" / "server"),
                    str(HERE / "TestUtils.java"), str(HERE / "Server.java")], check=True)
    for name, url in AGENTS.items():
        fetch(url, out / "jacoco" / name)
    (out / "jacoco" / "options").write_text(OPTIONS)
    (out / "start").write_text(START)
    print(f"built PharmCAT in {out}")


if __name__ == "__main__":
    main()
