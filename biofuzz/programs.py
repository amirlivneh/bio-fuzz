"""Line coverage of a project that is tested as released programs (``release_command`` in project.yaml).

Fuzzing starts the programs that the project publishes, and those do not record which lines run. The project's
``coverage_build`` command therefore builds the same release once more, with clang's source-based coverage, into
``coverage-programs/<project>/``:

* ``bin/``: the programs, under the names of the released ones, and their plugins in folders;
* ``source/``: the source files that count as the project's own code;
* ``root``: the folder where the source was compiled (the reports name files relative to it);
* ``llvm``: the major version of LLVM that compiled them, because its tools must read the recorded data.

Only the coverage replay after fuzzing uses these programs. The harness finds them through ``BIOFUZZ_PROGRAMS``.
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
from pathlib import Path

FOLDER = "coverage-programs"
START_SECONDS = 60  # most time for a program to print its version

Lines = dict[str, tuple[set[int], set[int]]]  # file: (lines that ran, lines that did not)


def folder(project) -> Path | None:
    """The coverage build of ``project``, or None when there is none on this machine."""
    path = Path(FOLDER) / project.name
    return path.resolve() if (path / "bin").is_dir() else None


def environment(build: Path, profiles: Path) -> dict[str, str]:
    """Variables that make a harness start the programs of ``build``, which then record their lines in ``profiles``.

    ``%4m`` keeps four files for each program. Every run adds its counts to one of them, so the folder stays small.
    """
    return {"BIOFUZZ_PROGRAMS": str(build / "bin"), "LLVM_PROFILE_FILE": str(profiles / "%4m.profraw")}


def _tool(build: Path, name: str) -> str:
    version = (build / "llvm").read_text().strip()
    return shutil.which(f"{name}-{version}") or name


def _run(*command) -> str:
    done = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{Path(command[0]).name} failed: {done.stderr[-2000:]}")
    return done.stdout


def start_all(build: Path, profiles: Path) -> None:
    """Start every program without work to do. These lines run in every search, like the import of a Python package."""
    env = {**os.environ, **environment(build, profiles)}
    for program in sorted(p for p in (build / "bin").iterdir() if p.is_file()):
        subprocess.run([str(program), "-version"], env=env, capture_output=True, timeout=START_SECONDS)


def parse_lcov(text: str, root: str) -> Lines:
    """The lines of each file under ``root`` in an lcov report."""
    files: Lines = {}
    ran: set[int] | None = None
    missed: set[int] = set()
    for line in text.splitlines():
        if line.startswith("SF:"):
            name = os.path.normpath(line[3:])
            ran = missed = set()
            if name.startswith(root + "/"):
                ran, missed = files.setdefault(name[len(root) + 1:], (set(), set()))
            else:
                ran = None
        elif line.startswith("DA:") and ran is not None:
            number, count = line[3:].split(",")[:2]
            (ran if int(count) else missed).add(int(number))
    return {name: (ran, missed - ran) for name, (ran, missed) in files.items()}


def read_lines(build: Path, profiles: Path) -> Lines | None:
    """The lines that the recorded runs executed, or None when no run was recorded."""
    recorded = sorted(profiles.glob("*.profraw"))
    if not recorded:
        return None
    merged = profiles / "all.profdata"
    _run(_tool(build, "llvm-profdata"), "merge", "-sparse", "-failure-mode=all", "-o", merged, *recorded)
    first, *others = sorted(p for p in (build / "bin").rglob("*") if p.is_file())
    objects = [arg for program in others for arg in ("-object", program)]
    report = _run(_tool(build, "llvm-cov"), "export", "-format=lcov", f"-instr-profile={merged}", first, *objects)
    # The recorded files include the headers of other libraries, for their inline functions.
    return {name: ran for name, ran in parse_lcov(report, (build / "root").read_text().strip()).items() if (build / "source" / name).is_file()}


STYLE = """<style>body{font:14px system-ui,sans-serif;margin:24px}pre{font:12px/1.45 ui-monospace,monospace;tab-size:4}
b{font-weight:400;background:#c9efd0}i{font-style:normal;background:#f8d0cd}td,th{padding:2px 12px;text-align:right}
td:first-child,th:first-child{text-align:left}@media(prefers-color-scheme:dark){body{background:#161616;color:#ddd}
a{color:#8ab4f8}b{background:#174a24}i{background:#5a2320}}</style>"""


def _page(title: str, body: str) -> str:
    return f"<!doctype html><meta charset=utf-8><title>{html.escape(title)}</title>{STYLE}<h1>{html.escape(title)}</h1>{body}"


def write_html(build: Path, lines: Lines, out: Path, title: str) -> None:
    """An index of the files, and a page for each file with at least one line that ran.

    One element spans each run of equal lines, because the dashboard keeps these pages for every target and
    GitHub Pages limits the size of a site.
    """
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    rows = []
    for number, (name, (ran, missed)) in enumerate(sorted(lines.items())):
        label = html.escape(name)
        if ran:
            parts, open_tag = [], ""
            for at, text in enumerate((build / "source" / name).read_text(errors="replace").splitlines(), 1):
                tag = "b" if at in ran else "i" if at in missed else ""
                if tag != open_tag:
                    parts.append((f"</{open_tag}>" if open_tag else "") + (f"<{tag}>" if tag else ""))
                    open_tag = tag
                parts.append(f"{at:5} {html.escape(text, quote=False)}\n")
            parts.append(f"</{open_tag}>" if open_tag else "")
            legend = "<p><a href=index.html>All files</a> · <b>ran</b> · <i>did not run</i></p>"
            (out / f"{number}.html").write_text(_page(name, f"{legend}<pre>{''.join(parts)}</pre>"))
            label = f"<a href={number}.html>{label}</a>"
        total = len(ran) + len(missed)
        rows.append(f"<tr><td>{label}<td>{len(ran)}<td>{total}<td>{100 * len(ran) / max(total, 1):.0f}%")
    table = "<table><tr><th>File<th>Lines that ran<th>Lines<th>Share" + "".join(rows) + "</table>"
    (out / "index.html").write_text(_page(title, table))
