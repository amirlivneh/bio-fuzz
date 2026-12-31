"""Line coverage of released programs, from a second build that records its lines."""

import json

from biofuzz import campaign, programs
from biofuzz.project import load_project
from conftest import FIXTURES

LCOV = """SF:/build/c++/src/algo/blast/a.c
FN:1,main
DA:1,5
DA:2,0
DA:4,18446744073709551615
end_of_record
SF:/build/c++/src/app/../algo/blast/b.c
DA:7,0
end_of_record
SF:/usr/include/c++/13/vector
DA:9,1
end_of_record
"""


def _build(tmp_path):
    build = tmp_path / "coverage-programs" / "toy"
    (build / "bin").mkdir(parents=True)
    (build / "source/src/algo/blast").mkdir(parents=True)
    (build / "source/src/algo/blast/a.c").write_text("int main() {\n  if (a<b) return 1;\n\n  return 0;\n")
    (build / "root").write_text("/build/c++")
    (build / "llvm").write_text("18")
    return build


def test_lcov_lines_of_the_project_only():
    assert programs.parse_lcov(LCOV, "/build/c++") == {"src/algo/blast/a.c": ({1, 4}, {2}), "src/algo/blast/b.c": (set(), {7})}


def test_programs_are_measured_like_a_package(tmp_path, monkeypatch):
    """Lines that run when a program only starts count as import lines, and the report shows the source."""
    _build(tmp_path)
    monkeypatch.chdir(tmp_path)
    lines = programs.parse_lcov(LCOV, "/build/c++")
    monkeypatch.setattr(programs, "read_lines", lambda build, profiles: {"src/algo/blast/a.c": ({1}, {2, 4})} if profiles.name == "started" else lines)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "x").write_bytes(b"abc")
    project = load_project(FIXTURES / "projects" / "toy")
    project.release_command = "toy -version"
    stats = campaign.measure_coverage(project, "ratio", corpus, tmp_path / "coverage-programs/toy/bin", tmp_path)
    assert (stats["lines_covered"], stats["lines_total"], stats["lines_import"], stats["reach_pct"]) == (2, 4, 1, 33.333)
    files = json.loads((tmp_path / "coverage.json").read_text())["files"]
    assert files["src/algo/blast/a.c"] == {"executed": [1, 4], "missing": [2], "import": [1]}
    page = (tmp_path / "coverage-html/0.html").read_text()
    assert "<b>    1 int main() {\n</b><i>    2   if (a&lt;b) return 1;\n</i>    3 \n<b>    4   return 0;\n</b>" in page
    assert not (tmp_path / "coverage-html/1.html").exists()  # nothing ran in b.c: only listed


def test_no_coverage_build_means_no_numbers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = load_project(FIXTURES / "projects" / "toy")
    project.release_command = "toy -version"
    assert campaign.measure_coverage(project, "ratio", tmp_path, tmp_path, tmp_path) == {}


def test_plugins_and_the_commit(tmp_path, monkeypatch):
    """llvm-cov reads the programs and their plugins; only the programs start on their own."""
    build = _build(tmp_path)
    (build / "bin/plugins").mkdir()
    for name in ("tool", "plugins/one.so"):
        (build / "bin" / name).write_text("")
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "0.profraw").write_text("")
    calls = []
    monkeypatch.setattr(programs, "_run", lambda *command: calls.append([str(c) for c in command]) or LCOV)
    programs.read_lines(build, profiles)
    assert {str(build / "bin/tool"), str(build / "bin/plugins/one.so")} <= set(calls[-1])
    started = []
    monkeypatch.setattr(programs.subprocess, "run", lambda command, **_: started.append(command[0]))
    programs.start_all(build, profiles)
    assert started == [str(build / "bin/tool")]
    project = load_project(FIXTURES / "projects" / "toy")
    project.coverage_build = "make {commit}"
    assert project.meta("abc")["coverage_build"] == "make abc"


JACOCO = """<report name="x"><package name="org/pharmgkb/pharmcat">
<sourcefile name="PharmCAT.java"><line nr="1" mi="0" ci="4"/><line nr="2" mi="3" ci="0"/></sourcefile>
<sourcefile name="Other.java"><line nr="1" mi="1" ci="0"/></sourcefile></package></report>"""


def _java_build(tmp_path):
    build = tmp_path / "coverage-programs" / "cat"
    (build / "bin").mkdir(parents=True)
    (build / "jacoco").mkdir()
    (build / "jacoco/options").write_text("includes=org.pharmgkb.*\n")
    (build / "source/org/pharmgkb/pharmcat").mkdir(parents=True)
    (build / "source/org/pharmgkb/pharmcat/PharmCAT.java").write_text("class PharmCAT {\n}\n")
    (build / "start").write_text("java -jar pharmcat.jar\n")
    return build


def test_jacoco_lines_of_the_source_only(tmp_path, monkeypatch):
    """A Java build records its lines with the JaCoCo agent, and only files that were copied are counted."""
    build = _java_build(tmp_path)
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "7.exec").write_text("")
    calls = []
    monkeypatch.setattr(programs, "_run", lambda *command: calls.append([str(c) for c in command])
                        or (profiles / "7.xml").write_text(JACOCO))
    assert programs.read_lines(build, profiles) == {"org/pharmgkb/pharmcat/PharmCAT.java": ({1}, {2})}
    assert str(build / "classes") in calls[0] and str(profiles / "7.exec") in calls[0]
    assert programs.read_lines(build, tmp_path / "empty") is None


def test_java_agent_and_start(tmp_path, monkeypatch):
    """Each process writes a file of its own, and the build says how to start the programs once."""
    build = _java_build(tmp_path)
    profiles = tmp_path / "profiles"
    env = programs.environment(build, profiles)
    assert env["BIOFUZZ_PROGRAMS"] == str(build / "bin")
    assert env["BIOFUZZ_JAVA"] == f"-javaagent:{build / 'jacoco/jacocoagent.jar'}=destfile={profiles}/{{pid}}.exec,append=true,includes=org.pharmgkb.*"
    started = []
    monkeypatch.setattr(programs.subprocess, "run", lambda command, **kw: started.append((command, kw["env"]["BIOFUZZ_JAVA"])))
    programs.start_all(build, profiles)
    assert started[0][0] == ["sh", "-c", "java -jar pharmcat.jar\n"] and "{pid}" not in started[0][1]
