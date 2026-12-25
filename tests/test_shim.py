"""Harnesses written for the development branch run on older versions of a project."""

import json
import os
import subprocess
import sys
from pathlib import Path

from biofuzz.shim import defaults_table

ROOT = Path(__file__).resolve().parent.parent
HARNESS = """
from biofuzz import harness
with harness.instrumented_imports("shimdemo"):
    import shimdemo
    from shimdemo.api import moved, added
    from shimdemo.gone import thing
    from shimdemo.gone import GoneError
    import shimdemo.gone.deep as deep
    from shimdemo.old import scale, READERS, KINDS

FORMATS = sorted(READERS)
KIND_LIST = list(KINDS)

def test_one_input(data):
    with harness.rejects():
        moved(data[0])
    if data[0] in (3, 4):
        harness.check(scale(2, mode="plain" if data[0] == 3 else "log") == 4, "scale", check="scale")
    if data[0] == 5:
        harness.check(scale(factor=2) == 4, "renamed", check="renamed")
    if data[0] == 6:
        try:
            harness.check(False, "picked", check=f"{FORMATS[1]} {KIND_LIST[1]}")
        except GoneError:
            pass
    if data[0] == 9:
        added()
    if data[0] == 10:
        deep.call()
    harness.check(data[0] != 7, "seven", check="not seven")

harness.run(test_one_input)
"""


def _run(tmp_path, byte, constants=None):
    src, harnesses = tmp_path / "src", tmp_path / "p" / "harnesses"
    (src / "shimdemo").mkdir(parents=True, exist_ok=True)
    harnesses.mkdir(parents=True, exist_ok=True)
    (src / "shimdemo" / "__init__.py").write_text("")
    (src / "shimdemo" / "old.py").write_text("def moved(x):\n    if x == 8:\n        raise ValueError('no eights')\n\n"
                                              "def scale(x):\n    return 2 * x\n\n"
                                              "class K:\n    def __init__(self, n): self.n = n\n"
                                              "    def __str__(self): return self.n\n"
                                              "READERS = {'a': 1, 'c': 2}\nKINDS = [K('x'), K('z'), K('y')]\n")
    dev = tmp_path / "dev"
    (dev / "shimdemo").mkdir(parents=True, exist_ok=True)
    (dev / "shimdemo" / "scaling.py").write_text("def scale(x, *, mode='plain'):\n    return 2 * x\n")
    (tmp_path / "defaults.json").write_text(json.dumps(defaults_table(dev, ["shimdemo"])))
    script, inp, out = harnesses / "fuzz_x.py", tmp_path / "in.bin", tmp_path / "log.json"
    script.write_text(HARNESS)
    inp.write_bytes(bytes([byte]))
    env = dict(os.environ, PYTHONPATH=f"{src}{os.pathsep}{ROOT}", BIOFUZZ_SOURCE=str(src), BIOFUZZ_PACKAGES="shimdemo",
               BIOFUZZ_DEFAULTS=str(tmp_path / "defaults.json"), BIOFUZZ_OLD_NAMES='{"factor": "x"}')
    if constants:
        env["BIOFUZZ_CONSTANTS"] = str(constants)
    res = subprocess.run([sys.executable, "-m", "biofuzz.shim", str(out), str(script), "--finding", str(inp)], env=env,
                         capture_output=True, text=True)
    return res, json.loads(out.read_text())


def test_names_that_moved_are_found_and_missing_ones_matter_only_when_used(tmp_path):
    res, log = _run(tmp_path, 1)
    assert res.returncode == 0 and res.stdout.strip() == "null", res.stderr
    assert log["checks"] == ["not seven"] and not log["absent"] and log["root"] == str(tmp_path / "src")
    res, log = _run(tmp_path, 7)
    assert res.returncode == 1 and json.loads(res.stdout)["signature"] == "wrong result: not seven"
    _, log = _run(tmp_path, 8)
    assert log["rejected"][0]["message"] == "no eights"
    res, log = _run(tmp_path, 9)
    assert res.returncode == 4 and log["absent"][0] == {"name": "shimdemo.api.added", "why": "does not exist", "defined": []}
    res, log = _run(tmp_path, 10)  # "import a.b.c as x" of a module that does not exist
    assert res.returncode == 4 and log["absent"][0]["name"] == "shimdemo.gone.deep.call"


def test_a_new_parameter_is_left_out_only_at_its_default(tmp_path):
    res, log = _run(tmp_path, 3)
    assert res.stdout.strip() == "null" and log["checks"] == ["scale", "not seven"], res.stderr
    res, _ = _run(tmp_path, 4)
    assert res.returncode == 1 and "unexpected keyword argument 'mode'" in json.loads(res.stdout)["message"]
    res, _ = _run(tmp_path, 5)
    assert res.stdout.strip() == "null", res.stderr


def test_a_position_in_a_list_means_the_same_item_as_on_the_development_branch(tmp_path):
    constants = tmp_path / "constants.json"
    res, _ = _run(tmp_path, 6, constants)  # the first replay saves the lists
    assert json.loads(res.stdout)["signature"] == "wrong result: c z", res.stderr
    saved = json.loads(constants.read_text())["__main__"]
    assert saved["FORMATS"] == ["text", "['a', 'c']"] and saved["KIND_LIST"] == ["names", ["x", "z", "y"]]
    constants.write_text(json.dumps({"__main__": {"FORMATS": ["text", "['a', 'b', 'c']"], "KIND_LIST": ["names", ["x", "y", "z"]]}}))
    res, _ = _run(tmp_path, 6, constants)
    assert json.loads(res.stdout)["signature"] == "wrong result: b y", res.stderr


def test_the_defaults_of_methods_and_dataclasses_are_listed(tmp_path):
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "x.py").write_text("class A:\n    size: int = 3\n    def f(self, a, b=1, *, c, d=Mode.FAST): ...\n")
    assert defaults_table(tmp_path, ["demo"]) == {"A.__init__": {"size": ["3"]}, "A.f": {"b": ["1"], "d": ["Mode.FAST"]}}
