import json
import os
import subprocess
import sys

import pytest

from biofuzz import harness, stateful

HARNESS = '''
from biofuzz import harness, stateful

class Box:
    """The code under test: a box whose second `add` after a `lock` that was refused loses a value."""
    def __init__(self):
        self.values, self.open = [], True
    def add(self, v):
        self.values.append(v)
    def close(self):
        self.open = False
    def reopen(self):
        if not self.open:
            self.values = self.values[:1]  # the planted bug: needs close, then reopen, and two values
        self.open = True

class BoxMachine(stateful.Machine):
    def __init__(self, p):
        self.box, self.model = Box(), [p.int(0, 9)]
        self.box.add(self.model[0])
        harness.code(f"box = Box(); box.add({self.model[0]})")

    @stateful.operation("a")
    def add(self, p):
        v = p.int(0, 99)
        harness.code(f"box.add({v})")
        self.box.add(v)
        self.model.append(v)

    @stateful.operation("c")
    def close_it(self, p):
        if not self.box.open:
            return stateful.SKIPPED
        harness.code("box.close()")
        self.box.close()

    @stateful.operation("o")
    def reopen(self, p):
        harness.code("box.reopen()")
        self.box.reopen()

    @stateful.operation("r")
    def read(self, p):
        harness.code("box.values")

    def check(self):
        harness.check(self.box.values == self.model, "The box lost a value", check="values", expected=self.model, got=self.box.values)

    def show(self):
        return ["print(box.values)"]

if __name__ == "__main__":
    stateful.run(BoxMachine)
'''
FAILING = stateful.join(b"\x05", [b"r1", b"a\x07", b"r", b"?junk", b"c", b"c", b"r22", b"a\x09\x09", b"o", b"r", b"a"])


def _run(script, *args, **env):
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True, env={**os.environ, **env})


@pytest.fixture
def script(tmp_path):
    d = tmp_path / "harnesses"
    d.mkdir()
    path = d / "fuzz_box.py"
    path.write_text(HARNESS)
    return path


def test_planted_sequence_bug_is_shrunk_and_replays_in_a_new_process(script, tmp_path):
    src, out = tmp_path / "in.bin", tmp_path / "min.json"
    src.write_bytes(FAILING)
    before = json.loads(_run(script, "--finding", src).stdout)
    assert before["signature"] == "wrong result: values after reopen"
    assert _run(script, "--minimize", src, BIOFUZZ_MINIMIZE_OUT=str(out), BIOFUZZ_MINIMIZE_SECONDS="10").returncode == 0
    small = json.loads(out.read_text())
    assert small["signature"] == before["signature"]
    assert [v.split(":")[0] for k, v in small["notes"] if k.startswith("step")] in (["add", "close it", "reopen"], ["close it", "add", "reopen"])
    src.write_bytes(__import__("base64").b64decode(small["input_b64"]))
    again = json.loads(_run(script, "--finding", src).stdout)
    assert (again["signature"], again["reproducer"]) == (small["signature"], small["reproducer"])
    assert [line for line in again["reproducer"].splitlines() if line.startswith("# Step")][-1] == "# Step 3: reopen"
    assert again["reproducer"].rstrip().endswith("print(box.values)")


def test_fuzzing_finds_the_planted_sequence_bug(script, tmp_path):
    prepared, findings = tmp_path / "prepared", tmp_path / "findings"
    assert _run(script, "--prepare", prepared).returncode == 0
    tokens = (prepared / "auto.dict").read_text().splitlines()
    assert '"\\xfe\\xffa"' in tokens and len(tokens) == 4
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    # Only the seeds with one operation: the fuzzer has to build the sequence itself.
    for f in (prepared / "seeds").iterdir():
        if f.read_bytes().count(stateful.SEPARATOR) == 1:
            (corpus / f.name).write_bytes(f.read_bytes())
    res = _run(script, corpus, f"-dict={prepared / 'auto.dict'}", "-max_total_time=20", "-runs=200000", "-seed=1", BIOFUZZ_FINDINGS_DIR=str(findings))
    assert res.returncode == 0, res.stderr[-2000:]
    found = [json.loads(p.read_text())["signature"] for p in findings.glob("finding-*.json")]
    assert found == ["wrong result: values after reopen"]


class Counter(stateful.Machine):
    MAX_STEPS = 3
    closed = 0

    def __init__(self, p):
        self.value = self.model = 0

    @stateful.operation("+")
    def add(self, p):
        self.value += 1
        self.model += 1

    @stateful.operation("!")
    def fail(self, p):
        self.value += 1  # half done, then refused
        return stateful.REFUSED

    @stateful.operation("~", blame="a write")
    def write(self, p):
        return self.fail(p)

    @stateful.operation("e")
    def explode(self, p):
        raise RuntimeError("boom")

    @stateful.operation("s")
    def skip(self, p):
        return stateful.SKIPPED

    def check(self):
        harness.check(self.value == self.model, "wrong value", check="value")

    def close(self):
        Counter.closed += 1


def _outcome(data):
    return harness._outcome(harness._wrap(stateful.test(Counter)), data)[0]


def test_a_refused_operation_that_changed_the_state_is_found():
    assert _outcome(stateful.join(b"", [b"+", b"!"])) == "wrong result: value after a refused fail"
    assert _outcome(stateful.join(b"", [b"~"])) == "wrong result: value after a refused write"


def test_the_reproducer_goes_on_after_a_refused_operation():
    class Refusing(Counter):
        @stateful.operation("f")
        def fail_cleanly(self, p):
            harness.code("c.fail()")
            return stateful.REFUSED

    harness._outcome(harness._wrap(stateful.test(Refusing)), stateful.join(b"", [b"f"]))
    assert harness._CTX.code == ["# Step 1: fail cleanly (refused)", "try:", "    c.fail()", "except Exception as e:", "    print('refused:', e)"]


def test_steps_are_recorded_limited_and_cleaned_up():
    before = Counter.closed
    assert _outcome(stateful.join(b"", [b"s", b"", b"zz", b"+", b"+", b"s", b"+", b"!"])) == ""  # the fourth step does not run
    assert [k for k, _ in harness._CTX.notes] == ["step 1", "step 2", "step 3"]
    assert "boom" in _outcome(stateful.join(b"", [b"+", b"e"]))
    assert harness._CTX.notes[-1] == ("step 2", "explode")
    assert Counter.closed == before + 2


def test_operation_codes_are_unique():
    with pytest.raises(TypeError, match="share the code"):
        class Bad(stateful.Machine):
            @stateful.operation("a")
            def one(self, p): ...

            @stateful.operation("a")
            def two(self, p): ...
