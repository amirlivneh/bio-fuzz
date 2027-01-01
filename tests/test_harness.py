"""Finding signatures and keep-going behaviour of the harness runtime."""

import json

import pytest

from biofuzz import harness


def _raise(exc):
    try:
        raise exc
    except Exception as e:  # noqa: BLE001
        return e


def test_wrong_result_signature_uses_check_id():
    e = _raise(harness.WrongResult("Flip moved a voxel", check="world position"))
    assert harness.classify(e) == ("wrong-result", "wrong result: world position")


def test_rust_panic_is_a_finding_and_not_the_end_of_the_process(tmp_path):
    panic = type("PanicException", (BaseException,), {})

    def target(data):
        raise panic(f"byte index {len(data)} is not a char boundary; it is inside 'x' of `some text`")

    harness.keep_going(harness._wrap(target), str(tmp_path))(b"ab")
    assert [json.loads(f.read_text())["signature"] for f in tmp_path.glob("finding-*.json")] == [
        "Panic in test_harness.py:target: byte index N is not a char boundary"]


def test_wrapped_exception_uses_innermost_cause():
    try:
        try:
            {}["missing"]
        except KeyError as inner:
            raise RuntimeError("applying transform <X object at 0x7f>") from inner
    except RuntimeError as e:
        err = e
    kind, sig = harness.classify(err)
    assert kind == "crash" and sig.startswith("KeyError in ")
    rec = harness.finding_record(err, b"abc")
    assert rec["exception"] == "KeyError"


def test_keep_going_records_each_signature_once(tmp_path):
    calls = []

    def target(data):
        calls.append(data)
        harness.note("data", data)
        if data.startswith(b"a"):
            raise harness.WrongResult("bad a", check="a")
        if data.startswith(b"b"):
            raise ValueError("bad b")

    run = harness.keep_going(harness._wrap(target), str(tmp_path))
    for d in [b"aaaa", b"aa", b"bbb", b"ok", b"a"] + [b"b"] * 12:
        run(d)  # never raises: fuzzing continues past every finding
    files = sorted(tmp_path.glob("finding-*.json"))
    assert len(files) == 2
    recs = {json.loads(f.read_text())["signature"]: json.loads(f.read_text()) for f in files}
    a = recs["wrong result: a"]
    assert a["input_len"] == 1 and a["notes"] == [["data", "b'a'"]]  # the shortest input is kept
    b = next(v for k, v in recs.items() if k.startswith("ValueError"))
    assert b["hits"] >= 10


def test_crash_signature_has_message_class_without_numbers():
    def fail(a, b):
        raise RuntimeError(f"output with shape [{a}, 1, 1] doesn't match the broadcast shape [1, 1, {b}] at 0x7f3a")

    sigs = []
    for a, b in ((1, 2), (3, 17)):
        try:
            fail(a, b)
        except RuntimeError as e:
            sigs.append(harness.classify(e)[1])
    assert sigs[0] == sigs[1]
    assert sigs[0].endswith(": output with shape [N, ...] doesn't match the broadcast shape [N, ...] at <addr>")
    try:
        raise RuntimeError("The size of tensor a (60) must match the size of tensor b (61) at non-singleton dimension 2")
    except RuntimeError as e:
        other = harness.classify(e)[1]
    assert other.split(":", 1)[0] == sigs[0].split(":", 1)[0] and other != sigs[0]
    # NumPy prints arrays without commas: [2 0] and [2 0 3] are the same class of message
    assert harness.message_class(ValueError("size should be positive, got [2 0].")) == \
        harness.message_class(ValueError("size should be positive, got [2 0 3].")) == \
        harness.message_class(ValueError("size should be positive, got [ 2  0  3]."))
    assert harness.message_class(ValueError("Got [1, 1, tensor(2), tensor(0)]")) == "Got [N, ...]"


def test_assertion_raised_by_a_library_the_target_called_is_a_target_crash(tmp_path, monkeypatch):
    """numpy.testing.assert_equal inside the project is the project's crash, not a harness check."""
    pkg = tmp_path / "site-packages" / "proj"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        "import numpy as np\n"
        "def split(a, b):\n    np.testing.assert_equal(a + b, 1.0)\n"
        "def strict(x):\n    raise ValueError(f'overlap must be < 1, got {x}')\n"
        "def broken(x):\n    return [][x]\n")
    monkeypatch.syspath_prepend(str(pkg.parent))
    monkeypatch.setattr(harness, "_PACKAGES", ["proj"])
    import proj

    def outcome(fn, *args):
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001
            return harness.classify(exc), harness.is_validation(exc)

    (kind, sig), validation = outcome(proj.split, 0.7, 0.2)
    assert kind == "crash" and sig.startswith("AssertionError in proj/__init__.py:split") and not validation
    (kind, sig), validation = outcome(proj.strict, 2)
    assert kind == "crash" and validation
    (kind, sig), validation = outcome(proj.broken, 3)
    assert kind == "crash" and not validation


def test_a_library_called_with_wrong_arguments_is_not_a_refusal(tmp_path, monkeypatch):
    """``json.dumps(x, sort=True)`` inside the project is its mistake; a value that JSON cannot store is a refusal."""
    pkg = tmp_path / "site-packages" / "proj_calls"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        "import json\n"
        "def wrong_call(x):\n    return json.dumps(x, sort=True)\n"
        "def refused(x):\n    return json.dumps(x)\n")
    monkeypatch.syspath_prepend(str(pkg.parent))
    monkeypatch.setattr(harness, "_PACKAGES", ["proj_calls"])
    import proj_calls

    with harness.rejects(strict=True) as r:
        proj_calls.refused({1, 2})
    assert not r.ok
    with pytest.raises(TypeError), harness.rejects(strict=True):
        proj_calls.wrong_call([1])


def test_minimize_returns_settings_to_defaults_and_shrinks(tmp_path, monkeypatch, capsys):
    def target(data: bytes) -> None:
        p = harness.Params(data)
        mode = harness.setting("mode", p.pick(["plain", "fancy"]), "plain")
        n = p.int(0, 200)
        harness.check(n < 100, "n too large", check="n")
        del mode

    src = tmp_path / "in.bin"
    src.write_bytes(bytes([1, 250, 7, 7, 7, 7, 199, 1]))
    out = tmp_path / "min.json"
    monkeypatch.setenv("BIOFUZZ_MINIMIZE_OUT", str(out))
    monkeypatch.setenv("BIOFUZZ_MINIMIZE_SECONDS", "5")
    harness._minimize(harness._wrap(target), str(src))
    import json

    rec = json.loads(out.read_text())
    assert rec["signature"] == "wrong result: n" and rec["non_default"] == [] and rec["input_len"] <= 2


def test_hang_signature_uses_the_frames_all_samples_share(monkeypatch):
    monkeypatch.setattr(harness, "_PACKAGES", ["Bio"])
    outer = [("/x/harnesses/fuzz_a.py", "test_one_input"), ("/s/Bio/pairwise2.py", "__call__"),
             ("/s/Bio/pairwise2.py", "_recover_alignments")]
    e = _raise(harness.Hang("slow", [outer + [("/s/Bio/pairwise2.py", "_find_gap_open")], outer]))
    assert harness.classify(e)[1] == "hang in Bio/pairwise2.py:_recover_alignments"


def test_hang_signature_names_the_loop_and_not_the_line_reader_it_calls():
    parser = [("/s/Bio/SearchIO/hmmer3_text.py", "_parse_hit")]
    sample = parser + [("/s/Bio/SearchIO/_utils.py", "read_forward")]
    assert harness.stable_frames([sample, sample]) == parser


def test_hang_while_the_items_of_the_caller_are_read_is_named_after_the_caller():
    parser = [("/s/Bio/AlignIO/__init__.py", "parse"), ("/s/Bio/AlignIO/PhylipIO.py", "__next__")]
    sample = parser + [("/s/Bio/Align/__init__.py", "__init__"), ("/s/Bio/Align/__init__.py", "extend")]
    assert harness.stable_frames([sample, sample]) == parser
    inner = sample + [("/s/Bio/AlignIO/PhylipIO.py", "<genexpr>")]
    assert harness.stable_frames([inner, inner]) == parser


def test_hang_in_one_step_of_a_reader_is_named_after_the_reader():
    reader = [("/s/Bio/Align/interfaces.py", "__next__"), ("/s/Bio/Align/phylip.py", "_read_next_alignment")]
    step = reader + [("/s/Bio/Align/phylip.py", "_read_file")]
    block = step + [("/s/Bio/Align/phylip.py", "_parse_interleaved_first_block")]
    for stack in (reader, step, block):
        assert harness.stable_frames([stack, stack]) == reader


def test_replay_stops_at_the_memory_limit(tmp_path):
    import os
    import subprocess
    import sys

    script = tmp_path / "grow.py"
    script.write_text("from biofuzz import harness\n"
                      "def test_one_input(data):\n"
                      "    chunks = []\n"
                      "    while True:\n"
                      "        chunks.append(bytearray(1 << 24))\n"
                      "harness.run(test_one_input)\n")
    src = tmp_path / "in.bin"
    src.write_bytes(b"x")
    env = dict(os.environ, BIOFUZZ_RSS_LIMIT_MB="300")
    res = subprocess.run([sys.executable, str(script), "--finding", str(src)], env=env,
                         capture_output=True, text=True, timeout=120)
    assert res.returncode in harness.OOM_EXITS  # the thread or the second process, whichever sees it first
    assert "Out of memory" in res.stderr and "in test_one_input" in res.stderr


def test_replay_stops_at_the_memory_limit_inside_one_c_call(tmp_path):
    import os
    import subprocess
    import sys

    script = tmp_path / "grow.py"
    # one repeat holds the interpreter lock until all 3 GB are written, so no Python thread can run
    script.write_text("from biofuzz import harness\n"
                      "def test_one_input(data):\n"
                      "    len(b'ab' * (3 << 29))\n"
                      "harness.run(test_one_input)\n")
    src = tmp_path / "in.bin"
    src.write_bytes(b"x")
    env = dict(os.environ, BIOFUZZ_RSS_LIMIT_MB="200")
    res = subprocess.run([sys.executable, str(script), "--finding", str(src)], env=env,
                         capture_output=True, text=True, timeout=120)
    assert res.returncode in harness.OOM_EXITS
    assert "Out of memory" in res.stderr and "in test_one_input" in res.stderr and "Traceback" not in res.stderr


def test_no_jit_for_named_packages_keeps_the_jit_of_other_libraries(monkeypatch):
    import sys
    import types

    def njit(*args, **options):
        def compiled(fn):
            return ("compiled", fn)
        return compiled(args[0]) if args else compiled

    def function_of(module):
        fn = types.FunctionType((lambda: None).__code__, {})
        fn.__module__ = module
        return fn

    extending = types.SimpleNamespace(register_jitable=njit)
    numba = types.SimpleNamespace(jit=njit, njit=njit, extending=extending)
    monkeypatch.setitem(sys.modules, "numba", numba)
    monkeypatch.setitem(sys.modules, "numba.extending", extending)
    monkeypatch.setenv("NUMBA_NUM_THREADS", "1")
    monkeypatch.setattr(harness, "_OFFLINE", False)
    harness.no_jit_when_fuzzing("scanpy")
    ours, theirs = function_of("scanpy.metrics"), function_of("umap.layouts")
    for decorate in (numba.njit, numba.njit(cache=True), numba.jit(nopython=True), extending.register_jitable):
        assert decorate(ours) is ours
        assert decorate(theirs) == ("compiled", theirs)


def test_a_call_of_a_deprecated_function_is_not_a_finding(monkeypatch):
    import sys
    import types

    def old():
        raise ZeroDivisionError

    def kept():
        raise ZeroDivisionError

    old.__deprecated__ = "will be removed"
    public, private = types.ModuleType("someproject.api"), types.ModuleType("someproject._old")
    public.old = private.old = old
    public.kept = kept

    class Placeholder:
        """What a project leaves in place of an optional package that is not installed."""

        def __getattr__(self, name):
            raise ImportError(name)

    public.missing = Placeholder()
    monkeypatch.setitem(sys.modules, public.__name__, public)
    monkeypatch.setitem(sys.modules, private.__name__, private)
    harness._skip_deprecated(["someproject"])
    for limit in (0, 5):
        harness._wrap(lambda data: public.old(), limit)(b"")
        with pytest.raises(ZeroDivisionError):
            harness._wrap(lambda data: public.kept(), limit)(b"")
    assert private.old is old


def test_mode_seeds_reach_every_combination_of_the_first_draws():
    seen = set()
    for blob in harness.mode_seeds(3, 5, per=2):
        p = harness.Params(blob)
        seen.add((p.pick("abc"), p.int(0, 4)))
    assert len(seen) == 15



def test_the_fuzzer_gets_feedback_from_a_module_that_is_loaded_on_first_use(tmp_path):
    """A module that the project imports inside a function is instrumented too.

    The nested comparisons are out of reach for blind mutation in this number of runs, so the
    fuzzer finds the last branch only with coverage feedback from the module.
    """
    pytest.importorskip("atheris")
    import os
    import subprocess
    import sys
    from pathlib import Path

    package = tmp_path / "lazydemo"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "late.py").write_text(
        "def nested(data):\n"
        "    if len(data) > 3 and data[0] == 70:\n"
        "        if data[1] == 85:\n"
        "            if data[2] == 90:\n"
        "                if data[3] == 90:\n"
        "                    raise RuntimeError('reached the last branch')\n")
    script = tmp_path / "fuzz_lazy.py"
    script.write_text(
        "import sys\n"
        "from biofuzz import harness\n"
        "with harness.instrumented_imports('lazydemo'):\n"
        "    import lazydemo\n"
        "def test_one_input(data):\n"
        "    from lazydemo import late\n"
        "    late.nested(data)\n"
        "harness.run(test_one_input)\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("BIOFUZZ_")}
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(Path(harness.__file__).parent.parent)])
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    res = subprocess.run([sys.executable, str(script), "-runs=400000", "-seed=1", str(corpus)], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=300)
    assert "reached the last branch" in res.stdout + res.stderr


def test_a_slow_first_call_before_the_fuzzer_starts_does_not_count_as_a_hang(tmp_path):
    pytest.importorskip("atheris")
    import os
    import subprocess
    import sys

    script = tmp_path / "fuzz_slow_start.py"
    script.write_text(
        "import time\n"
        "from biofuzz import harness\n"
        "ready = []\n"
        "def target(data):\n"
        "    if not ready:\n"
        "        ready.append(time.sleep(5))\n"
        "        raise ValueError('the fuzzer meets this input again')\n"
        "harness.run(target, warm_up=b'')\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("BIOFUZZ_")}
    res = subprocess.run([sys.executable, str(script), "-runs=10", "-timeout=2", f"-artifact_prefix={tmp_path}/"], env=env,
                         cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr[-2000:]


def test_fuzzing_frees_the_results_of_comparisons(tmp_path):
    import os
    import subprocess
    import sys

    script = tmp_path / "compare.py"
    # 300 inputs with a result of 10 MB each: 3 GB if the results stay in memory
    script.write_text("from biofuzz import harness\n"
                      "class Big:\n"
                      "    def __gt__(self, other):\n"
                      "        return b'x' * 10_000_000\n"
                      "BIG = Big()\n"
                      "def test_one_input(data):\n"
                      "    BIG > len(data)\n"
                      "harness.run(test_one_input)\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("BIOFUZZ_")}
    res = subprocess.run([sys.executable, str(script), "-runs=300", "-rss_limit_mb=1000"], env=env,
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
