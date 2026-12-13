"""Finding signatures and keep-going behaviour of the harness runtime."""

import json

from biofuzz import harness


def _raise(exc):
    try:
        raise exc
    except Exception as e:  # noqa: BLE001
        return e


def test_wrong_result_signature_uses_check_id_and_priority():
    e = _raise(harness.WrongResult("Flip moved a voxel", check="world position", priority=harness.MID))
    assert harness.classify(e) == ("wrong-result", "wrong result: world position", "mid")


def test_wrapped_exception_uses_innermost_cause():
    try:
        try:
            {}["missing"]
        except KeyError as inner:
            raise RuntimeError("applying transform <X object at 0x7f>") from inner
    except RuntimeError as e:
        err = e
    kind, sig, prio = harness.classify(err)
    assert kind == "crash" and sig.startswith("KeyError in ") and prio == "mid"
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
