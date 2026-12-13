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
