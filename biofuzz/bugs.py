"""Which findings are one bug, decided before an issue is opened.

A signature names a failure for people and for replays on other versions. It is too fine to decide
whether an issue is new: a message that quotes the input gives every input its own signature, and
each target that reaches a bug has its own. So a crash also has a *bug key*:

* the exception type and the innermost function of the project (the start of the signature);
* the text of the failing line (not its number, so that code above it can move);
* the function of the library that raised, when the project's line called one;
* the message, with quoted text and numbers left out.

Two crashes with one key get one issue, whichever targets found them. So do two crashes in different
functions of one file that differ only in the function (:func:`_family`): a parser with a method per XML
tag repeats one statement in each, and each would get an issue. The message stays in the key
because one line can hold two bugs (a wrong shape and a wrong number of windows, for example).
A hang or native crash is keyed by its frame. A wrong result has no failing line, so it keeps its own
issue; :func:`lookalikes` only names issues that a person should compare it with.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from typing import Iterable

QUOTED = re.compile(r"""(?<!\w)(?:'(?:[^'\\]|\\.)*'(?!\w)|"(?:[^"\\]|\\.)*"(?!\w)|`[^`]*`)""")
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|inf|nan)"
_FRAME = re.compile(r'^\s*File "([^"]+)", line \d+, in (\S+)\n(?!\s*File ")[ \t]*(.*)$', re.MULTILINE)
_ANY_FRAME = re.compile(r'^\s*File "([^"]+)", line \d+, in (\S+)$', re.MULTILINE)
_CHAINED = re.compile(r"\n(?:The above exception was the direct cause|During handling of the above exception)[^\n]*\n")
_HINT = re.compile(r"[.;]? Did you (?:mean|forget)\b.*$")  # Python adds it only when it prints the traceback
_NAME = r"[\w.]+(?:\[[^\]=]*\])?"
_ASSIGNED = re.compile(rf"{_NAME}(?:\s*,\s*{_NAME})*\s*=\s*(?!=)(?=\S)")
_NO_STATE = re.compile(r": ('[\w.]+' object has no attribute '_\w+')")
# int() and float() of the same text: a line that reads whole and decimal numbers gives both
_NOT_A_NUMBER = re.compile(r"(?:invalid literal for int\(\) with base N|could not convert string to float): '\.\.\.'")
FRAME_KINDS = ("hang in ", "native crash in ", "out of memory in ")


def message_key(text: str, limit: int = 100) -> str:
    """The first line of a message without what came from the input: quoted text, numbers, shapes, lists of numbers."""
    text = (text or "").strip().split("\n", 1)[0]
    text = text.split("; it is inside")[0]  # Rust quotes the text that it could not cut
    text = _HINT.sub("", text)
    text = QUOTED.sub("'...'", text)
    text = re.sub(r"(?<!\w)\d{1,7}(?:x\d{1,7})+(?!\w)", "N", text)  # a shape such as 0x86 is no address
    text = re.sub(r"(?<![\w.])0x[0-9a-fA-F]+", "<addr>", text)
    text = re.sub(r"(?<![\w.])(/[^\s:'\"]+)+", "<path>", text)
    text = re.sub(rf"(?<![\w.]){_NUMBER}(?!\w)", "N", text)
    text = re.sub(r"\bint(?:8|16|32|64)\b", "int", text)
    # a shape or list of numbers, also one that the end of the line cuts
    text = re.sub(r"([\[(])\s*N(?:[\s,]+N)*[\s,]*(?:\.\.\.)?[\s,]*(?:[\])],?|$)", r"\1N)", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def crash_key(where: str, line: str, library: str, message: str) -> str:
    """``where`` is the start of a crash signature: "KeyError in pkg/file.py:function"."""
    parts = [where, re.sub(r"\s+", " ", line or "").strip(), library, message_key(message)]
    return json.dumps(parts, ensure_ascii=True).replace(">", "\\u003e")  # it is kept in an HTML comment


def library_name(filename: str, function: str) -> str:
    return f"{os.path.basename(filename.replace(chr(92), '/'))}:{function}"


def crash_where(signature: str) -> str:
    """"KeyError in pkg/file.py:function" from a crash signature; "" for any other kind."""
    m = re.match(r"(?!hang in |native crash|out of memory|wrong result|behavior change)\w+ in [^\s:]+:[^\s:]+", signature or "")
    return m.group(0) if m else ""


def from_traceback(signature: str, traceback: str) -> str:
    """The key of a crash whose record has none, from the traceback in its issue. "" when it cannot be told."""
    where = crash_where(signature)
    if not where or not traceback:
        return ""
    exception, place = where.split(" in ", 1)
    path, function = place.rsplit(":", 1)
    for part in _CHAINED.split(traceback):  # the innermost cause comes first
        end = re.search(rf"^(?:[\w.]+\.)?{re.escape(exception)}(?:: (.*))?$", part, re.MULTILINE)
        if not end:
            continue
        head = part[: end.start()]
        frames = list(_ANY_FRAME.finditer(head))
        lines = {m.start(): m.group(3) for m in _FRAME.finditer(head)}
        mine = [i for i, m in enumerate(frames)
                if m.group(2) == function and ("/" + m.group(1).replace("\\", "/")).endswith("/" + path)]
        if not mine:
            continue
        frame, last = frames[mine[-1]], frames[-1]
        library = library_name(*last.groups()) if last is not frame else ""
        return crash_key(where, lines.get(frame.start(), ""), library, end.group(1) or "")
    return ""


def _family(signature: str, bug: str) -> str:
    """A crash key without the function, for functions of one file that fail in the same way.

    They do when the failing statement is the same, whatever it assigns to, or when the same private attribute
    of the same class is missing: the object is not in the state that all of them expect. A text that is no number
    is one failure of a line, whether the line reads whole or decimal numbers."""
    try:
        where, line, library, message = json.loads(bug)
    except ValueError:
        return bug
    if not line:
        return bug
    message = _NOT_A_NUMBER.sub("not a number: '...'", message)
    place = where.rsplit(":", 1)[0]
    missing = _NO_STATE.search(signature)
    return json.dumps([place, missing.group(1)] if missing else [place, _ASSIGNED.sub("", line, count=1) if
                      _ASSIGNED.match(line) else line, library, message])


def key(project: str, target: str, signature: str, bug: str = "") -> str:
    """What decides whether two findings share an issue."""
    if bug:
        return f"{project}|{_family(signature, bug)}"
    if signature.startswith(FRAME_KINDS):
        return f"{project}|{signature}"
    return f"{project}|{target}|{signature}"


def of_finding(project: str, finding: dict) -> str:
    return key(project, finding["target"], finding["signature"], finding.get("bug") or "")


def likeness(a: str, b: str) -> float:
    """How alike two signatures are. It picks the closest issue when two bugs share a key."""
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def moved(old: str, new: str) -> bool:
    """True when two crash keys differ only in the text of the line or in the library: upstream edited the code."""
    try:
        a, b = json.loads(old), json.loads(new)
    except ValueError:
        return False
    return a != b and (a[0], a[3]) == (b[0], b[3])


def function(finding: dict) -> str:
    """The project's function that a crash, hang or native crash is in; "" for a wrong result."""
    m = re.match(r"(?!wrong result|behavior change)[\w ]+ in ([^\s:]+:[^\s:]+)", finding.get("signature") or "")
    return m.group(1) if m else ""


def identity(finding: dict) -> str:
    """What makes two findings of one target the same one."""
    return finding.get("bug") or finding["signature"]


def combine(old: dict | None, new: dict, limit: int = 10) -> dict:
    """One record of a bug from two: the shorter input leads, the other is kept as a variant.

    ``variants`` holds an input for each other signature, at most ``limit``. One key can hide a second bug,
    so these inputs are replayed when the bug looks fixed. Hits and ``found`` are left to the caller."""
    if old is None:
        return new
    lead, other = (old, new) if old["input_len"] <= new["input_len"] else (new, old)
    variants = {**(other.get("variants") or {}), **(lead.get("variants") or {}), other["signature"]: other["input_b64"]}
    variants.pop(lead["signature"], None)
    out = {k: v for k, v in lead.items() if k != "variants"}
    if variants:
        out["variants"] = dict(list(variants.items())[-limit:])
    return out


def lookalikes(check: str, others: Iterable[tuple[int, str]], limit: int = 5) -> list[int]:
    """Issues of the same target whose check has nearly the same name, closest first.

    ``check`` and ``others`` hold signatures of wrong results. Names that differ in one word usually
    name one property under several settings, such as a merge of ``varm`` and of ``obsm``.
    """
    def words(text: str) -> list[str]:
        return re.findall(r"[^\W_]+", text.removeprefix("wrong result: ").lower())

    mine, found = words(check), []
    for number, other in others:
        theirs = words(other)
        same = sum(m.size for m in difflib.SequenceMatcher(None, mine, theirs, autojunk=False).get_matching_blocks())
        if max(len(mine), len(theirs)) - same <= 1 and same >= 2:
            found.append((-same / max(len(mine), len(theirs)), number))
    return [number for _, number in sorted(found)[:limit]]
