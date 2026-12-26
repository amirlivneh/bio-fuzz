"""Scripts in issues that fail while the bug exists: the ``assert`` at the end of a reproducer.

A harness writes the lines of a standalone script with :func:`biofuzz.harness.code`, and its check knows the
expected and the actual value. This module joins the two::

    distance = tree.distance("A", "B")
    assert abs(distance - 8) < 1e-6, f"expected 8, got {distance}"

Which expression of the script gives the actual value comes from ``projects/<name>/asserts.py`` (see
:func:`load`), or else from a run of the script: the printed value, or the variable, that equals what the check
got. A new script is used only when a run shows that

* it fails, with an ``AssertionError``, and
* the same assert with the *actual* value in place of the expected one passes. So the comparison has the right
  form, and the script passes once the project returns the expected value.

Otherwise the script stays as it was. A script that raises the project's error needs no assert.
"""

from __future__ import annotations

import ast
import fnmatch
import importlib.util
import json
import keyword
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

MAX_VALUES = 200  # numbers and texts in a value that an assert can show
MAX_CHARS = 4000
SECONDS = 60
NO_NETWORK = "http://127.0.0.1:9"  # a proxy that refuses everything: a script gets no answer of a real server


class NotPlain(ValueError):
    """The value has no short form as a Python literal."""


def plain(value: Any) -> Any:
    """The value made of lists, dicts, texts and numbers only (JSON keeps it)."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        value = (value.float() if str(value.dtype) == "torch.bfloat16" else value).numpy()
    if hasattr(value, "tolist") and hasattr(value, "dtype"):
        value = value.tolist()
    if value is None or isinstance(value, (bool, int, float, str)):
        if type(value) not in (type(None), bool, int, float, str):
            raise NotPlain(type(value).__name__)  # an enum, or another subclass with its own repr
        return value
    if type(value) in (list, tuple):
        return [plain(v) for v in value]
    if isinstance(value, dict) and all(type(k) is str for k in value):
        return {k: plain(v) for k, v in value.items()}
    raise NotPlain(type(value).__name__)


def _count(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + sum(_count(v) for v in value.values())
    return 1 + sum(_count(v) for v in value) if isinstance(value, list) else 1


def values(expected: Any, got: Any) -> dict | None:
    """What an issue's script needs to know of a failed check, or None when the values are too large or no plain data."""
    if expected is None:  # the check did not say what is right
        return None
    try:
        out = {"expected": plain(expected), "got": plain(got)}
        if max(_count(v) for v in out.values()) > MAX_VALUES or len(json.dumps(out)) > MAX_CHARS:
            return None
    except Exception:  # noqa: BLE001 - any object can be here, and the finding matters more than its script
        return None
    out["array"] = any(hasattr(v, "dtype") and getattr(v, "ndim", 0) for v in (expected, got))
    out["single"] = any("float32" in str(getattr(v, "dtype", "")) or "float16" in str(getattr(v, "dtype", "")) for v in (expected, got))
    return out


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _leaves(v: Any) -> list:
    if isinstance(v, dict):
        return [x for k in v for x in _leaves(v[k])]
    return [x for y in v for x in _leaves(y)] if isinstance(v, list) else [v]


def shape(v: Any) -> tuple | None:
    """The shape of nested lists of numbers, or None when they are not one array."""
    if not isinstance(v, list):
        return () if _number(v) or isinstance(v, bool) else None
    inner = {shape(x) for x in v}
    if None in inner or len(inner) > 1:
        return None
    return (len(v), *(inner.pop() if inner else ()))


def _by_chance(v: Any) -> bool:
    """True for a value so common that a variable or a printed value can have it for another reason."""
    return v is None or isinstance(v, (bool, int)) and -10 <= v <= 10 or v in (0.0, 1.0, "", [], {})


def same(a: Any, b: Any) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if _number(a) and _number(b):
        return a == b or math.isnan(a) and math.isnan(b) or math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def tolerance(expected: list, got: list, single: bool) -> float:
    """A power of ten: far below the error that was found, and above the rounding of a correct result."""
    finite = [abs(x) for x in expected if math.isfinite(x)]
    scale = max([1.0, *finite])
    tol = (1e-4 if single else 1e-6) * scale
    gaps = [abs(e - g) for e, g in zip(expected, got) if math.isfinite(e) and math.isfinite(g) and not same(e, g)]
    if len(expected) == len(got) and gaps:
        tol = min(tol, max(gaps) / 10)
    return float(f"1e{math.floor(math.log10(tol))}")


def _power(tol: float) -> str:
    """1e-6, not Python's 1e-06."""
    return re.sub(r"e([-+])0*", lambda m: "e" + m.group(1).strip("+"), f"{tol:g}")


def _rounded(v: Any, tol: float) -> Any:
    """The numbers with as few digits as the tolerance allows."""
    if isinstance(v, list):
        return [_rounded(x, tol) for x in v]
    if not isinstance(v, float) or not math.isfinite(v):
        return v
    if abs(v - round(v)) <= tol / 100 and abs(v) < 1e15:
        return float(round(v))
    return next((r for d in range(1, 17) if abs((r := float(f"{v:.{d}g}")) - v) <= tol / 100), v)


def source(v: Any) -> tuple[str, bool]:
    """The value as Python code, and whether it needs NumPy (``nan`` and ``inf`` have no literal)."""
    if isinstance(v, float) and not math.isfinite(v):
        return ("np.nan" if math.isnan(v) else "np.inf" if v > 0 else "-np.inf"), True
    if isinstance(v, list):
        parts = [source(x) for x in v]
        return "[" + ", ".join(p for p, _ in parts) + "]", any(n for _, n in parts)
    if isinstance(v, dict):
        parts = [source(x) for x in v.values()]
        return "{" + ", ".join(f"{k!r}: {p}" for k, (p, _) in zip(v, parts)) + "}", any(n for _, n in parts)
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return str(int(v)), False
    return repr(v), False


def _comparable(expected: Any, got: Any) -> bool:
    """False when the expected value is a description ("no differences"), or both values are of different kinds."""
    kinds = [("number" if _number(v) else type(v).__name__) for v in (expected, got)]
    return kinds[0] == kinds[1] or None in (expected, got) and "str" not in kinds


def comparison(name: str, vals: dict, twin: bool = False) -> list[str]:
    """Lines that assert that the variable ``name`` has the expected value.

    ``twin`` puts the actual value in the place of the expected one, with the same comparison.
    """
    exp, got = vals["expected"], vals["got"]
    want = got if twin else exp
    if _number(exp) and _number(got) and (isinstance(exp, float) or isinstance(got, float)):
        if math.isfinite(want):
            tol = tolerance([float(exp)], [float(got)], vals.get("single", False))
            code, _ = source(_rounded(float(want), tol))
            left = f"{name} - {code}" if not code.startswith("-") else f"{name} + {code[1:]}"
            left = f"abs({left})" if code != "0" else f"abs({name})"
            return [f'assert {left} < {_power(tol)}, f"expected {code}, got {{{name}}}"']
        code, _ = source(float(want))
        test = f"np.isnan({name})" if math.isnan(want) else f"{name} == {code}"
        return ["import numpy as np", f'assert {test}, f"expected {code[-3:] if code != "-np.inf" else "-inf"}, got {{{name}}}"']
    es, gs = shape(exp), shape(got)
    floats = any(isinstance(x, float) for x in _leaves(exp) + _leaves(got))
    if vals.get("array") and es is not None and gs is not None and es != gs:
        size = gs if twin else es
        return [f'assert tuple({name}.shape) == {size}, f"expected shape {size}, got {{tuple({name}.shape)}}"']
    if es and gs and es == gs and floats:
        tol = tolerance(_leaves(exp), _leaves(got), vals.get("single", False))
        code, _ = source(_rounded(want, tol))
        nan = ", equal_nan=True" if any(isinstance(x, float) and math.isnan(x) for x in _leaves(want)) else ""
        return ["import numpy as np", f"expected = {code}",
                f'assert np.allclose({name}, expected, rtol=0, atol={_power(tol)}{nan}), f"expected {{expected}}, got {{{name}}}"']
    if floats and isinstance(exp, list) and isinstance(got, list) and len(exp) != len(got):
        return [f'assert len({name}) == {len(want)}, f"expected {len(want)} values, got {{len({name})}}: {{{name}}}"']
    code, numpy = source(want)
    head = ["import numpy as np"] if numpy else []
    show = f"{{{name}!r}}" if isinstance(exp, str) else f"{{{name}}}"
    if isinstance(exp, (int, type(None))) and not isinstance(got, (list, dict)):
        op = "is" if want is None or isinstance(want, bool) else "=="
        return head + [f'assert {name} {op} {code}, f"expected {code}, got {show}"']
    if len(code) <= 40 and '"' not in code and "\\" not in code and "{" not in code:
        return head + [f'assert {name} == {code}, f"expected {code}, got {show}"']
    return head + [f"expected = {code}", f'assert {name} == expected, f"expected {{expected{'!r' if isinstance(exp, str) else ''}}}, got {show}"']


# --------------------------------------------------------------------------- the script


def _only_prints(node: ast.stmt) -> bool:
    """A ``print``, or a loop that only prints."""
    return bool(_printed(node)) or isinstance(node, ast.For) and not node.orelse and all(map(_only_prints, node.body))


def _printed(node: ast.stmt) -> ast.Call | None:
    call = node.value if isinstance(node, ast.Expr) else None
    return call if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "print" else None


def without_prints(text: str) -> str:
    """The script without its top-level ``print`` lines: the assert says what they showed."""
    lines, body = text.splitlines(), ast.parse(text).body
    keep = {n for node in body if not _only_prints(node) for n in range(node.lineno, node.end_lineno + 1)}
    drop = {n for node in body if _only_prints(node) for n in range(node.lineno, node.end_lineno + 1)}
    lines = [x for n, x in enumerate(lines, 1) if n not in drop or n in keep]
    return "\n".join(lines).rstrip() + "\n"


def _join(text: str, lines: list[str]) -> str:
    """The script with ``lines`` at its end. Their imports go to the top, once."""
    have = set(text.splitlines())
    imports = [x for x in lines if re.match(r"(import|from) \S+", x) and x not in have]
    rest = [x for x in lines if not re.match(r"(import|from) \S+", x)]
    gap = [""] if imports and not re.match(r"(import|from) \S+", text.lstrip("\n")) else []
    return "\n".join([*imports, *gap, text.rstrip("\n"), *rest]).strip("\n") + "\n"


def _name(expr: str, taken: set[str]) -> str:
    """A name for the value of an expression: what the last call or attribute is called."""
    tail = ""
    try:
        node = ast.parse(expr, mode="eval").body
        while isinstance(node, ast.Subscript):
            node = node.value
        node = node.func if isinstance(node, ast.Call) else node
        tail = node.attr if isinstance(node, ast.Attribute) else ""
    except SyntaxError:
        pass
    tail = tail.lower().strip("_")
    if not tail.isidentifier() or keyword.iskeyword(tail) or tail in taken or len(tail) < 3 or tail in ("tolist", "item", "numpy", "shape"):
        tail = "result"
    while tail in taken:
        tail += "_"
    return tail


_RUNNER = r'''
import ast, contextlib, io, json, sys
spec = json.load(open(sys.argv[1]))
sys.path.insert(0, spec["root"])
from biofuzz import asserts
sys.path.pop(0)
text, got, found = spec["script"], spec["got"], []
tree = ast.parse(text)
scope = {"__name__": "__main__"}

def look(node, value, where):
    for form in ("", ".tolist()", "list()"):
        try:
            v = value.tolist() if form == ".tolist()" else list(value) if form == "list()" else value
            if asserts.same(asserts.plain(v), got):
                found.append({"expr": ast.get_source_segment(text, node) if not isinstance(node, str) else node, "where": where, "form": form})
                break
        except Exception:
            pass

error = None
try:
    for node in tree.body:
        call = asserts._printed(node)
        if call:
            for k, arg in enumerate(call.args):
                if isinstance(arg, (ast.Constant, ast.Starred, ast.JoinedStr)):
                    continue
                name = f"_printed_{node.lineno}_{k}"
                step = ast.Module([ast.Assign([ast.Name(name, ast.Store())], arg)], [])
                exec(compile(ast.fix_missing_locations(step), "script", "exec", dont_inherit=True), scope)
                look(arg, scope[name], node.lineno)
                call.args[k] = ast.Name(name, ast.Load())
        exec(compile(ast.fix_missing_locations(ast.Module([node], [])), "script", "exec", dont_inherit=True), scope)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and not asserts._by_chance(got) and any(isinstance(n, ast.Call) for n in ast.walk(node.value)):
            look(node.targets[0], scope[node.targets[0].id], 0)
except BaseException as e:
    error = [type(e).__name__, str(e)[:300]]
json.dump({"found": found, "error": error, "names": sorted(k for k in scope if not k.startswith("_"))}, open(spec["out"], "w"))
'''


def _run(args: list[str], cwd: str, seconds: float) -> tuple[int | None, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("BIOFUZZ_")}
    env.setdefault("MPLBACKEND", "Agg")
    env.update({k: NO_NETWORK for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")})
    try:
        res = subprocess.run([sys.executable, *args], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, errors="replace", timeout=seconds)
        return res.returncode, res.stderr
    except subprocess.TimeoutExpired:
        return None, ""


def _files(where: str, files: dict[str, str]) -> bool:
    for name, text in (files or {}).items():
        path = Path(where, name).resolve()
        if not path.is_relative_to(Path(where).resolve()):
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
    return True


def outcome(script: str, files: dict[str, str] | None = None, checkout: Path | None = None) -> str:
    """How the script ends when a user runs it: "passed", "timeout" or the name of its error.

    ``checkout`` is a checkout of the project. Scripts that read the project's own test data find it at ``tests``.
    """
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as work:
        Path(tmp, "script.py").write_text(script, encoding="utf-8")
        if not _files(work, files or {}):
            return "bad file name"
        for name in ("tests", "Tests"):  # Biopython's folder has a capital letter
            if checkout and Path(checkout, name).is_dir() and not Path(work, name).exists():
                Path(work, name).symlink_to(Path(checkout, name).resolve())
        rc, err = _run([str(Path(tmp, "script.py"))], work, SECONDS)
    if rc is None:
        return "timeout"
    if rc == 0:
        return "passed"
    _, _, trace = err.rpartition("Traceback (most recent call last):\n")
    name = next((x for x in trace.splitlines() if x[:1].strip()), "").split(":")[0]  # the first line after the frames
    return name.rsplit(".", 1)[-1] if re.fullmatch(r"[\w.]+", name) else f"exit code {rc}"


def _explore(script: str, finding: dict, got: Any) -> dict:
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as work:
        spec, out = Path(tmp, "spec.json"), Path(tmp, "out.json")
        spec.write_text(json.dumps({"script": script, "got": got, "out": str(out), "root": str(Path(__file__).resolve().parent.parent)}))
        Path(tmp, "runner.py").write_text(_RUNNER)
        if not _files(work, finding.get("files") or {}):
            return {}
        _run([str(Path(tmp, "runner.py")), str(spec)], work, SECONDS)
        return json.loads(out.read_text()) if out.exists() else {}


Proof = Any  # see load
KEEP = "keep"


def load(project_dir: Path) -> dict[str, Proof]:
    """The hand-written proofs of a project: ``PROOFS`` in ``projects/<name>/asserts.py``, by the name of the check.

    The name is the ``check=`` of the harness; ``*`` stands for any text. A proof is one of

    * ``(name, expression)`` or ``(name, expression, lines before it)``: the expression gives the value that the
      check got. The comparison with the expected value is written here;
    * a text: the last lines of the script, with an ``assert`` of the correct behavior. For values that are no plain data;
    * ``{"script": text, "then": proof}``: another script, when the lines of the harness do not run alone;
      With ``"tries": 5`` the new script gets five runs to fail, for a bug that does not show in every run;
    * ``{"fails": "NameError"}``: the script stays, because it already ends with this error (a regular expression);
    * ``KEEP``: leave the script alone, because it needs a server or a program;
    * a function of the finding that returns one of these, or None when it does not know this case.
    """
    path = Path(project_dir) / "asserts.py"
    if not path.exists():
        return {}
    spec = importlib.util.spec_from_file_location(f"biofuzz_asserts_{Path(project_dir).name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PROOFS


def _proof(finding: dict, proofs: dict[str, Proof]) -> Proof:
    check = finding.get("signature", "").removeprefix("wrong result: ")
    proof = proofs.get(check) or next((v for k, v in proofs.items() if "*" in k and fnmatch.fnmatchcase(check, k)), None)
    return proof(finding) if callable(proof) else proof


def printed(finding: dict, which: int = -1) -> list[str]:
    """The arguments of one top-level ``print`` of the finding's script (the last one), as code."""
    script = finding["reproducer"]
    calls = [c for c in map(_printed, ast.parse(script).body) if c]
    return [ast.get_source_segment(script, arg) for arg in calls[which].args]


def shown(finding: dict, field: str) -> str:
    """The text that the check gives as "expected" or "got". A finding holds its repr."""
    try:
        value = ast.literal_eval(finding[field])
    except (ValueError, SyntaxError, TypeError):
        value = finding[field]
    return value if isinstance(value, str) else f"{finding[field]}"


def _scripts(script: str, proof: Proof, finding: dict) -> tuple[str, str] | None:
    """(script with an assert, the same with the actual value as the expected one or "")."""
    if isinstance(proof, dict):
        if "script" not in proof:
            return None
        script, proof = proof["script"], proof.get("then")
    bare, vals = without_prints(script), finding.get("values")
    if isinstance(proof, str):
        return _join(bare, proof.strip("\n").splitlines()), ""
    if vals is None or not _comparable(vals["expected"], vals["got"]):
        return None
    if proof:
        name, expr, *before = proof
        lines = [x for text in before for x in text.splitlines()]
    else:
        taken = {n.id for n in ast.walk(ast.parse(bare)) if isinstance(n, ast.Name)}
        seen = _explore(script, finding, vals["got"])
        exprs = {(f["expr"], f["form"]): f for f in seen.get("found", [])}
        pick = [f for f in exprs.values() if f["where"]] or list(exprs.values())
        shown = sum(not isinstance(a, ast.Constant) for c in map(_printed, ast.parse(script).body) if c for a in c.args)
        if len(pick) != 1 or _by_chance(vals["got"]) and shown != 1:
            return None  # not found, or one of several values, and only one of them has to change
        plain_expr, form, lines = pick[0]["expr"], pick[0]["form"], []
        expr = f"list({plain_expr})" if form == "list()" else plain_expr + form
        name = expr if expr.isidentifier() else _name(plain_expr, taken | set(seen.get("names", [])))
    if name != expr:
        lines = [*lines, f"{name} = {expr}"]
    return _join(bare, lines + comparison(name, vals)), _join(bare, lines + comparison(name, vals, twin=True))


def shows_error(finding: dict, checkout: Path | None = None) -> str:
    """How the script of a crash or a hang ends. ``finding["asserts"]`` is set only when the script shows that failure.

    A script that ends in another way lacks a step of the harness, so an issue keeps the script that it has.
    """
    end = outcome(finding.get("reproducer") or "", finding.get("files"), checkout)
    want = "timeout" if finding.get("kind") == "hang" else finding.get("signature", "").split(" in ")[0].rsplit(".", 1)[-1]
    if end != want:
        return f"kept: the script ends with {end}, not with {want}"
    finding["asserts"] = True
    return f"the script ends with {end}"


def _reported(end: str, finding: dict) -> bool:
    """True when the script ends with the error, or the crash, that the check reports as the actual result."""
    if end.startswith("exit code -"):
        return "exit code -" in f"{finding.get('got')}"
    return end not in ("passed", "timeout") and re.search(rf"\b{re.escape(end)}\b", f"{finding.get('got')}") is not None


def add(finding: dict, proofs: dict[str, Proof] | None = None, checkout: Path | None = None) -> str:
    """Give the finding's script an assert when that is possible. Returns what was done, for the log.

    ``finding["asserts"]`` then says whether the script fails while the bug exists.
    """
    script, files = finding.get("reproducer") or "", finding.get("files")
    if finding.get("kind") != "wrong-result" or not script:
        return "no script to change"
    finding["asserts"] = False
    try:
        proof = _proof(finding, proofs or {})
        if proof == KEEP:
            return "kept: marked to stay as it is"
        pair = _scripts(script, proof, finding)
        if pair:
            new, twin = pair
            for _ in range(proof.get("tries", 1) if isinstance(proof, dict) else 1):
                if (end := outcome(new, files, checkout)) != "passed":
                    break
            if end != "AssertionError" and not _reported(end, finding):
                return f"kept: with an assert the script ends with {end}"
            if twin and (end := outcome(twin, files, checkout)) != "passed":
                return f"kept: the assert does not accept the value that the check got ({end})"
            finding.update(reproducer=new, asserts=True)
            return "assert added"
        end = outcome(script, files, checkout)
        fails = proof["fails"] if isinstance(proof, dict) and "fails" in proof else None
    except Exception as e:  # noqa: BLE001 - the finding is filed with the script of its harness
        return f"kept: {type(e).__name__}: {e}"
    if not (re.fullmatch(fails, end) if fails else _reported(end, finding)):
        return f"kept: no line of the script gives the value that the check got (it ends with {end})"
    finding["asserts"] = True
    return f"the script fails by itself with {end}"
