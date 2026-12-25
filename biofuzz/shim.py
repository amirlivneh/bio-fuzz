"""Run one harness on another version of the project: ``python -m biofuzz.shim OUT HARNESS --finding FILE``.

A harness is written for the development branch. On an older commit a name it imports may not exist
yet, or may live in another module, although the saved input never touches it. This runner keeps such
a harness usable:

* a name that is missing where the harness looks for it is taken from the module of the project that
  defines it at that commit;
* a name that exists nowhere becomes a placeholder. Only using it ends the replay, as "absent".

* a parameter that the old version does not have yet is left out of the call when the input gives it the
  value that is the default on the development branch (``BIOFUZZ_DEFAULTS``): the call means the same.
  A parameter that was renamed gets its old name (``renamed_parameters`` in project.yaml).

* a constant list of the harness that is made from the project, such as its file formats, keeps the
  development branch's items and order (``BIOFUZZ_CONSTANTS``). The input picks from it by position, so
  with an older list the same bytes would mean another test case.

It also records what a plain replay does not show and :mod:`biofuzz.bisect` needs, in the JSON file OUT:
which checks ran, which errors ``harness.rejects`` swallowed, and what was absent. Without that, an
old version that merely refuses the input would look like one that gives the right answer.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import collections.abc
import functools
import importlib
import json
import os
import re
import runpy
import sys
import traceback
import types
import warnings
from pathlib import Path

from . import harness

LOG: dict = {"checks": [], "rejected": [], "absent": [], "root": ""}
ROOT = Path(os.environ.get("BIOFUZZ_SOURCE", "."))
PACKAGES = [p for p in os.environ.get("BIOFUZZ_PACKAGES", "").split(",") if p]


class Absent(BaseException):
    """The input needs something this version does not have. Not an Exception: harnesses must not catch it."""


def defining_files(name: str) -> list[str]:
    """Modules of the project that define ``name`` at this commit, the shortest path first."""
    if not name.isidentifier():
        return []
    pattern = re.compile(rf"^(?:async\s+)?(?:def|class)\s+{re.escape(name)}\b|^{re.escape(name)}\s*[:=]", re.MULTILINE)
    found = []
    for pkg in PACKAGES:
        for path in (ROOT / pkg).rglob("*.py"):
            if "test" in path.name or "/tests/" in str(path):
                continue
            if pattern.search(path.read_text(errors="replace")):
                parts = path.relative_to(ROOT).with_suffix("").parts
                found.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return sorted(found, key=lambda m: (m.count("."), m))


def find_elsewhere(name: str):
    """(True, the object) when another module of the project defines ``name``."""
    for module in defining_files(name):
        try:
            return True, getattr(importlib.import_module(module), name)
        except Exception:  # noqa: BLE001 - that module does not import here
            continue
    return False, None


class Placeholder:
    """Stands for a missing name; using it raises :class:`Absent`, unless it leads to a name that moved."""

    def __init__(self, path: str, why: str):
        self.__dict__.update(_path=path, _why=why)

    def _use(self, *_a, **_k):
        LOG["absent"].append({"name": self._path, "why": self._why,
                              "defined": defining_files(self._path.rsplit(".", 1)[-1])[:3]})
        raise Absent(f"{self._path}: {self._why}")

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        ok, value = find_elsewhere(name)
        return value if ok else Placeholder(f"{self._path}.{name}", self._why)

    __call__ = __iter__ = __getitem__ = __len__ = __contains__ = __enter__ = __instancecheck__ = _use


def _ours(name: str) -> bool:
    return name.split(".")[0] in PACKAGES


def lookup(module_name: str, name: str, module=None, why: str = "does not exist"):
    if module is not None and hasattr(module, name):
        return getattr(module, name)
    try:
        return importlib.import_module(f"{module_name}.{name}")
    except ModuleNotFoundError as e:
        if not _ours(e.name or ""):
            why = f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001 - the old code does not run with these dependencies
        why = f"{type(e).__name__}: {e}"
    ok, value = find_elsewhere(name)
    if ok:
        return value
    if name.endswith(("Error", "Exception", "Warning")) and why == "does not exist":
        return type(name, (Exception,), {})  # an old version never raises it, but "except" needs a class
    return Placeholder(f"{module_name}.{name}", why)


def patch_imports() -> None:
    real = builtins.__import__

    def tolerant(name, globals=None, locals=None, fromlist=(), level=0):
        caller = (globals or {}).get("__file__") or ""
        if level or not _ours(name) or "/harnesses/" not in caller:
            return real(name, globals, locals, fromlist, level)
        top = real(name.split(".")[0])  # without the package itself there is nothing to test
        if not fromlist and "." not in name:
            return top
        why = "does not exist"
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as e:
            module = None
            if not _ours(e.name or ""):
                why = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001
            module, why = None, f"{type(e).__name__}: {e}"
        if not fromlist:
            if module is None:  # "import a.b.c as x" and sys.modules["a.b.c"] look here for it
                parts = name.split(".")
                for n in range(2, len(parts) + 1):
                    sys.modules.setdefault(".".join(parts[:n]), Placeholder(".".join(parts[:n]), why))
            return top
        out = types.ModuleType(name)
        if module is not None:
            out.__dict__.update(module.__dict__)
        for item in fromlist:
            if item != "*":
                setattr(out, item, lookup(name, item, module, why))
        return out

    builtins.__import__ = tolerant


NO_PARAMETER = re.compile(r"([\w.]+)\(\) got an unexpected keyword argument '(\w+)'")


def defaults_table(root: Path, packages: list[str]) -> dict[str, dict[str, list[str]]]:
    """{"function" or "Class.method": {parameter: [source text of its default, ...]}} for a source tree.

    Made once by the process that searches, because an old Python cannot parse the development branch."""
    table: dict[str, dict[str, list[str]]] = {}

    def add(name: str, parameter: str, default: ast.expr | None) -> None:
        if default is not None:
            table.setdefault(name, {}).setdefault(parameter, []).append(ast.unparse(default))

    for path in (p for pkg in packages for p in (root / pkg).rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except SyntaxError:
            continue
        for scope in [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))]:
            prefix = f"{scope.name}." if isinstance(scope, ast.ClassDef) else ""
            for node in scope.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    plain, a = [*node.args.posonlyargs, *node.args.args], node.args
                    for arg, default in [*zip(plain[len(plain) - len(a.defaults):], a.defaults), *zip(a.kwonlyargs, a.kw_defaults)]:
                        add(prefix + node.name, arg.arg, default)
                elif prefix and isinstance(node, ast.AnnAssign):  # a dataclass field
                    add(f"{prefix}__init__", ast.unparse(node.target), node.value)
    return table


def development_defaults(qualname: str, parameter: str) -> list[str]:
    path = os.environ.get("BIOFUZZ_DEFAULTS", "")
    table = json.loads(Path(path).read_text()) if path else {}
    return table.get(".".join(qualname.split(".")[-2:]), {}).get(parameter, [])


def is_default(value, defaults: list[str]) -> bool:
    for text in defaults:
        try:
            default = ast.literal_eval(text)
        except (ValueError, SyntaxError):  # an enum member, such as MetricReduction.MEAN for "mean"
            if str(getattr(value, "value", value)).lower() == text.rsplit(".", 1)[-1].lower():
                return True
            continue
        if type(value) is type(default) and value == default or value is default:
            return True
    return False


def allow_default(qualname: str, parameter: str, namespace: dict) -> bool:
    """Let the function take ``parameter`` when it has the development branch's default. False if not possible."""
    defaults = development_defaults(qualname, parameter)
    old_name = json.loads(os.environ.get("BIOFUZZ_OLD_NAMES") or "{}").get(parameter)
    if not defaults and not old_name:
        return False

    def tolerant(function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            if parameter in kwargs and is_default(kwargs[parameter], defaults):
                del kwargs[parameter]
            elif parameter in kwargs and old_name:
                kwargs[old_name] = kwargs.pop(parameter)
            return function(*args, **kwargs)

        return call

    scopes = [namespace] + [vars(m) for n, m in list(sys.modules.items()) if m is not None and _ours(n)]
    *owner, name = qualname.split(".")
    replaced: dict[int, object] = {}
    for scope in scopes:
        for key, value in list(scope.items()):
            if owner and isinstance(value, type) and value.__qualname__ == ".".join(owner) and name in vars(value):
                if id(value) not in replaced:
                    replaced[id(value)] = value
                    setattr(value, name, tolerant(vars(value)[name]))
            elif not owner and callable(value) and getattr(value, "__qualname__", "") == name \
                    and _ours(getattr(value, "__module__", None) or ""):
                scope[key] = replaced.setdefault(id(value), tolerant(value))
    return bool(replaced)


PYTHON_2_NAMES = re.compile(r"name '(basestring|unicode|unichr|long|xrange|reduce|raw_input|file)' is not defined")


def root_cause(exc: BaseException) -> BaseException:
    """The error behind a wrapper such as "applying transform ..."."""
    while exc.__cause__ is not None:
        exc = exc.__cause__
    return exc


def record_exit() -> None:
    """A command line that this version refuses is a refused input, not a crash."""
    LOG["rejected"].append({"error": "SystemExit", "message": LAST_USAGE_ERROR[0] or "the command stops at once",
                            "class": "SystemExit", "in_harness": True})


LAST_USAGE_ERROR = [""]


def with_defaults(test_one_input, limit: int = 12):
    """Repeat the input while leaving out one more unknown parameter helps."""

    def test(data: bytes) -> None:
        tried = set()
        while True:
            for key in ("checks", "rejected", "absent"):
                LOG[key].clear()
            error = None
            try:
                test_one_input(data)
            except TypeError as e:
                error = e
            except SystemExit:
                record_exit()
                return
            messages = [str(error)] if error else [r["message"] for r in LOG["rejected"] if r["error"] == "TypeError"]
            new = [m.groups() for text in messages if (m := NO_PARAMETER.search(text)) and m.groups() not in tried]
            if new and len(tried) < limit and allow_default(*new[0], test_one_input.__globals__):
                tried.add(new[0])
                harness._CTX.reset()
                continue
            if error:
                raise error
            return

    return test


def _harness_scopes(test_one_input) -> dict[str, dict]:
    """The global names of the harness and of the helper modules next to it."""
    scopes = {"__main__": test_one_input.__globals__}
    folder = Path(test_one_input.__globals__.get("__file__") or "?").resolve().parent
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if name != "__main__" and path and Path(path).resolve().parent == folder:
            scopes[name] = vars(module)
    return scopes


def constants(scope: dict) -> dict[str, list]:
    """{name: [kind, content]} of the lists that a harness module holds in constants.

    "text" is the source text of a list of plain values, "names" the names of a list of objects."""
    found: dict[str, list] = {}
    for name, value in scope.items():
        if not re.fullmatch(r"_?[A-Z][A-Z0-9_]*", name) or not isinstance(value, (list, tuple)) or not value:
            continue
        try:
            text = repr(value)
            if ast.literal_eval(text) == value and str(ROOT) not in text:
                found[name] = ["text", text]
            continue
        except Exception:  # noqa: BLE001 - it holds more than plain values
            pass
        try:
            names = [str(v) for v in value]
        except Exception:  # noqa: BLE001
            continue
        if len(set(names)) == len(names) and not any(" at 0x" in n for n in names):
            found[name] = ["names", names]
    return found


def pin_constants(test_one_input) -> None:
    """Save the development branch's constant lists, or use the saved ones on another commit."""
    if not os.environ.get("BIOFUZZ_CONSTANTS"):
        return
    path, scopes = Path(os.environ["BIOFUZZ_CONSTANTS"]), _harness_scopes(test_one_input)
    if not path.exists():
        path.write_text(json.dumps({name: constants(scope) for name, scope in scopes.items()}))
        return
    for module, saved in json.loads(path.read_text()).items():
        scope = scopes.get(module, {})
        now = constants(scope)
        for name, (kind, content) in saved.items():
            if name not in scope or now.get(name) == [kind, content]:
                continue
            if kind == "text":
                scope[name] = ast.literal_eval(content)
            elif now.get(name, [""])[0] == "names":
                old = dict(zip(now[name][1], scope[name]))
                scope[name] = type(scope[name])(old[n] if n in old else Placeholder(n, "does not exist") for n in content)


def patch_harness() -> None:
    run = harness.run

    def pinned_run(test, *a, **k):
        pin_constants(test)
        run(with_defaults(test), *a, **k)

    harness.run = pinned_run
    check, leave = harness.check, harness.rejects.__exit__

    def recording_check(cond, summary, **kw):
        LOG["checks"].append(kw.get("check") or summary)
        return check(cond, summary, **kw)

    def recording_leave(self, exc_type, exc, tb):
        swallowed = leave(self, exc_type, exc, tb)
        if swallowed:
            frames = traceback.extract_tb(tb)
            cause = root_cause(exc)
            LOG["rejected"].append({"error": type(cause).__name__, "message": str(cause)[:300],
                                    "class": harness.message_class(exc),
                                    "in_harness": bool(frames) and harness._is_harness_frame(frames[-1].filename)})
        return swallowed

    usage_error = argparse.ArgumentParser.error

    def recording_usage_error(self, message):
        LAST_USAGE_ERROR[0] = message
        return usage_error(self, message)

    argparse.ArgumentParser.error = recording_usage_error
    harness.check = recording_check
    harness.rejects.__exit__ = recording_leave


OLD_NUMPY_NAMES = {"float_": "float64", "complex_": "complex128", "unicode_": "str_", "string_": "bytes_", "Inf": "inf", "Infinity": "inf",
                   "NaN": "nan", "product": "prod", "cumproduct": "cumprod", "in1d": "isin", "row_stack": "vstack", "trapz": "trapezoid"}


def restore_old_names() -> None:
    """Names for the same thing that Python 3.10 and NumPy 2 removed: old commits import them."""
    for name in collections.abc.__all__:
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))
    try:
        import numpy as np
    except ImportError:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for old, new in OLD_NUMPY_NAMES.items():
            if not hasattr(np, old) and hasattr(np, new):
                setattr(np, old, getattr(np, new))
        for old, builtin in (("int", int), ("float", float), ("object", object), ("str", str), ("complex", complex)):
            if not hasattr(np, old):
                setattr(np, old, builtin)


def main() -> None:
    out, script = sys.argv[1], sys.argv[2]
    sys.argv = sys.argv[2:]
    restore_old_names()
    patch_imports()
    patch_harness()

    def save() -> None:
        LOG["root"] = next((str(Path(getattr(sys.modules[p], "__file__", None) or "?").parent.parent)
                            for p in PACKAGES if p in sys.modules), "")
        for key in ("checks", "rejected", "absent"):
            LOG[key] = LOG[key][:2000]
        Path(out).write_text(json.dumps(LOG))

    try:
        runpy.run_path(script, run_name="__main__")
    except Absent as e:
        print(e, file=sys.stderr)
        save()
        sys.stdout.flush()
        os._exit(harness_exit_absent)
    finally:
        save()


harness_exit_absent = 4

if __name__ == "__main__":
    # The harness must see the same module object that is patched here.
    from biofuzz import shim

    shim.main()
