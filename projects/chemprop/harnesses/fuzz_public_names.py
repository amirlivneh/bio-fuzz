#!/usr/bin/env python3
"""Check that chemprop's packages have all the names that they export.

``__all__`` lists the public names of a package. ``from package import *`` imports each of them, and it fails if one
name does not exist. Each input picks one package of chemprop and imports its public names in a new namespace.
"""

import importlib
import pkgutil

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import chemprop

PACKAGES = ["chemprop.nn", "chemprop.featurizers", "chemprop.uncertainty", "chemprop.data", "chemprop.models"]
PACKAGES += sorted(m.name for m in pkgutil.walk_packages(chemprop.__path__, "chemprop.") if m.ispkg and ".cli" not in m.name and m.name not in PACKAGES)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name = p.pick(PACKAGES)
    harness.feature("package", name)
    try:
        package = importlib.import_module(name)
    except ImportError:  # an optional dependency
        return
    harness.code(f"from {name} import *")
    problem = ""
    try:
        exec(f"from {name} import *", {})  # noqa: S102 -- the names come from chemprop
    except AttributeError as error:
        missing = [n for n in package.__all__ if not hasattr(package, n)]
        problem = f"AttributeError: {error}"
        harness.note("missing names", missing)
    harness.check(not problem, "`from package import *` fails for a package of chemprop, because its __all__ has names that do not exist", check="public names",
                  expected=f"every name in {name}.__all__ exists", got=problem, priority=harness.MID,
                  why="chemprop.nn, chemprop.featurizers and chemprop.uncertainty list classes in __all__ that were removed or renamed. A star import of these packages always fails.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(PACKAGES), per=2))
