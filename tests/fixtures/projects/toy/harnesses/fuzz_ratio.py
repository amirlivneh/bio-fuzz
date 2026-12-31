#!/usr/bin/env python3
"""Toy harness: two bugs that must be found and must not stop fuzzing, plus a native crash."""

from biofuzz import harness

with harness.instrumented_imports("toylib"):
    import toylib


def test_one_input(data: bytes) -> None:
    toylib.crash(data)
    p = harness.Params(data)
    x = p.int(0, 9)
    harness.note("x", x)
    harness.code(f"print(toylib.double({x}))", imports=["import toylib"])
    harness.check(toylib.double(x) == 2 * x, f"double({x}) is wrong", check="double", expected=2 * x,
                  got=toylib.double(x), why="Doubling must double.")
    a, b = p.int(0, 3), p.int(0, 3)
    harness.note("ratio input", f"{a}/{b}")
    toylib.ratio(f"{a}/{b}")
    with harness.rejects(strict=True):  # a crash on a line of the library is no refusal
        toylib.positive(None if p.int(0, 3) == 3 else 1)


if __name__ == "__main__":
    harness.run(test_one_input)
