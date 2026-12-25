# Adding a project

1. `projects/<name>/project.yaml`:

   ```yaml
   name: mylib
   display_name: MyLib
   description: One line about the project.
   repo: https://github.com/org/mylib
   branch: main
   packages: [mylib]            # instrumented and measured for coverage
   python: "3.12"               # optional: the Python version CI uses (default 3.12)
   install:
     - pip install "mylib @ git+https://github.com/org/mylib@{commit}"
   build_native: python setup.py build_ext --inplace  # optional: compiles C modules for `biofuzz bisect`
   native_sources: [src/rust, Cargo.toml]  # optional: what build_native compiles outside of the packages
   # (build_native runs in a checkout of the older version; $PROJECT_DIR is the folder of this file)
   renamed_parameters: {new: old}  # optional: lets `biofuzz bisect` call older versions
   targets:                     # optional per-target settings
     slow_target: {timeout: 120, max_seconds: 12600, workers: 2, plateau_seconds: 0, dict: smiles, regression: false}
   known_issues: []             # optional: findings tracked elsewhere
   ```

2. One executable `projects/<name>/harnesses/fuzz_<target>.py` per target:

   ```python
   #!/usr/bin/env python3
   from biofuzz import harness

   with harness.instrumented_imports("mylib"):
       import mylib

   def test_one_input(data: bytes) -> None:
       p = harness.Params(data)
       mode = p.pick(["fast", "exact"])
       x = p.floats(p.int(1, 64), -1e3, 1e3)
       harness.note("mode", mode)                                  # shown in issues
       harness.code(f"mylib.f(x, mode={mode!r})", imports=["import mylib"])  # standalone reproducer
       got, want = mylib.f(x, mode=mode), reference_f(x)
       harness.check(abs(got - want) < 1e-9, f"f(mode={mode!r}) disagrees with the reference",
                     check="f matches reference", expected=want, got=got,
                     why="Every caller of f gets the wrong number.")

   if __name__ == "__main__":
       harness.run(test_one_input)
   ```

   For bugs that need several calls on one object or file, write a `stateful.Machine` instead of
   `test_one_input`. The start of [`biofuzz/stateful.py`](../biofuzz/stateful.py) has an example and the rules.

3. Optional seeds in `projects/<name>/seeds/<target>/`.

The workflows pick up new projects and targets automatically.

## Bugs you already know

You often know a bug before continuous fuzzing reports it, because you read the code or saw the failure in a local
run while you wrote the test. Declare each one in `project.yaml` in the same commit as the test. The issue then
says so, and nobody takes the bug for a result of the search:

```yaml
known_when_written:
  - match: "^wrong result: f matches reference$"  # regular expression, searched in the signature
    how: read          # read (in the project's code), local run, or reported (somebody had reported it)
    targets: [exact]   # optional
```

`biofuzz run` prints the signature of each finding. This list only adds a line to the issue. To file no issue at all,
use `known_issues`.
