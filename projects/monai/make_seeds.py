#!/usr/bin/env python3
"""Write seeds/ for the MONAI targets.

The MONAI harnesses decode every setting and value from the input with FuzzedDataProvider, so any
byte string is a valid input. Seeds are random byte strings of a few lengths, so the first runs
start from many different settings instead of from the all-zero defaults.

Existing seed directories are kept (pass --force to rewrite them), so adding a target does not change
the seeds of the others. Each target's seeds depend only on its name.
"""

import hashlib
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    force = "--force" in sys.argv
    for harness in sorted((ROOT / "harnesses").glob("fuzz_*.py")):
        target = harness.stem.removeprefix("fuzz_")
        d = ROOT / "seeds" / target
        if d.exists() and not force:
            continue
        rng = random.Random(target)
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        for n in [16, 32, 64, 128, 256, 512] * 4:
            blob = bytes(rng.randrange(256) for _ in range(n))
            (d / hashlib.sha1(blob).hexdigest()).write_bytes(blob)


if __name__ == "__main__":
    main()
