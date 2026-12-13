#!/usr/bin/env python3
"""Write seeds/ for the DeepChem targets.

The DeepChem harnesses decode every setting and value from the input with FuzzedDataProvider, so any
byte string is a valid input. Seeds are random byte strings of a few lengths, so the first runs
start from many different settings instead of from the all-zero defaults.
"""

import hashlib
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    rng = random.Random(0)
    for harness in sorted((ROOT / "harnesses").glob("fuzz_*.py")):
        target = harness.stem.removeprefix("fuzz_")
        d = ROOT / "seeds" / target
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        for n in [16, 32, 64, 128, 256, 512] * 4:
            blob = bytes(rng.randrange(256) for _ in range(n))
            (d / hashlib.sha1(blob).hexdigest()).write_bytes(blob)


if __name__ == "__main__":
    main()
