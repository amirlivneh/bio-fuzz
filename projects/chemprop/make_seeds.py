#!/usr/bin/env python3
"""Regenerate seeds/ from chemprop's test data plus hand-picked edge cases.

Seeds give the fuzzer valid molecules and reactions to mutate; RDKit's C++ parser is not
instrumented, so without seeds the fuzzer rarely stumbles on valid SMILES. Run from anywhere:
``python make_seeds.py --chemprop path/to/chemprop``.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import random
import shutil
import struct

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "seeds"

EDGE_SMILES = [
    "C",
    "[H][H]",
    "[Na+].[Cl-]",
    "C/C=C/C",
    "C[C@H](N)C(=O)O",
    "c1ccccc1",
    "[2H]C",
    "[NH4+]",
    "C1CC2CCC1C2",
    "[Fe+2]",
    "O=C=O",
    "C#N",
    "[C-]#[O+]",
    "c1ccc2ccccc2c1",
    "*C",
    "[F:2][Cl:1]",
    "B(O)O",
    "[Si](C)(C)(C)C",
    "CC(=O)[O-].[Na+]",
    "N#Cc1ccccc1",
]
EDGE_RXNS = [
    "[CH3:1][OH:2]>>[CH2:1]=[O:2]",
    "[C:1]>>[C:1]",
    "CC>>CC",
    "[O:1]=[C:2]>[Pt]>[O:1][C:2]",
    "[Na+:1].[Cl-:2]>>[Na:1][Cl:2]",
]


def smiles(path, n):
    with open(path) as fh:
        return [row[0] for row in list(csv.reader(fh))[1 : n + 1]]


def write(target, blobs):
    d = OUT / target
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for b in blobs:
        (d / hashlib.sha1(b).hexdigest()).write_bytes(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chemprop", type=Path, default=ROOT.parent.parent / "upstream" / "chemprop", help="chemprop checkout")
    data = ap.parse_args().chemprop / "tests" / "data"
    rng = random.Random(0)
    mols = smiles(data / "smis.csv", 40) + EDGE_SMILES
    rxns = smiles(data / "regression" / "rxn" / "rxn.csv", 15) + EDGE_RXNS

    write("molgraph", [bytes([rng.randrange(16), i % 3]) + s.encode() for i, s in enumerate(mols)])
    write("model", [bytes([rng.randrange(256), rng.randrange(256)]) + s.encode() for s in mols])
    write("reaction", [bytes([rng.randrange(8), i % 6]) + s.encode() for i, s in enumerate(rxns)])
    write(
        "mol_featurizers",
        [bytes([rng.randrange(5), rng.randrange(64), rng.randrange(2)]) + s.encode() for s in mols],
    )
    pipeline = []
    for _ in range(20):
        group = "\n".join(rng.sample(mols, rng.randint(1, 6))).encode()
        tail = bytes(rng.randrange(256) for _ in range(64))
        pipeline.append(group + b"\x00" + tail)
    write("data_pipeline", pipeline)
    write(
        "metrics",
        [b"".join(struct.pack("<d", rng.uniform(-50, 50)) for _ in range(40)) for _ in range(10)],
    )
    write_featurizer_settings()


def write_featurizer_settings():
    # Decoded with FuzzedDataProvider (every byte string is valid), so random bytes of a few lengths.
    rng = random.Random("featurizer_settings")
    write("featurizer_settings", [bytes(rng.randrange(256) for _ in range(n)) for n in [32, 64, 128, 256] * 6])


if __name__ == "__main__":
    main()
