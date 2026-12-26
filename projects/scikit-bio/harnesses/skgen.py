"""Shared by the scikit-bio harnesses: realistic sequences, trees and count tables, with the code that builds them.

The bulk of the data (letters, counts, branch lengths) comes from a random generator whose seed the fuzzer
draws. An input that runs out of bytes then still gives a sample of ordinary size and content, instead of
a constant sequence or an empty table. The fuzzer draws the choices: sizes, settings, and which
features the data has (gaps, ambiguous letters, zeros, ties, multifurcations).
"""

from __future__ import annotations

import io
import math
import os
import re
import warnings

import numpy as np

from biofuzz import harness

warnings.filterwarnings("ignore")  # negative eigenvalues, constant inputs: warnings that most inputs give
np.seterr(all="ignore")
# Some compiled loops start one thread per CPU for every tiny step. Next to other busy processes that takes seconds.
os.environ.setdefault("OMP_NUM_THREADS", "1")
harness.no_jit_when_fuzzing("skbio")  # before a harness imports skbio

PROT = "ACDEFGHIKLMNPQRSTVWY"
DEGENERATE = {"DNA": "RYSWKMBDHVN", "RNA": "RYSWKMBDHVN", "Protein": "BZX"}
LETTERS = {"DNA": "ACGT", "RNA": "ACGU", "Protein": PROT}
IUPAC = {"R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT"}


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def engine(p) -> str:
    """The compiled code behind a function: Cython by default, or the same algorithm written with Numba."""
    return harness.setting("engine", p.pick(["cython", "cython", "numba"]), "cython")


# ----------------------------------------------------------------------- comparisons


def same(got, want, rtol: float = 1e-7, atol: float = 1e-9) -> bool:
    """Whether two numbers or arrays agree; NaN equals NaN."""
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    return got.shape == want.shape and bool(np.allclose(got, want, rtol=rtol, atol=atol, equal_nan=True))


def equal(got, want, summary: str, check: str, why: str, rtol: float = 1e-7, atol: float = 1e-9, **kw) -> None:
    """Report numbers that differ from the reference by more than rounding."""
    harness.check(same(got, want, rtol, atol), summary, check=check, expected=want, got=got, why=why, **kw)


def exact(got, want, summary: str, check: str, why: str, **kw) -> None:
    harness.check(got == want, summary, check=check, expected=want, got=got, why=why, **kw)


# ----------------------------------------------------------------------- sequences


def sequence(gen, n: int, kind: str = "DNA", degenerate: float = 0, gaps: float = 0) -> str:
    """Random letters with the composition of a real sequence, not all letters equally often."""
    letters = LETTERS[kind]
    out = gen.choice(list(letters), n, p=gen.dirichlet(np.full(len(letters), 20.0)))
    for rate, extra in ((degenerate, DEGENERATE[kind]), (gaps, "-")):
        if rate:
            out = np.where(gen.random(n) < rate, gen.choice(list(extra), n), out)
    return "".join(out)


def mutate(gen, text: str, kind: str = "DNA", substitutions: float = 0.15, indels: float = 0.04) -> str:
    """A relative of a sequence: some letters replaced, some short pieces inserted or deleted."""
    out, i = [], 0
    while i < len(text):
        r = gen.random()
        if r < indels / 2:
            i += int(gen.integers(1, 5))
            continue
        if r < indels:
            out.append(sequence(gen, int(gen.integers(1, 5)), kind))
        out.append(str(gen.choice(list(LETTERS[kind]))) if gen.random() < substitutions else text[i])
        i += 1
    return "".join(out) or text[:1]


def aligned(gen, rows: int, columns: int, kind: str = "DNA", gaps: float = 0.0, degenerate: float = 0.0, divergence: float = 0.2) -> list[str]:
    """Rows of an alignment: relatives of one sequence, with runs of gaps."""
    base = np.array(list(sequence(gen, columns, kind)))
    out = []
    for _ in range(rows):
        row = np.where(gen.random(columns) < divergence, gen.choice(list(LETTERS[kind]), columns), base)
        if degenerate:
            row = np.where(gen.random(columns) < degenerate, gen.choice(list(DEGENERATE[kind]), columns), row)
        for start in np.flatnonzero(gen.random(columns) < gaps / 2.5):
            row[start:start + int(gen.integers(1, 5))] = "-"
        if (row == "-").all():
            row[0] = base[0]
        out.append("".join(row))
    return out


# ----------------------------------------------------------------------- trees


class Node:
    """A plain tree: the independent model that skbio's trees are compared with."""

    def __init__(self, name=None, length=None, children=()):
        self.name, self.length, self.children = name, length, list(children)

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

    def tips(self) -> list:
        return [n for n in self.walk() if not n.children]

    def newick(self) -> str:
        inner = "(" + ",".join(c.newick() for c in self.children) + ")" if self.children else ""
        return inner + (self.name or "") + ("" if self.length is None else f":{self.length!r}")

    def edges(self) -> list:
        """(names of the tips below, length) of every branch below this node."""
        return [(frozenset(t.name for t in n.tips()), n.length) for n in self.walk() if n is not self]


def tree(gen, names, multifurcations: float = 0.0, unrooted: bool = False, inner_names: bool = False, zeros: float = 0.0, ultrametric: bool = False) -> Node:
    """A random tree over the given tip names, with lengths of two decimals."""
    heights = {}
    nodes = [Node(name, 0.0) for name in names]
    for node in nodes:
        heights[id(node)] = 0.0
    last, number = 0.0, 0
    while len(nodes) > 1:
        k = 3 if len(nodes) > 3 and gen.random() < multifurcations else 2
        if unrooted and len(nodes) <= 3:
            k = len(nodes)
        picked = [nodes.pop(int(gen.integers(len(nodes)))) for _ in range(k)]
        last = round(last + float(gen.integers(5, 100)) / 100, 2)
        for child in picked:
            if ultrametric:
                child.length = round(last - heights[id(child)], 2)
            else:
                child.length = 0.0 if gen.random() < zeros else float(gen.integers(1, 200)) / 100
        parent = Node(f"n{number}" if inner_names else None, None, picked)
        number += 1
        heights[id(parent)] = last
        nodes.append(parent)
    return nodes[0]


def distances(root: Node, names, unit: bool = False) -> np.ndarray:
    """Path lengths between tips: the sum of the branches that separate the two."""
    index = {name: i for i, name in enumerate(names)}
    out = np.zeros((len(names), len(names)))
    for below, length in root.edges():
        inside = np.zeros(len(names), dtype=bool)
        inside[[index[name] for name in below]] = True
        out[np.ix_(inside, ~inside)] += 1 if unit else length or 0.0
    return out + out.T


def splits(root: Node) -> dict:
    """{split of the tips in two sides: length} of the tree without its root, trivial splits included."""
    everything = frozenset(t.name for t in root.tips())
    out: dict = {}
    for below, length in root.edges():
        key = frozenset([below, everything - below])
        out[key] = out.get(key, 0.0) + (length or 0.0)
    return out


def from_skbio(node) -> Node:
    """The plain model of a TreeNode, read through its public attributes only."""
    return Node(node.name, node.length, [from_skbio(c) for c in node.children])


# ----------------------------------------------------------------------- count tables


def counts(gen, samples: int, taxa: int, depth: int = 200, sparsity: float = 0.3, dtype=int) -> np.ndarray:
    """A table of taxon counts (samples in rows) as sequencing gives it: skewed, with zeros, no empty sample."""
    table = np.zeros((samples, taxa), dtype=dtype)
    base = gen.lognormal(0, 1.5, taxa)
    for i in range(samples):
        weights = base * gen.lognormal(0, 0.7, taxa) * (gen.random(taxa) >= sparsity)
        if np.count_nonzero(weights) < 2:
            weights[gen.permutation(taxa)[:2]] = 1.0
        table[i] = gen.multinomial(int(depth * gen.uniform(0.5, 1.5)), weights / weights.sum())
    return table


def closed(x, axis=-1) -> np.ndarray:
    """Proportions that add up to one"""
    return x / x.sum(axis, keepdims=True)


def matrix(gen, model: Node, names, noise: float = 0.0) -> np.ndarray:
    """Distances of a tree, exact or with the relative error of an estimate from sequences."""
    out = distances(model, names)
    if noise:
        error = np.triu(gen.normal(0, noise, out.shape), 1)
        out = np.round(out * np.clip(1 + error + error.T, 0.2, None), 4)
    return out


def text(value) -> str:
    """Source code of a list, an array or a number."""
    return repr(value.tolist() if hasattr(value, "tolist") else value)


def written(obj, fmt: str, **kw) -> str:
    out = io.StringIO()
    obj.write(out, format=fmt, **kw)
    return out.getvalue()


def ids(n: int, prefix: str = "s") -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


__all__ = [name for name in dir() if not name.startswith("_")] + ["math", "re"]
