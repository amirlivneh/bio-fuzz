#!/usr/bin/env python3
"""Fuzz Biotite's RNA secondary structure functions against brute force.

Each input is a set of base pairs, sometimes with scores and helices, or a dot-bracket text. Checks:

1. Dot-bracket text and base pairs convert into each other without loss.
2. The nested part that ``pseudoknots`` keeps has no crossing, and no other choice scores higher.
3. Every pseudoknot order is free of crossings, and the order of the given pairs does not matter.
"""

from itertools import combinations

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.structure as struc

IMPORTS = btgen.IMPORTS
WHY = "Dot-bracket text is how RNA structures are stored and compared; a lost or moved pair is another fold."
OPEN, CLOSE = "([{<ABCDEFGHIJKLMNOPQRSTUVWXYZ", ")]}>abcdefghijklmnopqrstuvwxyz"


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    (from_pairs if p.int(0, 3) else from_text)(p)


def crossing(a, b):
    return a[0] < b[0] < a[1] < b[1] or b[0] < a[0] < b[1] < a[1]


def parse(text):
    stacks, out = {}, []
    for i, c in enumerate(text):
        if c in OPEN:
            stacks.setdefault(OPEN.index(c), []).append(i)
        elif c in CLOSE:
            out.append((stacks[CLOSE.index(c)].pop(), i))
    return sorted(out)


def from_pairs(p):
    length = p.int(2, 40)
    free, pairs = list(range(length)), []
    for _ in range(p.int(0, 9)):
        if len(free) < 2:
            break
        i, j = sorted((p.pick(free), p.pick(free)))
        while i < j and i in free and j in free and len(pairs) < 12:  # a helix
            pairs.append((i, j))
            free.remove(i), free.remove(j)
            if p.int(0, 2) == 2:
                break
            i, j = i + 1, j - 1
    flipped = [(j, i) if p.int(0, 5) == 5 else (i, j) for i, j in pairs]
    scores = [p.int(1, 6) for _ in pairs] if p.bool() else None
    most = harness.setting("max_pseudoknot_order", p.pick([None, 0, 1]), None)
    array = np.array(flipped, dtype=int).reshape(-1, 2)
    harness.code(f"pairs = np.array({flipped!r}, dtype=int).reshape(-1, 2)", f"scores = {None if scores is None else f'np.array({scores!r})'}", f"print(struc.pseudoknots(pairs, scores=scores, max_pseudoknot_order={most}))",
                 f"print(struc.dot_bracket(pairs, {length}, scores=scores, max_pseudoknot_order={most}))", imports=IMPORTS)
    given = None if scores is None else np.array(scores)
    orders = struc.pseudoknots(array, scores=given, max_pseudoknot_order=most)
    weight = scores or [1] * len(pairs)
    n = len(pairs)
    best = 0
    if n:
        clash = [[crossing(pairs[i], pairs[j]) for j in range(n)] for i in range(n)]
        best = search(clash, weight)
    for row in orders.tolist():
        if not n:
            continue
        got = sum(w for w, o in zip(weight, row) if o == 0)
        harness.check(got == best, "pseudoknots does not keep the nested pairs with the highest score", check="pseudoknots: optimum", expected=best, got=(got, row), why=WHY)
        for k in set(row) - {-1}:
            level = [pairs[i] for i in range(n) if row[i] == k]
            harness.check(not any(crossing(a, b) for a, b in combinations(level, 2)), "Two pairs of one pseudoknot order cross each other", check="pseudoknots: crossing", expected="no crossing", got=row, why=WHY)
        if most is None:
            harness.check(-1 not in row, "pseudoknots leaves out a pair although no highest order is given", check="pseudoknots: all pairs", got=row, why=WHY)
        else:
            harness.check(max(row) <= most, "pseudoknots exceeds max_pseudoknot_order", check="pseudoknots: highest order", expected=most, got=max(row), why=WHY)
    if orders.max(initial=0) >= len(OPEN):
        return
    # equally good solutions come in no fixed order, so the two functions are compared as sets
    allowed = {tuple(sorted(pairs[i] for i in range(n) if row[i] != -1)) for row in orders.tolist()}
    for text in struc.dot_bracket(array, length, scores=given, max_pseudoknot_order=most):
        want = parse(text)
        harness.check(len(text) == length and tuple(want) in allowed, "dot_bracket text does not hold the base pairs", check="dot_bracket: pairs", expected=sorted(allowed), got=text, why=WHY)
        again = [tuple(map(int, x)) for x in struc.base_pairs_from_dot_bracket(text)]
        harness.check(again == want, "base_pairs_from_dot_bracket gives other pairs than the text has", check="dot_bracket: round trip", expected=want, got=again, why=WHY)
    if n > 1:
        turned = struc.pseudoknots(array[::-1], scores=None if given is None else given[::-1], max_pseudoknot_order=most)
        a, b = {tuple(r) for r in orders.tolist()}, {tuple(r[::-1]) for r in turned.tolist()}
        harness.check(a == b, "pseudoknots depends on the order of the pairs", check="pseudoknots: order of pairs", expected=sorted(a)[:6], got=sorted(b)[:6], why=WHY)


def search(clash, weight):
    """The highest score of pairs without a crossing."""
    n = len(weight)

    def go(i, banned, score, rest):
        nonlocal best
        if score > best:
            best = score
        if i == n or score + rest <= best:
            return
        if i not in banned:
            go(i + 1, banned | {j for j in range(i + 1, n) if clash[i][j]}, score + weight[i], rest - weight[i])
        go(i + 1, banned, score, rest - weight[i])

    best = 0
    go(0, frozenset(), 0, sum(weight))
    return best


def from_text(p):
    text = "".join(p.pick("(().)[].{}<>Aa") for _ in range(p.int(0, 24)))
    harness.code(f"print(struc.base_pairs_from_dot_bracket({text!r}))", imports=IMPORTS)
    try:
        want = parse(text)
        valid = 2 * len(want) == sum(c != "." for c in text)
    except (KeyError, IndexError):
        valid = False
    with harness.rejects(ValueError, IndexError) as r:
        got = [tuple(map(int, x)) for x in struc.base_pairs_from_dot_bracket(text)]
    harness.check(r.ok == valid, "base_pairs_from_dot_bracket accepts unbalanced text or refuses balanced text", check="text: valid", expected=valid, got=r.ok, why=WHY)
    if r.ok:
        harness.check(got == want, "base_pairs_from_dot_bracket gives other pairs than the text has", check="text: pairs", expected=want, got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(4))
