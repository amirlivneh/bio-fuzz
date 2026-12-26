#!/usr/bin/env python3
"""Fuzz the less common options of Biotite's functions, which the other targets leave at their defaults.

Checks, each against a short independent model or the same call without the option:

1. ``hbond`` between two selections, with either side as donor: the bonds of the whole structure that join the selections.
2. ``lddt`` with atom and partner masks, without contacts inside a chain, and with a filter: the definition over the pairs left.
3. ``align_vectors`` moves the first position onto the second and the first direction onto the second.
4. CIGAR strings with introns give the alignment back, and count as many bases as the alignment has.
5. Scores of a profile with background frequencies, CIF columns with a chosen value for missing cells, other gap letters.
6. ``sasa`` for chosen atoms equals the values of the whole structure. Bond length limits of the continuity checks.
"""

import warnings

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence as seq
    import biotite.sequence.align as align
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx

btgen.use_ccd()
IMPORTS = [*btgen.IMPORTS, "import biotite.structure.info as info"]
WHY = "The option selects what the analysis looks at, so a wrong pair or atom changes the conclusion."


def chosen(p, n: int) -> np.ndarray:
    return np.random.default_rng(p.int(0, 65535)).random(n) < p.pick([0.3, 0.5, 0.8])


def bonds_between(p):
    atoms, src = btgen.residues(p, pool=("SER", "LYS", "ASP", "HIS", "HOH", "G", "U", "NAG"), lo=2, hi=5, hydrogens=True)
    a, b = chosen(p, len(atoms)), chosen(p, len(atoms))
    side = p.pick(["both", "donor", "acceptor"])
    limits = {"cutoff_dist": p.pick([2.5, 3.5]), "cutoff_angle": p.pick([120, 90])}
    elements = p.pick([None, ("O",), ("N", "O")])
    if elements:
        limits.update(donor_elements=elements, acceptor_elements=elements)
    harness.code(*src, "a, b = np.zeros((2, len(atoms)), dtype=bool)", f"a[{np.flatnonzero(a).tolist()}] = True", f"b[{np.flatnonzero(b).tolist()}] = True", f"found = sorted(struc.hbond(atoms, a, b, selection1_type={side!r}, **{limits!r}).tolist())", "print(found)", imports=IMPORTS)
    every = struc.hbond(atoms, cutoff_dist=limits["cutoff_dist"], cutoff_angle=limits["cutoff_angle"]).tolist()
    if elements:
        every = [t for t in every if atoms.element[t[0]] in elements and atoms.element[t[2]] in elements]
    want = sorted(t for t in every if (side != "acceptor" and a[t[0]] and b[t[2]]) or (side != "donor" and b[t[0]] and a[t[2]]))
    found = sorted(struc.hbond(atoms, a, b, selection1_type=side, **limits).tolist())
    harness.feature("bonds", len(want))
    harness.check(found == want, "hbond between two selections gives other bonds than the whole structure has between them", check="hbond: selections", expected=want, got=found, why=WHY)


def local_distances(p):
    atoms, src = btgen.residues(p, lo=2, hi=5, hydrogens=False)
    n = len(atoms)
    rng = np.random.default_rng(p.int(0, 65535))
    noise = np.round(rng.normal(scale=p.pick([0.3, 1.5]), size=(n, 3)), 2).astype(np.float32)
    options, keep = {"inclusion_radius": p.pick([8, 15])}, np.ones((n, n), dtype=bool)
    np.fill_diagonal(keep, False)
    lines = []
    left, right = np.ones(n, dtype=bool), np.ones(n, dtype=bool)
    if p.bool():
        left = options["atom_mask"] = chosen(p, n)
        lines += ["a = np.zeros(len(atoms), dtype=bool)", f"a[{np.flatnonzero(left).tolist()}] = True"]
    if p.bool():
        right = options["partner_mask"] = chosen(p, n)
        lines += ["b = np.zeros(len(atoms), dtype=bool)", f"b[{np.flatnonzero(right).tolist()}] = True"]
    if p.bool():
        options["exclude_same_chain"] = True
    if p.bool():
        options["filter_function"] = lambda pairs: np.abs(pairs[:, 0] - pairs[:, 1]) > 6
        keep &= np.abs(np.subtract.outer(np.arange(n), np.arange(n))) > 6
    level = p.pick(["all", "atom", "residue"])
    shown = ", ".join(f"{k}={ {'atom_mask': 'a', 'partner_mask': 'b', 'filter_function': 'lambda pairs: np.abs(pairs[:, 0] - pairs[:, 1]) > 6'}.get(k, v)}" for k, v in options.items())
    harness.code(*src, f"other = atoms.coord + np.array({noise.tolist()}, dtype=np.float32)", *lines, f"found = struc.lddt(atoms, other, aggregation={level!r}, {shown}).tolist()", "print(found)", imports=IMPORTS)
    other = atoms.coord + noise
    before, after = (np.linalg.norm(c[:, None] - c[None], axis=-1) for c in (atoms.coord.astype(float), other.astype(float)))
    same_chain = atoms.chain_id[:, None] == atoms.chain_id[None]
    keep &= ~(same_chain & (atoms.res_id[:, None] == atoms.res_id[None]))
    if options.get("exclude_same_chain"):
        keep &= ~same_chain
    keep &= (before <= options["inclusion_radius"]) & left[:, None] & right[None]
    change = np.abs(before - after)
    if np.abs(before - options["inclusion_radius"]).min() < 1e-3 or min(np.abs(change - b).min() for b in (0.5, 1, 2, 4)) < 1e-4:
        return  # float32 decides
    kept = np.mean([change <= b for b in (0.5, 1.0, 2.0, 4.0)], axis=0)
    bins = {"all": np.zeros(n, dtype=int), "atom": np.arange(n), "residue": struc.get_residue_positions(atoms, np.arange(n))}[level]
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore")
        want = [float((kept * keep)[bins == b].sum() / keep[bins == b].sum()) if keep[bins == b].sum() else float("nan") for b in range(bins.max() + 1)]
        found = np.atleast_1d(struc.lddt(atoms, other, aggregation=level, **options)).astype(float).tolist()
    harness.check(np.allclose(found, want, atol=1e-4, equal_nan=True), "lddt with masks or filters differs from its definition", check="lddt: options", expected=want, got=found, why=WHY)


def vectors(p):
    rng = np.random.default_rng(p.int(0, 65535))
    v, w, x, y = np.round(rng.normal(scale=3, size=(4, 3)), 2)
    if p.int(0, 3) == 0:
        w = -v * 2
    harness.code(f"v, w, x, y = np.array({np.round([v, w, x, y], 3).tolist()})", "move = struc.align_vectors(v, w, x, y)", "print(move.apply(np.array([x, x + v], dtype=np.float32)), y, w)", imports=IMPORTS)
    start, end = struc.align_vectors(v, w, x, y).apply(np.array([x, x + v], dtype=np.float32)).astype(float)
    harness.check(np.allclose(start, y, atol=1e-3), "The start position does not reach the target position", check="align_vectors: position", expected=y.tolist(), got=start.tolist(), why=WHY)
    harness.check(np.allclose((end - start) / np.linalg.norm(v), w / np.linalg.norm(w), atol=1e-3), "The start direction does not reach the target direction", check="align_vectors: direction", expected=(w / np.linalg.norm(w)).tolist(), got=((end - start) / np.linalg.norm(v)).tolist(), why=WHY)


def introns(p):
    """A read of messenger RNA against its gene: exons that match, introns between them"""
    rng = np.random.default_rng(p.int(0, 65535))
    draw = lambda n: "".join(rng.choice(list("ACGT"), n))  # noqa: E731
    exons, gaps = [draw(int(rng.integers(3, 12))) for _ in range(p.int(2, 4))], []
    gene, read, trace = draw(p.int(0, 5)), "", []
    for i, exon in enumerate(exons):
        if i:
            gaps.append((len(gene), len(gene) + int(rng.integers(4, 20))))
            trace += [[k, -1] for k in range(*gaps[-1])]
            gene += draw(gaps[-1][1] - gaps[-1][0])
        trace += [[len(gene) + k, len(read) + k] for k in range(len(exon))]
        gene += exon
        read += exon
        if p.int(0, 2) == 0:  # one base that only the gene has
            trace.append([len(gene), -1])
            gene += draw(1)
    while trace[-1][1] == -1:
        trace.pop()
    gene += draw(p.int(0, 5))
    clip = draw(p.int(0, 4))
    trace = np.array([[a, b if b < 0 else b + len(clip)] for a, b in trace])
    read = clip + read
    hard = bool(clip) and p.bool()
    harness.code(f"gene, read = seq.NucleotideSequence({gene!r}), seq.NucleotideSequence({read!r})", f"alignment = align.Alignment([gene, read], np.array({trace.tolist()}))", f"cigar = align.write_alignment_to_cigar(alignment, introns={gaps}, hard_clip={hard})", "print(cigar)", imports=["import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align"])
    a, b = seq.NucleotideSequence(gene), seq.NucleotideSequence(read)
    cigar = align.write_alignment_to_cigar(align.Alignment([a, b], trace), introns=gaps, hard_clip=hard)
    want, last = [], None
    inside = {k for g in gaps for k in range(*g)}
    for r, s in trace.tolist():
        letter = "M" if s >= 0 else "N" if r in inside else "D"
        if letter == last:
            want[-1][0] += 1
        else:
            want.append([1, letter])
        last = letter
    text = (f"{len(clip)}{'H' if hard else 'S'}" if clip else "") + "".join(f"{n}{c}" for n, c in want)
    harness.check(cigar == text, "The CIGAR string does not describe the alignment", check="write_alignment_to_cigar: introns", expected=text, got=cigar, why=WHY)
    if not hard:
        back = align.read_alignment_from_cigar(cigar, int(trace[0, 0]), a, b)
        inner = back.trace[np.flatnonzero((back.trace >= 0).all(axis=1))]
        pairs = trace[(trace >= 0).all(axis=1)]
        harness.check(inner.tolist() == pairs.tolist(), "The CIGAR string gives other pairs of bases back", check="read_alignment_from_cigar: introns", expected=pairs.tolist(), got=inner.tolist(), why=WHY)


def small_options(p):
    kind = p.pick(["profile", "column", "gaps"])
    rng = np.random.default_rng(p.int(0, 65535))
    harness.feature(kind)
    if kind == "profile":
        rows = ["".join(rng.choice(list("ACGT"), 6)) for _ in range(p.int(2, 6))]
        background, extra, text = np.round(rng.dirichlet(np.full(4, 8)), 3), p.pick([1, 2]), "".join(rng.choice(list("ACGT"), 6))
        harness.code(f"alignment = align.Alignment([seq.NucleotideSequence(s) for s in {rows!r}], np.repeat(np.arange(6)[:, None], {len(rows)}, axis=1))", "profile = seq.SequenceProfile.from_alignment(alignment)", f"found = profile.sequence_score(seq.NucleotideSequence({text!r}), np.array({background.tolist()}), pseudocount={extra})", "print(found)", imports=["import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align"])
        profile = seq.SequenceProfile.from_alignment(align.Alignment([seq.NucleotideSequence(s) for s in rows], np.repeat(np.arange(6)[:, None], len(rows), axis=1)))
        want = sum(np.log2((sum(r[i] == c for r in rows) + extra / 4) / (len(rows) + extra) / background["ACGT".index(c)]) for i, c in enumerate(text))
        found = profile.sequence_score(seq.NucleotideSequence(text), background, pseudocount=extra)
        harness.check(abs(found - want) < 1e-6, "The score of a sequence differs from the sum of its log odds", check="sequence_score: background", expected=want, got=found, why=WHY)
    elif kind == "column":
        dtype, fill = p.pick([(int, -1), (float, np.nan), (str, "none")])
        cells = [str(rng.integers(0, 500)) if rng.random() < 0.6 else str(rng.choice([".", "?"])) for _ in range(p.int(1, 8))]
        cls = p.pick(["CIF", "BinaryCIF"])
        harness.code(f"cells = {cells!r}", f"column = pdbx.CIFColumn(cells, [{{'.': 1, '?': 2}}.get(c, 0) for c in cells])", *(["column = pdbx.BinaryCIFColumn(np.array([0 if c in '.?' else int(c) for c in cells]), np.array([{'.': 1, '?': 2}.get(c, 0) for c in cells], dtype=np.uint8))"] if cls == "BinaryCIF" else []), f"found = column.as_array({dtype.__name__}, masked_value={'np.nan' if dtype is float else repr(fill)}).tolist()", "print(found)", imports=["import numpy as np", "import biotite.structure.io.pdbx as pdbx"])
        mask = np.array([{".": 1, "?": 2}.get(c, 0) for c in cells], dtype=np.uint8)
        column = pdbx.CIFColumn(cells, mask) if cls == "CIF" else pdbx.BinaryCIFColumn(np.array([0 if c in ".?" else int(c) for c in cells]), mask)
        found = column.as_array(dtype, masked_value=fill).tolist()
        want = [fill if c in ".?" else dtype(c) for c in cells]
        harness.check(str(found) == str(want), "A missing cell does not get the chosen value", check="as_array: masked_value", expected=want, got=found, why=WHY)
    else:
        rows = ["".join(rng.choice(list("ACGT-"), 8)) for _ in range(p.int(2, 4))]
        other = p.pick([".", "_", "~"])
        harness.code(f"rows = {[r.replace('-', other) for r in rows]!r}", f"found = align.Alignment.from_strings(rows, seq.NucleotideSequence, gap_character={other!r}).get_gapped_sequences()", "print(found)", imports=["import biotite.sequence as seq", "import biotite.sequence.align as align"])
        found = align.Alignment.from_strings([r.replace("-", other) for r in rows], seq.NucleotideSequence, gap_character=other).get_gapped_sequences()
        harness.check(found == rows, "Another gap letter gives another alignment", check="from_strings: gap_character", expected=rows, got=found, why=WHY)


def surfaces(p):
    atoms, src = btgen.residues(p, pool=btgen.AMINO, lo=2, hi=4, hydrogens=p.bool())
    if p.bool():
        keep = chosen(p, len(atoms))
        points = p.pick([100, 300])
        harness.code(*src, "keep = np.zeros(len(atoms), dtype=bool)", f"keep[{np.flatnonzero(keep).tolist()}] = True", f"found = struc.sasa(atoms, atom_filter=keep, point_number={points})[keep].tolist()", f"print(found, struc.sasa(atoms, point_number={points})[keep])", imports=IMPORTS)
        want, found = struc.sasa(atoms, point_number=points), struc.sasa(atoms, atom_filter=keep, point_number=points)
        harness.check(np.allclose(found[keep], want[keep], equal_nan=True), "The surface of a chosen atom differs from its surface in the whole structure", check="sasa: atom_filter", expected=want[keep].tolist(), got=found[keep].tolist(), why=WHY)
        harness.check(bool(np.isnan(found[~keep]).all()), "An atom that was not chosen has a surface", check="sasa: other atoms", why=WHY)
    else:
        low, high = p.pick([(1.2, 1.8), (1.0, 2.0), (1.4, 1.6)])
        harness.code(*src, f"found = struc.check_linear_continuity(atoms, min_len={low}, max_len={high}).tolist()", "print(found)", imports=IMPORTS)
        steps = np.linalg.norm(np.diff(atoms.coord.astype(float), axis=0), axis=1)
        if min(np.abs(steps - low).min(), np.abs(steps - high).min()) < 1e-4:
            return
        want = (np.flatnonzero((steps < low) | (steps > high)) + 1).tolist()
        found = struc.check_linear_continuity(atoms, min_len=low, max_len=high).tolist()
        harness.check(found == want, "The breaks in the chain are not where the bond length leaves the limits", check="check_linear_continuity: limits", expected=want, got=found, why=WHY)


MODES = [bonds_between, bonds_between, local_distances, local_distances, vectors, introns, small_options, surfaces]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(len(MODES)))
