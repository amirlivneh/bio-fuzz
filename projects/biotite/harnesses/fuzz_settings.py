#!/usr/bin/env python3
"""Fuzz settings of Biotite functions that no other target changes.

Checks:

1. ``write_alignment_to_cigar`` with the rows in another order gives the same CIGAR string.
2. ``log_odds_matrix`` and ``sequence_score`` follow their formula with other background frequencies.
3. ``read(allow_duplicates=True)`` keeps every entry of a FASTA or FASTQ file.
4. ``partial_charges`` keeps the total charge for any number of steps.
5. Selectors give the same k-mers without the alphabet check.
6. ``sasa`` with the point distribution of the caller gives the surface of separate spheres.
7. A GenBank, Clustal or FASTQ file whose entries are set, inserted and deleted holds the entries of a list with the same changes.
8. ``save_sequences`` and ``load_sequences`` keep the sequences for every file suffix.
9. Distances, ``repeat_box`` and ``rdf`` in right-angled and skewed boxes equal a loop over the periodic images.
10. ``density`` with a selection, weights and edges equals ``numpy.histogramdd``; ``lddt`` with its options equals a loop over pairs.
11. An ``AnnotatedSequence`` changes where the feature, range or position says.
12. ``from_mol`` and ``to_mol`` for molecules that RDKit made: conformers, added hydrogen atoms, isotopes, bonds and properties.
13. A PDBQT file holds the remarks of each model, and ``set_structure`` follows its choices for bonds, root and atom types.
14. Score tables for structural alphabets, alphabet mappers, sums of sequences and masses follow their definition.
15. ``read_iter_structure`` gives the models of the trajectory, one by one or in groups.
16. ``get_sse`` gives the helix and strand ranges of the file.
17. An A3M file holds the whole sequences, also of an alignment without end gaps.
18. Bonds and hydrogen bonds stay if atoms move by whole box vectors.
"""

import io
import itertools
import os
import tempfile

import numpy as np
from btgen import use_ccd

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.interface.rdkit as birdkit
    import biotite.sequence as seq
    import biotite.sequence.align as align
    import biotite.sequence.io as seqio
    import biotite.sequence.io.clustal as clustal
    import biotite.sequence.io.fasta as fasta
    import biotite.sequence.io.fastq as fastq
    import biotite.sequence.io.genbank as gb
    import biotite.structure as struc
    import biotite.structure.alphabet as strucalph
    import biotite.structure.io.dcd as dcd
    import biotite.structure.io.netcdf as netcdf
    import biotite.structure.io.pdbqt as pdbqt
    import biotite.structure.io.pdbx as pdbx
    import biotite.structure.io.trr as trr
    import biotite.structure.io.xtc as xtc
    from biotite.structure import info

IMPORTS = ["import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align", "import biotite.structure as struc"]
use_ccd()
WHY = "The caller chose this setting, so the result must follow it."
WHY_EDIT = "The file or the sequence is written from this object, so a wrong entry reaches every later step."
WHY_BOX = "Simulations use periodic boxes, and every distance in them depends on the nearest image."
WHY_RDKIT = "Molecules move between RDKit and Biotite in docking and design work."


def rng(p) -> np.random.Generator:
    return np.random.default_rng(p.int(0, 65535))


def dna(gen, n) -> str:
    return "".join(gen.choice(list("ACGT"), n))


def mode_cigar(p, gen):
    reference = dna(gen, p.int(10, 40))
    start = p.int(0, 4)
    segment = list(reference[start : start + p.int(5, 30)])
    for _ in range(p.int(0, 3)):
        i = p.int(1, len(segment) - 2)
        segment[i] = p.pick(["", segment[i] + "T", dna(gen, 1)])
    segment = "".join(segment)
    matrix = align.SubstitutionMatrix.std_nucleotide_matrix()
    result = align.align_optimal(seq.NucleotideSequence(reference), seq.NucleotideSequence(segment), matrix, terminal_penalty=False, gap_penalty=(-10, -1), max_number=1)[0]
    turned = align.Alignment(result.sequences[::-1], result.trace[:, ::-1], result.score)
    options = dict(distinguish_matches=p.bool(), hard_clip=p.bool(), include_terminal_gaps=p.bool())
    harness.note("sequences", (reference, segment))
    harness.note("options", options)
    want = align.write_alignment_to_cigar(result, **options)
    got = align.write_alignment_to_cigar(turned, reference_index=1, segment_index=0, **options)
    harness.check(got == want, "The CIGAR string depends on the order of the rows", check="cigar: row order", expected=want, got=got, why=WHY)


def mode_profile(p, gen):
    rows, width, pseudo = p.int(2, 6), p.int(2, 6), p.int(1, 3)
    texts = [dna(gen, width) for _ in range(rows)]
    background = np.round(gen.dirichlet([3, 3, 3, 3]) * 0.8 + 0.05, 3)
    query = dna(gen, width)
    harness.code(f"texts = {texts}", f"background = np.array({background.tolist()})",
                 f"alignment = align.Alignment([seq.NucleotideSequence(t) for t in texts], np.repeat(np.arange({width})[:, None], {rows}, axis=1), 0)",
                 "profile = seq.SequenceProfile.from_alignment(alignment)", f"found = float(profile.sequence_score(seq.NucleotideSequence({query!r}), background, pseudocount={pseudo}))", "print(found)", imports=IMPORTS)
    alignment = align.Alignment([seq.NucleotideSequence(t) for t in texts], np.repeat(np.arange(width)[:, None], rows, axis=1), 0)
    profile = seq.SequenceProfile.from_alignment(alignment)
    counts = np.array([[sum(t[i] == c for t in texts) for c in "ACGT"] for i in range(width)])
    odds = np.log2((counts + pseudo / 4) / (rows + pseudo) / background)
    made = profile.log_odds_matrix(background, pseudocount=pseudo)
    harness.check(np.allclose(made, odds, atol=1e-5), "The log odds of a profile do not follow the background frequencies", check="profile: log odds", expected=odds.tolist(), got=made.tolist(), why=WHY)
    want = float(sum(odds[i, "ACGT".index(c)] for i, c in enumerate(query)))
    found = float(profile.sequence_score(seq.NucleotideSequence(query), background, pseudocount=pseudo))
    harness.check(abs(found - want) < 1e-4, "The score of a sequence does not follow the background frequencies", check="profile: sequence score", expected=want, got=found, why=WHY)


def mode_twice(p, gen):
    names = [p.pick(["a", "b", "c"]) for _ in range(p.int(1, 6))]
    texts = [dna(gen, p.int(1, 12)) for _ in names]
    scores = [gen.integers(0, 40, len(t)).tolist() for t in texts]
    want, seen = [], {}
    for n in names:
        want.append(n if n not in seen else f"{n}_{seen[n]}")
        seen[n] = seen.get(n, 0) + 1
    if p.bool():
        text = "".join(f">{n}\n{t}\n" for n, t in zip(names, texts))
        harness.code(f"print(dict(fasta.FastaFile.read(io.StringIO({text!r}), allow_duplicates=True).items()))", imports=["import io", "import biotite.sequence.io.fasta as fasta"])
        found = list(fasta.FastaFile.read(io.StringIO(text), allow_duplicates=True).items())
        expected = list(zip(want, texts))
    else:
        text = "".join(f"@{n}\n{t}\n+\n{''.join(chr(33 + s) for s in q)}\n" for n, t, q in zip(names, texts, scores))
        harness.code(f"file = fastq.FastqFile.read(io.StringIO({text!r}), offset=33, allow_duplicates=True)", "print({k: (str(s), q.tolist()) for k, (s, q) in file.items()})", imports=["import io", "import biotite.sequence.io.fastq as fastq"])
        found = [(k, str(s), q.tolist()) for k, (s, q) in fastq.FastqFile.read(io.StringIO(text), offset=33, allow_duplicates=True).items()]
        expected = list(zip(want, texts, scores))
    harness.check(found == expected, "Entries with one name are lost or changed", check="duplicate entries", expected=expected, got=found, why=WHY)


def mode_charges(p, gen):
    n = p.int(2, 6)
    elements = ["C"] + [p.pick(["C", "C", "O", "N"]) for _ in range(n - 1)]
    given = [p.pick([0, 0, 0, 1, -1]) if e != "C" else 0 for e in elements]
    links = [(i, i + 1, 1) for i in range(n - 1)]
    steps = p.int(1, 12)
    harness.code(f"atoms = struc.array([struc.Atom([1.5 * i, 0, 0], element=e, charge=c) for i, (e, c) in enumerate(zip({elements}, {given}))])", f"atoms.bonds = struc.BondList({n}, np.array({links}))",
                 f"found = struc.partial_charges(atoms, iteration_step_num={steps})", "print(found, found.sum())", imports=IMPORTS)
    atoms = struc.array([struc.Atom([1.5 * i, 0, 0], element=e, charge=c) for i, (e, c) in enumerate(zip(elements, given))])
    atoms.bonds = struc.BondList(n, np.array(links))
    found = struc.partial_charges(atoms, iteration_step_num=steps)
    if np.isnan(found).any():
        raise harness.Skipped("no parameters for this atom type")
    harness.check(abs(found.sum() - sum(given)) < 1e-3, "Partial charges do not add up to the charge of the molecule", check="partial charges: total", expected=sum(given), got=float(found.sum()), why=WHY)


def mode_selectors(p, gen):
    text = dna(gen, p.int(12, 40))
    sequence = seq.NucleotideSequence(text)
    k = p.int(3, 5)
    alphabet = align.KmerAlphabet(sequence.alphabet, k)
    name = p.pick(["Minimizer", "Syncmer", "CachedSyncmer", "Mincode"])
    selector = {"Minimizer": lambda: align.MinimizerSelector(alphabet, 4), "Syncmer": lambda: align.SyncmerSelector(sequence.alphabet, k, 2),
                "CachedSyncmer": lambda: align.CachedSyncmerSelector(sequence.alphabet, k, 2), "Mincode": lambda: align.MincodeSelector(alphabet, 3)}[name]()
    harness.note("call", f"{name}Selector, k={k}, {text!r}")
    first, second = selector.select(sequence), selector.select(sequence, alphabet_check=False)
    harness.check(all(np.array_equal(a, b) for a, b in zip(first, second)), "The alphabet check changes the selected k-mers", check="selector: alphabet check", expected=[x.tolist() for x in first], got=[x.tolist() for x in second], why=WHY)


def mode_spheres(p, gen):
    n = p.int(1, 4)
    radii = np.round(gen.uniform(1, 2, n), 2)
    points = gen.normal(size=(200, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    harness.code(f"atoms = struc.array([struc.Atom([20 * i, 0, 0], element='C') for i in range({n})])", "points = np.random.default_rng(0).normal(size=(200, 3))", "points /= np.linalg.norm(points, axis=1)[:, None]",
                 f"print(struc.sasa(atoms, vdw_radii=np.array({radii.tolist()}), point_distr=lambda n: points[:n], point_number=200))", imports=IMPORTS)
    atoms = struc.array([struc.Atom([20 * i, 0, 0], element="C") for i in range(n)])
    want = 4 * np.pi * (radii + 1.4) ** 2
    for distribution in ("Fibonacci", lambda count: points[:count]):
        found = struc.sasa(atoms, vdw_radii=radii, point_distr=distribution, point_number=200)
        harness.check(np.allclose(found, want, rtol=1e-3), "Atoms that are far apart have another surface than a sphere", check="sasa: point distribution", expected=want.tolist(), got=found.tolist(), why=WHY)


def mode_genbank(p, gen):
    """A GenBank file whose fields are set, inserted and deleted holds the fields of a list that gets the same changes"""
    def record():
        name = p.pick(["DEFINITION", "ACCESSION", "KEYWORDS", "SOURCE", "REFERENCE", "FEATURES", "ORIGIN", "COMMENT"])
        if name == "FEATURES":
            return name, ["     gene            1..9", '                     /gene="abc"'], {}
        if name == "ORIGIN":
            return name, ["        1 " + dna(gen, 10).lower()], {}
        content = [f"text {gen.integers(100)}" for _ in range(p.int(1, 3))]
        return name, content, {n: [f"more {gen.integers(100)}" for _ in range(p.int(1, 2))] for n in (["ORGANISM", "TITLE"][: p.int(0, 2)] if name in ("SOURCE", "REFERENCE") else [])}

    file, fields, log = gb.GenBankFile(), [], ["file = gb.GenBankFile()"]
    for _ in range(p.int(1, 4)):
        fields.append(record())
        log.append(f"file.append(gb.GenBankRecord{fields[-1]!r})")
        file.append(gb.GenBankRecord(*fields[-1]))
    for _ in range(p.int(1, 6)):
        action = p.pick(["set", "insert", "delete"])
        if action == "delete" and len(fields) < 2:
            continue
        i, new = p.int(0, len(fields) - (action != "insert")), record()
        if action == "set":
            i -= len(fields) * p.bool()
            fields[i] = new
            log.append(f"file[{i}] = gb.GenBankRecord{new!r}")
            file[i] = gb.GenBankRecord(*new)
        elif action == "insert":
            fields.insert(i, new)
            log.append(f"file.insert({i}, gb.GenBankRecord{new!r})")
            file.insert(i, gb.GenBankRecord(*new))
        else:
            del fields[i]
            log.append(f"del file[{i}]")
            del file[i]
    harness.code(*log, "again = gb.GenBankFile.read(io.StringIO('\\n'.join(file.lines) + '\\n'))", "print([(f.name, f.content, dict(f.subfields)) for f in file])", "print([(f.name, f.content, dict(f.subfields)) for f in again])", imports=["import io", "import biotite.sequence.io.genbank as gb"])
    again = gb.GenBankFile.read(io.StringIO("\n".join(file.lines) + "\n"))
    for name, f in {"edited file": file, "file read again": again}.items():
        found = [(x.name, list(x.content), {k: list(v) for k, v in x.subfields.items()}) for x in f]
        harness.check(found == fields, "A GenBank file holds other fields than the caller put in", check=f"genbank edits: {name}", expected=fields, got=found, why=WHY_EDIT)


def mode_sequence_files(p, gen):
    """save_sequences and load_sequences, and the entries of Clustal and FASTQ files that were set one by one"""
    count, width = p.int(1, 5), p.int(1, 90)
    texts = {f"s{i}": dna(gen, width) for i in range(count)}
    suffix = p.pick([".fasta", ".fa", ".fna", ".fastq", ".fq"])
    harness.note("sequences", {"suffix": suffix, **texts})
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "x" + suffix)
        seqio.save_sequences(path, {k: seq.NucleotideSequence(v) for k, v in texts.items()})
        found = {k: str(v) for k, v in seqio.load_sequences(path).items()}
        harness.check(found == texts, "load_sequences gives other sequences than save_sequences wrote", check=f"sequence files: {suffix}", expected=texts, got=found, why=WHY_EDIT)
        one = str(seqio.load_sequence(path))
        harness.check(one == texts["s0"], "load_sequence does not give the first sequence", check=f"sequence files: first of {suffix}", expected=texts["s0"], got=one, why=WHY_EDIT)
    rows = {k: "".join(c if gen.random() > 0.2 else "-" for c in v) for k, v in texts.items()}
    file = clustal.ClustalFile()
    for name, row in rows.items():
        file[name] = row
    changed = p.pick(list(rows))
    rows[changed] = file[changed] = dna(gen, width)
    if count > 1 and p.bool():
        gone = p.pick(list(rows))
        del rows[gone], file[gone]
    again = clustal.ClustalFile.read(io.StringIO("\n".join(file.lines) + "\n"))
    harness.check(dict(file.items()) == rows and dict(again.items()) == rows, "A Clustal file holds other rows than the caller set", check="sequence files: clustal", expected=rows, got=[dict(file.items()), dict(again.items())], why=WHY_EDIT)
    offset = p.pick([fastq.FastqFile.Offset.SANGER, fastq.FastqFile.Offset.ILLUMINA_1_3])
    scores = {k: gen.integers(0, 41, len(v)) for k, v in texts.items()}
    lines = fastq.FastqFile(offset=offset, chars_per_line=p.pick([None, 7, 80]))
    for name in texts:
        lines[name] = (texts[name], scores[name])
    lines[changed] = (texts[changed][::-1], scores[changed][::-1])
    again = fastq.FastqFile.read(io.StringIO("\n".join(lines.lines) + "\n"), offset=offset)
    for name in texts:
        want = (texts[name], scores[name].tolist()) if name != changed else (texts[name][::-1], scores[name][::-1].tolist())
        for f in (lines, again):
            s, q = fastq.get_sequence(f, name)
            harness.check((str(s), q.tolist()) == want, "A FASTQ file holds another read than the caller set", check="sequence files: fastq", expected=want, got=(str(s), q.tolist()), why=WHY_EDIT)


def box_of(p, gen, skew=0.25):
    """A periodic box, and whether its sides are at right angles"""
    box = np.diag(np.round(gen.uniform(8, 15, 3), 1))
    if p.bool():
        box = box + np.round(np.tril(gen.uniform(-skew, skew, (3, 3)), -1) * box.diagonal().min(), 1)
    return box.astype(np.float32)


def nearest_image(d, box):
    """Shortest vector among the periodic images of ``d``"""
    shifts = np.array(list(itertools.product(range(-3, 4), repeat=3)))
    images = np.asarray(d, float)[..., None, :] + shifts @ np.asarray(box, float)
    return np.linalg.norm(images, axis=-1).min(-1)


def mode_boxes(p, gen):
    """Distances, copies and radial distributions in periodic boxes"""
    models, n = p.int(1, 3), p.int(2, 6)
    boxes = np.stack([box_of(p, gen) for _ in range(models)])
    one_box = p.bool()
    if one_box:
        boxes[:] = boxes[0]
    coord = np.round(np.stack([gen.random((n, 3)) @ b for b in boxes]), 2).astype(np.float32)
    atoms = struc.AtomArrayStack(models, n)
    atoms.coord, atoms.box = coord, boxes
    atoms.element[:] = "C"
    atoms.res_id = np.arange(n)
    harness.note("boxes", boxes.tolist())
    harness.note("coordinates", coord.tolist())
    other = np.round(gen.random((models, n, 3)) @ boxes, 2).astype(np.float32)
    cases = {
        "one atom": (coord[0, 0], other[0, 0], boxes[0]),
        "one model": (coord[0], other[0], boxes[0]),
        "atom and model": (coord[0, 0], other[0], boxes[0]),
        "models": (coord, other, boxes),
        "models, one box": (coord, other, boxes[0]),
    }
    for name, (a, b, box) in cases.items():
        found = struc.distance(a, b, box=box)
        d = np.asarray(b, float) - np.asarray(a, float)
        want = nearest_image(d, box) if np.ndim(box) == 2 else np.stack([nearest_image(x, y) for x, y in zip(d, box)])
        harness.check(np.allclose(found, want, atol=2e-3), "The distance in a periodic box is not the one to the nearest image", check=f"boxes: distance, {name}", expected=want.tolist(), got=np.asarray(found).tolist(), why=WHY_BOX)
    ids = p.bool()
    if ids:
        atoms.set_annotation("sym_id", gen.integers(0, 3, n))
    amount = p.int(1, 2)
    for name, given in {"model": atoms[0], "stack": atoms}.items():
        copies, index = struc.repeat_box(given, amount)
        times = (2 * amount + 1) ** 3
        shifts = [np.zeros(3)] + [np.array(s) for s in itertools.product(range(-amount, amount + 1), repeat=3) if any(s)]
        ok = copies.array_length() == n * times and index.tolist() == list(range(n)) * times
        harness.check(ok, "repeat_box gives another number of copies", check=f"boxes: number of copies, {name}", expected=n * times, got=copies.array_length(), why=WHY_BOX)
        for m in range(models if name == "stack" else 1):
            got = copies.coord[m] if name == "stack" else copies.coord
            want = np.concatenate([coord[m] + s @ boxes[m] for s in shifts])
            row = lambda x: np.array(sorted(np.round(np.c_[np.tile(np.arange(n), times), x], 1).tolist()))  # noqa: E731
            near = all(np.linalg.norm(got[i::n][:, None] - want[i::n][None], axis=-1).min(1).max() < 0.01 for i in range(n))
            harness.check(near and np.allclose(got[:n], coord[m], atol=1e-3) and len(row(got)) == len(want), "repeat_box does not put the copies at whole box vectors", check=f"boxes: copies, {name}", expected=want[: 2 * n].tolist(), got=got[: 2 * n].tolist(), why=WHY_BOX)
        if ids:
            want = np.concatenate([atoms.sym_id + i * (atoms.sym_id.max() + 1) for i in range(times)])
            harness.check(np.array_equal(copies.sym_id, want), "repeat_box gives two copies the same sym_id", check="boxes: sym_id", expected=want[: 3 * n].tolist(), got=copies.sym_id[: 3 * n].tolist(), why=WHY_BOX)
    keep = gen.random(n) < 0.7
    keep[0] = True
    centers = {"one point": other[0, 0], "points": other[0, :2], "points per model": other[:, :2]}
    name = p.pick(list(centers))
    edges = np.array([0.5, 1.5, 2.5, 3.9])
    for given in (None, boxes):
        found = struc.rdf(centers[name], atoms, selection=keep, bins=edges, box=given, periodic=True)[1]
        points = np.broadcast_to(np.atleast_2d(centers[name]) if name != "points per model" else centers[name], (models, *np.atleast_2d(other[0, :2] if name != "one point" else other[0, 0]).shape))
        reach = np.stack([nearest_image(coord[m][keep][None] - points[m][:, None], boxes[m]) for m in range(models)])
        if (np.abs(reach[..., None] - edges) < 2e-3).any():
            continue
        volume = np.mean([abs(np.linalg.det(b.astype(float))) for b in boxes])
        shell = 4 / 3 * np.pi * np.diff(edges**3)
        want = np.histogram(reach, edges)[0] / (shell * keep.sum() / volume * models * points.shape[1])
        harness.check(np.allclose(found, want, rtol=1e-3), "rdf differs from a count of the nearest images", check=f"boxes: rdf, {name}", expected=want.tolist(), got=found.tolist(), why=WHY_BOX)


def mode_histogram(p, gen):
    """density with a selection, weights and given edges vs a histogram of the chosen atoms"""
    models, n = p.int(1, 3), p.int(2, 8)
    coord = np.round(gen.uniform(0, 5, (models, n, 3)), 2).astype(np.float32)
    keep = gen.random(n) < 0.7 if p.bool() else None
    weight = {"none": None, "per atom": np.round(gen.random(n), 2), "per model": np.round(gen.random((models, n)), 2)}[kind := p.pick(["none", "per atom", "per model"])]
    edges = [np.array([0.0, 1.5, 3, 5])] * 3 if p.bool() else None
    norm = p.bool()
    harness.note("call", {"coordinates": coord.tolist(), "selection": None if keep is None else keep.tolist(), "weights": None if weight is None else weight.tolist(), "density": norm})
    if keep is not None and (not keep.any() or (weight is not None and norm)):
        return
    given = coord if p.bool() or models > 1 or kind == "per model" else coord[0]
    found, used = struc.density(given, selection=keep, bins=edges, weights=weight, density=norm, delta=p.pick([1.0, 0.7]))
    chosen = coord if keep is None else coord[:, keep]
    w = None if weight is None else np.broadcast_to(weight, (models, n))[:, slice(None) if keep is None else keep].reshape(-1)
    want = np.histogramdd(chosen.reshape(-1, 3), bins=used, weights=w, density=norm)[0]
    harness.check(np.allclose(found, want), "density differs from a histogram of the selected atoms", check=f"histogram: weights {kind}", expected=want.tolist(), got=found.tolist(), why=WHY)


def mode_lddt(p, gen):
    """lddt with its options vs a loop over all pairs"""
    n = p.int(3, 12)
    ref = struc.AtomArray(n)
    ref.coord = np.round(gen.uniform(0, 9, (n, 3)), 2).astype(np.float32)
    ref.res_id = np.sort(gen.integers(1, 5, n))
    ref.chain_id[:] = np.where(ref.res_id < 3, "A", "B")
    ref.atom_name[:] = "C"
    sub = ref.copy()
    sub.coord = (ref.coord + np.round(gen.normal(0, 1, (n, 3)), 2)).astype(np.float32)
    opts = dict(inclusion_radius=p.pick([5, 8, 15]), exclude_same_residue=p.bool(), exclude_same_chain=p.int(0, 3) == 0, symmetric=p.bool())
    bins = p.pick([(0.5, 1.0, 2.0, 4.0), (0.3, 1.1)])
    masks = {k: (gen.random(n) < 0.7 if p.int(0, 2) == 0 else None) for k in ("atom_mask", "partner_mask")}
    level = p.pick(["all", "chain", "residue", "atom", "array"])
    group = gen.integers(0, 3, n)
    harness.note("call", {**opts, "distance_bins": bins, "aggregation": group.tolist() if level == "array" else level, **{k: None if v is None else v.tolist() for k, v in masks.items()}})
    harness.note("reference", ref.coord.tolist())
    harness.note("subject", sub.coord.tolist())
    harness.note("residues", ref.res_id.tolist())
    found = struc.lddt(ref, sub, aggregation=group if level == "array" else level, distance_bins=bins, **masks, **opts)
    label = {"all": np.zeros(n, int), "chain": (ref.chain_id == "B").astype(int), "residue": np.unique(ref.res_id, return_inverse=True)[1], "atom": np.arange(n), "array": group}[level]
    if level == "chain":
        label = np.unique(label, return_inverse=True)[1]
    dist = [np.linalg.norm(x[:, None].astype(float) - x[None], axis=-1) for x in (ref.coord, sub.coord)]
    if any((np.abs(d - opts["inclusion_radius"]) < 1e-3).any() for d in dist) or any((np.abs(np.abs(dist[0] - dist[1]) - b) < 1e-3).any() for b in bins):
        return
    parts = [[] for _ in range(label.max() + 1)]
    for i, j in itertools.permutations(range(n), 2):
        near = dist[0][i, j] < opts["inclusion_radius"] or (opts["symmetric"] and dist[1][i, j] < opts["inclusion_radius"])
        same_chain, same_res = ref.chain_id[i] == ref.chain_id[j], ref.res_id[i] == ref.res_id[j]
        allowed = all(m is None or m[k] for m, k in ((masks["atom_mask"], i), (masks["partner_mask"], j)))
        if near and allowed and not (opts["exclude_same_chain"] and same_chain) and not (opts["exclude_same_residue"] and same_res):
            parts[label[i]].append(np.mean([abs(dist[0][i, j] - dist[1][i, j]) <= b for b in bins]))
    want = np.array([np.mean(x) if x else np.nan for x in parts])
    harness.check(np.allclose(np.atleast_1d(found), want, atol=1e-5, equal_nan=True), "lddt differs from a loop over all pairs", check=f"lddt: {level}", expected=want.tolist(), got=np.atleast_1d(found).tolist(), why="The lDDT score measures how good a predicted structure is.")


def mode_annotated(p, gen):
    """An annotated sequence that is changed by feature, by range and by position"""
    n, start = p.int(8, 30), p.pick([1, 1, 5, 100])
    text = dna(gen, n)
    first = start + p.int(0, n - 4)
    last = p.int(first + 1, start + n - 1)
    strand = p.pick([seq.Location.Strand.FORWARD, seq.Location.Strand.REVERSE])
    spot = seq.Location(first, last, strand)
    feature = seq.Feature("gene", [spot])
    notes = seq.Annotation()
    notes += feature
    notes += seq.Annotation([seq.Feature("CDS", [seq.Location(start, start + 2)])])
    whole = seq.AnnotatedSequence(notes, seq.NucleotideSequence(text), sequence_start=start)
    want = list(text)
    part, piece, letter = dna(gen, last - first + 1), dna(gen, 3), p.pick("ACGT")
    at, lo = start + p.int(0, n - 1), start + p.int(0, n - 3)
    harness.code("whole = seq.AnnotatedSequence(seq.Annotation(), seq.NucleotideSequence(%r), sequence_start=%d)" % (text, start),
                 f"feature = seq.Feature('gene', [seq.Location({first}, {last}, seq.Location.Strand.{strand.name})])",
                 f"whole[feature] = seq.NucleotideSequence({part!r})", f"whole[{lo}:{lo + 3}] = seq.NucleotideSequence({piece!r})", f"whole[{at}] = {letter!r}", "print(whole.sequence, whole[feature])", imports=IMPORTS)
    whole[feature] = seq.NucleotideSequence(part)
    there = str(whole[feature])
    harness.check(there == part, "A feature holds another sequence than the one that was put in", check="annotated: feature", expected=part, got=there, why=WHY_EDIT)
    want[first - start : last - start + 1] = part if strand == seq.Location.Strand.FORWARD else part.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    whole[lo : lo + 3] = seq.NucleotideSequence(piece)
    want[lo - start : lo - start + 3] = piece
    whole[at] = letter
    want[at - start] = letter
    harness.check(str(whole.sequence) == "".join(want), "An annotated sequence changes at another place than the caller names", check="annotated: sequence", expected="".join(want), got=str(whole.sequence), why=WHY_EDIT)
    harness.check({f.key for f in whole.annotation} == {"gene", "CDS"}, "An annotation loses a feature that was added with +=", check="annotated: added features", expected=["CDS", "gene"], got=sorted(f.key for f in whole.annotation), why=WHY_EDIT)
    shown = str(spot)
    harness.check(shown == (f"{first}-{last} >" if strand == seq.Location.Strand.FORWARD else f"< {first}-{last}"), "A location is shown with other numbers", check="annotated: shown location", expected=[first, last], got=shown, why=WHY_EDIT)
    others = [seq.Feature("x", [seq.Location(a, a + b)]) for a, b in gen.integers(1, 6, (4, 2)).tolist()]
    order = [f.get_location_range() for f in sorted(others)]
    want_order = sorted(order, key=lambda r: (r[0], -r[1]))
    harness.check(order == want_order and all((a > b) == (b < a) for a in others for b in others), "Features are not in the order of their places", check="annotated: order", expected=want_order, got=order, why=WHY_EDIT)


def mode_rdkit(p, gen):
    """Molecules that RDKit made: conformers, added hydrogen atoms, isotopes, ring bonds and properties"""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    smiles = p.pick(["CCO", "c1ccccc1O", "C[C@@H](C(=O)[O-])[NH3+]", "[2H]OC", "C1CC1C#N", "c1cc[nH]c1", "CC(=O)Nc1ccc(O)cc1", "N#Cc1ccncc1", "[NH3]->[Cu+2]"])
    flat, solid, explicit = p.int(0, 2), p.int(0, 2), p.bool()
    molecule = Chem.MolFromSmiles(smiles)
    if explicit:
        molecule = Chem.AddHs(molecule)
    n = molecule.GetNumAtoms()
    shapes = []
    for kind in ["2D"] * flat + ["3D"] * solid:
        c = Chem.Conformer(n)
        xyz = np.round(gen.uniform(-5, 5, (n, 3)), 2) * ([1, 1, 0] if kind == "2D" else [1, 1, 1])
        c.SetPositions(np.ascontiguousarray(xyz, dtype=np.float64))
        c.Set3D(kind == "3D")
        molecule.AddConformer(c, assignId=True)
        shapes.append((kind, xyz))
    for atom in molecule.GetAtoms():
        atom.SetIntProp("count", atom.GetIdx() * 3)
        atom.SetBoolProp("even", atom.GetIdx() % 2 == 0)
        atom.SetDoubleProp("half", atom.GetIdx() / 2)
        atom.SetProp("word", f"w{atom.GetIdx()}")
        if p.int(0, 1) == 0 or atom.GetSymbol() != "H":
            info = Chem.AtomPDBResidueInfo(f" X{atom.GetIdx()}", residueName="LIG", residueNumber=7, chainId="B", insertionCode="", isHeteroAtom=True)
            atom.SetMonomerInfo(info) if atom.GetSymbol() != "H" else None
    harness.note("molecule", {"smiles": smiles, "hydrogen atoms": explicit, "flat conformers": flat, "3D conformers": solid})
    add = p.pick([None, False, True])
    which = p.pick([None, "2D", "3D"])
    before = Chem.MolToMolBlock(molecule, confId=-1) if molecule.GetNumConformers() else Chem.MolToSmiles(molecule)
    atoms = birdkit.from_mol(molecule, conformer_id=which, add_hydrogen=add)
    after = Chem.MolToMolBlock(molecule, confId=-1) if molecule.GetNumConformers() else Chem.MolToSmiles(molecule)
    harness.check(before == after and molecule.GetNumAtoms() == n, "from_mol changes the molecule of the caller", check="rdkit: input kept", expected=before, got=after, why=WHY_RDKIT)
    want = [x for k, x in shapes if which in (None, k)]
    harness.check(atoms.stack_depth() == max(1, len(want)), "from_mol gives another number of models than conformers", check="rdkit: number of conformers", expected=max(1, len(want)), got=atoms.stack_depth(), why=WHY_RDKIT)
    for i, xyz in enumerate(want):
        harness.check(np.allclose(atoms.coord[i, :n], xyz, atol=1e-3), "from_mol moves atoms", check="rdkit: coordinates", expected=xyz.tolist(), got=atoms.coord[i, :n].tolist(), why=WHY_RDKIT)
    if not want:
        harness.check(np.isnan(atoms.coord).all(), "from_mol gives atoms without a conformer a place", check="rdkit: no conformer", expected="NaN", got=atoms.coord.tolist(), why=WHY_RDKIT)
    hydrogens = add if add is not None else molecule.GetNumAtoms() == molecule.GetNumHeavyAtoms()
    full = Chem.AddHs(molecule) if hydrogens else molecule
    harness.check(atoms.array_length() == full.GetNumAtoms(), "from_mol gives another number of atoms than RDKit", check="rdkit: number of atoms", expected=full.GetNumAtoms(), got=atoms.array_length(), why=WHY_RDKIT)
    names = ["D" if a.GetIsotope() == 2 and a.GetSymbol() == "H" else a.GetSymbol().upper() for a in full.GetAtoms()]
    harness.check(atoms.element.tolist() == names, "from_mol gives other elements", check="rdkit: elements", expected=names, got=atoms.element.tolist(), why=WHY_RDKIT)
    charges = [a.GetFormalCharge() for a in full.GetAtoms()]
    harness.check(atoms.charge.tolist() == charges, "from_mol gives other charges", check="rdkit: charges", expected=charges, got=atoms.charge.tolist(), why=WHY_RDKIT)
    rows = set(atoms.res_name.tolist()), set(atoms.res_id.tolist()), set(atoms.chain_id.tolist()), set(atoms.hetero.tolist())
    alone = any(a.GetSymbol() == "H" and all(b.GetSymbol() == "H" for b in a.GetNeighbors()) for a in full.GetAtoms())
    harness.check(alone or rows == ({"LIG"}, {7}, {"B"}, {True}), "A hydrogen atom does not take the residue of its heavy atom", check="rdkit: residue of hydrogen atoms", expected=["LIG", 7, "B", True], got=[sorted(map(str, r)) for r in rows], why=WHY_RDKIT)
    for prop, make in {"count": lambda i: i * 3, "even": lambda i: i % 2 == 0, "half": lambda i: i / 2, "word": lambda i: f"w{i}"}.items():
        got = atoms.get_annotation(prop)[:n].tolist()
        harness.check(got == [make(i) for i in range(n)], "from_mol gives other atom properties", check=f"rdkit: property {prop}", expected=[make(i) for i in range(n)], got=got, why=WHY_RDKIT)
    flat_rings = Chem.Mol(full)
    Chem.Kekulize(flat_rings)
    kinds = {"SINGLE": "SINGLE", "DOUBLE": "DOUBLE", "TRIPLE": "TRIPLE", "DATIVE": "COORDINATION"}
    bonds = {(*sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())), ("AROMATIC_" if b2.GetIsAromatic() else "") + kinds[b.GetBondType().name]) for b, b2 in zip(flat_rings.GetBonds(), full.GetBonds())}
    got = {(int(a), int(b), struc.BondType(t).name) for a, b, t in atoms.bonds.as_array()}
    ring = lambda s: {(a, b, "AROMATIC" if t.startswith("AROMATIC") else t) for a, b, t in s}  # noqa: E731
    harness.check(ring(got) == ring(bonds), "from_mol gives other bonds than RDKit", check="rdkit: bonds", expected=sorted(bonds), got=sorted(got), why=WHY_RDKIT)
    if "COORDINATION" in {t for *_, t in got} or not want:
        return
    for dative, kek in itertools.product((False, True), repeat=2):
        back = birdkit.to_mol(atoms, kekulize=kek, use_dative_bonds=dative, include_extra_annotations=[] if hydrogens else ["count", "even", "half", "word"], explicit_hydrogen=True if hydrogens or explicit else None)
        again = birdkit.from_mol(back, add_hydrogen=False)
        same = all(np.array_equal(again.get_annotation(k), atoms.get_annotation(k)) for k in ("element", "charge", "res_id", "res_name", "atom_name")) and np.allclose(again.coord, atoms.coord, atol=1e-3, equal_nan=True)
        harness.check(same, "A molecule changes on the way to RDKit and back", check="rdkit: there and back", expected=atoms.element.tolist(), got=again.element.tolist(), why=WHY_RDKIT)


def mode_remarks(p, gen):
    """Remarks of a PDBQT file with several models, and the choices for rotatable bonds"""
    models = p.int(1, 4)
    notes = [[f"note {m} {i}" for i in range(p.int(0, 3))] for m in range(models)]
    lines = []
    for m in range(models):
        lines += ([f"MODEL {m + 1}"] if models > 1 or p.bool() else []) + [f"REMARK {t}" for t in notes[m]]
        lines += ["ATOM      1  C1  LIG A   1       1.000   2.000   3.000  1.00  0.00     0.100 C ", "ENDMDL" if models > 1 else "TORSDOF 0"]
    file = pdbqt.PDBQTFile.read(io.StringIO("\n".join(lines) + "\n"))
    harness.note("file", lines)
    texts = ["\n".join(t) for t in notes]
    harness.check(list(file.get_remarks()) == texts, "get_remarks gives other remarks than the models have", check="remarks: all models", expected=texts, got=list(file.get_remarks()), why=WHY_EDIT)
    for m in range(-models, models + 1):
        if m:
            want = texts[m - 1 if m > 0 else m]
            harness.check(file.get_remarks(model=m) == want, "get_remarks gives the remarks of another model", check="remarks: one model", expected=want, got=file.get_remarks(model=m), why=WHY_EDIT)
    atoms = info.residue(p.pick(["ALA", "SER", "PHE", "LYS", "TYR", "GLU", "TRP"]))
    atoms.chain_id[:], atoms.res_id[:] = "A", 1
    bonds = struc.find_rotatable_bonds(atoms.bonds)
    shares = np.round(gen.uniform(-1, 1, atoms.array_length()), 3)
    roots = np.flatnonzero(atoms.element != "H")
    choice = p.pick(["none", "rigid", "all", "list"])
    out = pdbqt.PDBQTFile()
    given = {"none": None, "rigid": "rigid", "all": "all", "list": bonds}[choice]
    root = int(p.pick(list(roots))) if choice != "none" and p.bool() else None
    kinds = np.array([e[:1] for e in atoms.element]) if p.bool() else None
    torsdof = p.bool()
    harness.note("structure", {"residue": str(atoms.res_name[0]), "rotatable_bonds": choice, "root": root, "torsdof": torsdof, "atom_types": kinds is not None})
    mask = out.set_structure(atoms, charges=shares, atom_types=kinds, rotatable_bonds=given, root=root, include_torsdof=torsdof)
    kept = atoms[mask]
    again = pdbqt.PDBQTFile.read(io.StringIO("\n".join(out.lines) + "\n")).get_structure(model=1)
    key = lambda a: sorted((str(n), *np.round(c, 2).tolist()) for n, c in zip(a.atom_name, a.coord.astype(float)))  # noqa: E731
    harness.check(np.allclose([k[1:] for k in key(kept)], [k[1:] for k in key(again)], atol=0.011) and [k[0] for k in key(kept)] == [k[0] for k in key(again)], "A PDBQT file holds other atoms than the structure", check="remarks: atoms", expected=key(kept), got=key(again), why=WHY_EDIT)
    if kinds is not None:
        rows = {line[12:16].strip(): line[77:79].strip() for line in out.lines if line.startswith(("ATOM", "HETATM"))}
        want = dict(zip(kept.atom_name.tolist(), kinds[mask].tolist()))
        harness.check(rows == want, "A PDBQT file holds other atom types than the caller gave", check="remarks: atom types", expected=want, got=rows, why=WHY_EDIT)
    end = [line for line in out.lines if line.startswith("TORSDOF")]
    branches = sum(line.startswith("BRANCH") for line in out.lines)
    harness.check(len(end) == torsdof and (not torsdof or int(end[0].split()[1]) == branches), "The number of torsions in a PDBQT file is not its number of branches", check="remarks: torsions", expected=branches, got=end, why=WHY_EDIT)
    harness.check(any(line == "ROOT" for line in out.lines) == (choice != "none"), "A PDBQT file has no root", check="remarks: root", expected=choice != "none", got=out.lines[:2], why=WHY_EDIT)


def mode_tables(p, gen):
    """Score tables for structural alphabets, and small comparisons of values"""
    a, b = p.int(-5, 5), p.int(-5, 5)
    for name, plain, other, blank in (("blocks", "std_protein_blocks_matrix", strucalph.ProteinBlocksSequence, "undefined_symbol"), ("clepaps", "std_clepaps_matrix", strucalph.ClepapsSequence, "unknown_symbol")):
        make = getattr(align.SubstitutionMatrix, plain)
        old, new = make(), make(a, b)
        letters = other.alphabet.get_symbols()
        bad = letters.index(getattr(other, blank))
        want = np.array(old.score_matrix())
        want[bad], want[:, bad], want[bad, bad] = b, b, a
        harness.check(np.array_equal(new.score_matrix(), want), "The score table has other values than the caller gave", check=f"tables: {name}", expected=want.tolist(), got=new.score_matrix().tolist(), why=WHY)
    text = "".join(gen.choice(strucalph.ProteinBlocksSequence.alphabet.get_symbols(), p.int(1, 20)))
    found = str(strucalph.ProteinBlocksSequence(text).remove_undefined())
    want = text.replace(strucalph.ProteinBlocksSequence.undefined_symbol, "")
    harness.check(found.lower() == want.lower(), "remove_undefined removes other symbols", check="tables: undefined symbols", expected=want, got=found, why=WHY)
    kinds = [("KmerAlphabet", seq.NucleotideSequence.unambiguous_alphabet(), k, s) for k in (2, 3) for s in (None, "1" + "0" * p.int(1, 2) + "1" * (k - 1))]
    made = [align.KmerAlphabet(*x[1:]) for x in kinds]
    again = [align.KmerAlphabet(*x[1:]) for x in kinds]
    for i, x in enumerate(made):
        for j, y in enumerate(again):
            harness.check((x == y) == (i == j), "Two k-mer alphabets compare wrong", check="tables: k-mer alphabets", expected=i == j, got=x == y, why=WHY)
    source, target = seq.NucleotideSequence.unambiguous_alphabet(), seq.NucleotideSequence.ambiguous_alphabet()
    turned = seq.LetterAlphabet("TGCA")
    for to in (target, turned):
        mapper = seq.AlphabetMapper(source, to)
        for given in (2, np.int64(1), [0, 3, 1], np.array([0, 3], dtype=np.uint8), np.array([2, 1], dtype=np.int64)):
            want = [to.encode(source.decode(int(c))) for c in np.atleast_1d(given)]
            harness.check(np.atleast_1d(mapper[given]).tolist() == want, "An alphabet mapper gives the code of another symbol", check="tables: alphabet mapper", expected=want, got=np.atleast_1d(mapper[given]).tolist(), why=WHY)
    one, two = dna(gen, 5), "".join(gen.choice(list("ACGTNRY"), 5))
    for x, y in ((one, two), (two, one)):
        both = str(seq.NucleotideSequence(x) + seq.NucleotideSequence(y))
        harness.check(both == x + y, "The sum of two sequences is not one after the other", check="tables: joined sequences", expected=x + y, got=both, why=WHY)
    heavy, light = str(p.pick(["ALA", "GLY", "HEM", "ATP", "TRP"])), str(p.pick(["C", "N", "FE", "H"]))
    atoms = info.residue(heavy)
    total = float(info.mass(atoms))
    harness.check(abs(total - sum(info.mass(str(e), is_residue=False) for e in atoms.element)) < 0.01 and abs(total - info.mass(heavy, is_residue=True)) < 0.15, "The mass of a residue is not the sum of its atoms", check="tables: mass", expected=float(info.mass(heavy, is_residue=True)), got=total, why=WHY)
    harness.check(info.mass(atoms[0]) == info.mass(str(atoms.element[0]), is_residue=False) and info.mass(light) == info.mass(light, is_residue=False), "An atom has another mass than its element", check="tables: mass of an atom", expected=None, got=None, why=WHY)
    for t in struc.BondType:
        plain = t.without_aromaticity()
        want = t.name.replace("AROMATIC_", "").replace("AROMATIC", "ANY")
        harness.check(plain.name == want, "without_aromaticity gives another bond", check="tables: bond types", expected=want, got=plain.name, why=WHY)


def mode_frames(p, gen):
    """Structures read from a trajectory one by one or in groups vs the whole trajectory"""
    kind = p.pick(["xtc", "trr", "dcd", "netcdf"])
    cls = {"xtc": xtc.XTCFile, "trr": trr.TRRFile, "dcd": dcd.DCDFile, "netcdf": netcdf.NetCDFFile}[kind]
    models, n = p.int(1, 9), p.int(1, 12)
    stack = struc.AtomArrayStack(models, n)
    stack.coord = np.round(gen.uniform(0, 50, (models, n, 3)), 1).astype(np.float32)
    stack.box = np.stack([np.diag(gen.integers(20, 60, 3)).astype(np.float32)] * models)
    stack.res_id = np.arange(n)
    stack.element[:] = "C"
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "x." + kind)
        file = cls()
        file.set_structure(stack)
        file.write(path)
        start, stop, step, size = p.pick([None, 1]), p.pick([None, models]), p.pick([None, 2]) if kind != "dcd" else None, p.pick([None, 1, 2, 3])
        pick = np.sort(gen.choice(n, p.int(1, n), replace=False)) if kind != "trr" and p.bool() else None  # a known crash: TRR files with a choice of atoms
        harness.note("call", dict(format=kind, models=models, atoms=n, start=start, stop=stop, step=step, stack_size=size, atom_i=None if pick is None else pick.tolist()))
        if start and start >= models:
            return
        template = stack if pick is None else stack[:, pick]
        want = template[slice(start, stop, step)]
        parts = list(cls.read_iter_structure(path, template if p.bool() else template[0], start, stop, step, pick, **({} if size is None else {"stack_size": size})))
    found = struc.stack(parts) if size is None else parts[0] if len(parts) == 1 else struc.stack([m for part in parts for m in part])
    ok = found.coord.shape == want.coord.shape and np.allclose(found.coord, want.coord, atol=0.06) and np.allclose(found.box, want.box, atol=0.01) and np.array_equal(found.res_id, want.res_id)
    harness.check(ok, "read_iter_structure gives other models than the trajectory has", check=f"frames: {kind}, {'one by one' if size is None else 'in groups'}", expected=want.coord.tolist(), got=found.coord.tolist(), why="Long trajectories are read this way, because they do not fit into memory.")


def mode_sse(p, gen):
    """get_sse vs the helix and strand ranges in the file"""
    n = p.int(8, 30)
    chains = ["A", "B"][: p.int(1, 2)]
    want = {c: np.zeros(n, int) for c in chains}
    ranges = {"struct_conf": [], "struct_sheet_range": []}
    for c in chains:
        at = 1
        while at + 3 < n and p.int(0, 4):
            size = p.int(2, 5)
            stop = min(at + size, n)
            what = p.pick(["HELX_P", "TURN_P", "sheet"])
            (ranges["struct_sheet_range"] if what == "sheet" else ranges["struct_conf"]).append((c, at, stop, what))
            if what != "TURN_P":
                want[c][at - 1 : stop] = 1 if what == "HELX_P" else 2
            at = stop + p.int(1, 3)
    seen = gen.random((len(chains), n)) < 0.8
    seen[:, 0] = True
    block = {
        "entity_poly": {"entity_id": ["1"], "type": ["polypeptide(L)"], "pdbx_seq_one_letter_code_can": ["A" * n], "pdbx_seq_one_letter_code": ["A" * n]},
        "struct_asym": {"id": chains, "entity_id": ["1"] * len(chains)},
        "atom_site": {"label_asym_id": [c for i, c in enumerate(chains) for r in range(n) if seen[i, r]], "label_seq_id": [str(r + 1) for i in range(len(chains)) for r in range(n) if seen[i, r]]},
    }
    block["atom_site"]["pdbx_PDB_model_num"] = ["1"] * len(block["atom_site"]["label_asym_id"])
    for name, rows in ranges.items():
        if rows:
            block[name] = {"beg_label_asym_id": [r[0] for r in rows], "beg_label_seq_id": [str(r[1]) for r in rows], "end_label_seq_id": [str(r[2]) for r in rows]}
            if name == "struct_conf":
                block[name]["conf_type_id"] = [r[3] for r in rows]
    file = pdbx.CIFFile({"x": pdbx.CIFBlock({k: pdbx.CIFCategory(v) for k, v in block.items()})})
    harness.attach("structure.cif", file.serialize())
    harness.note("ranges", ranges)
    for model in (None, 1):
        found = pdbx.get_sse(file, match_model=model)
        for i, c in enumerate(chains):
            part = want[c] if model is None else want[c][seen[i]]
            given = [struc.PSeaElement(int(x)).name for x in found[c]]
            expected = [["COIL", "HELIX", "STRAND"][int(x)] for x in part]
            harness.check(given == expected, "get_sse gives other secondary structure than the ranges in the file", check=f"sse: {'all residues' if model is None else 'resolved residues'}", expected=expected, got=given, why=WHY_EDIT)


def mode_a3m(p, gen):
    """An alignment without its end gaps gives an A3M file with the whole sequences"""
    core = dna(gen, p.int(4, 15))
    left, right = dna(gen, p.int(0, 5)), dna(gen, p.int(0, 5))
    query = (left if (query_left := p.bool()) else "") + core + (right if (query_right := p.bool()) else "")
    target = (left if not query_left else "") + core + (right if not query_right else "")
    n, a, b = len(core), len(left) * query_left, len(left) * (not query_left)
    trace = np.stack([np.arange(n) + a, np.arange(n) + b], axis=1)
    pair = align.Alignment([seq.NucleotideSequence(query), seq.NucleotideSequence(target)], trace)
    harness.code("file = fasta.FastaFile()", f"trace = np.stack([np.arange({n}) + {a}, np.arange({n}) + {b}], axis=1)", f"pair = align.Alignment([seq.NucleotideSequence({query!r}), seq.NucleotideSequence({target!r})], trace)",
                 "fasta.set_a3m_alignments(file, [pair], 'query', ['target'])", "print(file)", imports=[*IMPORTS, "import biotite.sequence.io.fasta as fasta"])
    file = fasta.FastaFile()
    fasta.set_a3m_alignments(file, [pair], "query", ["target"])
    want = {"query": query, "target": (left.lower() if not query_left else "-" * len(left)) + core + (right.lower() if not query_right else "-" * len(right))}
    harness.check(dict(file.items()) == want, "An A3M file leaves out the ends of the sequences", check="a3m: ends", expected=want, got=dict(file.items()), why=WHY_EDIT)
    back = fasta.get_a3m_alignments(file)[0]
    harness.check([str(x) for x in back.sequences] == [query, target] and back.trace[(back.trace != -1).all(1)].tolist() == trace.tolist(), "An A3M file gives another alignment back", check="a3m: there and back", expected=trace.tolist(), got=back.trace.tolist(), why=WHY_EDIT)


def mode_wrapped(p, gen):
    """Bonds and hydrogen bonds do not change if atoms move by whole box vectors"""
    parts = []
    for i in range(p.int(1, 3)):
        part = info.residue(p.pick(["ALA", "SER", "GLY", "ASP", "LYS"]))
        part.res_id[:], part.chain_id[:] = i + 1, "A"
        part.coord = part.coord - part.coord.mean(0) + gen.uniform(-3, 3, 3)
        parts.append(part)
    atoms = struc.concatenate(parts)
    box = box_of(p, gen) + 20 * np.eye(3, dtype=np.float32)
    atoms.box = box
    moved = atoms.copy()
    moved.coord = (atoms.coord + gen.integers(-1, 2, (len(atoms), 3)) @ box).astype(np.float32)
    harness.note("box", box.tolist())
    harness.note("structure", [str(part.res_name[0]) for part in parts])
    harness.note("moved coordinates", moved.coord.tolist())
    between, kind = p.bool(), p.pick([struc.BondType.ANY, struc.BondType.SINGLE])
    bonds = {k: struc.connect_via_distances(a, inter_residue=between, default_bond_type=kind, periodic=periodic).as_set() for k, a, periodic in (("plain", atoms, False), ("periodic", atoms, True), ("moved", moved, True))}
    for k in ("periodic", "moved"):
        harness.check(bonds[k] == bonds["plain"], "A periodic box changes the bonds of a molecule", check=f"wrapped: bonds, {k}", expected=sorted(bonds["plain"])[:20], got=sorted(bonds[k])[:20], why=WHY_BOX)
    for a in (atoms, moved):
        a.bonds = struc.BondList(len(a), np.array(sorted(bonds["plain"])))
    first, role = gen.random(len(atoms)) < 0.6, p.pick(["both", "donor", "acceptor"])
    links = {k: {tuple(map(int, x)) for x in struc.hbond(a, first, None, role, periodic=periodic)} for k, a, periodic in (("plain", atoms, False), ("periodic", atoms, True), ("moved", moved, True))}
    for k in ("periodic", "moved"):
        harness.check(links[k] == links["plain"], "A periodic box changes the hydrogen bonds of a molecule", check=f"wrapped: hydrogen bonds, {k}", expected=sorted(links["plain"]), got=sorted(links[k]), why=WHY_BOX)
    whole, mask = struc.hbond(struc.stack([moved, atoms]), first, None, role, periodic=True)
    harness.check(all({tuple(map(int, x)) for x in whole[m]} == links["plain"] for m in mask), "A stack has other hydrogen bonds than its models", check="wrapped: hydrogen bonds of a stack", expected=sorted(links["plain"]), got=[whole[m].tolist() for m in mask], why=WHY_BOX)


MODES = ["cigar", "profile", "twice", "charges", "selectors", "spheres", "genbank", "sequence_files", "boxes", "histogram", "lddt", "annotated", "rdkit", "remarks", "tables", "frames", "sse", "a3m", "wrapped"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
