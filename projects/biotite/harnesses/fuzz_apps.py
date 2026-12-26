#!/usr/bin/env python3
"""Fuzz Biotite's wrappers of external programs against programs that live inside the harness.

``biotite.application`` writes input files for a program, starts it, and reads its output back into
Biotite objects. No program starts here (see ``fakeproc.py``): each stand-in reads the files that
Biotite wrote, so the harness sees exactly what the real program would get, and it answers in the
layout of the real program with content that the harness chose. Whatever Biotite returns must be
that content.

Each input picks one wrapper:

1. ``msa`` (Clustal Omega, MAFFT, MUSCLE 3 and 5): the program gets the given sequences, also for
   sequences with a custom alphabet; the returned alignment has the rows, the row order, the guide
   tree and the distance matrix that the program wrote.
2. ``dssp``: the program gets the structure, and each residue gets the secondary structure letter
   of its line, also when the output marks chain breaks.
3. ``tantan``: the returned masks are the masked letters of the output.
4. ``vina``: each atom of ligand and flexible side chains gets the docked position of the line with
   its serial number; atoms that Vina dropped are NaN; energies are those of the output.
5. ``sra``: reads and quality scores are those of the files that ``fasterq-dump`` wrote.
6. ``futures``: a run that failed, was cancelled or ran out of time reports that, combined and
   post-processed runs give the results of their parts, and no temporary file is left behind.
"""

import gc
import glob
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import CancelledError
from pathlib import Path

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.application as app
    import biotite.application.autodock as autodock
    import biotite.application.clustalo as clustalo
    import biotite.application.dssp as dssp
    import biotite.application.mafft as mafft
    import biotite.application.muscle as muscle
    import biotite.application.sra as sra
    import biotite.application.tantan as tantan
    import biotite.sequence as seq
    import biotite.sequence.align as align
    import biotite.sequence.phylo as phylo
    import biotite.structure as struc
    import biotite.structure.info as info
    import biotite.structure.io.pdbx as pdbx

import fakeproc
from fakeproc import TOOLS

btgen.use_ccd()
IMPORTS = ["import numpy as np", "import biotite.sequence as seq", "import biotite.sequence.align as align", "import biotite.structure as struc"]
WHY = ("The wrappers are how Biotite users run alignment, folding and docking programs. A row, residue or atom that is paired with the "
       "wrong part of the program's output gives results that look valid and belong to something else.")
PROTEIN_LETTERS = "ACDEFGHIKLMNPQRSTVWYBZX*"
REFUSED: list = []  # the refusal of the current input, if any


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def temp_files(run) -> list[str]:
    """Paths on a command line that are inside the temporary folder."""
    return [w for w in run.command[1:] if w.startswith(fakeproc.own_tempdir() + os.sep)]


def left_behind(before: set) -> list[str]:
    return sorted(set(glob.glob(os.path.join(fakeproc.own_tempdir(), "*"))) - before)


def started(future):
    harness.note("command", repr(TOOLS.runs[-1]) if TOOLS.runs else future.command)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    TOOLS.reset()
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    before = set(glob.glob(os.path.join(fakeproc.own_tempdir(), "*")))
    REFUSED.clear()
    try:
        mode(p)
    finally:
        gc.collect()
        rest = left_behind(before)
        for path in rest:  # the next input starts clean, whatever this one found
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.unlink(path)
    if REFUSED:
        check(not rest, "A call that the wrapper refuses leaves the temporary files that it had already written", "temporary files after a refused call", "no file left",
              (repr(REFUSED[0]), rest[:6]), harness.LOW)
    check(not rest, "A finished run of an external program leaves temporary files behind", "temporary files removed", "no file left", rest[:6], harness.LOW)


# --------------------------------------------------------------------------- multiple sequence alignment


def newick(p, leaves: list[str]) -> tuple[str, dict]:
    """A random rooted tree over ``leaves`` in the layout the programs write, and each leaf's distance to the root."""
    nodes = [(name, {name: 0.0}) for name in leaves]
    while len(nodes) > 1:
        i = p.int(0, len(nodes) - 1)
        a = nodes.pop(i)
        b = nodes.pop(p.int(0, len(nodes) - 1))
        da, db = p.int(0, 2000) / 1000, p.int(0, 2000) / 1000
        depth = {k: v + da for k, v in a[1].items()} | {k: v + db for k, v in b[1].items()}
        nodes.append((f"(\n{a[0]}:{da:g}\n,\n{b[0]}:{db:g}\n)", depth))
    return nodes[0][0] + "\n;\n", nodes[0][1]


def check_tree(tree, depth: dict, n: int, what: str):
    leaves = sorted(phylo.get_leaves(tree))
    check(leaves == list(range(n)), f"The {what} does not have one leaf for each sequence", "msa: tree leaves", list(range(n)), leaves)
    root = phylo.get_root(tree)
    for leaf in range(n):
        got = phylo.get_distance(tree, leaf, root)
        check(abs(got - depth[leaf]) < 1e-6, f"A leaf of the {what} is at another distance from the root than the program wrote", "msa: tree distances",
              depth[leaf], got)


def mode_msa(p):
    which = p.pick(["clustalo", "mafft", "muscle3", "muscle5"])
    harness.feature("msa", which)
    kind = p.pick(["protein", "nucleotide", "custom", "protein", "nucleotide", "custom", "mixed"])
    n = p.pick([3, 2, 4, 5, 2, 3, 1])
    code = []
    if kind == "custom":
        size = p.pick([3, 5, 20, 25])  # 21 to 24 symbols would need the letters that stand for several amino acids
        alphabet = seq.Alphabet([f"s{i}" for i in range(size)])
        sequences = []
        for i in range(n):
            s = seq.GeneralSequence(alphabet)
            s.code = np.array([p.int(0, size - 1) for _ in range(p.int(0, 12))], dtype=np.uint8)
            sequences.append(s)
            code.append(f"s{i} = seq.GeneralSequence(alphabet); s{i}.code = np.array({s.code.tolist()}, dtype=np.uint8)")
        code.insert(0, f"alphabet = seq.Alphabet([f's{{i}}' for i in range({size})])")
        texts = ["".join(PROTEIN_LETTERS[c] for c in s.code) if size <= len(PROTEIN_LETTERS) else None for s in sequences]
    else:
        sequences, texts = [], []
        for i in range(n):
            protein = kind == "protein" or (kind == "mixed" and i % 2 == 0)
            text = btgen.letters(p, btgen.PROT_ALL[:23] if protein else btgen.NUC_AMBIGUOUS, 0 if p.int(0, 9) == 0 else 1, 14)
            sequences.append(seq.ProteinSequence(text) if protein else seq.NucleotideSequence(text))
            texts.append(text)
            code.append(f"s{i} = seq.{'ProteinSequence' if protein else 'NucleotideSequence'}({text!r})")
    matrix_kind = p.pick(["none", "none", "std", "custom", "none", "std", "custom", "asymmetric"])
    matrix = None
    if matrix_kind == "std":
        matrix = align.SubstitutionMatrix.std_nucleotide_matrix() if kind == "nucleotide" else align.SubstitutionMatrix.std_protein_matrix()
        code.append(f"matrix = align.SubstitutionMatrix.{'std_nucleotide_matrix' if kind == 'nucleotide' else 'std_protein_matrix'}()")
    elif matrix_kind in ("custom", "asymmetric"):
        alph = sequences[0].get_alphabet()
        rng = np.random.default_rng(p.int(0, 999))
        scores = rng.integers(-5, 9, (len(alph), len(alph)))
        if matrix_kind == "custom":
            scores = scores + scores.T
        matrix = align.SubstitutionMatrix(alph, alph, scores.astype(np.int32))
        code.append(f"matrix = align.SubstitutionMatrix(s0.get_alphabet(), s0.get_alphabet(), np.array({scores.tolist()}, dtype=np.int32))")
    gap = p.pick([None, None, -5, (-10, -1), -2.5, (0, 0), None, -1, (-3.5, -0.5), 3, (-3, 2)])
    kwargs, shown = {}, []
    if which in ("mafft", "muscle3"):
        kwargs.update(matrix=matrix, gap_penalty=gap)
        shown += ["matrix=matrix" if matrix is not None else "matrix=None", f"gap_penalty={gap!r}"]
    elif which == "clustalo":
        if p.bool():
            kwargs["use_full_matrix"] = True
            shown.append("use_full_matrix=True")
        if p.int(0, 3) == 0:
            d = np.random.default_rng(p.int(0, 99)).random((n, n)).round(3)
            kwargs["distance_matrix"] = d = (d + d.T) * (1 - np.eye(n))
            shown.append(f"distance_matrix=np.array({d.tolist()})")
        if p.int(0, 3) == 0 and n > 1:
            text, _ = newick(p, [str(i) for i in range(n if p.int(0, 5) else n - 1)])
            kwargs["guide_tree"] = phylo.from_newick(text.replace("\n", ""))
            shown.append(f"guide_tree=phylo.from_newick({text.replace(chr(10), '')!r})")
    else:
        kwargs["super5"] = p.bool()
        shown.append(f"super5={kwargs['super5']}")
    extra = {"clustalo": [("iterations", 2), ("threads", 1)], "mafft": [("thread", 2)], "muscle3": [("maxiters", 2), ("diags", None)],
             "muscle5": [("threads", 1), ("perturb", 7)]}[which]
    for key, value in extra:
        if p.int(0, 4) == 0:
            kwargs[key] = value
            shown.append(f"{key}={value!r}")
    if p.int(0, 19) == 0:
        kwargs["out"] = "elsewhere"  # not an allowed option: must be refused
        shown.append("out='elsewhere'")

    # what the program will answer
    plan = [[p.int(0, 16) for _ in range(p.int(0, 3))] for _ in range(n)]
    order = list(range(n))
    for i in range(n - 1, 0, -1):
        j = p.int(0, i)
        order[i], order[j] = order[j], order[i]
    version = p.pick({"clustalo": ["1.2.4"], "mafft": ["v7.505 (2022/Apr/10)"], "muscle3": ["MUSCLE v3.8.1551 by Robert C. Edgar", "muscle 5.1.linux64 [12f0e2]"],
                      "muscle5": ["muscle 5.1.linux64 [12f0e2]", "muscle 5.3.linux64 [d9725ac]", "MUSCLE v3.8.1551 by Robert C. Edgar"]}[which])
    tree_text, depth = newick(p, [str(i) for i in range(n)])
    tree2_text, depth2 = newick(p, [str(i) for i in range(n)])
    if which == "mafft":  # MAFFT names its leaves <rank>_<header>
        tree_text, depth = newick(p, [f"{i + 1}_{i}" for i in range(n)])
        depth = {k.split("_")[1]: v for k, v in depth.items()}
    depth, depth2 = {int(k): v for k, v in depth.items()}, {int(k): v for k, v in depth2.items()}
    distances = np.random.default_rng(p.int(0, 99)).random((n, n)).round(6)
    empty_tree = which == "muscle3" and p.int(0, 7) == 0
    TOOLS.exit_code = p.pick([0] * 9 + [1])
    TOOLS.stderr = b"FATAL: something\nwent wrong\n" if TOOLS.exit_code else b""
    seen = {}

    def program(run):
        path = {"clustalo": run.after("--in"), "mafft": run.command[-1] if run.after("--aamatrix") is None else None, "muscle3": run.after("-in"),
                "muscle5": run.after("-align") or run.after("-super5")}[which]
        if path is None:  # MAFFT with a matrix: the input file is the first word that is not an option
            path = next(w for w in run.command[1:] if w.endswith(".fa"))
        entries = fakeproc.read_fasta(Path(path).read_text())
        seen["input"] = entries
        rows = []
        for (_, text), gaps in zip(entries, plan):
            row = list(text)
            for g in gaps:
                row.insert(min(g, len(row)), "-")
            rows.append("".join(row))
        width = max((len(r) for r in rows), default=0)
        rows = [r.ljust(width, "-") for r in rows]
        seen["rows"] = rows
        out = fakeproc.fasta([(str(i), rows[i]) for i in order if i < len(rows)])
        if which == "mafft":
            Path(path + ".tree").write_text(tree_text)
            return out.encode()
        Path(run.after({"clustalo": "--out", "muscle3": "-out", "muscle5": "-output"}[which])).write_text(out)
        if which == "clustalo":
            if run.after("--distmat-in"):
                seen["distances"] = np.loadtxt(run.after("--distmat-in"), skiprows=1, ndmin=2)[:, 1:]
            if run.after("--guidetree-out"):
                Path(run.after("--guidetree-out")).write_text(tree_text)
            if run.after("--distmat-out"):
                Path(run.after("--distmat-out")).write_text(f"{n}\n" + "".join(f"{i} " + " ".join(f"{x:.6f}" for x in distances[i]) + "\n" for i in range(n)))
        if which == "muscle3" and not empty_tree:
            Path(run.after("-tree1")).write_text(tree_text)
            Path(run.after("-tree2")).write_text(tree2_text)
        return b""

    name = {"clustalo": "clustalo", "mafft": "mafft", "muscle3": "muscle", "muscle5": "muscle"}[which]
    TOOLS.install(name, program, version)
    cls = {"clustalo": clustalo.ClustalOmegaApp, "mafft": mafft.MafftApp, "muscle3": muscle.Muscle3App, "muscle5": muscle.Muscle5App}[which]
    harness.note("program", f"{name}, which reports the version {version!r} and exits with code {TOOLS.exit_code}")
    harness.note("rows the program writes (as index: gap positions)", {i: g for i, g in enumerate(plan)})
    harness.note("row order the program writes", order)
    harness.code(*code, f"sequences = [{', '.join(f's{i}' for i in range(n))}]",
                 f"result = {cls.__module__}.{cls.__name__}().run(sequences, {', '.join(shown)}).result()",
                 "print(result.alignment, result.order)", imports=IMPORTS + [f"import {cls.__module__}", "import biotite.sequence.phylo as phylo"])
    with harness.rejects(app.VersionError):
        application = cls()
    wrong_version = (which == "muscle3") != version.startswith("MUSCLE v3") if which.startswith("muscle") else False
    if which.startswith("muscle"):
        check(("application" in locals()) != wrong_version, f"{cls.__name__} accepts a MUSCLE of the wrong major version, or refuses the right one", "msa: version",
              "refused" if wrong_version else "accepted", version, harness.MID)
    if wrong_version or "application" not in locals():
        return
    with harness.rejects(strict=True) as r:
        future = application.run(sequences, **kwargs)
    if not r.ok:
        REFUSED.append(r.error)
        return
    error = future.exception()
    started(future)
    if TOOLS.exit_code:
        check(isinstance(error, subprocess.SubprocessError) and "went wrong" in str(error), "A failed program is not reported with its error text", "msa: failure reported",
              "SubprocessError with the text of standard error", repr(error), harness.MID)
        return
    run = TOOLS.runs[-1]
    if texts[0] is not None and kind != "mixed":
        want = [(str(i), t) for i, t in enumerate(texts)]
        check(seen.get("input") == want, f"{cls.__name__} does not hand the given sequences to the program", "msa: input file", want, seen.get("input"))
    if error is not None:
        if harness.is_refusal(error):
            return
        raise error
    result = future.result()
    rows = seen["rows"]
    trace = result.alignment.trace
    want_trace = np.array([[-1 if c == "-" else sum(x != "-" for x in row[:k]) for k, c in enumerate(row)] for row in rows]).T.reshape(-1, n)
    check(trace.shape == want_trace.shape and (trace == want_trace).all(), "The returned alignment does not hold the rows that the program wrote", "msa: rows",
          rows, result.alignment.get_gapped_sequences() if kind != "custom" else trace.T.tolist())
    check(all(a is b or a == b for a, b in zip(result.alignment.sequences, sequences)), "The returned alignment does not refer to the given sequences", "msa: sequences",
          [str(s) for s in sequences], [str(s) for s in result.alignment.sequences])
    check(result.order.tolist() == order, "The row order is not the order in which the program wrote the rows", "msa: order", order, result.order.tolist())
    if which == "clustalo":
        if "guide_tree" in kwargs:
            check(result.guide_tree is kwargs["guide_tree"], "ClustalOmegaResult does not return the given guide tree", "msa: given tree", priority=harness.LOW)
            check(run.after("--guidetree-in") is not None and run.after("--guidetree-out") is None, "The given guide tree is not passed to Clustal Omega", "msa: tree option",
                  "--guidetree-in", repr(run))
        else:
            check_tree(result.guide_tree, depth, n, "guide tree")
        if kwargs.get("use_full_matrix"):
            check(np.allclose(result.distance_matrix, distances, atol=1e-9), "The distance matrix is not the one that Clustal Omega wrote", "msa: distance matrix",
                  distances.tolist(), np.asarray(result.distance_matrix).tolist())
        else:
            check(result.distance_matrix is None, "A distance matrix is returned although none was asked for", "msa: no distance matrix", priority=harness.LOW)
        if "distance_matrix" in kwargs:
            given = seen.get("distances")
            check(given is not None and np.allclose(given, kwargs["distance_matrix"], atol=1e-5), "The given distance matrix is not what Clustal Omega gets", "msa: distance input",
                  kwargs["distance_matrix"].tolist(), None if given is None else given.tolist())
    elif which == "mafft":
        check_tree(result.guide_tree, depth, n, "guide tree")
    elif which == "muscle3":
        if empty_tree:
            check(result.guide_tree_kmer is None and result.guide_tree_identity is None, "A guide tree is returned although MUSCLE wrote none", "msa: no tree", priority=harness.LOW)
        else:
            check_tree(result.guide_tree_kmer, depth, n, "first guide tree")
            check_tree(result.guide_tree_identity, depth2, n, "second guide tree")
    left = [f for f in temp_files(run) if os.path.exists(f)]
    check(not left, "Temporary files of a finished run still exist", "msa: files removed", [], left, harness.LOW)


# --------------------------------------------------------------------------- DSSP

SSE = "CHBEGITSP"


def mode_dssp(p):
    pool = btgen.AMINO if p.int(0, 7) else btgen.RESIDUES
    atoms, src = btgen.residues(p, pool=pool, lo=1, hi=6)
    extras = []
    if p.int(0, 3) == 0:
        atoms.set_annotation("b_factor", np.linspace(1, 50, len(atoms)))
        extras.append("atoms.set_annotation('b_factor', np.linspace(1, 50, len(atoms)))")
    if p.int(0, 3) == 0:
        atoms.res_id += p.pick([10, -3, 100])
        atoms.ins_code[: len(atoms) // 2] = p.pick(["A", ""])
    n = struc.get_residue_count(atoms)
    symbols = [p.pick(SSE + " ") for _ in range(n)]
    breaks = [p.int(0, 9) == 0 for _ in range(n)]
    version = p.pick(["mkdssp version 4.2.2", "mkdssp version 4.4.10", None, "mkdssp 3.0.0", "mkdssp version 4.5.3"])
    seen = {}

    def program(run):
        new = len(run.command) == 3 and not run.command[1].startswith("-")
        seen["new"] = new
        source, target = (run.command[1], run.command[2]) if new else (run.after("-i"), run.after("-o"))
        seen["cif"] = Path(source).read_text()
        lines = ["==== Secondary Structure Definition by the program DSSP, NKI version 4.2                           ==== DATE=2026-01-01        .",
                 "  #  RESIDUE AA STRUCTURE BP1 BP2  ACC     N-H-->O    O-->H-N    N-H-->O    O-->H-N    TCO  KAPPA ALPHA  PHI   PSI    X-CA   Y-CA   Z-CA"]
        number = 0
        for i, s in enumerate(symbols):
            if breaks[i] and i:
                number += 1
                lines.append(f"{number:5d}        !*             0   0    0      0, 0.0     0, 0.0     0, 0.0     0, 0.0   0.000 360.0 360.0 360.0 360.0    0.0    0.0    0.0")
            number += 1
            lines.append(f"{number:5d}{i + 1:5d} A A  {s}           0   0  100      0, 0.0     0, 0.0     0, 0.0     0, 0.0   0.000 360.0 360.0 360.0 360.0    0.0    0.0    0.0")
        Path(target).write_text("\n".join(lines) + "\n")
        return b""

    TOOLS.install("mkdssp", program, version)
    harness.note("program", f"mkdssp, which reports the version {version!r} and writes the letters {''.join(symbols)!r}" + (" with chain breaks" if any(breaks[1:]) else ""))
    harness.code(*src, *extras, "from biotite.application.dssp import DsspApp", "print(DsspApp().run(atoms).result())", imports=btgen.IMPORTS + ["import biotite.structure.info as info"])
    with harness.rejects(struc.BadStructureError, strict=True) as r:
        future = dssp.DsspApp().run(atoms)
    amino = bool(struc.filter_amino_acids(atoms).all())
    check(r.ok == amino, "DsspApp accepts a structure with other residues than amino acids, or refuses one of amino acids only", "dssp: amino acids only",
          amino, r.ok, harness.MID)
    if not r.ok:
        REFUSED.append(r.error)
        return
    result = future.result()
    started(future)
    want_new = version is not None and int(version.split()[-1].split(".")[0]) >= 4
    check(seen["new"] == want_new, "DsspApp uses the command line of the wrong DSSP version", "dssp: command line", "DSSP 4 arguments" if want_new else "-i and -o", repr(TOOLS.runs[-1]),
          harness.MID)
    want = [SSE.index(s) if s != " " else 0 for s in symbols]
    check(result.tolist() == want, "The secondary structure of a residue is not the letter of its line in the DSSP output", "dssp: letters", want, result.tolist())
    back = pdbx.get_structure(pdbx.CIFFile.read(fakeproc.io.StringIO(seen["cif"])), model=1)
    check(len(back) == len(atoms) and np.allclose(back.coord, atoms.coord, atol=2e-3) and back.res_name.tolist() == atoms.res_name.tolist()
          and back.atom_name.tolist() == atoms.atom_name.tolist(), "The structure that DSSP gets is not the given structure", "dssp: input file",
          (len(atoms), atoms.atom_name.tolist()[:12]), (len(back), back.atom_name.tolist()[:12]))
    check(struc.get_residue_count(back) == n, "The structure that DSSP gets has another number of residues", "dssp: input residues", n, struc.get_residue_count(back))
    letters = dssp.DsspElement.to_symbols(result)
    check(dssp.DsspElement.from_symbols(letters).tolist() == want and [dssp.DsspElement.from_symbol(s).symbol for s in letters] == list(letters),
          "DsspElement symbols do not convert back to the same elements", "dssp: symbols", priority=harness.MID)


# --------------------------------------------------------------------------- tantan


def mode_tantan(p):
    n = p.pick([2, 1, 3, 4, 0])
    kinds = p.pick(["protein", "nucleotide", "protein", "nucleotide", "mixed"])
    sequences, texts, code = [], [], []
    for i in range(n):
        protein = kinds == "protein" or (kinds == "mixed" and p.bool())
        text = btgen.letters(p, btgen.PROT if protein else btgen.NUC, 1, 30)
        sequences.append(seq.ProteinSequence(text) if protein else seq.NucleotideSequence(text))
        texts.append(text)
        code.append(f"seq.{'ProteinSequence' if protein else 'NucleotideSequence'}({text!r})")
    matrix, matrix_code = None, "None"
    choice = p.pick(["none", "none", "std", "other", "asymmetric"])
    if choice == "std":
        matrix = align.SubstitutionMatrix.std_protein_matrix() if kinds == "protein" else align.SubstitutionMatrix.std_nucleotide_matrix()
        matrix_code = f"align.SubstitutionMatrix.{'std_protein_matrix' if kinds == 'protein' else 'std_nucleotide_matrix'}()"
    elif choice == "other":
        matrix, matrix_code = align.SubstitutionMatrix.std_protein_matrix(), "align.SubstitutionMatrix.std_protein_matrix()"
    elif choice == "asymmetric":
        alph = seq.NucleotideSequence.alphabet_unambiguous
        scores = np.arange(16).reshape(4, 4)
        matrix, matrix_code = align.SubstitutionMatrix(alph, alph, scores), "align.SubstitutionMatrix(seq.NucleotideSequence.alphabet_unambiguous, seq.NucleotideSequence.alphabet_unambiguous, np.arange(16).reshape(4, 4))"
    kwargs = {}
    for key, value in (("r", 0.01), ("w", 50), ("e", 0.1), ("s", 0.9), ("x", "N")):
        if p.int(0, 5) == 0:
            kwargs[key] = value
    masks = [[p.int(0, 3) == 0 for _ in t] if p.int(0, 2) else [p.int(1, 6) < i < 15 for i in range(len(t))] for t in texts]
    seen = {}

    def program(run):
        seen["input"] = fakeproc.read_fasta(Path(run.command[-1]).read_text())
        letter = run.after("-x")
        return fakeproc.fasta([(h, "".join(letter if m else c for c, m in zip(s, mask))) for (h, s), mask in zip(seen["input"], masks)], width=10**6).encode()

    TOOLS.install("tantan", program, "tantan 49")
    shown = "".join(f", {k}={v!r}" for k, v in kwargs.items())
    harness.note("program", f"tantan, which masks {[''.join('!' if m else '.' for m in mask) for mask in masks]}")
    harness.code(f"sequences = [{', '.join(code)}]", "from biotite.application.tantan import TantanApp", f"print(TantanApp().run(sequences, matrix={matrix_code}{shown}).result())", imports=IMPORTS)
    with harness.rejects(ValueError, TypeError, strict=True) as r:
        future = tantan.TantanApp().run(sequences, matrix=matrix, **kwargs)
    if not r.ok:
        REFUSED.append(r.error)
        check("x" in kwargs or kinds == "mixed" or choice in ("other", "asymmetric") or (choice == "std" and n == 0), "TantanApp refuses sequences of one kind with a fitting matrix",
              "tantan: accepted", "a result", repr(r.error), harness.MID)
        return
    check("x" not in kwargs, "TantanApp accepts an option that it sets itself", "tantan: option refused", priority=harness.LOW)
    result = future.result()
    started(future)
    run = TOOLS.runs[-1]
    want = [(f"sequence_{i}", t) for i, t in enumerate(texts)]
    check(seen["input"] == want, "TantanApp does not hand the given sequences to tantan", "tantan: input file", want, seen["input"])
    protein = bool(sequences) and isinstance(sequences[0], seq.ProteinSequence)
    check(run.has("-p") == protein, "TantanApp passes the protein flag for nucleotide sequences, or leaves it out for protein sequences", "tantan: protein flag", protein, repr(run))
    got = [m.tolist() for m in result]
    check(got == masks, "The returned masks are not the masked letters of the tantan output", "tantan: masks", masks, got)


# --------------------------------------------------------------------------- AutoDock Vina


def pdbqt_shift(text: str, delta, keep_root: bool = False):
    """PDBQT text with every atom moved by ``delta``, and {serial: new position}."""
    out, where, in_root = [], {}, False
    for line in text.splitlines():
        if line.startswith("ROOT"):
            in_root = True
        elif line.startswith("ENDROOT"):
            in_root = False
        if line.startswith(("ATOM", "HETATM")):
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            if not (keep_root and in_root):
                xyz = np.round(xyz + delta, 3)
            where[int(line[6:11])] = xyz
            line = f"{line[:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{line[54:]}"
        out.append(line)
    return out, where


def mode_vina(p):
    name = p.pick(["ALA", "GLY", "SER", "ATP", "HOH", "NAG", "PHE"])
    ligand = info.residue(name)
    ligand.coord = ligand.coord + np.float32(p.int(-20, 20))
    receptor, src = btgen.residues(p, pool=btgen.AMINO, lo=1, hi=3, hydrogens=p.bool())
    flexible, flex_code = None, "None"
    if p.int(0, 2):
        res = p.int(1, struc.get_residue_count(receptor))
        flexible = receptor.res_id == res
        if p.int(0, 4) == 0:
            flexible = flexible & (receptor.atom_name == "CB")  # one atom selects its whole residue
            flex_code = f"(atoms.res_id == {res}) & (atoms.atom_name == 'CB')"
        else:
            flex_code = f"atoms.res_id == {res}"
    seed = p.pick([None, 1, 7, 0, 12345])
    kwargs = {}
    for key, value in (("cpu", 1), ("num_modes", 3), ("exhaustiveness", 2), ("energy_range", 4.5)):
        if p.int(0, 4) == 0:
            kwargs[key] = value
    models = p.int(1, 4)
    deltas = [np.array([p.int(-30, 30) / 4 for _ in range(3)]) for _ in range(models)]
    energies = [round(-9 + 1.5 * m + p.int(0, 99) / 100, 3) for m in range(models)]
    center, size = np.array([p.int(-50, 50) / 2 for _ in range(3)]), np.array([p.int(2, 60) / 2 for _ in range(3)])
    seen = {}

    def program(run):
        ligand_text = Path(run.after("--ligand")).read_text()
        flex_text = Path(run.after("--flex")).read_text() if run.after("--flex") else ""
        seen["receptor"] = Path(run.after("--receptor")).read_text()
        seen["ligand"], seen["flex"], seen["where"] = ligand_text, flex_text, []
        out = []
        for m in range(models):
            lines, where = pdbqt_shift(ligand_text, deltas[m])
            flex_lines, flex_where = pdbqt_shift(flex_text, -deltas[m], keep_root=True)
            out += [f"MODEL {m + 1}", f"REMARK VINA RESULT:{energies[m]:10.3f}      0.000      0.000", "REMARK INTER + INTRA:          -1.000"] + lines + flex_lines + ["ENDMDL"]
            seen["where"].append(where | flex_where)
        Path(run.after("--out")).write_text("\n".join(out) + "\n")
        return b"mode |   affinity | dist from best mode\n"

    TOOLS.install("vina", program, "AutoDock Vina v1.2.5")
    shown = "".join(f", {k}={v!r}" for k, v in kwargs.items())
    harness.note("program", f"vina, which writes {models} models: the ligand moved by {[d.tolist() for d in deltas]}, the side chains by the opposite, energies {energies}")
    harness.code(*src, f"ligand = info.residue({name!r})", f"ligand.coord += np.float32({int(ligand.coord[0, 0] - info.residue(name).coord[0, 0])})", "from biotite.application.autodock import VinaApp",
                 f"result = VinaApp().run(ligand, atoms, np.array({center.tolist()}), np.array({size.tolist()}), flexible={flex_code}, seed={seed}{shown}).result()",
                 "print(result.energies, result.ligand_coord, result.receptor_coord)", imports=btgen.IMPORTS + ["import biotite.structure.info as info"])
    with harness.rejects(struc.BadStructureError, ValueError, strict=True) as r:
        future = autodock.VinaApp().run(ligand, receptor, center, size, flexible=flexible, seed=seed, **kwargs)
    if not r.ok:
        REFUSED.append(r.error)
        check(seed == 0 or flexible is not None, "VinaApp refuses a docking run without flexible residues", "vina: accepted", "a result", repr(r.error), harness.MID)
        return
    check(seed != 0, "VinaApp accepts the seed 0, which Vina reads as a random seed", "vina: seed 0", priority=harness.LOW)
    result = future.result()
    started(future)
    run = TOOLS.runs[-1]
    for axis, k in enumerate("xyz"):
        check(abs(float(run.after(f"--center_{k}")) - center[axis]) < 1e-3 and abs(float(run.after(f"--size_{k}")) - size[axis]) < 1e-3, "Vina gets another search box than given",
              "vina: box", (center.tolist(), size.tolist()), repr(run))
    check((run.after("--seed") == str(seed)) if seed is not None else not run.has("--seed"), "Vina does not get the given seed", "vina: seed", seed, repr(run), harness.MID)
    check(np.allclose(result.energies, energies), "The energies are not those of the Vina output", "vina: energies", energies, result.energies.tolist())
    check(result.ligand_coord.shape == (models, len(ligand), 3) and result.receptor_coord.shape == (models, len(receptor), 3), "The docked coordinates have the wrong shape", "vina: shapes",
          ((models, len(ligand), 3), (models, len(receptor), 3)), (result.ligand_coord.shape, result.receptor_coord.shape))
    n_ligand = len(ligand)
    in_flexible = np.zeros(len(receptor), dtype=bool)
    if flexible is not None:
        starts = struc.get_residue_starts(receptor, add_exclusive_stop=True)
        for a, b in zip(starts[:-1], starts[1:]):
            in_flexible[a:b] = flexible[a:b].any()
    for m in range(models):
        where = seen["where"][m]
        for i in range(n_ligand):
            got = result.ligand_coord[m, i]
            if i + 1 in where:
                check(np.allclose(got, where[i + 1], atol=2e-3), "A ligand atom does not get the docked position of its line in the Vina output", "vina: ligand positions",
                      (m, i, where[i + 1].tolist()), got.tolist())
            else:
                check(np.isnan(got).all(), "A ligand atom that Vina dropped has a position", "vina: dropped ligand atoms", "NaN", (m, i, got.tolist()), harness.MID)
        for i in range(len(receptor)):
            got = result.receptor_coord[m, i]
            serial = n_ligand + i + 1
            if serial in where:
                check(np.allclose(got, where[serial], atol=2e-3), "A side chain atom does not get the docked position of its line in the Vina output", "vina: side chain positions",
                      (m, i, receptor.atom_name[i], where[serial].tolist()), got.tolist())
            elif not in_flexible[i]:
                check(np.allclose(got, receptor.coord[i], atol=1e-6), "A receptor atom outside of the flexible residues moved", "vina: rigid positions", (m, i, receptor.coord[i].tolist()),
                      got.tolist())
    rigid_serials = {int(line[6:11]) for line in seen["receptor"].splitlines() if line.startswith(("ATOM", "HETATM"))}
    flex_serials = {int(line[6:11]) for line in seen["flex"].splitlines() if line.startswith(("ATOM", "HETATM"))}
    heavy = {n_ligand + i + 1 for i in range(len(receptor)) if receptor.element[i] != "H"}
    roots = {n_ligand + i + 1 for i in range(len(receptor)) if receptor.atom_name[i] == "CA"}
    check(heavy <= rigid_serials | flex_serials, "A heavy atom of the receptor is in neither file that Vina gets", "vina: all atoms passed on", [],
          sorted(heavy - rigid_serials - flex_serials))
    check(not ((rigid_serials & flex_serials) - roots), "An atom is in the rigid and in the flexible receptor file", "vina: atoms passed once", [],
          sorted((rigid_serials & flex_serials) - roots), harness.MID)


# --------------------------------------------------------------------------- SRA


def mode_sra(p):
    accession = p.pick(["SRR000001", "ERR4398512", "SRR1"])
    fasta = p.bool()
    files = p.pick([2, 1, 3, 0])
    reads = [[("".join(p.pick("ACGTN") for _ in range(p.int(1, 12))), p.int(0, 40)) for _ in range(p.int(1, 4))] for _ in range(files)]
    offset = quality_base = p.pick([33, 33, 64])
    use_prefetch = p.bool()
    own_folder = p.int(0, 3) == 0
    folder = tempfile.mkdtemp(prefix="reads-", dir=os.path.dirname(fakeproc.own_tempdir())) if own_folder else None
    seen = {}

    def prefetch(run):
        seen["prefetch"] = run
        os.makedirs(os.path.join(run.after("-O"), run.command[-1]), exist_ok=True)
        return b""

    def dump(run):
        target = run.after("-o")
        stem, suffix = os.path.splitext(target)
        seen["source"] = run.command[-1]
        for k, entries in enumerate(reads):
            path = target if files == 1 else f"{stem}_{k + 1}{suffix}"
            with open(path, "w") as out:
                for j, (bases, quality) in enumerate(entries):
                    if run.has("--fasta"):
                        out.write(f">{accession}.{j + 1} {j + 1} length={len(bases)}\n{bases}\n")
                    else:
                        out.write(f"@{accession}.{j + 1} {j + 1} length={len(bases)}\n{bases}\n+{accession}.{j + 1} {j + 1} length={len(bases)}\n{chr(quality_base + quality) * len(bases)}\n")
        return b""

    TOOLS.install("prefetch", prefetch, "prefetch : 3.0.3")
    TOOLS.install("fasterq-dump", dump, '"fasterq-dump" version 3.0.3')
    harness.note("files that fasterq-dump writes (bases, quality)", reads)
    harness.code("from biotite.application.sra import FastqDumpApp, PrefetchApp", f"prefetch = PrefetchApp().run({accession!r}).result()" if use_prefetch else "prefetch = None",
                 f"result = FastqDumpApp().extract_{'fasta' if fasta else 'fastq'}({accession!r}, prefetch).result()",
                 "print(result.get_sequences())" if fasta else f"print(result.get_sequences_and_scores(offset={offset!r}))")
    try:
        fetched = None
        if use_prefetch:
            fetched = sra.PrefetchApp().run(accession, **({"max_size": "1G"} if p.bool() else {})).result()
            check(Path(fetched.directory, accession).is_dir(), "PrefetchApp does not return the folder that prefetch wrote into", "sra: prefetch folder", priority=harness.MID)
        application = sra.FastqDumpApp()
        prefix = os.path.join(folder, "reads") if own_folder else None
        extra = {"threads": 2} if p.bool() else {}
        future = (application.extract_fasta if fasta else application.extract_fastq)(accession, fetched, prefix, **extra)
        result = future.result()
        started(future)
        if use_prefetch:
            check(seen["source"] == str(Path(fetched.directory, accession)), "fasterq-dump does not read from the folder that prefetch wrote", "sra: prefetched input",
                  str(Path(fetched.directory, accession)), seen["source"], harness.MID)
        check(len(result.file_paths) == files, "The result does not list every file that fasterq-dump wrote", "sra: files", files, [str(f) for f in result.file_paths])
        want = [{f"{accession}.{j + 1} {j + 1} length={len(b)}": b for j, (b, _) in enumerate(entries)} for entries in reads]
        if fasta:
            got = [{k: str(v) for k, v in d.items()} for d in result.get_sequences()]
            check(got == want, "The sequences are not the reads that fasterq-dump wrote", "sra: FASTA reads", want, got)
            check(len(result.get_files()) == files, "get_files does not return one file for each file written", "sra: get_files", priority=harness.MID)
        else:
            got = result.get_sequences_and_scores(offset=offset)
            check([{k: str(v[0]) for k, v in d.items()} for d in got] == want, "The sequences are not the reads that fasterq-dump wrote", "sra: FASTQ reads", want,
                  [{k: str(v[0]) for k, v in d.items()} for d in got])
            scores = [[v[1].tolist() for v in d.values()] for d in got]
            want_scores = [[[q] * len(b) for b, q in entries] for entries in reads]
            check(scores == want_scores, "The quality scores are not those that fasterq-dump wrote", "sra: scores", want_scores, scores)
            check([{k: str(v) for k, v in d.items()} for d in result.get_sequences(offset=offset)] == want, "get_sequences and get_sequences_and_scores disagree", "sra: get_sequences",
                  priority=harness.MID)
        del result, future, fetched
    finally:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
        for path in glob.glob(os.path.join(fakeproc.own_tempdir(), "*_sra")):
            shutil.rmtree(path, ignore_errors=True)


# --------------------------------------------------------------------------- futures


def mode_futures(p):
    texts = [btgen.letters(p, btgen.NUC, 1, 12) for _ in range(p.int(1, 3))]

    def program(run):
        entries = fakeproc.read_fasta(Path(run.command[-1]).read_text())
        return fakeproc.fasta([(h, "!" * len(s)) for h, s in entries]).encode()

    TOOLS.install("tantan", program, "tantan 49")
    application = tantan.TantanApp()
    harness.code("from biotite.application.tantan import TantanApp", f"sequences = [seq.NucleotideSequence(t) for t in {texts!r}]", "future = TantanApp().run(sequences)", imports=IMPORTS)
    what = p.pick(["timeout", "cancel", "fail", "composite", "postprocess", "late cancel", "version", "missing"])
    harness.feature("future", what)
    harness.note("scenario", what)

    def start(k=None):
        return application.run([seq.NucleotideSequence(t) for t in (texts if k is None else texts[k:k + 1])])

    want = [[True] * len(t) for t in texts]
    if what == "timeout":
        TOOLS.never_ends = True
        future = start()
        check(future.running() and not future.done(), "A run that has not ended is reported as done", "futures: running")
        try:
            future.result(timeout=0.01)
            check(False, "result(timeout) returns although the program is still running", "futures: timeout")
        except TimeoutError:
            pass
        TOOLS.never_ends = False
        check([m.tolist() for m in future.result()] == want, "A run gives no result after an earlier wait ran out of time", "futures: result after timeout", want)
        check(future.done() and not future.running() and not future.cancelled(), "A finished run is not reported as done", "futures: done")
        check(not future.cancel(), "cancel() reports success on a finished run", "futures: cancel after end", priority=harness.MID)
    elif what in ("cancel", "late cancel"):
        TOOLS.never_ends = what == "cancel"
        future = start()
        files = [w for w in future.command.split() if w.startswith(fakeproc.own_tempdir() + os.sep)]
        if what == "late cancel":
            future.result()
            check(not future.cancel() and not future.cancelled(), "cancel() reports success on a finished run", "futures: cancel after end", priority=harness.MID)
            return
        check(future.cancel() and future.cancelled() and future.done() and not future.running(), "A cancelled run is not reported as cancelled", "futures: cancelled")
        check(future.cancel(), "A second cancel() of a cancelled run reports failure", "futures: cancel twice", priority=harness.LOW)
        for call in (future.result, future.exception):
            try:
                call()
                check(False, "A cancelled run returns a result", "futures: result of cancelled run")
            except CancelledError:
                pass
        left = [f for f in files if os.path.exists(f)]
        check(not left, "A cancelled run leaves its temporary files behind", "futures: files of cancelled run", [], left, harness.LOW)
    elif what == "fail":
        TOOLS.exit_code, TOOLS.stderr = p.pick([1, 2, 127, -11]), "tantan: bad\ninput é".encode()
        future = start()
        error = future.exception()
        check(isinstance(error, subprocess.SubprocessError) and str(TOOLS.exit_code) in str(error) and "bad input" in str(error), "A failed program is not reported with its exit code and error text",
              "futures: failure", f"SubprocessError with exit code {TOOLS.exit_code}", repr(error), harness.MID)
        try:
            future.result()
            check(False, "result() of a failed run returns", "futures: result of failed run")
        except subprocess.SubprocessError:
            pass
        check(future.stderr() == TOOLS.stderr, "stderr() of a failed run is not what the program wrote", "futures: stderr", TOOLS.stderr, future.stderr(), harness.MID)
    elif what == "composite":
        fail = p.int(0, 3) == 0
        futures = [start(k) for k in range(len(texts))]
        if fail:
            TOOLS.exit_code = 3
        both = app.CompositeFuture(*futures)
        if fail:
            check(isinstance(both.exception(), subprocess.SubprocessError), "A combined run does not report the failure of a part", "futures: combined failure", "SubprocessError",
                  repr(both.exception()), harness.MID)
            return
        got = [[m.tolist() for m in part] for part in both.result()]
        check(got == [[w] for w in want], "A combined run does not give the results of its parts in order", "futures: combined", [[w] for w in want], got)
        check(both.done() and all(f.done() for f in futures), "A finished combined run is not done", "futures: combined done", priority=harness.MID)
    elif what == "postprocess":
        future = app.PostprocessFuture(start(), lambda masks: sum(int(m.sum()) for m in masks))
        check(future.result() == sum(len(t) for t in texts), "A post-processed run does not apply the function to the result", "futures: postprocess", sum(len(t) for t in texts), future.result())
        inner = start()
        outer = app.PostprocessFuture(inner, lambda masks: 1 / 0)
        check(isinstance(outer.exception(), ZeroDivisionError), "An error in the post-processing function is not the exception of the run", "futures: postprocess error", "ZeroDivisionError",
              repr(outer.exception()), harness.MID)
    elif what == "version":
        text = p.pick(["tantan 49", "tantan 51", "tantan 13", "tantan 0.5", "tantan"])
        TOOLS.versions["tantan"] = text
        harness.note("--version prints", text)
        harness.code("print(TantanApp().version)  # the installed tantan prints " + repr(text))
        try:
            version = application.version
        except subprocess.SubprocessError as e:
            check(not any(c.isdigit() for c in text), "LocalApp.version cannot read the version that tantan prints: tantan versions are a single number", "version: tantan",
                  text, repr(e), harness.LOW)
            return
        check(str(version) in text, "LocalApp.version is not the version that the program printed", "version: parsed", text, str(version), harness.MID)
    else:
        try:
            tantan.TantanApp("no-such-program")
            check(False, "LocalApp accepts a program that is not installed", "futures: missing program")
        except FileNotFoundError:
            pass
        check(str(application.path).endswith("tantan") and application.path.is_absolute(), "LocalApp.path is not the absolute path of the program", "futures: path", priority=harness.LOW)


MODES = [mode_msa, mode_dssp, mode_tantan, mode_vina, mode_sra, mode_futures]

if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(len(MODES)))
