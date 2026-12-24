#!/usr/bin/env python3
"""Fuzz Biotite's wrappers of MMseqs2 and Foldseek against a search program that lives inside the harness.

No program starts (see ``fakeproc.py``). The stand-in keeps its databases in memory, keyed by the
database path that Biotite passes on the command line, and answers each subcommand in the file
layout of MMseqs2 15 (FASTA, alignment tables with CIGAR text, cluster tables, A3M files, PSSM
tables). The hits, clusters and scores are chosen by the harness, so every value that Biotite reads
back is known.

Each input runs one workflow:

1. ``sequences``: sequences written to a database come back unchanged, with the first word of the
   header as identifier.
2. ``search``: every hit of the alignment table comes back; each alignment pairs the residues that
   its CIGAR text pairs, at the given start positions, ordered by E-value; the program gets the
   given substitution matrix and gap penalties.
3. ``cluster``: each representative has the members that the program wrote.
4. ``msa``: alignments read from A3M files pair the residues that the file pairs; alignments
   written as a Stockholm file place each residue of a hit under its query residue.
5. ``profile``: the position-specific scores are those of the PSSM table.
6. ``foldseek``: the program gets the given structures; 3Di sequences and the multimer report are
   read back.
7. ``databases``: a database can be copied and moved; a database of one program is refused by the
   other; ``--version`` output is read correctly.
"""

import gc
import glob
import os
import shutil
import tempfile
from pathlib import Path

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.application.mmseqs as mm
    import biotite.sequence as seq
    import biotite.sequence.align as align
    import biotite.structure as struc
    import biotite.structure.alphabet as strucalph
    import biotite.structure.io.pdbx as pdbx

import fakeproc
from fakeproc import TOOLS

btgen.use_ccd()
IMPORTS = ["import biotite.application.mmseqs as mm", "import biotite.sequence as seq", "import biotite.sequence.align as align"]
WHY = ("Search hits, clusters and profiles are what users take from MMseqs2 and Foldseek. An alignment that is shifted by one residue, or a hit, "
       "member or score that is assigned to the wrong sequence, is a wrong biological result that looks valid.")
AMINO = "ACDEFGHIKLMNPQRSTVWY"
I3D = "ACDEFGHIKLMNPQRSTVWY"
FLAGS = {"-a"}
MMSEQS_HELP = ("MMseqs2 (Many against Many sequence searching) is an open-source software suite for very fast,\nparallelized protein sequence searches and "
               "clustering of huge protein sequence data sets.\n\nPlease cite: M. Steinegger and J. Soding. MMseqs2 enables sensitive protein sequence searching "
               "for the analysis of massive data sets. Nature Biotechnology, doi:10.1038/nbt.3988 (2017).\n\nMMseqs2 Version: 15-6f452+ds-2\n"
               "© Martin Steinegger (martin.steinegger@snu.ac.kr)\n\nusage: mmseqs <command> [<args>]\n")


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


# --------------------------------------------------------------------------- the stand-in


class World:
    """The databases of the stand-in program and the answers that the harness chose for it."""

    def __init__(self, seed: int, n_hits: int):
        self.rng = np.random.default_rng(seed)
        self.n_hits = n_hits
        self.dbs: dict[str, dict] = {}
        self.hits: list[dict] = []
        self.clusters: dict[str, list[str]] = {}
        self.pssm: list[tuple[str, np.ndarray]] = []
        self.report: list[list[str]] = []
        self.three_di: dict[str, str] = {}
        self.files: dict[str, str] = {}
        self.log: list[fakeproc.Run] = []

    def __call__(self, run):
        self.log.append(run)
        sub, words = run.command[1], run.command[2:]
        args, options, i = [], {}, 0
        while i < len(words):
            w = words[i]
            if w in FLAGS:
                options[w] = True
            elif w.startswith("-") and not w.startswith(tempfile.gettempdir()) and i + 1 < len(words) and not w.lstrip("-").replace(".", "").isdigit():
                options[w] = words[i + 1]
                i += 1
            else:
                args.append(w)
            i += 1
        run.options, run.args = options, args
        getattr(self, "do_" + sub)(args, options)
        return b""

    def store(self, name, **content):
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_text("stand-in database\n")
        self.dbs[name] = content

    # sequence databases
    def do_createdb(self, args, options):
        *inputs, name = args
        entries = []
        for path in inputs:
            text = Path(path).read_text()
            self.files[path] = text
            if path.endswith(".cif"):
                stem = Path(path).stem
                chains = list(dict.fromkeys(pdbx.get_structure(pdbx.CIFFile.read(path), model=1).chain_id.tolist()))
                for chain in chains:
                    letters = "".join(self.rng.choice(list(AMINO), int(self.rng.integers(3, 9))))
                    entries.append((f"{stem}_{chain}", letters))
                    self.three_di[f"{stem}_{chain}"] = "".join(self.rng.choice(list(I3D), len(letters)))
            else:
                entries += fakeproc.read_fasta(text)
        self.store(name, kind="seq", entries=entries, dbtype=options.get("--dbtype"))

    def do_databases(self, args, options):
        self.store(args[1], kind="seq", entries=[("weights", "A")])

    def do_createsubdb(self, args, options):
        self.store(args[2], **self.dbs[args[1]])

    def do_createindex(self, args, options):
        pass

    def do_lndb(self, args, options):
        if args[1].endswith("_ss_h"):
            base = args[1][: -len("_ss_h")]
            self.store(base + "_ss", kind="seq", entries=[(h, self.three_di.get(h.split()[0], "")) for h, _ in self.dbs[base]["entries"]])

    def do_convert2fasta(self, args, options):
        Path(args[1]).write_text(fakeproc.fasta(self.dbs[args[0]]["entries"], width=10**6))

    # search
    def make_hits(self, query, target):
        pairs = [(q, t) for q in query for t in target]
        self.rng.shuffle(pairs)
        hits = []
        for (qh, qs), (th, ts) in pairs[: self.n_hits]:
            if not qs or not ts:
                continue
            qi, ti = int(self.rng.integers(0, len(qs))), int(self.rng.integers(0, len(ts)))
            ops, q, t = [], qi, ti
            while q < len(qs) and t < len(ts):
                run = int(self.rng.integers(1, 5))
                run = min(run, len(qs) - q, len(ts) - t)
                ops.append(("M", run))
                q, t = q + run, t + run
                kind = self.rng.choice(["I", "D", "end", "M"])
                if kind == "end" or q >= len(qs) - 1 or t >= len(ts) - 1:
                    break
                if kind == "I":
                    ops.append(("I", 1))
                    q += 1
                elif kind == "D":
                    ops.append(("D", 1))
                    t += 1
            if ops[-1][0] != "M":
                ops.pop()
            merged = []
            for op, n in ops:
                if merged and merged[-1][0] == op:
                    merged[-1] = (op, merged[-1][1] + n)
                else:
                    merged.append((op, n))
            hits.append({"query": qh.split()[0], "target": th.split()[0], "qheader": qh, "theader": th, "qstart": qi + 1, "tstart": ti + 1,
                         "cigar": "".join(f"{n}{op}" for op, n in merged), "evalue": f"{10.0 ** -float(self.rng.integers(0, 30)) * float(self.rng.integers(1, 9)):.3E}",
                         "tseq": ts, "qseq": qs, "ops": merged, "bits": str(int(self.rng.integers(10, 300)))})
        return hits

    def do_search(self, args, options):
        q, t, name = args[:3]
        self.hits = self.make_hits(self.dbs[q]["entries"], self.dbs[t]["entries"])
        self.store(name, kind="ali", hits=self.hits, query=q, target=t)

    do_rbh = do_multimersearch = do_search

    def do_align(self, args, options):
        self.store(args[3], **self.dbs[args[2]])

    do_structurealign = do_align

    def do_convertalis(self, args, options):
        q, t, ali, out = args
        columns = options.get("--format-output", "query,target,evalue").split(",")
        lines = ["\t".join(columns)] if options.get("--format-mode") == "4" else []
        three_di = t.endswith("_ss") or q.endswith("_ss")
        for hit in self.dbs[ali]["hits"]:
            row = dict(hit, tseq=self.three_di.get(hit["target"], hit["tseq"]) if three_di else hit["tseq"])
            lines.append("\t".join(str(row[c]) for c in columns))
        Path(out).write_text("\n".join(lines) + "\n" if lines else "")

    # clusters
    def do_cluster(self, args, options):
        names = [h.split()[0] for h, _ in self.dbs[args[0]]["entries"]]
        self.clusters = {}
        for name in names:
            if self.clusters and self.rng.integers(0, 2):
                self.clusters[self.rng.choice(list(self.clusters))].append(name)
            else:
                self.clusters[name] = [name]
        self.store(args[1], kind="cluster", clusters=self.clusters)

    do_linclust = do_cluster

    def do_createtsv(self, args, options):
        db = self.dbs[args[2]]
        if db["kind"] == "cluster":
            rows = [(rep, member) for rep, members in db["clusters"].items() for member in members]
        else:
            rows = [(h["query"], h["target"], h["bits"]) for h in db["hits"]]
        Path(args[3]).write_text("".join("\t".join(r) + "\n" for r in rows))

    def do_createmultimerreport(self, args, options):
        self.report = [[f"q{i}", f"t{i}", "A,B", "C,D", f"{self.rng.random():.5f}", f"{self.rng.random():.5f}", ",".join(f"{x:.4f}" for x in self.rng.random(9)),
                        ",".join(f"{x:.4f}" for x in self.rng.random(3)), str(i)] for i in range(int(self.rng.integers(0, 4)))]
        Path(args[3]).write_text("".join("\t".join(r) + "\n" for r in self.report))

    # multiple alignments and profiles
    def a3m(self, hits_of_query, header, sequence):
        rows = [(header, sequence)]
        for hit in hits_of_query:
            q, t, row = hit["qstart"] - 1, hit["tstart"] - 1, "-" * (hit["qstart"] - 1)
            for op, n in hit["ops"]:
                if op == "M":
                    row += hit["tseq"][t:t + n]
                    q, t = q + n, t + n
                elif op == "I":
                    row += "-" * n
                    q += n
                else:
                    row += hit["tseq"][t:t + n].lower()
                    t += n
            rows.append((hit["target"], row + "-" * (len(sequence) - q)))
        return rows

    def do_result2msa(self, args, options):
        q, t, ali, name = args
        files = []
        for header, sequence in self.dbs[q]["entries"]:
            mine = [h for h in self.dbs[ali]["hits"] if h["qheader"] == header]
            files.append(self.a3m(mine, header.split()[0], sequence))
        self.store(name, kind="msa", files=files)

    def do_convertmsa(self, args, options):
        text = Path(args[0]).read_text()
        self.files[args[0]] = text
        files, current, name = [], None, None
        for line in text.splitlines():
            if line.startswith("#=GF AC"):
                name = line.split()[2]
            elif line.startswith("//"):
                files.append(current)
                current = None
            elif line and not line.startswith("#"):
                label, row = line.split()
                current = (current or []) + [(name if not current else label, row)]
        self.store(args[1], kind="msa", files=files)

    def do_unpackdb(self, args, options):
        for i, rows in enumerate(self.dbs[args[0]]["files"]):
            Path(args[1], str(i)).write_text(fakeproc.fasta(rows, width=10**6))

    def profile(self, name, entries):
        self.pssm = [(s, self.rng.integers(-9, 12, (len(s), 20))) for _, s in entries]
        self.store(name, kind="profile", entries=entries)

    def do_msa2profile(self, args, options):
        self.profile(args[1], [(rows[0][0], rows[0][1]) for rows in self.dbs[args[0]]["files"]])

    def do_result2profile(self, args, options):
        self.profile(args[3], self.dbs[args[0]]["entries"])

    def do_profile2repseq(self, args, options):
        self.store(args[1], kind="seq", entries=self.dbs[args[0]]["entries"])

    do_profile2consensus = do_profile2repseq

    def do_profile2pssm(self, args, options):
        out = ""
        for i, (consensus, scores) in enumerate(self.pssm):
            out += f"Query profile of sequence {i}\nPos\tCns\t" + "\t".join(AMINO) + "\n"
            out += "".join(f"{k}\t{c}\t" + "\t".join(str(int(x)) for x in scores[k]) + "\n" for k, c in enumerate(consensus))
        Path(args[1]).write_text(out)


def pairs_of(hit):
    """(query position, target position) of every column of a hit, -1 for a gap."""
    q, t, out = hit["qstart"] - 1, hit["tstart"] - 1, []
    for op, n in hit["ops"]:
        for _ in range(n):
            if op == "M":
                out.append((q, t))
                q, t = q + 1, t + 1
            elif op == "I":
                out.append((q, -1))
                q += 1
            else:
                out.append((-1, t))
                t += 1
    return out


def protein(p, lo=1, hi=14):
    return btgen.letters(p, AMINO, lo, hi)


def sequence_set(p, prefix, kind="protein"):
    out = {}
    for i in range(p.pick([2, 1, 3, 4])):
        name = f"{prefix}{i}" + p.pick(["", "", " some description", " x"])
        out[name] = protein(p) if kind == "protein" else btgen.letters(p, "ACGT", 1, 14)
    return out


def as_objects(p, texts, kind="protein"):
    if kind == "nucleotide":
        return {k: seq.NucleotideSequence(v) for k, v in texts.items()}
    return {k: (seq.ProteinSequence(v) if p.int(0, 3) else v) for k, v in texts.items()}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    TOOLS.reset()
    mode = p.pick(MODES)
    world = World(p.int(0, 65535), p.pick([3, 1, 2, 5, 0, 8]))
    TOOLS.install("mmseqs", world, MMSEQS_HELP)
    TOOLS.install("foldseek", world, "foldseek Version: 10-941cd33")
    before = set(glob.glob(os.path.join(fakeproc.own_tempdir(), "*")))
    harness.feature("mode", mode.__name__)
    refused = [False]
    try:
        mode(p, world, refused)
    finally:
        gc.collect()
        rest = sorted(set(glob.glob(os.path.join(fakeproc.own_tempdir(), "*"))) - before)
        for path in rest:
            shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else os.unlink(path)
    rest = [r for r in rest if os.path.basename(r) != "work"]  # the folder given as tmp_dir is the user's own
    if not refused[0]:
        check(not rest, "A finished MMseqs2 or Foldseek workflow leaves temporary files or folders behind after its objects are gone", "temporary files removed", [],
              [os.path.basename(r) for r in rest[:6]], harness.LOW)


def commands(world):
    harness.note("commands", [repr(r)[:160] for r in world.log[:10]])


# --------------------------------------------------------------------------- workflows


def mode_sequences(p, world, refused):
    kind = p.pick(["protein", "nucleotide", "mixed"])
    texts = sequence_set(p, "s", "nucleotide" if kind == "nucleotide" else "protein")
    given = as_objects(p, texts, "nucleotide" if kind == "nucleotide" else "protein")
    if kind == "mixed":
        given["n"] = seq.NucleotideSequence("ACGT")
    harness.code(f"sequences = {{k: seq.{'NucleotideSequence' if kind == 'nucleotide' else 'ProteinSequence'}(v) for k, v in {texts!r}.items()}}", "app = mm.MMseqsApp()",
                 "print(mm.get_sequences_from_database(app, mm.create_database_from_sequences(app, sequences)))", imports=IMPORTS)
    app = mm.MMseqsApp()
    with harness.rejects(ValueError, strict=True) as r:
        db = mm.create_database_from_sequences(app, given)
    check(r.ok == (kind != "mixed"), "A mix of protein and nucleotide sequences is accepted, or sequences of one kind are refused", "sequences: one kind", kind != "mixed", r.ok,
          harness.MID)
    if not r.ok:
        refused[0] = True
        return
    commands(world)
    got_type = world.log[0].options.get("--dbtype")
    check(got_type == ("2" if kind == "nucleotide" else "1"), "createdb gets the wrong database type", "sequences: database type", "2" if kind == "nucleotide" else "1", got_type)
    stored = world.dbs[str(db.name)]["entries"]
    check(stored == list(texts.items()), "The program does not get the given sequences", "sequences: input file", list(texts.items()), stored)
    got = mm.get_sequences_from_database(app, db)
    want = {k.split()[0]: v for k, v in texts.items()}
    check(got == want, "Sequences read from a database are not the sequences written to it", "sequences: round trip", want, got)
    if p.bool():
        sub = app.create_sub_db(db, db).result()
        app.create_index(sub, **({"k": 5} if p.bool() else {})).result()
        check(mm.get_sequences_from_database(app, sub) == want, "A sub-database does not give its sequences", "sequences: sub-database", want, priority=harness.MID)
        target = Path(fakeproc.own_tempdir(), "out.fasta")
        path = app.convert_to_fasta(db, target).result()
        check(path == target and fakeproc.read_fasta(target.read_text()) == list(texts.items()), "convert_to_fasta does not write to the given path", "sequences: FASTA path",
              priority=harness.MID)
        target.unlink()


def scoring(p):
    """Keyword arguments for matrix and gap penalty, their source code, and what the program must get."""
    kwargs, shown, want = {}, [], {}
    choice = p.pick(["none", "none", "blosum", "custom", "asymmetric"])
    if choice == "blosum":
        kwargs["matrix"] = align.SubstitutionMatrix.std_protein_matrix()
        shown.append("matrix=align.SubstitutionMatrix.std_protein_matrix()")
    elif choice in ("custom", "asymmetric"):
        alphabet = seq.ProteinSequence.alphabet_unambiguous if p.bool() else seq.ProteinSequence.alphabet_ambiguous
        scores = np.random.default_rng(p.int(0, 999)).integers(-9, 12, (len(alphabet), len(alphabet)))
        scores = scores + scores.T if choice == "custom" else scores
        kwargs["matrix"] = align.SubstitutionMatrix(alphabet, alphabet, scores.astype(np.int32))
        shown.append(f"matrix=align.SubstitutionMatrix(seq.ProteinSequence.alphabet_{'un' if len(alphabet) == 20 else ''}ambiguous, "
                     f"seq.ProteinSequence.alphabet_{'un' if len(alphabet) == 20 else ''}ambiguous, np.array({scores.tolist()}, dtype=np.int32))")
    gap = p.pick([None, None, (-11, -1), -5, (-3, -3), 2])
    if gap is not None:
        kwargs["gap_penalty"] = gap
        shown.append(f"gap_penalty={gap!r}")
        want["gap"] = (str(-gap[0]), str(-gap[1])) if isinstance(gap, tuple) else (str(-gap), str(-gap))
    return kwargs, shown, want, choice == "asymmetric" or gap == 2


def check_scoring(run, kwargs, want, matrix_text):
    if "gap" in want:
        got = (run.options.get("--gap-open"), run.options.get("--gap-extend"))
        check(got == want["gap"], "The program gets other gap penalties than given", "search: gap penalties", want["gap"], got)
    if "matrix" in kwargs:
        matrix = kwargs["matrix"]
        lines = [line.split() for line in matrix_text.splitlines() if line and not line.startswith("#")]
        symbols = lines[0]
        table = {row[0]: dict(zip(symbols, map(int, row[1:]))) for row in lines[1:]}
        alphabet = [str(s) for s in matrix.get_alphabet1()]
        bad = []
        for a in symbols:
            for b in symbols:
                expected = matrix.get_score(a, b) if a in alphabet and b in alphabet else 0
                if table[a][b] != expected:
                    bad.append((a, b, expected, table[a][b]))
        check(set(AMINO) <= set(symbols) and not bad, "The substitution matrix file that the program gets has other scores than the given matrix", "search: matrix file",
              "the scores of the matrix", bad[:5] or symbols)


def mode_search(p, world, refused):
    queries, targets = sequence_set(p, "q"), sequence_set(p, "t")
    kwargs, shown, want, invalid = scoring(p)
    how = p.pick(["search", "rbh", "search+align"])
    harness.code(f"queries = {{k: seq.ProteinSequence(v) for k, v in {queries!r}.items()}}", f"targets = {{k: seq.ProteinSequence(v) for k, v in {targets!r}.items()}}",
                 "app = mm.MMseqsApp()", "query_db, target_db = mm.create_database_from_sequences(app, queries), mm.create_database_from_sequences(app, targets)",
                 f"alignment_db = app.{'search_reciprocal_best_hits' if how == 'rbh' else 'search'}(query_db, target_db{''.join(', ' + s for s in shown)}).result()",
                 "print(mm.get_alignments(app, alignment_db))", imports=IMPORTS + ["import numpy as np"])
    app = mm.MMseqsApp()
    if p.int(0, 5) == 0:
        app.tmp_dir = Path(fakeproc.own_tempdir(), "work", "deeper")
    query_db, target_db = mm.create_database_from_sequences(app, as_objects(p, queries)), mm.create_database_from_sequences(app, as_objects(p, targets))
    matrix_text = [""]
    original = world.do_search

    def search(args, options):
        if "--sub-mat" in options:
            matrix_text[0] = Path(options["--sub-mat"]).read_text()
        original(args, options)

    world.do_search = world.do_rbh = search
    extra = {"e": 10.0, "a": None} if p.bool() else {}
    with harness.rejects(ValueError, strict=True) as r:
        future = (app.search_reciprocal_best_hits if how == "rbh" else app.search)(query_db, target_db, **kwargs, **extra)
    check(r.ok != invalid, "An asymmetric matrix or a positive gap penalty is accepted, or valid scoring is refused", "search: scoring accepted", not invalid,
          "accepted" if r.ok else repr(r.error), harness.MID)
    if not r.ok:
        refused[0] = True
        return
    alignment_db = future.result()
    check_scoring(world.log[-1], kwargs, want, matrix_text[0])
    check(alignment_db.query_db is query_db and alignment_db.target_db is target_db, "The alignment database does not refer to its query and target database", "search: databases",
          priority=harness.MID)
    if how == "search+align":
        alignment_db = app.align(alignment_db, **({"a": None} if p.bool() else {})).result()
    hits = world.hits
    harness.note("hits the program reports", [{k: h[k] for k in ("query", "target", "qstart", "tstart", "cigar", "evalue")} for h in hits])
    columns = [c for c in ["query", "target", "evalue", "cigar", "qstart", "tstart", "bits", "tseq"] if p.int(0, 2)] or ["query"]
    table = mm.get_alignment_table(app, alignment_db, columns)
    want_table = {c: [str(h[c]) for h in hits] for c in columns}
    check(table == want_table, "The alignment table is not the table that the program wrote", "search: table", want_table, table)
    for bad in ([], ["query", "query"]):
        try:
            mm.get_alignment_table(app, alignment_db, bad)
            check(False, "get_alignment_table accepts no column or the same column twice", "search: columns refused", priority=harness.LOW)
        except ValueError:
            pass
    unique = len({(h["query"], h["target"]) for h in hits}) == len(hits)
    alignments = mm.get_alignments(app, alignment_db)
    commands(world)
    if not unique:
        return
    order = [(h["query"], h["target"]) for h in sorted(hits, key=lambda h: float(h["evalue"]))]
    check(list(alignments) == order, "The alignments are not all hits, ordered by E-value", "search: hits", order, list(alignments))
    for hit in hits:
        alignment = alignments[hit["query"], hit["target"]]
        got = [tuple(row) for row in alignment.trace.tolist()]
        check(got == pairs_of(hit), "An alignment does not pair the residues that the CIGAR text of the hit pairs", "search: alignment",
              (hit["qstart"], hit["tstart"], hit["cigar"], pairs_of(hit)), got)
        check(str(alignment.sequences[0]) == hit["qseq"] and str(alignment.sequences[1]) == hit["tseq"], "An alignment refers to other sequences than query and target of its hit",
              "search: sequences", (hit["qseq"], hit["tseq"]), tuple(str(s) for s in alignment.sequences))
    if p.bool():
        tsv = app.create_tsv(alignment_db).result()
        rows = [line.split("\t") for line in Path(tsv.name).read_text().splitlines()]
        tsv.close()
        check(rows == [[h["query"], h["target"], h["bits"]] for h in hits], "create_tsv does not return the table that the program wrote", "search: tsv", priority=harness.MID)


def mode_cluster(p, world, refused):
    texts = sequence_set(p, "s")
    kwargs, shown, want, invalid = scoring(p)
    linear = p.bool()
    harness.code(f"sequences = {{k: seq.ProteinSequence(v) for k, v in {texts!r}.items()}}", "app = mm.MMseqsApp()", "db = mm.create_database_from_sequences(app, sequences)",
                 f"print(mm.get_clusters(app, app.{'cluster_linear' if linear else 'cluster'}(db{''.join(', ' + s for s in shown)}).result()))", imports=IMPORTS + ["import numpy as np"])
    app = mm.MMseqsApp()
    db = mm.create_database_from_sequences(app, as_objects(p, texts))
    with harness.rejects(ValueError, strict=True) as r:
        future = (app.cluster_linear if linear else app.cluster)(db, **kwargs, **({"min_seq_id": 0.5, "c": 0.8} if p.bool() else {}))
    if not r.ok:
        refused[0] = True
        check(invalid, "Valid scoring is refused", "search: scoring accepted", priority=harness.MID)
        return
    cluster_db = future.result()
    check(cluster_db.sequence_db is db, "The cluster database does not refer to its sequence database", "cluster: database", priority=harness.MID)
    got = mm.get_clusters(app, cluster_db)
    commands(world)
    harness.note("clusters the program reports", world.clusters)
    check(got == world.clusters and list(got) == list(world.clusters), "The clusters are not the representatives and members that the program wrote", "cluster: members", world.clusters, got)


def gapped_alignment(p, query: str):
    """An alignment of ``query`` with a random hit: (Alignment, hit row under the query, source code)."""
    trace, hit, row, t = [], "", ["-"] * len(query), 0
    for q in range(len(query)):
        kind = p.int(0, 5)
        if kind == 0:  # residue of the hit between two query residues
            hit += p.pick(AMINO)
            trace.append((-1, t))
            t += 1
        if kind == 1:  # query residue without partner
            trace.append((q, -1))
        else:
            letter = p.pick(AMINO)
            hit += letter
            row[q] = letter
            trace.append((q, t))
            t += 1
    if not hit:
        hit, trace = "A", trace + [(-1, 0)]
    return trace, hit, "".join(row)


def mode_msa(p, world, refused):
    app = mm.MMseqsApp()
    if p.bool():  # read: search, then result2msa
        queries, targets = sequence_set(p, "q"), sequence_set(p, "t")
        harness.code(f"queries = {{k: seq.ProteinSequence(v) for k, v in {queries!r}.items()}}", f"targets = {{k: seq.ProteinSequence(v) for k, v in {targets!r}.items()}}",
                     "app = mm.MMseqsApp()", "query_db, target_db = mm.create_database_from_sequences(app, queries), mm.create_database_from_sequences(app, targets)",
                     "msa_db = app.result_to_msa(app.search(query_db, target_db).result(), msa_format_mode=mm.MSAFormatMode.A3M).result()", "print(mm.get_msa_from_database(app, msa_db))",
                     imports=IMPORTS)
        query_db, target_db = mm.create_database_from_sequences(app, queries), mm.create_database_from_sequences(app, targets)
        alignment_db = app.search(query_db, target_db).result()
        try:
            app.result_to_msa(alignment_db, msa_format_mode=mm.MSAFormatMode.STOCKHOLM)
            check(False, "result_to_msa accepts the Stockholm format, which gives no database", "msa: Stockholm refused", priority=harness.LOW)
        except ValueError:
            pass
        msa_db = app.result_to_msa(alignment_db, **({"msa_format_mode": mm.MSAFormatMode.A3M} if p.bool() else {})).result()
        got = mm.get_msa_from_database(app, msa_db)
        commands(world)
        harness.note("A3M files the program writes", world.dbs[str(msa_db.name)]["files"])
        check(list(got) == [k.split()[0] for k in queries], "The alignments are not keyed by the identifiers of the queries", "msa: identifiers", [k.split()[0] for k in queries], list(got))
        for header, text in queries.items():
            mine = [h for h in world.hits if h["qheader"] == header]
            alignments = got[header.split()[0]]
            check(len(alignments) == len(mine), "A query does not get one alignment for each of its hits", "msa: number of alignments", len(mine), len(alignments))
            for hit, alignment in zip(mine, alignments):
                start, columns, t = hit["qstart"] - 1, [], 0
                for q, tt in pairs_of(hit):
                    columns.append((q, -1 if tt == -1 else t))
                    t += tt != -1
                want = [(q, -1) for q in range(start)] + columns + [(q, -1) for q in range(max(c[0] for c in columns) + 1, len(text))]
                got_trace = [tuple(r) for r in alignment.trace.tolist()]
                check(got_trace == want, "An alignment read from an A3M file does not pair the residues that the file pairs", "msa: A3M alignment", want, got_trace)
        profile_db = app.msa_to_profile(msa_db, **({"match_mode": mm.ProfileMatchMode.FIRST_SEQUENCE} if p.bool() else {})).result()
        back = mm.get_sequences_from_database(app, profile_db)
        check(back == {k.split()[0]: v for k, v in queries.items()}, "The sequences of a profile database are not its queries", "msa: profile sequences",
              {k.split()[0]: v for k, v in queries.items()}, back)
        return
    msa, want_rows, code = {}, {}, []
    for i in range(p.pick([1, 2, 3])):
        name = f"m{i}" + (" x" if p.int(0, 9) == 0 else "")
        query_text = protein(p, 1, 12)
        query = seq.ProteinSequence(query_text)
        alignments, rows = [], [query_text]
        for _ in range(p.pick([1, 2, 0, 3])):
            trace, hit, row = gapped_alignment(p, query_text)
            alignments.append(align.Alignment([query if p.int(0, 4) else seq.ProteinSequence(query_text), seq.ProteinSequence(hit)], np.array(trace, dtype=np.int64)))
            rows.append(row)
            code.append(f"# {name!r}: {query_text!r} with {hit!r}, trace {trace}")
        msa[name], want_rows[name] = alignments, rows
    harness.code(*code, "msa_db = mm.create_database_from_msa(mm.MMseqsApp(), msa)", imports=IMPORTS)
    valid = all(" " not in k for k in msa) and all(len(v) for v in msa.values())
    with harness.rejects(ValueError, strict=True) as r:
        msa_db = mm.create_database_from_msa(app, msa)
    check(r.ok == valid, "An identifier with a space or an empty list of alignments is accepted, or valid alignments are refused", "msa: accepted", valid,
          "accepted" if r.ok else repr(r.error), harness.MID)
    if not r.ok:
        refused[0] = True
        return
    stored = world.dbs[str(msa_db.name)]["files"]
    got_rows = {rows[0][0]: [row for _, row in rows] for rows in stored}
    check(got_rows == want_rows, "The Stockholm file that the program gets does not place each residue of a hit under its query residue", "msa: Stockholm file", want_rows, got_rows)
    back = mm.get_msa_from_database(app, msa_db)
    for name, rows in want_rows.items():
        texts = [a.get_gapped_sequences()[1] for a in back[name]]
        check(texts == rows[1:] and all(a.get_gapped_sequences()[0] == rows[0] for a in back[name]), "Alignments written to a database come back with other rows",
              "msa: round trip", rows, texts)


def mode_profile(p, world, refused):
    queries, targets = sequence_set(p, "q"), sequence_set(p, "t")
    harness.code(f"queries = {{k: seq.ProteinSequence(v) for k, v in {queries!r}.items()}}", f"targets = {{k: seq.ProteinSequence(v) for k, v in {targets!r}.items()}}",
                 "app = mm.MMseqsApp()", "query_db, target_db = mm.create_database_from_sequences(app, queries), mm.create_database_from_sequences(app, targets)",
                 "profile_db = app.result_to_profile(app.search(query_db, target_db).result()).result()", "print(mm.get_matrix_from_profile(app, profile_db))", imports=IMPORTS)
    app = mm.MMseqsApp()
    query_db, target_db = mm.create_database_from_sequences(app, queries), mm.create_database_from_sequences(app, targets)
    profile_db = app.result_to_profile(app.search(query_db, target_db).result()).result()
    matrices = mm.get_matrix_from_profile(app, profile_db)
    commands(world)
    check(len(matrices) == len(world.pssm), "Not every profile of the PSSM table gives a matrix", "profile: number of matrices", len(world.pssm), len(matrices))
    alphabet = seq.ProteinSequence.alphabet_ambiguous
    for matrix, (consensus, scores) in zip(matrices, world.pssm):
        table = matrix.score_matrix()
        want = np.zeros((len(consensus), len(alphabet)), dtype=int)
        for k, letter in enumerate(AMINO):
            want[:, alphabet.encode(letter)] = scores[:, k]
        check(table.shape == want.shape and (table == want).all(), "The position-specific scores are not those of the PSSM table", "profile: scores", want.tolist(), table.tolist())
    for convert in (app.profile_to_sequences, app.profile_to_consensus):
        got = mm.get_sequences_from_database(app, convert(profile_db).result())
        check(got == {k.split()[0]: v for k, v in queries.items()}, "The sequences of a profile are not read back", "profile: sequences", priority=harness.MID)
    alignment_db = app.search(profile_db, target_db, **({"num_iterations": 2} if p.bool() else {})).result()
    if len({(h["query"], h["target"]) for h in world.hits}) == len(world.hits):
        alignments = mm.get_alignments(app, alignment_db)
        for hit in world.hits:
            got = [tuple(row) for row in alignments[hit["query"], hit["target"]].trace.tolist()]
            check(got == pairs_of(hit), "An alignment of a profile search does not pair the residues that its CIGAR text pairs", "profile: alignment", pairs_of(hit), got)


def mode_foldseek(p, world, refused):
    app = mm.FoldseekApp()
    structures, code = {}, []
    for i in range(p.pick([2, 1, 3])):
        atoms, src = btgen.residues(p, pool=btgen.AMINO, lo=1, hi=4, hydrogens=False)
        if p.int(0, 3) == 0:
            atoms.set_annotation("b_factor", np.full(len(atoms), 20.0))
        name = f"x{i}" + p.pick(["", "", "", "", "", "", "", "", " y", "/z"])
        structures[name] = atoms
        code += src + [f"structures[{name!r}] = atoms"]
    harness.code("structures = {}", *code, "app = mm.FoldseekApp()", "db = mm.create_database_from_structures(app, structures)",
                 "print(mm.get_sequences_from_database(app, db, as_3di=True))", imports=IMPORTS + btgen.IMPORTS + ["import biotite.structure.info as info"])
    valid = all(" " not in k and "/" not in k for k in structures)
    with harness.rejects(ValueError, strict=True) as r:
        db = mm.create_database_from_structures(app, structures, **({"threads": 1} if p.bool() else {}))
    check(r.ok == valid, "An identifier with a space or a slash is accepted, or valid identifiers are refused", "foldseek: identifiers", valid, "accepted" if r.ok else repr(r.error),
          harness.MID)
    if not r.ok:
        refused[0] = True
        return
    check(world.log[0].options.get("--chain-name-mode") == "1", "createdb does not get the chain name mode", "foldseek: chain names", priority=harness.MID)
    for name, atoms in structures.items():
        text = next((t for path, t in world.files.items() if Path(path).name == f"{name}.cif"), None)
        check(text is not None, "A structure is not handed to Foldseek under its identifier", "foldseek: file names", name, list(world.files))
        back = pdbx.get_structure(pdbx.CIFFile.read(fakeproc.io.StringIO(text)), model=1)
        check(len(back) == len(atoms) and np.allclose(back.coord, atoms.coord, atol=2e-3) and back.atom_name.tolist() == atoms.atom_name.tolist(),
              "The structure file that Foldseek gets is not the given structure", "foldseek: structure file", len(atoms), len(back))
    entries = world.dbs[str(db.name)]["entries"]
    got = mm.get_sequences_from_database(app, db)
    check(got == dict(entries), "Amino acid sequences of a structure database are not read back", "foldseek: sequences", dict(entries), got)
    got = mm.get_sequences_from_database(app, db, as_3di=True)
    want = {h: world.three_di[h] for h, _ in entries}
    check(got == want, "3Di sequences of a structure database are not read back", "foldseek: 3Di sequences", want, got)
    how = p.pick(["search", "rbh", "multimer", "cluster", "weights"])
    if how == "cluster":
        got = mm.get_clusters(app, app.cluster(db).result())
        check(got == world.clusters, "The clusters are not those that Foldseek wrote", "foldseek: clusters", world.clusters, got)
    elif how == "weights":
        text = {"p0": protein(p)}
        weights = app.databases("ProstT5").result() if p.bool() else None
        sequence_db = mm.create_database_from_sequences(app, text, prostt5_weights=weights)
        check(mm.get_sequences_from_database(app, sequence_db) == text, "Sequences given to Foldseek are not read back", "foldseek: sequence database", text, priority=harness.MID)
        try:
            mm.create_database_from_sequences(app, {"n": seq.NucleotideSequence("ACGT")})
            check(False, "Foldseek accepts nucleotide sequences", "foldseek: nucleotides refused", priority=harness.LOW)
        except TypeError:
            pass
    else:
        search = {"search": app.search, "rbh": app.search_reciprocal_best_hits, "multimer": app.search_multimers}[how]
        alignment_db = search(db, db).result()
        if p.bool():
            alignment_db = app.structure_align(alignment_db).result()
        hits = world.hits
        if how == "multimer":
            report = mm.get_multimer_report(app, alignment_db)
            columns = ["query", "target", "query_chains", "target_chains", "query_tm_score", "target_tm_score", "rotation", "translation"]
            want = {c: [row[k] for row in world.report] for k, c in enumerate(columns)}
            check(report == want, "The multimer report is not the table that Foldseek wrote", "foldseek: multimer report", want, report)
        if len({(h["query"], h["target"]) for h in hits}) == len(hits):
            as_3di = p.bool()
            alignments = mm.get_alignments(app, alignment_db, **({"sequence_type": strucalph.I3DSequence} if as_3di else {}))
            for hit in hits:
                alignment = alignments[hit["query"], hit["target"]]
                got = [tuple(row) for row in alignment.trace.tolist()]
                check(got == pairs_of(hit), "A structure alignment does not pair the residues that its CIGAR text pairs", "foldseek: alignment", pairs_of(hit), got)
                want = (world.three_di[hit["query"]], world.three_di[hit["target"]]) if as_3di else (hit["qseq"], hit["tseq"])
                got = tuple("".join(s.symbols).upper() for s in alignment.sequences)
                check(got == tuple(w.upper() for w in want), "A structure alignment refers to other sequences than query and target of its hit", "foldseek: aligned sequences", want, got)
    commands(world)


def mode_databases(p, world, refused):
    what = p.pick(["copy", "move", "mix", "version", "path"])
    harness.feature("databases", what)
    app = mm.MMseqsApp()
    texts = sequence_set(p, "s")
    harness.note("scenario", what)
    harness.code(f"sequences = {{k: seq.ProteinSequence(v) for k, v in {texts!r}.items()}}", "app = mm.MMseqsApp()", "db = mm.create_database_from_sequences(app, sequences)", imports=IMPORTS)
    if what == "version":
        harness.code("print(app.version)  # `mmseqs --version` prints its help text, which holds 'doi:10.1038/nbt.3988' before 'MMseqs2 Version: 15-6f452+ds-2'")
        version = str(app.version)
        check(version.startswith("15"), "LocalApp.version of MMseqs2 is a number from the citation in the help text, not the version", "version: mmseqs", "15", version, harness.LOW)
        return
    db = mm.create_database_from_sequences(app, texts)
    if what == "mix":
        other = mm.FoldseekApp()
        check(db.is_compatible_with(app) and not db.is_compatible_with(other), "is_compatible_with does not tell the two programs apart", "databases: compatible", priority=harness.MID)
        try:
            other.convert_to_fasta(db)
            check(False, "A database of MMseqs2 is accepted by Foldseek", "databases: other program refused", priority=harness.MID)
        except ValueError:
            refused[0] = True
        return
    if what == "path":
        folder = Path(fakeproc.own_tempdir(), "mine", "db")
        own = mm.SequenceDatabase(app, folder, suffix=p.pick(["", "_x"]))
        check(own.path == folder and folder.is_dir() and own.name.parent == folder, "A database with a given path is not placed there", "databases: path", priority=harness.MID)
        shutil.rmtree(folder.parent)
        return
    files = sorted(f.name for f in db.path.iterdir())
    destination = Path(fakeproc.own_tempdir(), "kept")
    exists = p.pick(["no", "no", "empty", "full", "file"])
    force = p.bool()
    if exists == "empty":
        destination.mkdir()
    elif exists == "full":
        destination.mkdir()
        (destination / "other").write_text("x")
    elif exists == "file":
        destination.write_text("x")
    harness.note("destination", f"{exists}, force={force}")
    harness.code(f"db.{what}('kept', force={force})  # the destination: {exists}")
    source = db.path
    try:
        with harness.rejects(FileExistsError, strict=True) as r:
            result = db.copy(destination, force=force) if what == "copy" else db.move(destination, force=force)
        allowed = force or exists in ("no", "empty")
        check(r.ok == allowed, "A destination that exists is overwritten without force, or a free destination is refused", "databases: destination", allowed, r.ok, harness.MID)
        if not r.ok:
            check(source.is_dir() and sorted(f.name for f in source.iterdir()) == files, "A refused copy or move changes the database", "databases: refused keeps source",
                  priority=harness.MID)
            return
        moved = result if what == "copy" else db
        check(moved.path == destination and sorted(f.name for f in destination.iterdir()) == files, "The copied or moved database does not hold the files of the database",
              "databases: files", files, sorted(f.name for f in destination.iterdir()) if destination.is_dir() else None)
        check(source.exists() == (what == "copy"), "A copy removes the source, or a move keeps it", "databases: source", what == "copy", source.exists())
        check(moved.name == destination / "database", "The name of a copied or moved database is not inside its new folder", "databases: name", str(destination / "database"),
              str(moved.name), harness.MID)
        del moved, result
        gc.collect()
        check(destination.is_dir(), "A copied or moved database is removed together with the temporary database it came from", "databases: kept", priority=harness.MID)
    finally:
        if destination.is_dir():
            shutil.rmtree(destination)
        elif destination.exists():
            destination.unlink()


MODES = [mode_sequences, mode_search, mode_cluster, mode_msa, mode_profile, mode_foldseek, mode_databases]

if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(len(MODES)))
