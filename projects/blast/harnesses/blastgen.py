"""Sequences, options and program runs that the BLAST+ harnesses share.

A search is drawn in two steps. First a program and related sequences: a few ancestors, and queries and subjects that are
pieces of them with substitutions, insertions and deletions, on either strand, between unrelated letters. Then options
that BLAST+ documents for this program. Every search runs in its own empty folder.
"""

import os
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from Bio.Align import substitution_matrices
from Bio.Data import CodonTable

from biofuzz import harness

AMINO = "ACDEFGHIKLMNPQRSTVWY"
PROGRAMS = ["blastn", "blastp", "blastx", "tblastn", "tblastx"]
QUERY_DNA = {"blastn", "blastx", "tblastx"}  # the query is DNA
SUBJECT_DNA = {"blastn", "tblastn", "tblastx"}
QUERY_CODONS = {"blastx", "tblastx"}  # the query is translated
SUBJECT_CODONS = {"tblastn", "tblastx"}
GAPS = {"BLOSUM62": [(11, 1), (10, 1), (9, 2), (12, 1)], "BLOSUM45": [(14, 2), (13, 3), (15, 2)],
        "PAM30": [(9, 1), (10, 1), (7, 2)], "PAM70": [(10, 1), (11, 1), (8, 2)]}  # as in NCBI's manual; BLOSUM80 has other values in Biopython
SCORES = [(1, -2, 5, 2), (2, -3, 5, 2), (1, -3, 5, 2), (1, -2, 2, 2), (1, -1, 5, 2), (4, -5, 12, 8), (1, -4, 5, 2)]
CODES = [1, 2, 4, 5, 11]
_COMPLEMENT = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")
_CODON = {}
# BLAST+ sends usage statistics to NCBI unless this is off.
# The coverage replay sets BIOFUZZ_PROGRAMS to the folder of the programs that record their lines (biofuzz/programs.py).
_FOLDERS = [os.environ.get("BIOFUZZ_PROGRAMS", ""), str(Path(sys.executable).parent), os.environ.get("PATH", "")]
ENV = {**os.environ, "BLAST_USAGE_REPORT": "false", "PATH": os.pathsep.join(filter(None, _FOLDERS))}
WORK = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None


def installed() -> bool:
    return shutil.which("blastn", path=ENV["PATH"]) is not None


def reverse_complement(dna: str) -> str:
    return dna.translate(_COMPLEMENT)[::-1]


def translate(dna: str, code: int = 1) -> str:
    if code not in _CODON:
        table = CodonTable.unambiguous_dna_by_id[code]
        _CODON[code] = {**table.forward_table, **{c: "*" for c in table.stop_codons if c not in table.forward_table}}
    return "".join(_CODON[code].get(dna[i:i + 3], "X") for i in range(0, len(dna) - 2, 3))


@dataclass
class Search:
    program: str
    queries: dict[str, str]
    subjects: dict[str, str]
    options: list[str] = field(default_factory=list)
    ungapped: bool = False
    scores: tuple = ()  # (reward, penalty, gap open, gap extend), or (matrix, gap open, gap extend)
    exact_scores: bool = True  # False when BLAST+ rescales the matrix for each pair of sequences
    query_code: int = 1
    subject_code: int = 1

    def note(self) -> None:
        harness.note("program", " ".join([self.program, *self.options]))
        harness.note("queries", {k: len(v) for k, v in self.queries.items()})
        harness.note("subjects", {k: len(v) for k, v in self.subjects.items()})


def _change(rng, text, letters, substitutions, indels):
    out = []
    for letter in text:
        x = rng.random()
        if x < substitutions:
            out.append(rng.choice(letters))
        elif x < substitutions + indels:
            continue
        else:
            out.append(letter)
            if x > 1 - indels:
                out.append("".join(rng.choice(letters) for _ in range(rng.choice([1, 1, 2, 3, 6]))))
    return "".join(out)


def _family(p, rng, letters, size, count_q, count_s):
    """Queries and subjects that share pieces of the same ancestors."""
    ancestors = ["".join(rng.choice(letters) for _ in range(rng.randint(size, 3 * size))) for _ in range(p.int(1, 3))]
    substitutions, indels = p.pick([0.05, 0.0, 0.15, 0.3]), p.pick([0.0, 0.01, 0.03])
    flank, repeats = p.pick([0, size // 10, size // 2]), p.pick([False, True])

    def member():
        text = ""
        for _ in range(2 if repeats and rng.random() < 0.4 else 1):
            ancestor = rng.choice(ancestors)
            n = rng.randint(size // 2, len(ancestor))
            start = rng.randint(0, len(ancestor) - n)
            text += "".join(rng.choice(letters) for _ in range(rng.randint(0, flank)))
            text += _change(rng, ancestor[start:start + n], letters, substitutions, indels)
        return text + "".join(rng.choice(letters) for _ in range(rng.randint(0, flank)))

    return [member() for _ in range(count_q)], [member() for _ in range(count_s)]


def _encode(rng, protein, code):
    """DNA of a protein, with a few bases around it, on either strand."""
    translate("ATG", code)
    codons = {}
    for codon, amino in _CODON[code].items():
        codons.setdefault(amino, []).append(codon)
    dna = "".join(rng.choice(codons[a]) for a in protein)
    dna = "".join(rng.choice("ACGT") for _ in range(rng.randint(0, 8))) + dna + "".join(rng.choice("ACGT") for _ in range(rng.randint(0, 8)))
    return reverse_complement(dna) if rng.random() < 0.5 else dna


def draw(p: harness.Params, programs=PROGRAMS, masking: bool = True) -> Search:
    """A search with documented options. The first choice of every option is its default."""
    program = p.pick(programs)
    rng = random.Random(p.int(0, 2**32 - 1))
    count_q, count_s = p.int(1, 5), p.int(1, 7)
    s = Search(program, {}, {})
    if program == "blastn":
        qs, ss = _family(p, rng, "ACGT", 120, count_q, count_s)
        qs, ss = ([reverse_complement(x) if rng.random() < 0.3 else x for x in xs] for xs in (qs, ss))
    else:
        qs, ss = _family(p, rng, AMINO, 50, count_q, count_s)
        if program in QUERY_CODONS:
            s.query_code = harness.setting("query_gencode", p.pick(CODES), 1)
            qs = [_encode(rng, x, s.query_code) for x in qs]
        if program in SUBJECT_CODONS:
            s.subject_code = harness.setting("db_gencode", p.pick(CODES), 1)
            ss = [_encode(rng, x, s.subject_code) for x in ss]
    s.queries = {f"q{k + 1}": x for k, x in enumerate(qs)}
    s.subjects = {f"s{k + 1}": x for k, x in enumerate(ss)}

    def option(name, values, default=None):
        value = harness.setting(name, p.pick([default, *values]), default)
        if value is not None:
            s.options += [f"-{name}", str(value)]
        return value

    option("evalue", [1e-5, 1e-3, 1], None)
    if s.query_code != 1:
        s.options += ["-query_gencode", str(s.query_code)]
    if s.subject_code != 1:
        s.options += ["-db_gencode", str(s.subject_code)]
    s.ungapped = harness.setting("ungapped", program != "tblastx" and p.int(0, 3) == 3, False)
    if s.ungapped:
        s.options += ["-ungapped"]
    if program == "blastn":
        option("task", ["blastn", "dc-megablast", "blastn-short"], None)
        s.scores = harness.setting("scores", p.pick(SCORES), SCORES[0])
        for name, value in zip(("reward", "penalty", "gapopen", "gapextend"), s.scores):
            s.options += [f"-{name}", str(value)]
        option("strand", ["plus", "minus"], None)
        if masking:
            option("dust", ["no", "yes"], None)
            option("soft_masking", ["false"], None)
    else:
        matrix = harness.setting("matrix", p.pick(list(GAPS)), "BLOSUM62")
        gaps = harness.setting("gap costs", p.pick(GAPS[matrix]), GAPS[matrix][0])
        s.scores = (matrix, *gaps)
        s.options += ["-matrix", matrix]
        if program != "tblastx":
            if not s.ungapped:
                s.options += ["-gapopen", str(gaps[0]), "-gapextend", str(gaps[1])]
            adjust = harness.setting("comp_based_stats", 0 if s.ungapped else p.pick([2, 0, 1, 3]), 2)
            s.exact_scores = adjust == 0
            if adjust != 2:
                s.options += ["-comp_based_stats", str(adjust)]
            if not s.ungapped and program in ("blastp", "tblastn") and harness.setting("use_sw_tback", p.int(0, 5) == 5, False) and adjust:
                s.options += ["-use_sw_tback"]
        if masking:
            option("seg", ["no", "yes"], None)
        if program in QUERY_CODONS:
            option("strand", ["plus", "minus"], None)
    harness.feature("search", program, s.ungapped, s.scores[0], count_q > 1)
    return s


class Folder:
    """An empty folder, the files of one search and the programs that run in it."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory(dir=WORK, ignore_cleanup_errors=True)

    def __enter__(self):
        self.path = Path(self.tmp.name)
        return self

    def __exit__(self, *exc):
        self.tmp.cleanup()

    def fasta(self, name: str, sequences: dict[str, str]) -> str:
        (self.path / name).write_text(fasta(sequences))
        return name

    def run(self, *command) -> str | None:
        """The output of a program, or None when it refuses its options. A program that dies is a finding."""
        command = [str(x) for x in command]
        done = subprocess.run(command, cwd=self.path, env=ENV, capture_output=True, text=True, errors="replace", timeout=100)
        harness.feature("exit", command[0], done.returncode)
        if done.returncode < 0 or done.returncode in (3, 4, 255):
            script(self, command)
            harness.code("value = done.returncode", "print(value, done.stderr)")
            harness.check(False, f"{command[0]} stops with an internal error", check=f"{command[0]} stops: {harness.message_class(Exception(done.stderr.strip()))}",
                          expected=0, got=done.returncode, why="The search has valid sequences and documented options, but the program gives no result.",
                          priority=harness.MID)
        return done.stdout if done.returncode == 0 else None


def fasta(sequences: dict[str, str]) -> str:
    return "".join(f">{name}\n{letters}\n" for name, letters in sequences.items())


def script(folder: Folder, *commands) -> None:
    """The start of a standalone script: the FASTA files of the folder, and the commands. ``done`` is the result of the last one."""
    harness.code(*[f"open({path.name!r}, 'w').write({path.read_text()!r})" for path in sorted(folder.path.glob("*.fa"))], imports=["import subprocess"])
    for command in commands:
        odd = ", errors='replace'" if command[0] == "blastdbcmd" else ""  # it can write bytes that are no text
        harness.code(f"done = subprocess.run({[str(x) for x in command]!r}, capture_output=True, text=True{odd})")


def command(s: Search, fields: list[str], *extra, query="query.fa", subject=("-subject", "subject.fa"), outfmt="6") -> list[str]:
    layout = " ".join([outfmt, *fields])
    return [s.program, "-query", query, *subject, *s.options, *map(str, extra), "-outfmt", layout]


def rows(text: str, fields: list[str]) -> list[dict[str, str]]:
    return [dict(zip(fields, line.split("\t"))) for line in text.splitlines() if line and not line.startswith("#")]


# a hit: what identifies one alignment
HIT = ["qseqid", "sseqid", "qstart", "qend", "sstart", "send", "score", "nident", "length"]


def hits(text: str) -> list[tuple]:
    return [(q, s, *map(int, rest)) for q, s, *rest in (line.split("\t") for line in text.splitlines() if line)]


def overlap(a, b, i):
    (a1, a2), (b1, b2) = sorted(a[i:i + 2]), sorted(b[i:i + 2])
    return (min(a2, b2) - max(a1, b1) + 1) / (a2 - a1 + 1)


def missing(want: list[tuple], got: list[tuple]) -> list[tuple]:
    """Hits of ``want`` that ``got`` lacks, without those that share their place with a hit at least as good.

    BLAST+ drops one of two alignments of the same place, and which of two equal ones it keeps can depend on the order of the search.
    Two equal ones can differ much in length, when the gain of the longer part pays exactly for its gaps and mismatches.
    """
    have = set(got)
    return [h for h in want if h not in have and not any(
        g[:2] == h[:2] and g[6] >= h[6] and all(max(overlap(h, g, i), overlap(g, h, i)) > 0.5 for i in (2, 4)) for g in got)]


def without_drop_offs(s: Search) -> list[str]:
    """The options without the drop-offs for gaps: BLAST+ then uses its defaults. A search without gaps refuses these options."""
    options = list(s.options)
    for name in ("-xdrop_gap", "-xdrop_gap_final"):
        if name in options:
            at = options.index(name)
            del options[at:at + 2]
    return options


def pieces(folder: Folder, s: Search, bits: float) -> list[tuple] | None:
    """The hits of ``s`` without gaps from this score on, or None when the program refuses the search. BLAST+ builds every hit on such a piece."""
    options = without_drop_offs(s)
    if "-ungapped" not in options:
        options.append("-ungapped")
    fields = [*HIT[:6], "bitscore"]
    text = folder.run(*command(Search(s.program, {}, {}, options), fields))
    return None if text is None else [(r["qseqid"], r["sseqid"], *(int(r[f]) for f in HIT[2:6])) for r in rows(text, fields) if float(r["bitscore"]) >= bits]


def piece_scores(folder: Folder, s: Search) -> list[tuple] | None:
    """The hits of ``s`` without gaps, or None when the program refuses the search."""
    text = folder.run(*command(Search(s.program, {}, {}, [o for o in without_drop_offs(s) if o != "-ungapped"] + ["-ungapped"]), HIT))
    return None if text is None else hits(text)


def best_piece(hit: tuple, pieces: list[tuple], query: str, subject: str) -> int:
    """The score of the best piece that is a part of the alignment, or 0.

    ``query`` and ``subject`` are the aligned letters. A piece of another repeat can lie inside the hit too, but it pairs other letters.
    """
    step = 1 if hit[4] <= hit[5] else -1
    q, s, pairs = hit[2], hit[4], set()  # the same number for all letter pairs between two gaps
    for a, b in zip(query, subject):
        pairs.add(q - step * s)
        q += a != "-"
        s += step * (b != "-")
    return max((x[6] for x in pieces if hit[:2] == x[:2] and all(overlap(x, hit, i) > 0.5 for i in (2, 4))
                and (x[4] <= x[5]) == (step == 1) and x[2] - step * x[4] in pairs), default=0)


def share_place(hit: tuple, other: tuple) -> bool:
    """Whether another hit with at least the same score has letters of both sequences in common with this one."""
    return hit[:2] == other[:2] and other[6] >= hit[6] and all(overlap(hit, other, i) > 0 for i in (2, 4))


def exact_hits(folder: Folder, s: Search) -> list[tuple] | None:
    """The hits of a megablast search with the slower ``-task blastn``, or None when the program refuses the search.

    With a high ``-xdrop_gap``, megablast can lose its best hit where the sequences have repeats. It starts the last pass in the longest
    piece of equal letters near the first alignment, which can belong to another repeat, and then reports that weaker hit
    (BLAST_GreedyGappedAlignment in blast_gapalign.c). ``-task blastn`` has another way to choose the start.
    """
    text = folder.run(*command(Search(s.program, {}, {}, [*s.options, "-task", "blastn"]), HIT))
    return None if text is None else hits(text)


def inside(hit: tuple, better: tuple) -> bool:
    """Whether ``-subject_besthit`` drops this hit because of a hit at least as good around it. It allows three letters on each side."""
    return hit != better and hit[:2] == better[:2] and better[6] >= hit[6] and better[2] - 3 <= hit[2] and hit[3] <= better[3] + 3


def holds(hit: tuple, pieces: list[tuple]) -> bool:
    """Whether a piece shares most of its places with the hit, or lies around it (when the search saw a part of the sequence only)."""
    return any(hit[:2] == x[:2] and all(max(overlap(x, hit, i), overlap(hit, x, i)) > 0.5 for i in (2, 4)) for x in pieces)


def found_at_once(s: Search, query: str, subject: str, limit: float = float("inf")) -> bool:
    """Whether the first pass of blastn can find this whole alignment.

    The first pass stops where the score drops by more than the score of the piece without gaps that it starts from, whatever ``-xdrop_gap``
    says (s_BlastDynProgNtGappedAlignment in blast_gapalign.c). It starts only from a piece with enough equal letters in a row. A longer
    gap splits the alignment there, and only the last pass joins the parts. An option that works on the first pass can then drop the parts
    in favor of other hits, on purpose. ``limit`` is the score of the best piece that blastn itself finds in this place: a quick
    first score can end a piece early, so it can be lower than the one computed here.
    """
    reward, penalty, gap_open, gap_extend = s.scores
    task = s.options[s.options.index("-task") + 1] if "-task" in s.options else "megablast"
    word = {"megablast": 28, "dc-megablast": 18, "blastn": 11, "blastn-short": 7}[task]  # 18: the length of the pattern of dc-megablast
    equal, has_word = 0, False
    piece = best_piece = drop = largest_drop = 0
    gap = None  # the sequence that has the gap
    for a, b in zip(query, subject):
        side = "query" if a == "-" else "subject" if b == "-" else None
        if side:
            value = -gap_extend - (gap_open if side != gap else 0)
            piece = 0
        else:
            value = reward if a == b else penalty
            piece = max(piece + value, 0)
        gap = side
        equal = equal + 1 if a == b else 0
        has_word = piece > 0 and (has_word or equal >= word)
        if has_word:
            best_piece = max(best_piece, piece)
        drop = max(drop - value, 0)
        largest_drop = max(largest_drop, drop)
    return largest_drop < min(best_piece, limit)


def starts_with_gap(s: Search, *aligned: str) -> bool:
    """Whether an alignment of ``-use_sw_tback`` starts with a gap, which no best alignment does.

    BLAST+ aligns the sequences again from the first place that Smith-Waterman found, without the places that other hits took
    (s_SWFindFinalEndsUsingXdrop in blast_kappa.c). In repeats, the gap can then come first. The table shows it as
    spaces, most columns and the other formats are wrong too, and tblastn stops. The issue about tblastn stands for all of them.
    """
    return "-use_sw_tback" in s.options and any(text[:1] in (" ", "-") for text in aligned)


def matrix(name: str):
    return substitution_matrices.load(name)
