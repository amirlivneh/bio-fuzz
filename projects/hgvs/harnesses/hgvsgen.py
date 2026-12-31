"""Shared by the hgvs harnesses: a small genome with one gene, variants on it, and an independent way to apply a variant.

hgvs reads transcripts from the UTA database and sequences from NCBI or SeqRepo. These harnesses never contact a
server: :data:`PROVIDER` is a data provider in memory with the same answers as hgvs's own ``UTABase`` (exons in genome
order, CIGAR strings in transcript order, 0-based half-open coordinates). The script in an issue contains it too.

The gene is realistic in what matters: exons and introns on either strand, untranslated regions, a coding sequence
that starts with ATG and has one stop codon at its end, and repeats, because repeats are where one variant has several
names. The letters come from a random generator whose seed the fuzzer draws. The fuzzer draws all the choices.

The checks do not trust a name that hgvs returns. :func:`read` takes the text of a name apart, and :class:`Gene`
applies it to the genome or the transcript with plain string operations.
"""

from __future__ import annotations

import logging
import random
import re
import socket
from dataclasses import dataclass, field

from biofuzz import harness

logging.disable(logging.CRITICAL)  # hgvs warns about each variant outside of the transcript


def _refuse(*_args, **_kwargs):
    raise RuntimeError("a fuzzing run must not contact a server")


socket.create_connection = _refuse
socket.socket.connect = _refuse

CHROM = "NC_000001.11"  # chromosome 1 of GRCh38
STOPS = ("TAA", "TAG", "TGA")
CODE = {a + b + c: "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"[16 * i + 4 * j + k]
        for i, a in enumerate("TCAG") for j, b in enumerate("TCAG") for k, c in enumerate("TCAG")}

IMPORTS = [
    "import hgvs", "from hgvs.assemblymapper import AssemblyMapper", "from hgvs.dataproviders.interface import Interface",
    "from hgvs.dataproviders.models import *", "from hgvs.normalizer import Normalizer", "from hgvs.parsers import Parser",
    "from hgvs.variantmapper import VariantMapper",
]
PROVIDER = '''
class LocalData(Interface):
    """Transcripts and sequences in memory instead of the UTA database."""
    required_version, url = "1.1", "memory"

    def __init__(self, sequences, transcripts, assembly={"NC_000001.11": "1"}):
        self.sequences, self.transcripts, self.assembly = sequences, transcripts, assembly
        super().__init__()

    def data_version(self): return "1"
    def schema_version(self): return "1.1"
    def get_assembly_map(self, assembly_name): return self.assembly
    def get_seq(self, ac, start_i=None, end_i=None): return self.sequences[ac][start_i:end_i]
    def get_acs_for_protein_seq(self, seq): return ["MD5_unknown"]
    def get_pro_ac_for_tx_ac(self, tx_ac): return self.transcripts[tx_ac].get("protein")
    def get_similar_transcripts(self, tx_ac): return []
    def get_tx_for_gene(self, gene): return [self.get_tx_info(ac, ref, "splign") for ac, t in self.transcripts.items() for ref in t["exons"]]
    def get_tx_mapping_options(self, tx_ac): return [TranscriptMappingOption(tx_ac, ref, "splign") for ref in self.transcripts[tx_ac]["exons"]]

    def get_tx_info(self, tx_ac, alt_ac, alt_aln_method):
        return TranscriptInfo(tx_ac, alt_ac, alt_aln_method, *self.transcripts[tx_ac]["cds"], "GENE")

    def get_tx_identity_info(self, tx_ac):
        exons = next(iter(self.transcripts[tx_ac]["exons"].values()))
        return TranscriptIdentityInfo(tx_ac, tx_ac, "transcript", *self.transcripts[tx_ac]["cds"], [e[1] - e[0] for e in exons], "GENE")

    def get_tx_exons(self, tx_ac, alt_ac, alt_aln_method):  # in the order of the genome, as in UTA
        t = self.transcripts[tx_ac]
        exons = [TranscriptExon(tx_ac, alt_ac, alt_aln_method, t["strand"], i, *e) for i, e in enumerate(t["exons"][alt_ac])]
        return sorted(exons, key=lambda e: e.alt_start_i)

    def get_tx_for_region(self, alt_ac, alt_aln_method, start_i, end_i):  # the condition of the UTA query
        found = []
        for ac, t in self.transcripts.items():
            if alt_ac in t["exons"]:
                low, high = min(e[2] for e in t["exons"][alt_ac]), max(e[3] for e in t["exons"][alt_ac])
                if None not in (start_i, end_i) and low < start_i and end_i <= high:
                    found.append(TranscriptRegionAlignment(ac, alt_ac, t["strand"], alt_aln_method, low, high))
        return found
'''.strip("\n")


def provider():
    """The class LocalData. Call it after the imports of hgvs."""
    space: dict = {}
    exec("\n".join(IMPORTS[2:4]) + "\n" + PROVIDER, space)  # noqa: S102 - the text above
    return space["LocalData"]


def complement(seq: str) -> str:
    return seq[::-1].translate(str.maketrans("ACGTUNacgt", "TGCAANtgca"))


def translate(cds: str) -> str:
    """The amino acids up to the first stop codon (as "*"), or up to the last complete codon."""
    out = ""
    for i in range(0, len(cds) - 2, 3):
        out += CODE[cds[i: i + 3]]
        if out[-1] == "*":
            break
    return out


# ----------------------------------------------------------------------- names


@dataclass
class Name:
    """A variant name taken apart: ``NM_1.2:c.10+3_12del``."""

    ac: str
    type: str
    start: str
    end: str
    kind: str  # sub, del, ins, dup, inv, delins, =
    alt: str = ""
    ref: str = ""


_POSITION = r"[-*]?\d+(?:[+-]\d+)?"
_NAME = re.compile(rf"^([\w.]+):([gcnm])\.({_POSITION})(?:_({_POSITION}))?(?:([ACGTN])>([ACGTN])|del([ACGTN]*)(?:ins([ACGTN]+))?|(ins)([ACGTN]+)|(dup|inv)([ACGTN]*)|([ACGTN]*)=)$")


def read(text) -> Name:
    m = _NAME.match(str(text))
    harness.check(m, f"hgvs wrote a name that is not valid: {text}", check="readable name", got=str(text),
                  why="No other program can read the name.")
    ac, kind, start, end, ref, alt, deleted, replaced, ins, inserted, other, other_ref, same = m.groups()
    end = end or start
    if ref:
        return Name(ac, kind, start, end, "sub", alt, ref)
    if ins:
        return Name(ac, kind, start, end, "ins", inserted)
    if other:
        return Name(ac, kind, start, end, other, ref=other_ref)
    if same is not None:
        return Name(ac, kind, start, end, "=", ref=same)
    return Name(ac, kind, start, end, "delins" if replaced else "del", replaced or "", deleted)


def edited(seq: str, start: int, end: int, kind: str, alt: str) -> tuple[int, int, str]:
    """A variant on 1-based positions as (first, last, text): seq[first:last] is replaced with text."""
    old = seq[start - 1: end]
    if kind == "ins":
        return start, end - 1, alt
    return start - 1, end, {"del": "", "dup": old * 2, "inv": complement(old), "=": old}.get(kind, alt)


def spliced(seq: str, edit: tuple[int, int, str]) -> str:
    return seq[: edit[0]] + edit[2] + seq[edit[1]:]


# ----------------------------------------------------------------------- the gene


@dataclass
class Gene:
    ac: str
    strand: int
    genome: str
    seq: str  # of the transcript
    exons: list  # (tx_start_i, tx_end_i, genome start_i, genome end_i, cigar) in transcript order
    cds: tuple  # (start_i, end_i) or (None, None)
    places: list = field(default_factory=list)  # the genome position (1-based) of each transcript base, None in a gap

    @property
    def type(self) -> str:
        return "n" if self.cds[0] is None else "c"

    @property
    def protein(self) -> str:
        return translate(self.seq[self.cds[0]: self.cds[1]])

    def record(self) -> dict:
        return {"strand": self.strand, "cds": self.cds, "exons": {CHROM: self.exons}, "protein": "NP_000001.1" if self.cds[0] is not None else None}

    # ---- numbers of the positions, from the definitions of the nomenclature

    def number(self, n: int, kind: str) -> str:
        """The n. or c. number of transcript base n (1 is the first one; 0 and less are before it)."""
        if kind == "n":
            return str(n if n > 0 else n - 1)
        start, end = self.cds
        if n > end:
            return f"*{n - end}"
        return str(n - start if n > start else n - start - 1)

    def index(self, number: str, kind: str) -> int:
        """The transcript base of an n. or c. number without offset."""
        if number[0] == "*":
            return self.cds[1] + int(number[1:])
        x = int(number)
        if kind == "n":
            return x if x > 0 else x + 1
        return x + self.cds[0] + (x < 0)

    def bounds(self) -> list[tuple[int, int, int, int]]:
        """Exons as (first tx base, last tx base, genome position of the first one, of the last one), all 1-based."""
        out = []
        for a, b, low, high, _ in self.exons:
            out.append((a + 1, b, low + 1, high) if self.strand == 1 else (a + 1, b, high, low + 1))
        return out

    def named(self, g: int, kind: str) -> str:
        """The n. or c. number of a genome position. The middle base of an intron counts from the exon before it."""
        rows = self.bounds()
        s = self.strand
        for i, (first, last, g_first, g_last) in enumerate(rows):
            before = (g_first - g) * s  # bases before the start of this exon
            if before > 0:
                if i == 0:
                    return self.number(first - before, kind)
                after = (g - rows[i - 1][3]) * s
                if after <= before:
                    return f"{self.number(first - 1, kind)}+{after}"
                return f"{self.number(first, kind)}-{before}"
            if (g_last - g) * s >= 0:
                return self.number(self.places.index(g) + 1, kind)
        return self.number(rows[-1][1] + (g - rows[-1][3]) * s, kind)

    def place(self, token: str, kind: str) -> int:
        """The genome position of an n. or c. number with offset."""
        number, sign, offset = re.match(r"([-*]?\d+)(?:([+-])(\d+))?$", token).groups()
        n = self.index(number, kind)
        rows = self.bounds()
        if n < 1:
            g = rows[0][2] + (n - 1) * self.strand
        elif n > len(self.seq):
            g = rows[-1][3] + (n - len(self.seq)) * self.strand
        else:
            g = self.places[n - 1]
        return g + (int(sign + offset) * self.strand if sign else 0)

    def middle(self, g: int) -> bool:
        """Whether g is the middle base of an intron with an odd number of bases."""
        rows = self.bounds()
        return any((g - a[3]) * self.strand == (b[2] - g) * self.strand > 0 for a, b in zip(rows, rows[1:]))

    def on_genome(self, name, second: bool = False) -> tuple[int, int, str]:
        """Any variant of this gene as an edit of the genome."""
        v = name if isinstance(name, Name) else read(name)
        if v.type == "g":
            return edited(self.genome, int(v.start), int(v.end), v.kind, v.alt)
        a, b = self.place(v.start, v.type), self.place(v.end, v.type)
        if v.kind == "ins" and abs(a - b) > 1:  # between two exons: after the first one or before the second one
            a, b = (b - self.strand, b) if second else (a, a + self.strand)
        if self.strand == -1:
            a, b = b, a
        return edited(self.genome, a, b, v.kind, complement(v.alt) if self.strand == -1 else v.alt)

    def between_exons(self, name) -> bool:
        """An insertion between the last base of an exon and the first base of the next one, such as c.71_72insT."""
        v = name if isinstance(name, Name) else read(name)
        return v.type != "g" and v.kind == "ins" and abs(self.place(v.start, v.type) - self.place(v.end, v.type)) > 1

    def same(self, name, edit: tuple[int, int, str]) -> bool:
        """Whether a name describes the genome that this edit gives."""
        want = spliced(self.genome, edit)
        return any(spliced(self.genome, self.on_genome(name, second)) == want for second in (False, True))

    def on_transcript(self, name) -> tuple[int, int, str]:
        """An exonic n. or c. variant as an edit of the transcript."""
        v = name if isinstance(name, Name) else read(name)
        return edited(self.seq, self.index(v.start, v.type), self.index(v.end, v.type), v.kind, v.alt)


# ----------------------------------------------------------------------- random parts


def letters(gen: random.Random, n: int, repeats: float = 0.4) -> str:
    """DNA with repeats of one to four letters, as in real genes."""
    out = ""
    while len(out) < n:
        if gen.random() < repeats / 4:
            out += "".join(gen.choices("ACGT", k=gen.choice([1, 1, 2, 3, 4]))) * gen.randint(3, 8)
        else:
            out += gen.choice("ACGT")
    return out[:n]


def coding(gen: random.Random, codons: int) -> str:
    """ATG, codons without a stop, and a stop codon."""
    text = letters(gen, 3 * codons)
    body = [text[i: i + 3] for i in range(0, len(text), 3)]
    return "ATG" + "".join(c if c not in STOPS else gen.choice("ACG") + c[1:] for c in body) + gen.choice(STOPS)


def draw_gene(p, coding_only: bool = False, gaps: bool = False, introns: bool = True, ac: str = "") -> Gene:
    gen = random.Random(p.int(0, 65535))
    strand = p.pick([1, -1])
    is_coding = coding_only or p.pick([True, True, True, False])
    exon_count = p.int(1, 4) if introns else 1
    if is_coding:
        five, body, three = letters(gen, p.int(12, 40)), coding(gen, p.int(20, 70)), letters(gen, p.int(12, 40))
        seq, cds = five + body + three, (len(five), len(five) + len(body))
    else:
        seq, cds = letters(gen, p.int(80, 250)), (None, None)
    # Exons of at least 15 bases
    cuts = sorted(gen.sample(range(1, len(seq) // 15), min(exon_count - 1, len(seq) // 15 - 1)))
    cuts = [0] + [15 * c + gen.randint(0, 0 if exon_count > 3 else 5) for c in cuts] + [len(seq)]
    cuts = [c for i, c in enumerate(cuts) if i == 0 or c - cuts[i - 1] >= 8 or i == len(cuts) - 1]
    genome, exons, places = letters(gen, p.int(40, 70)), [], []
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        if i:
            genome += letters(gen, p.int(24, 61))
        piece, cigar, start = seq[a:b], f"{b - a}=", len(genome)
        if gaps and b - a >= 30 and p.pick([True, True, False]):
            piece, cigar, inside = _gap(p, gen, piece)
        else:
            inside = list(range(1, b - a + 1))
        places += [None if x is None else start + x for x in inside]
        genome += piece
        exons.append([a, b, start, len(genome), cigar])
    genome += letters(gen, p.int(40, 70))
    if strand == -1:
        n = len(genome)
        genome = complement(genome)
        exons = [[a, b, n - d, n - c, cigar] for a, b, c, d, cigar in exons]
        places = [None if x is None else n + 1 - x for x in places]
    gene = Gene(ac or ("NM_000001.1" if is_coding else "NR_000001.1"), strand, genome, seq, exons, cds, places)
    harness.feature("gene", strand, len(exons), is_coding)
    return gene


def isoform(p, gene: Gene, ac: str) -> Gene:
    """Another transcript of a gene without alignment gaps: some inner exons are missing, or an end is shorter."""
    start, end = gene.cds if gene.cds[0] is not None else (1, len(gene.seq) - 1)
    parts = []
    for i, (a, b, low, high, _) in enumerate(gene.exons):
        needed = i in (0, len(gene.exons) - 1) or a <= start < b or a < end <= b
        if not needed and p.bool():
            continue
        front = p.int(0, max(min(start - a, b - a - 9), 0)) if i == 0 else 0
        back = p.int(0, max(min(b - end, b - a - front - 9), 0)) if i == len(gene.exons) - 1 else 0
        if gene.strand == 1:
            low, high = low + front, high - back
        else:
            low, high = low + back, high - front
        parts.append((a + front, b - back, low, high))
    seq, exons, places, cds = "", [], [], [None, None]
    for a, b, low, high in parts:
        if gene.cds[0] is not None and a <= start < b:
            cds[0] = len(seq) + start - a
        if gene.cds[0] is not None and a < end <= b:
            cds[1] = len(seq) + end - a
        exons.append([len(seq), len(seq) + b - a, low, high, f"{b - a}="])
        seq += gene.seq[a:b]
        places += gene.places[a:b]
    return Gene(ac, gene.strand, gene.genome, seq, exons, tuple(cds), places)


def _gap(p, gen, piece):
    """The genome of an exon that differs from the transcript by a few bases, its CIGAR string and the place of each base."""
    at, size, kind = p.int(10, len(piece) - 14), p.int(1, 4), p.pick(["I", "D", "X"])
    n = len(piece)
    if kind == "I":  # bases that only the genome has
        extra = letters(gen, size)
        return piece[:at] + extra + piece[at:], f"{at}={size}I{n - at}=", [*range(1, at + 1), *range(at + size + 1, n + size + 1)]
    if kind == "D":  # bases that only the transcript has
        return piece[:at] + piece[at + size:], f"{at}={size}D{n - at - size}=", [*range(1, at + 1), *[None] * size, *range(at + 1, n - size + 1)]
    other = gen.choice([x for x in "ACGT" if x != piece[at]])
    return piece[:at] + other + piece[at + 1:], f"{at}=1X{n - at - 1}=", list(range(1, n + 1))


def setup(LocalData, genes, assembly=None, sequences=None):
    """The data provider for genes on one genome. Its construction goes into the script."""
    genes = genes if isinstance(genes, list) else [genes]
    seqs = {CHROM: genes[0].genome, **{g.ac: g.seq for g in genes}, **{"NP_000001.1": g.protein for g in genes[:1] if g.cds[0] is not None}, **(sequences or {})}
    records = {g.ac: g.record() for g in genes}
    harness.code(PROVIDER, "", "", f"data = LocalData({seqs!r}, {records!r})", "parse = Parser().parse", imports=IMPORTS)
    for g in genes:
        harness.note("gene", f"{g.ac} on the {'forward' if g.strand == 1 else 'reverse'} strand, {len(g.exons)} exons, {len(g.seq)} bases, coding sequence {g.cds}")
    return LocalData(seqs, records)


def draw_edit(p, seq: str, start: int, longest: int = 12, kinds=("sub", "del", "ins", "dup", "delins", "inv", "=")) -> tuple[int, int, str, str]:
    """(first, last, kind, text) of a variant near position start (1-based) of seq, with ordinary sizes."""
    kind = p.pick(kinds)
    size = 1 if kind == "sub" else p.int(1, longest)
    if kind == "inv":
        size = max(size, 2)
    if kind == "ins":
        size = 2
    start = min(max(start, 1), len(seq) - size + 1)
    end, alt = start + size - 1, ""
    old = seq[start - 1: end]
    if kind == "sub":
        alt = p.pick([x for x in "ACGT" if x != old])
    elif kind in ("ins", "delins"):
        gen = random.Random(p.int(0, 4095))
        n = p.int(1, longest)
        style = p.pick(["random", "copy", "repeat"]) if kind == "ins" else p.pick(["random", "similar"])
        if style == "copy":  # the letters next to it: a duplication in other words
            alt = seq[max(start - n, 0): start] or "A"
        elif style == "repeat":
            alt = seq[start - 1] * n
        elif style == "similar":  # shares letters with the replaced sequence
            cut = gen.randint(0, len(old))
            alt = old[:cut] + letters(gen, gen.randint(1, 4)) + old[cut + gen.randint(0, 3):]
        else:
            alt = letters(gen, n)
        if alt == old:
            alt = complement(alt)[:1] + alt
        if kind == "delins" and len(alt) == 1 and size == 1:
            alt += "A"
    harness.feature("edit", kind)
    return start, end, kind, alt


def write(ac: str, type_: str, start, end, kind: str, alt: str, ref: str = "") -> str:
    """The text of a variant name."""
    where = f"{start}" if start == end else f"{start}_{end}"
    what = {"sub": f"{ref}>{alt}", "delins": f"delins{alt}", "ins": f"ins{alt}"}.get(kind, kind)
    return f"{ac}:{type_}.{where}{what}"


# ----------------------------------------------------------------------- the most 3' or 5' name


def smallest(seq: str, edit: tuple[int, int, str], direction: int = 3, low: int = 0, high: int | None = None) -> tuple[int, int, str]:
    """The shortest edit with the same result, moved as far as possible to one side between low and high."""
    start, end, alt = edit
    high = len(seq) if high is None else high
    old = seq[start:end]

    def prefix(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n

    for side in (("left", "right") if direction == 3 else ("right", "left")):
        if side == "left":
            n = prefix(old, alt)
            start, old, alt = start + n, old[n:], alt[n:]
        else:
            n = prefix(old[::-1], alt[::-1])
            end, old, alt = end - n, old[: len(old) - n], alt[: len(alt) - n]
    if bool(old) == bool(alt):
        return start, end, alt
    piece = old or alt
    while direction == 3 and end < high and seq[end] == piece[0]:
        piece = piece[1:] + piece[0]
        start, end = start + 1, end + 1
    while direction == 5 and start > low and seq[start - 1] == piece[-1]:
        piece = piece[-1] + piece[:-1]
        start, end = start - 1, end - 1
    return start, end, piece if alt else ""


def described(seq: str, edit: tuple[int, int, str], direction: int = 3) -> tuple[int, int, str, str]:
    """(start, end, kind, text) of the recommended name of a smallest edit."""
    start, end, alt = edit
    old = seq[start:end]
    if not old and not alt:
        return start, start, "=", ""
    if not old:
        if direction == 3 and seq[max(start - len(alt), 0): start] == alt:
            return start - len(alt) + 1, start, "dup", ""
        if direction == 5 and seq[start: start + len(alt)] == alt:
            return start + 1, start + len(alt), "dup", ""
        return start, start + 1, "ins", alt
    if not alt:
        return start + 1, end, "del", ""
    if len(old) == len(alt) == 1:
        return start + 1, end, "sub", alt
    if alt == complement(old):
        return start + 1, end, "inv", ""
    return start + 1, end, "delins", alt
