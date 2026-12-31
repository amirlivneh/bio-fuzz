"""Variant files, and runs of bcftools, that the bcftools harnesses share.

A harness draws a small genome and a file of variants (VCF) as Python objects, so it knows every value. It runs bcftools on the
file, reads the output with the small reader below, and compares it with its own calculation. Every run has an empty folder.
"""

import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from biofuzz import harness

# The coverage replay sets BIOFUZZ_PROGRAMS to the folder of the program that records its lines (biofuzz/programs.py).
_BIN = str(Path(sys.executable).parent)
PATH = os.pathsep.join(filter(None, [os.environ.get("BIOFUZZ_PROGRAMS", ""), _BIN, os.environ.get("PATH", "")]))
WORK = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
NUMBERS = {"Integer": int, "Float": float}


def _environment() -> dict[str, str]:
    """bcftools finds its plugins in the folder ``bcftools-plugins`` next to the program that runs."""
    program = shutil.which("bcftools", path=PATH)
    env = {**os.environ, "PATH": PATH}
    if program:
        env["BCFTOOLS_PLUGINS"] = str(Path(program).parent / "bcftools-plugins")
    return env


ENV = _environment()


def installed() -> bool:
    return shutil.which("bcftools", path=PATH) is not None


def reverse_complement(dna: str) -> str:
    return dna.translate(_COMPLEMENT)[::-1]


# ---------------------------------------------------------------- the file


@dataclass
class Record:
    chrom: str
    pos: int  # from 1
    id: str
    ref: str
    alts: list[str]
    qual: str = "."
    filter: str = "PASS"
    info: dict[str, str] = field(default_factory=dict)  # a flag has the value ""
    samples: list[dict[str, str]] = field(default_factory=list)  # the values of one sample, GT first

    @property
    def alleles(self) -> list[str]:
        return [self.ref, *self.alts]

    @property
    def end(self) -> int:
        return self.pos + len(self.ref) - 1

    def text(self) -> str:
        info = ";".join(k if v == "" else f"{k}={v}" for k, v in self.info.items()) or "."
        row = [self.chrom, str(self.pos), self.id, self.ref, ",".join(self.alts) or ".", self.qual, self.filter, info]
        if self.samples:
            keys = list(self.samples[0])
            row += [":".join(keys)] + [":".join(s[k] for k in keys) for s in self.samples]
        return "\t".join(row)


@dataclass
class Variants:
    contigs: dict[str, int]
    samples: list[str]
    records: list[Record]
    # tag: (Number, Type)
    info: dict[str, tuple[str, str]] = field(default_factory=dict)
    format: dict[str, tuple[str, str]] = field(default_factory=dict)
    filters: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = ["##fileformat=VCFv4.2", '##FILTER=<ID=PASS,Description="All filters passed">']
        lines += [f'##FILTER=<ID={x},Description="{x}">' for x in self.filters]
        lines += [f"##contig=<ID={name},length={n}>" for name, n in self.contigs.items()]
        for kind, tags in (("INFO", self.info), ("FORMAT", self.format)):
            lines += [f'##{kind}=<ID={tag},Number={n},Type={t},Description="{tag}">' for tag, (n, t) in tags.items()]
        lines.append("\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", *(["FORMAT", *self.samples] if self.samples else [])]))
        return "\n".join([*lines, *(r.text() for r in self.records)]) + "\n"


def read(text: str) -> Variants:
    out = Variants({}, [], [])
    for line in text.splitlines():
        if line.startswith("##"):
            if m := re.match(r"##(INFO|FORMAT)=<ID=([^,]+),Number=([^,]+),Type=([^,]+)", line):
                getattr(out, m[1].lower())[m[2]] = (m[3], m[4])
            elif m := re.match(r"##contig=<ID=([^,>]+)(?:,length=(\d+))?", line):
                out.contigs[m[1]] = int(m[2] or 0)
        elif line.startswith("#"):
            out.samples = line.split("\t")[9:]
        elif line:
            out.records.append(read_record(line))
    return out


def read_record(line: str) -> Record:
    chrom, pos, name, ref, alt, qual, flt, info, *rest = line.split("\t")
    pairs = {} if info == "." else dict((x.split("=", 1) + [""])[:2] for x in info.split(";"))
    keys = rest[0].split(":") if rest else []
    samples = [dict(zip(keys, [*s.split(":"), *["."] * len(keys)])) for s in rest[1:]]
    return Record(chrom, int(pos), name, ref, [] if alt == "." else alt.split(","), qual, flt, pairs, samples)


# ---------------------------------------------------------------- genotypes


def genotype(text: str) -> list[int | None]:
    return [None if a == "." else int(a) for a in re.split(r"[/|]", text)]


def number(text: str) -> float | None:
    return None if text == "." else float(text)


def vector(text: str) -> list[float | None]:
    return [number(x) for x in text.split(",")]


def pairs(alleles: int) -> list[tuple[int, int]]:
    """The genotypes of a diploid sample in the order of PL, GL and GP."""
    return [(a, b) for b in range(alleles) for a in range(b + 1)]


def close(a, b, digits: float = 1e-4) -> bool:
    """Whether two numbers, or lists of numbers, agree. bcftools keeps numbers in 32 bits and prints 6 digits."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, digits) for x, y in zip(a, b))
    if a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(a - b) <= digits * max(1e-3, abs(a), abs(b))


# ---------------------------------------------------------------- a drawn genome with variants


def genome(rng, size: int, names=("chr1",)) -> dict[str, str]:
    """Random DNA with some short repeats, where the place of an insertion or a deletion is ambiguous."""
    out = {}
    for name in names:
        text = ""
        while len(text) < size:
            if rng.random() < 0.12:
                text += "".join(rng.choice("ACGT") for _ in range(rng.choice([1, 1, 2, 3]))) * rng.randint(3, 7)
            else:
                text += "".join(rng.choice("ACGT") for _ in range(rng.randint(4, 16)))
        out[name] = text[:size]
    return out


def other_base(rng, base: str) -> str:
    return rng.choice([b for b in "ACGT" if b != base])


def allele(rng, seq: str, pos: int, kind: str, longest: int = 6) -> tuple[str, str]:
    """REF and ALT of a variant at ``pos`` (from 1) of the sequence. An insertion or deletion has the base before it."""
    at = pos - 1
    n = rng.randint(1, longest)
    if kind == "snp":
        return seq[at], other_base(rng, seq[at])
    if kind == "mnp":
        ref = seq[at:at + rng.randint(2, 4)]
        return ref, "".join(other_base(rng, b) if i in (0, len(ref) - 1) or rng.random() < 0.5 else b for i, b in enumerate(ref))
    if kind == "del":
        return seq[at:at + 1 + n], seq[at]
    if kind == "ins":
        # half of them repeat the bases that follow, as real insertions often do
        new = seq[at + 1:at + 1 + n] if rng.random() < 0.5 and at + n < len(seq) else "".join(rng.choice("ACGT") for _ in range(n))
        return seq[at], seq[at] + new
    ref = seq[at:at + rng.randint(2, 5)]  # complex: other letters and another length
    while True:
        alt = "".join(rng.choice("ACGT") for _ in range(rng.randint(1, 5)))
        if len(alt) != len(ref) and alt[0] != ref[0] and alt[-1] != ref[-1]:
            return ref, alt


def alleles(rng, seq: str, pos: int, kinds, count: int) -> tuple[str, list[str]]:
    """REF and up to ``count`` different ALT alleles that share it, as in a file with several alleles in one line."""
    made = [allele(rng, seq, pos, rng.choice(kinds)) for _ in range(count)]
    ref = max((r for r, _ in made), key=len)
    alts = []
    for r, a in made:
        full = a + ref[len(r):]
        if full != ref and full not in alts:
            alts.append(full)
    return ref, alts


def draw_sites(p: harness.Params, rng, seqs: dict[str, str], kinds, count: int, most_alts: int, gap: tuple[int, int] = (1, 12),
               first: int = 3) -> list[Record]:
    """Records in order that do not overlap: at least ``gap[0]`` untouched bases lie between two of them."""
    out = []
    for name, seq in seqs.items():
        pos = rng.randint(first, first + 12)
        while pos < len(seq) - 12 and len(out) < count:
            ref, alts = alleles(rng, seq, pos, kinds, rng.randint(1, most_alts))
            if alts:
                out.append(Record(name, pos, f"v{len(out) + 1}", ref, alts))
            pos += len(ref) + rng.randint(*gap)
    return out


def add_genotypes(rng, records: list[Record], samples: int, missing: float = 0.0, phased: float = 0.0, half_missing: float = 0.0,
                  haploid: float = 0.0) -> None:
    for r in records:
        common = rng.random()
        r.samples = []
        for _ in range(samples):
            pick = lambda: rng.randint(1, len(r.alts)) if r.alts and rng.random() < common else 0  # noqa: E731
            calls = [str(pick()) for _ in range(1 if rng.random() < haploid else 2)]
            if rng.random() < missing:
                calls = ["."] * len(calls)
            elif len(calls) == 2 and rng.random() < half_missing:
                calls[rng.randint(0, 1)] = "."
            r.samples.append({"GT": ("|" if rng.random() < phased else "/").join(calls)})


# FORMAT tags that callers write: (Number, Type)
FORMAT = {"GT": ("1", "String"), "DP": ("1", "Integer"), "GQ": ("1", "Integer"), "AD": ("R", "Integer"), "PL": ("G", "Integer"),
          "VF": ("A", "Float"), "FT": ("1", "String")}
INFO = {"DP": ("1", "Integer"), "MQ": ("1", "Float"), "AF": ("A", "Float"), "DB": ("0", "Flag"), "ADT": ("R", "Integer"), "SVT": ("1", "String"),
        "NS": ("1", "Integer"), "CLASS": (".", "String")}
WORDS = ["low", "mid", "high", "exon", "intron", "x1", "A-b"]


def value(rng, number: str, kind: str, alts: int, ploidy: int = 2, missing: float = 0.0) -> str:
    """A value of a tag as text. Numbers fit in the six digits that bcftools prints."""
    n = {"1": 1, "A": alts, "R": alts + 1, "G": len(pairs(alts + 1)) if ploidy == 2 else alts + 1, ".": rng.randint(1, 3)}[number]
    if n == 0 or rng.random() < missing:
        return "."
    if kind == "Integer":
        items = [str(rng.choice([0, rng.randint(0, 9), rng.randint(0, 60), rng.randint(0, 250)])) for _ in range(n)]
        if number == "G":
            items[rng.randrange(n)] = "0"
    elif kind == "Float":
        items = [f"{rng.choice([0, 1, rng.randint(0, 1000) / 1000, rng.randint(0, 1000) / 1000]):g}" for _ in range(n)]
    else:
        items = [rng.choice(WORDS) for _ in range(n)]
    return ",".join(items)


def add_info(rng, v: Variants, tags, missing: float = 0.0) -> None:
    for tag in tags:
        count, kind = v.info[tag] = INFO[tag]
        for r in v.records:
            if kind == "Flag":
                if rng.random() < 0.5:
                    r.info[tag] = ""
            elif rng.random() < missing:
                continue
            elif tag == "AF":  # the frequencies of the ALT alleles, which cannot sum to more than 1
                cuts = sorted(rng.choice([0, 1000, rng.randint(0, 1000)]) for _ in r.alts)
                r.info[tag] = ",".join(f"{(b - a) / 1000:g}" for a, b in zip([0, *cuts], cuts))
            else:
                r.info[tag] = value(rng, count, kind, len(r.alts))


def add_format(rng, v: Variants, tags, missing: float = 0.0) -> None:
    for tag in tags:
        count, kind = v.format[tag] = FORMAT[tag]
        for r in v.records:
            for s in r.samples:
                s[tag] = value(rng, count, kind, len(r.alts), len(genotype(s["GT"])), missing)


def apply(seq: str, changes: list[tuple[int, str, str]]) -> str:
    """The sequence after the changes (position from 1, REF, ALT), which must not overlap.

    The equal letters at the start of REF and ALT do not count: an insertion can follow a base that another line changes.
    """
    out, at, bare = [], 0, []
    for pos, ref, alt in changes:
        if seq[pos - 1:pos - 1 + len(ref)].upper() != ref.upper():
            return f"impossible change at {pos}: {ref}>{alt}"
        same = len(os.path.commonprefix([ref.upper(), alt.upper()]))
        bare.append((pos + same, len(ref) - same, ref[same:], alt[same:]))
    for pos, _, ref, alt in sorted(bare):
        if pos - 1 < at:
            return f"overlapping change at {pos}: {ref}>{alt}"
        out += [seq[at:pos - 1], alt]
        at = pos - 1 + len(ref)
    return "".join([*out, seq[at:]])


def haplotypes(seq: str, records: list[Record], sample: int) -> list[str]:
    """The DNA of each chromosome copy of a sample. A missing allele and ``*`` leave the reference as it is."""
    copies = max((len(genotype(r.samples[sample]["GT"])) for r in records), default=0)
    out = []
    for k in range(copies):
        changes = []
        for r in records:
            calls = genotype(r.samples[sample]["GT"])
            if k < len(calls) and calls[k] and r.alleles[calls[k]] != "*":
                changes.append((r.pos, r.ref, r.alleles[calls[k]]))
        out.append(apply(seq, changes))
    return out


# ---------------------------------------------------------------- running bcftools


class Folder:
    """An empty folder, the files of one test and the commands that ran in it. ``script`` turns them into a standalone script."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory(dir=WORK, ignore_cleanup_errors=True)
        self.steps: list[str] = []

    def __enter__(self):
        self.path = Path(self.tmp.name)
        return self

    def __exit__(self, *exc):
        self.tmp.cleanup()

    def write(self, name: str, text: str) -> str:
        (self.path / name).write_text(text)
        self.steps.append(f"open({name!r}, 'w').write({text!r})")
        return name

    def fasta(self, name: str, seqs: dict[str, str]) -> str:
        return self.write(name, "".join(f">{k}\n{s}\n" for k, s in seqs.items()))

    def indexed(self, name: str, v: Variants | str, kind: str = "z") -> str | None:
        """The file, compressed (``z``: VCF, ``b``: BCF) and with an index."""
        self.write("plain.vcf", v if isinstance(v, str) else v.text())
        return name if self.run("view", "--no-version", "-O", kind, "-W", "-o", name, "plain.vcf") is not None else None

    def table(self, name: str, rows, bed: bool) -> str:
        """A compressed table with an index: chromosome, start and end (from 0 and half open in a BED file), then values."""
        self.write(name.removesuffix(".gz"), "".join("\t".join(map(str, r)) + "\n" for r in rows))
        for command in (["bgzip", "-f", name.removesuffix(".gz")], ["tabix", *(["-p", "bed"] if bed else ["-s1", "-b2", "-e3"]), name]):
            subprocess.run(command, cwd=self.path, env=ENV, check=True, timeout=60)
            self.steps.append(f"subprocess.run({command!r}, check=True)")
        return name

    def run(self, *command, refusal=(), dies: bool = False) -> str | None:
        """The output of ``bcftools COMMAND``. None when bcftools refuses with one of the messages in ``refusal`` (all of them for ``None``).
        With ``dies``, a crash counts as a refusal: the caller reports it together with the other effects of the same bug.

        Every test asks for something that the manual describes, so any other failure is a finding.
        """
        command = ["bcftools", *map(str, command)]
        done = subprocess.run(command, cwd=self.path, env=ENV, capture_output=True, text=True, errors="replace", timeout=60)
        self.steps.append(f"done = subprocess.run({command!r}, capture_output=True, text=True)")
        self.stderr, self.returncode = done.stderr, done.returncode
        harness.feature("exit", command[1], done.returncode)
        if done.returncode == 0:
            return done.stdout
        if (done.returncode > 0 or dies) and (refusal is None or any(x in done.stderr for x in refusal)):
            return None
        self.script("value = done.returncode", "print(value, done.stderr)")
        what = "dies" if done.returncode < 0 else "stops"
        last = (done.stderr.strip().splitlines() or [""])[-1]
        harness.check(False, f"bcftools {command[1]} {what}", check=f"{command[1]} {what}: {harness.message_class(Exception(re.split(' *[^ ]*(?:chr|in[.]|out[.])', last)[0]))}",
                      expected=0, got=done.returncode, why="The file is valid and the options are documented, but bcftools gives no result.")

    def script(self, *lines: str) -> None:
        harness.code(*self.steps, *lines, imports=["import subprocess"])

    def check(self, ok, summary: str, *, check: str, expected, got, why: str, show: str = "") -> None:
        """``harness.check`` with a script. ``show`` is a Python expression that computes ``got`` from ``done``, the last command."""
        if not ok:
            self.script(f"value = {show or 'done.stdout'}", "print(value)")
        harness.check(ok, summary, check=check, expected=expected, got=got, why=why)


ROWS = "[line.split('\\t') for line in done.stdout.splitlines() if not line.startswith('#')]"


GENOTYPES = "[[f[0], int(f[1]), f[3], f[4], [s.split(':')[0] for s in f[9:]]] for f in " + ROWS + "]"
DNA = '''def dna(lines, name, text, sample):
    """The DNA of both chromosome copies of a sample: the alleles of each line replace REF, from the end to the start."""
    copies = [text, text]
    for f in reversed([f for f in lines if f[0] == name]):
        for k, allele in enumerate(f[9 + sample].split(":")[0].replace("/", "|").split("|")):
            alt = f[3] if allele == "." else [f[3], *f[4].split(",")][int(allele)]
            if alt not in (f[3], "*"):
                copies[k] = copies[k][:int(f[1]) - 1] + alt + copies[k][int(f[1]) - 1 + len(f[3]):]
    return copies
'''


def rows(text: str) -> list[list[str]]:
    return [line.split("\t") for line in text.splitlines() if line and not line.startswith("#")]


def start(data: bytes):
    """The settings and the random numbers of one input."""
    p = harness.Params(data)
    return p, random.Random(p.int(0, 2**32 - 1))
