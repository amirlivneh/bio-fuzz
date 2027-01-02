"""Samples, PharmCAT runs and an independent gene caller that the PharmCAT harnesses share.

A sample is drawn from PharmCAT's own allele definitions: two gene copies, each a named allele or a few single variants, written as the
VCF lines that PharmCAT asks for. Positions can be missing, and the genotypes can be phased, unphased or in phase sets.
``diplotypes`` calls the gene again in Python, by the rules in PharmCAT's documentation (Named Allele Matcher 101).

One Java process (Server.java) runs all samples, because starting PharmCAT takes seconds.
"""

import atexit
import functools
import json
import os
import random
import select
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path

from biofuzz import harness

# install.py puts the programs next to this Python. The coverage replay names the folder of a second copy (biofuzz/programs.py).
HOME = Path(os.environ.get("BIOFUZZ_PROGRAMS") or Path(sys.prefix) / "pharmcat")
WORK = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None
DATA = "org/pharmgkb/pharmcat/"
WAIT = 90  # seconds for one answer; a usual run takes less than one second
LOWEST_FUNCTION = ("DPYD", "RYR1")
AS_REFERENCE = {"CACNA1S", "DPYD", "G6PD", "NUDT15", "RYR1", "TPMT"}  # the documentation lists them under "Undocumented Variations"
CODES = {"R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT"}


def installed() -> bool:
    return (HOME / "pharmcat.jar").is_file() and shutil.which("java") is not None


@functools.cache
def _jar() -> zipfile.ZipFile:
    return zipfile.ZipFile(HOME / "pharmcat.jar")


@functools.cache
def data(name: str):
    """A JSON file of PharmCAT's data, such as ``phenotype/CYP2C9.json``."""
    return json.loads(_jar().read(DATA + name))


@functools.cache
def files(folder: str, ending: str) -> list[str]:
    return sorted(n.rsplit("/", 1)[1] for n in _jar().namelist() if n.startswith(DATA + folder) and n.endswith(ending))


# ---------------------------------------------------------------- allele definitions


@dataclass(frozen=True)
class Locus:
    chrom: str
    pos: int
    ref: str
    alts: tuple
    rsid: str | None


@dataclass
class Gene:
    name: str
    loci: list[Locus]
    alleles: dict[str, list]  # name: for each locus the set of its bases, or None where the definition is empty
    reference: str
    required: set[int]

    def bases(self, allele: str, i: int) -> frozenset:
        """The bases of a named allele at a locus. An empty cell of the definition means the reference."""
        given = self.alleles[allele][i]
        return given if given is not None else frozenset([self.loci[i].ref])


def _options(cell: str) -> frozenset:
    if len(cell) == 1:
        return frozenset(CODES.get(cell, cell))
    return frozenset(cell.split(" or "))


@functools.cache
def gene(name: str) -> Gene:
    d = data(f"definition/alleles/{name}_translation.json")
    exempt = data("definition/alleles/exemptions.json").get(name, {})
    loci = [Locus(v["chromosome"], v["position"], v["ref"], tuple(v["alts"]), v["rsid"]) for v in d["variants"]]
    alleles = {a["name"]: [None if c is None else _options(c) for c in a["alleles"]] for a in d["namedAlleles"]}
    return Gene(name, loci, alleles, next(a["name"] for a in d["namedAlleles"] if a["reference"]), set(exempt.get("requiredPositions") or []))


@functools.cache
def named_genes() -> frozenset:
    """Every gene with an allele definition file, CYP2D6 included."""
    return frozenset(n.removesuffix("_translation.json") for n in files("definition/alleles/", "_translation.json"))


@functools.cache
def genes() -> list[str]:
    """The genes that PharmCAT calls from a VCF file. CYP2D6 needs a research mode, so it is not among them."""
    return [n.removesuffix("_translation.json") for n in files("definition/alleles/", "_translation.json") if not n.startswith("CYP2D6")]


# ---------------------------------------------------------------- samples


@dataclass(frozen=True)
class Site:
    """One line of the VCF file. ``a`` and ``b`` are the bases of the two gene copies; ``b`` is None when there is one copy."""

    gene: str
    locus: Locus
    alts: tuple  # as written in the file
    a: str
    b: str | None
    phased: bool = False
    phase_set: int | None = None

    @property
    def het(self) -> bool:
        return self.b is not None and self.a != self.b

    @property
    def genotype(self) -> str:
        names = [self.locus.ref, *self.alts]
        parts = [str(names.index(x)) for x in (self.a, self.b) if x is not None]
        return ("|" if self.phased else "/").join(parts)


HEADER = """##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set">
##contig=<ID=chr1,assembly=GRCh38.p13,species="Homo sapiens">
"""


def vcf(*samples: list[Site], names: list[str] | None = None) -> str:
    """The VCF text of samples that have the same positions in the same order."""
    names = names or [f"S{k + 1}" for k in range(len(samples))]
    out = [HEADER + "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *names])]
    sets = any(s.phase_set is not None for sample in samples for s in sample)
    for row in zip(*samples):
        site = row[0]
        cells = [s.genotype + (f":{'.' if s.phase_set is None else s.phase_set}" if sets else "") for s in row]
        out.append("\t".join([site.locus.chrom, str(site.locus.pos), site.locus.rsid or ".", site.locus.ref, ",".join(site.alts) or ".", ".", "PASS", ".",
                              "GT:PS" if sets else "GT", *cells]))
    return "\n".join(out) + "\n"


def _copy(p, rng, g: Gene, kind: str) -> tuple[list[str], str]:
    """The bases of one gene copy, and what it was made from."""
    names = list(g.alleles)
    if kind == "variants":
        bases = [x.ref for x in g.loci]
        for i in rng.sample(range(len(bases)), min(len(bases), rng.choice([0, 1, 1, 2, 3]))):
            bases[i] = rng.choice(g.loci[i].alts)
        return bases, "single variants"
    name = names[p.int(0, len(names) - 1)]
    bases = [rng.choice(sorted(g.bases(name, i))) for i in range(len(g.loci))]
    if kind == "allele and a variant":
        i = rng.randrange(len(bases))
        bases[i] = rng.choice(g.loci[i].alts)
    return bases, name + (" and a variant" if kind == "allele and a variant" else "")


MISSING = ["none", "a few", "half", "without variant"]
PHASING = ["unphased", "phased", "phase sets", "mixed"]
UNPHASED_LIMIT = 7  # heterozygous places whose phase is open: the number of possible copies doubles with each


def draw_gene(p: harness.Params, name: str, phasing: str | None = None, missing: list[str] = MISSING, copies: int = 2) -> list[Site]:
    g = gene(name)
    rng = random.Random(p.int(0, 2**32 - 1))
    kind = p.pick(["alleles", "alleles", "allele and a variant", "variants"])
    (one, from_one), (two, from_two) = _copy(p, rng, g, kind), _copy(p, rng, g, kind)
    if p.int(0, 5) == 5:
        two, from_two = one, from_one
    lost = harness.setting(f"missing positions of {name}", p.pick(missing), "none")
    share = {"none": 0, "a few": 0.08, "half": 0.5, "without variant": 0}[lost]
    keep = [rng.random() >= share or x.pos in g.required for x in g.loci]
    if lost == "without variant":  # a position without data where one of the copies has a variant
        changed = [i for i, x in enumerate(g.loci) if (one[i] != x.ref or two[i] != x.ref) and x.pos not in g.required]
        for i in rng.sample(changed, min(len(changed), rng.choice([1, 1, 2]))):
            keep[i] = False
    if not any(keep):
        keep[0] = True
    phasing = phasing or harness.setting(f"phasing of {name}", p.pick(PHASING), "unphased")
    if copies == 1:
        phasing = "unphased"
    short = p.pick([False, True])  # list only the ALT alleles that the sample has
    blocks = rng.randint(1, 3)
    sites, unknown, turn = [], 0, {}
    for i, x in enumerate(g.loci):
        if not keep[i]:
            continue
        a, b = one[i], (two[i] if copies == 2 else None)
        used = {a, b} - {x.ref, None}
        alts = tuple(sorted(used)) if short else tuple(rng.sample(x.alts, len(x.alts)))
        phased, phase_set = phasing == "phased", None
        if phasing == "phase sets":
            phased, phase_set = True, (i * blocks // len(g.loci)) + 1
        elif phasing == "mixed":
            phased = rng.random() < 0.6
        if a != b and copies == 2 and not phased:
            unknown += 1
            phased = unknown > UNPHASED_LIMIT
        block = i if not phased else phase_set
        if copies == 2 and turn.setdefault(block, rng.random() < 0.5 and (not phased or phase_set is not None)):
            a, b = b, a  # a caller of variants does not know which copy comes first
        sites.append(Site(name, x, alts, a, b, phased, phase_set))
    harness.note(f"{name} drawn from", f"{from_one} / {from_two}" if copies == 2 else from_one)
    harness.feature("drawn", name, kind, lost, phasing)
    return sites


# ---------------------------------------------------------------- the independent caller


def reference_filled(sites: list[Site]) -> list[Site]:
    """The sample with every variant that no allele of the gene defines replaced by the reference."""
    return [replace(s, a=s.a if s.a in s.locus.alts else s.locus.ref, b=s.b if s.b is None or s.b in s.locus.alts else s.locus.ref) for s in sites]


def blocks_of(sites: list[Site]) -> list[list[Site]]:
    """Groups of places whose order of the two copies is known. Two groups can belong together in both ways."""
    groups: dict = {}
    for k, s in enumerate(sites):
        groups.setdefault(("set", s.phase_set) if s.phased else ("place", k) if s.het else ("set", None), []).append(s)
    return list(groups.values())


def callable_alleles(g: Gene, sites: list[Site]) -> dict[str, dict[int, tuple]]:
    """For each named allele that still has a defined position: at each position its bases, and whether the definition names them."""
    index = {x.pos: i for i, x in enumerate(g.loci)}
    have = [index[s.locus.pos] for s in sites]
    out = {}
    for name, cells in g.alleles.items():
        if any(cells[i] is not None for i in have):
            out[name] = {g.loci[i].pos: (g.bases(name, i), cells[i] is not None) for i in have}
    return out


def diplotypes(sites: list[Site], per_sample: bool = False) -> dict[tuple, int]:
    """Every pair of named alleles that explains the sample exactly, with its score. One name when there is one gene copy.

    A wobble (an allele with two possible bases) only counts "if the sample has a non-reference allele there". The default reads that for
    the gene copy of the allele, ``per_sample`` for the whole sample. PharmCAT is between the two, so a check accepts what is between them.
    """
    g = gene(sites[0].gene)
    alleles = callable_alleles(g, sites)

    def value(cells, site, base):
        """The score of a base, or None when the allele has another base."""
        options, given = cells[site.locus.pos]
        if base not in options:
            return None
        variant = base != site.locus.ref or (per_sample and (site.a != site.locus.ref or site.b not in (None, site.locus.ref)))
        wobble = len(options) > 1 and max(map(len, options)) == 1  # a choice between repeats of the reference is no wobble
        return int(given and (variant or not wobble))

    if sites[0].b is None:
        out = {}
        for name, cells in alleles.items():
            scores = [value(cells, s, s.a) for s in sites]
            if None not in scores:
                out[(name,)] = sum(scores)
        return out
    groups = blocks_of(sites)
    # for each allele and group, the score on the first and on the second copy as written
    table = {}
    for name, cells in alleles.items():
        rows = []
        for group in groups:
            sides = []
            for side in ("a", "b"):
                scores = [value(cells, s, getattr(s, side)) for s in group]
                sides.append(None if None in scores else sum(scores))
            rows.append(sides)
        if all(a is not None or b is not None for a, b in rows):
            table[name] = rows
    names, out = list(table), {}
    for i, one in enumerate(names):
        for two in names[i:]:
            total = 0
            for (a1, b1), (a2, b2) in zip(table[one], table[two]):
                ways = [x + y for x, y in ((a1, b2), (b1, a2)) if x is not None and y is not None]
                if not ways:
                    break
                total += max(ways)
            else:
                out[one, two] = total
    return out


# ---------------------------------------------------------------- running PharmCAT


class Failure(Exception):
    """PharmCAT stopped with a Java exception. ``trace`` is its stack trace."""

    def __init__(self, trace: str):
        lines = trace.strip().splitlines()
        super().__init__(lines[0] if lines else "no message")
        self.trace = trace
        own = [x.strip().removeprefix("at ") for x in lines if "org.pharmgkb" in x and x.strip().startswith("at ")]
        self.place = own[0].split("(")[0].removeprefix("org.pharmgkb.pharmcat.") if own else ""


class _Server:
    def __init__(self):
        self.pid = os.getpid()
        self.folder = tempfile.mkdtemp(prefix="pharmcat-", dir=WORK)
        # ``{pid}`` lets each worker record its coverage in a file of its own (biofuzz/programs.py).
        options = [x.replace("{pid}", str(self.pid)) for x in os.environ.get("BIOFUZZ_JAVA", "").split()]
        log = Path(self.folder) / "logback.xml"
        log.write_text('<configuration><root level="off"/></configuration>')  # PharmCAT writes a log file otherwise
        self.java = subprocess.Popen(
            ["java", "-Xmx900m", "-XX:+UseSerialGC", "-XX:TieredStopAtLevel=1", "-Xshare:auto", *options, f"-Dlogback.configurationFile={log}",
             "-cp", os.pathsep.join([str(HOME / "server"), str(HOME / "pharmcat.jar")]), "Server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=self.folder)
        if self._answer() != "ready":
            raise RuntimeError("PharmCAT's Java process does not start")

    def _answer(self) -> str | None:
        if not select.select([self.java.stdout], [], [], WAIT)[0]:
            return None
        return self.java.stdout.readline().decode(errors="replace").rstrip("\n")

    def ask(self, args: list[str]) -> str | None:
        self.java.stdin.write(("\t".join(args) + "\n").encode())
        self.java.stdin.flush()
        return self._answer()

    def close(self):
        if os.getpid() != self.pid:
            return
        try:
            self.java.stdin.close()  # ends the loop of the server, which then writes the coverage data
            self.java.wait(20)
        except (OSError, subprocess.TimeoutExpired):
            self.java.kill()
        shutil.rmtree(self.folder, ignore_errors=True)


_server: _Server | None = None


def server() -> _Server:
    global _server
    if _server is None or _server.pid != os.getpid() or _server.java.poll() is not None:
        if _server is not None:
            _server.close()
        _server = _Server()
        atexit.register(_server.close)
    return _server


@dataclass
class Run:
    """One folder with input files, and the runs of PharmCAT in it."""

    files: dict[str, str]
    commands: list[list[str]] = field(default_factory=list)

    def __enter__(self):
        self.path = Path(tempfile.mkdtemp(prefix="run-", dir=server().folder))
        for name, text in self.files.items():
            (self.path / name).parent.mkdir(exist_ok=True)
            (self.path / name).write_text(text, encoding="utf-8")
        return self

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)

    def pharmcat(self, *args: str, name: str = "out") -> None:
        """Run ``java -jar pharmcat.jar`` with these arguments. Files are named without a folder. The results are ``<name>.*``."""
        args = [*args, "-bf", name]
        self.commands.append(args)
        full = [str(self.path / a) if (self.path / a).is_file() else a for a in args]
        self._done(server().ask([*full, "-o", str(self.path)]))

    def tool(self, program: str, *args: str) -> None:
        """Run another program of the jar, such as ``BatchPharmCAT``. Files and folders are named without the folder of the run."""
        self.commands.append([program, *args])
        self._done(server().ask([program, *[str(self.path / a) if (self.path / a).exists() else a for a in args]]))

    def _done(self, answer: str | None) -> None:
        if answer == "ok":
            return
        if answer is None:
            server().java.kill()
            self.script()
            harness.check(False, "PharmCAT does not finish", check="PharmCAT does not finish", expected="a result", got=f"no result after {WAIT} seconds")
        raise Failure(answer.removeprefix("error").replace("\\n", "\n").replace("\\\\", "\\"))

    def read(self, ending: str, name: str = "out"):
        text = (self.path / f"{name}.{ending}").read_text(encoding="utf-8")
        return json.loads(text) if ending.endswith("json") else text

    def matches(self, name: str = "out") -> dict[str, dict]:
        return {r["gene"]: r for r in self.read("match.json", name)["results"]}

    def script(self) -> None:
        """The start of a standalone script: the input files, and the commands."""
        harness.code("# pharmcat.jar: https://github.com/PharmGKB/PharmCAT/releases/latest (pharmcat-<version>-all.jar)",
                     *[f"os.makedirs({f!r}, exist_ok=True)" for f in sorted({n.split("/")[0] for n in self.files if "/" in n})],
                     *[f"open({n!r}, 'w', encoding='utf-8').write({t!r})" for n, t in self.files.items()], imports=["import json", "import os", "import subprocess"])
        for args in self.commands:
            own = args[0].startswith("-")
            line = ["java", "-jar", "pharmcat.jar", *args, "-o", "."] if own else ["java", "-cp", "pharmcat.jar", f"org.pharmgkb.pharmcat.{args[0]}", *args[1:]]
            harness.code(f"subprocess.run({line!r}, check=True)")


def crash(run: Run, error: Failure, what: str) -> None:
    """Report that PharmCAT stopped on a valid input."""
    run.script()
    harness.attach("Java stack trace", error.trace[:6000])
    kind = str(error).split(":")[0].rsplit(".", 1)[-1]
    harness.check(False, f"PharmCAT stops with an error on {what}: {str(error)[:200]}", check=f"PharmCAT stops: {kind} in {error.place}",
                  expected="a result", got=str(error)[:600], why="The input follows PharmCAT's documentation, but there is no report for this patient.")


def named(result: dict) -> list[tuple]:
    """The diplotypes of a gene in a match.json file, as (names, score)."""
    out = []
    for d in result["diplotypes"]:
        names = [d["haplotype1"]["name"]] + ([d["haplotype2"]["name"]] if d.get("haplotype2") else [])
        out.append((tuple(sorted(names)), d["score"]))
    return out


def priorities(name: str) -> list[tuple[set, tuple]]:
    """For NAT2: sets of diplotypes that explain the same unphased sample, each with the one that PharmCAT picks because it is common."""
    listed = data("definition/alleles/exemptions.json").get(name, {}).get("unphasedDiplotypePriorities", [])
    return [({tuple(sorted(x.split("/"))) for x in d["list"]}, tuple(sorted(d["pick"].split("/")))) for d in listed]


def effectively_phased(sites: list[Site]) -> bool:
    return len(blocks_of([s for s in sites if s.het])) <= 1


def alike(name: str, pairs: dict[tuple, int]) -> dict[tuple, set]:
    """The expected diplotypes with sorted names. SLCO1B1 *45.001 and *45.002 are both reported as *45."""
    merge = data(f"definition/alleles/{name}_translation.json").get("suballelesMap") or {}
    out: dict = {}
    for names, score in pairs.items():
        out.setdefault(tuple(sorted(merge.get(n, n) for n in names)), set()).add(score)
    return out


# ---------------------------------------------------------------- phenotypes and prescribing guidance

ACTIVITY_SCORE_GENES = ("CYP2C9", "CYP2D6", "DPYD")  # Constants.ACTIVITY_SCORE_GENES
HLA_GENES = ("HLA-A", "HLA-B")
SINGLE_PLOIDY = ("G6PD", "MT-RNR1")  # Constants.SINGLE_PLOIDY
NO_RESULT = "No Result"
SOURCES = {("CPIC", "GuidelineAnnotation"): "CPIC Guideline Annotation", ("DPWG", "GuidelineAnnotation"): "DPWG Guideline Annotation",
           ("FDA", "LabelAnnotation"): "FDA Label Annotation", ("FDA", "PgxAssociation"): "FDA PGx Association"}
CPIC_WARFARIN = "PA166104949"  # the one guideline with its own annotation in the code, whatever the genotype is


@functools.cache
def phenotype(gene: str) -> dict:
    """PharmCAT's phenotype file of a gene: the function of each named allele, and every diplotype with its phenotype."""
    return data(f"phenotype/{gene.replace('-', '_')}.json")


@functools.cache
def report_genes() -> frozenset:
    """The genes PharmCAT keeps a result for, so that a guideline can ask for them."""
    named = {n.removesuffix("_translation.json") for n in files("definition/alleles/", "_translation.json")}
    scored = {n.removesuffix(".json").replace("_", "-") for n in files("phenotype/", ".json")}
    return frozenset(named | scored | set(HLA_GENES))


@functools.cache
def guidance() -> list[dict]:
    """The guidelines, with for each recommendation the drugs it is for and the gene results it is written for."""
    out = []
    for g in data("reporter/prescribing_guidance.json")["guidelines"]:
        head = g["guideline"]
        source = SOURCES.get((head["source"], head["objCls"]))
        if source is None:
            continue
        recs = [{"drugs": {c["name"].lower() for c in r["relatedChemicals"]}, "keys": r["lookupKey"],
                 "id": (tuple(r["implications"]), r["population"], json.dumps(r["lookupKey"], sort_keys=True))} for r in g["recommendations"]]
        out.append({"source": source, "id": head["id"], "genes": {x["symbol"] for x in head["relatedGenes"]} & report_genes(),
                    "drugs": {c["name"].lower() for c in head["relatedChemicals"]}, "recs": recs})
    return out


@functools.cache
def hla_alleles(gene: str) -> tuple:
    """The alleles of an HLA gene that the guidance asks about, such as ``*57:01``."""
    found = {v.removesuffix(" positive") for g in guidance() for r in g["recs"] for k in r["keys"]
             for v in [k.get(gene)] if isinstance(v, str) and v.endswith(" positive")}
    return tuple(sorted(found))


@dataclass
class Call:
    """What is known about one gene: the named alleles, and the gene results that a recommendation can be written for."""

    gene: str
    keys: list  # the lookup keys of the gene, as PharmCAT's documentation describes them
    alleles: dict = field(default_factory=dict)  # named allele: how many copies, for recommendations written for a diplotype
    exact: list = field(default_factory=list)  # the key of the diplotype, when the call also gives a phenotype


@functools.cache
def scored_genes() -> frozenset:
    """The genes with a phenotype file. The others (such as VKORC1) have no gene result, only named alleles."""
    return frozenset(n.removesuffix(".json").replace("_", "-") for n in files("phenotype/", ".json"))


def unknown_call(gene: str) -> Call:
    keys = [NO_RESULT] if gene in scored_genes() or gene in HLA_GENES else []
    return Call(gene, keys, {"Unknown": 1 if gene in SINGLE_PLOIDY else 2})


def diplotype_call(gene: str, record: dict) -> Call:
    """The gene result of a diplotype, from the phenotype file: ``record`` is one of its ``diplotypes``."""
    alleles = dict(record["diplotypekey"])
    return Call(gene, [record["lookupkey"]], alleles)


def hla_call(gene: str, names: list) -> Call:
    """An HLA diplotype: for each allele of the guidance, whether the sample has it (Matching Recommendations, method 4)."""
    keys = [f"{a} {'positive' if any(a in n for n in names) else 'negative'}" for a in hla_alleles(gene)]
    alleles: dict = {}
    for n in names:
        alleles[n] = alleles.get(n, 0) + 1
    return Call(gene, keys, alleles)


def _matches(key: dict, calls: dict, by_allele: bool) -> bool:
    for gene, want in key.items():
        call = calls.get(gene)
        if call is None:
            return False
        if by_allele:
            if not isinstance(want, dict) or {k: float(v) for k, v in want.items()} != {k: float(v) for k, v in call.alleles.items()}:
                return False
        elif not isinstance(want, str) or want not in call.keys:
            return False
    return True


def recommendations(calls: dict) -> dict:
    """The recommendations that every guideline gives for these gene results, as ``{source: {drug: {id, ...}}}``.

    Follows Matching-Recommendations: a recommendation written for a whole diplotype wins over one written for a gene result.
    """
    full = {g: calls.get(g, unknown_call(g)) for g in report_genes()}
    out: dict = {}
    for g in guidance():
        if g["id"] == CPIC_WARFARIN:
            continue  # PharmCAT always adds one annotation of its own for CPIC warfarin
        here = {gene: full[gene] for gene in g["genes"]}
        # a gene without a gene result (such as VKORC1) leaves the whole guideline without one: Genotype builds the lookup keys of
        # all its genes together, so one gene without a key leaves no key at all
        named = all(call.keys for call in here.values())
        for drug in g["drugs"]:
            recs = [r for r in g["recs"] if drug in r["drugs"]]
            found = {r["id"] for r in recs if any(_matches(k, here, True) for k in r["keys"])}
            if not found and named:
                found = {r["id"] for r in recs if any(_matches(k, here, False) for k in r["keys"])}
            if found:
                out.setdefault(g["source"], {}).setdefault(drug, set()).update(found)
    return out


def reported(report: dict) -> dict:
    """The same, read from a report.json file."""
    out: dict = {}
    for source, drugs in report["drugs"].items():
        for drug, d in drugs.items():
            found = {(tuple(a["implications"]), a["population"], json.dumps(a["lookupKey"], sort_keys=True))
                     for g in d["guidelines"] if g["id"] != CPIC_WARFARIN for a in g["annotations"]}
            if found:
                out.setdefault(source, {})[drug.lower()] = found
    return out
