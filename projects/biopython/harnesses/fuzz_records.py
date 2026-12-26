#!/usr/bin/env python3
"""Fuzz Biopython's database-record parsers with file bytes, starting from its own test files.

Each input is a file and one of about forty readers: Swiss-Prot, GenBank records, Entrez XML,
MEDLINE, KEGG (enzyme, compound, gene, map, KGML), ExPASy (ENZYME, PROSITE, PRODOC, ScanProsite,
Cellosaurus), SCOP (Cla, Des, Hie, Dom, Raf), UniGene, COMPASS, EMBOSS primer tools, GEO,
Affymetrix CEL, phenotype microarrays, GenePop, ACE and PHD assemblies, UniProt GOA, NMR peak
lists, Cluster data files and BGZF blocks. A damaged file may be refused; for an accepted file:

1. A phenotype-microarray plate written as JSON and read back has the same wells and signals.
2. A GenePop record written out and read back has the same populations and loci. Splitting it by
   population or by locus gives every individual its own alleles, and removing one leaves the rest.
3. BGZF data that Biopython compressed decompresses to the same bytes.

Every record is also printed and walked, for hangs and crashes of the interpreter.
"""

import importlib
import io
import os
import re
import tempfile
import urllib.request

import filefuzz
from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Entrez, bgzf, phenotype
    from Bio.Entrez import Parser as _entrez_parser


def _no_network(*_a, **_k):
    raise OSError("no network while fuzzing")


_entrez_parser.urlopen = _no_network  # Entrez downloads a DTD it does not know
urllib.request.urlopen = _no_network

# (name, module, function, how the function takes the file)
READERS = [
    ("swissprot", "Bio.SwissProt", "parse", "text"),
    ("swissprot-keywlist", "Bio.SwissProt.KeyWList", "parse", "text"),
    ("genbank-record", "Bio.GenBank", "parse", "text"),
    ("entrez-read", "Bio.Entrez", "read", "bytes"),
    ("entrez-parse", "Bio.Entrez", "parse", "bytes"),
    ("medline", "Bio.Medline", "parse", "text"),
    ("kegg-enzyme", "Bio.KEGG.Enzyme", "parse", "text"),
    ("kegg-compound", "Bio.KEGG.Compound", "parse", "text"),
    ("kegg-gene", "Bio.KEGG.Gene", "parse", "text"),
    ("kegg-map", "Bio.KEGG.Map", "parse", "text"),
    ("kegg-kgml", "Bio.KEGG.KGML.KGML_parser", "parse", "text"),
    ("expasy-enzyme", "Bio.ExPASy.Enzyme", "parse", "text"),
    ("expasy-prosite", "Bio.ExPASy.Prosite", "parse", "text"),
    ("expasy-prodoc", "Bio.ExPASy.Prodoc", "parse", "text"),
    ("expasy-scanprosite", "Bio.ExPASy.ScanProsite", "read", "bytes"),
    ("expasy-cellosaurus", "Bio.ExPASy.cellosaurus", "parse", "text"),
    ("scop-cla", "Bio.SCOP.Cla", "parse", "text"),
    ("scop-des", "Bio.SCOP.Des", "parse", "text"),
    ("scop-hie", "Bio.SCOP.Hie", "parse", "text"),
    ("scop-dom", "Bio.SCOP.Dom", "parse", "text"),
    ("scop-raf", "Bio.SCOP.Raf", "parse", "text"),
    ("unigene", "Bio.UniGene", "parse", "text"),
    ("compass", "Bio.Compass", "parse", "text"),
    ("emboss-primer3", "Bio.Emboss.Primer3", "parse", "text"),
    ("emboss-primersearch", "Bio.Emboss.PrimerSearch", "read", "text"),
    ("geo", "Bio.Geo", "parse", "text"),
    ("affy-cel", "Bio.Affy.CelFile", "read", "both"),
    ("phenotype-json", "Bio.phenotype", "parse", "pm-json"),
    ("phenotype-csv", "Bio.phenotype", "parse", "pm-csv"),
    ("genepop", "Bio.PopGen.GenePop", "read", "text"),
    ("genepop-file", "Bio.PopGen.GenePop.FileParser", "read", "path"),
    ("genepop-large", "Bio.PopGen.GenePop.LargeFileParser", "read", "text"),
    ("ace", "Bio.Sequencing.Ace", "read", "text"),
    ("ace-parse", "Bio.Sequencing.Ace", "parse", "text"),
    ("phd", "Bio.Sequencing.Phd", "parse", "text"),
    ("goa-gaf", "Bio.UniProt.GOA", "gafiterator", "text"),
    ("goa-gpa", "Bio.UniProt.GOA", "gpa_iterator", "text"),
    ("goa-gpi", "Bio.UniProt.GOA", "gpi_iterator", "text"),
    ("nmr-peaklist", "Bio.NMR.xpktools", "Peaklist", "path"),
    ("cluster", "Bio.Cluster", "read", "text"),
    ("bgzf", "Bio.bgzf", "BgzfReader", "bgzf"),
    ("scop-scop", "Bio.SCOP", "Scop", "scop"),
]
NAMES = [r[0] for r in READERS]
_MODULES: dict = {}


def reader(name):
    _, module, func, how = READERS[NAMES.index(name)]
    if module not in _MODULES:
        try:
            with harness.instrumented_imports("Bio"):
                _MODULES[module] = importlib.import_module(module)
        except Exception:  # noqa: BLE001 - a reader this Biopython no longer has
            _MODULES[module] = None
    mod = _MODULES[module]
    return (getattr(mod, func, None) if mod else None), how


def parse(name, body, limit=5):
    func, how = reader(name)
    if func is None:
        return None
    text = filefuzz.text(body)
    if how == "bgzf":
        return [func(fileobj=io.BytesIO(body), mode="rb").read(1 << 16)]
    if how == "scop":
        parts = text.split("\n%%\n")
        if len(parts) < 3:
            return None
        return [func(cla_handle=io.StringIO(parts[0]), des_handle=io.StringIO(parts[1]), hie_handle=io.StringIO(parts[2]))]
    if how == "path":
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f")
            with open(path, "wb") as fh:
                fh.write(body)
            found = func(path)
            if name == "genepop-file":
                return [genepop_file(found, d)]
            return [found]
    if how in ("pm-json", "pm-csv"):
        found = func(io.StringIO(text), how)
    elif how == "bytes":
        found = func(io.BytesIO(body))
    elif how == "both":
        found = filefuzz.open_both(func, body)
    else:
        found = func(io.StringIO(text))
    if hasattr(found, "__next__") or name.endswith("-parse") or NAMES.index(name) in ():
        out = []
        for rec in found:
            out.append(rec)
            if len(out) >= limit:
                break
        return out
    return [found]


def genepop_file(record, folder):
    """What ``FileParser.read`` gives for a file, as plain data: (loci, individuals per population, text form).

    The record reads its file as it goes and keeps it open, so everything is read here, before the
    file is removed.
    """
    try:
        loci = list(record.loci_list)
        pops, more = [[]], True
        while more and sum(map(len, pops)) < 200:
            got = record.get_individual()
            if got is True:
                pops.append([])
            elif got is False:
                more = False
            else:
                pops[-1].append(got)
        text = str(record) if not more else None
        for op in (lambda: record.remove_population(0, os.path.join(folder, "pop")),
                   lambda: record.remove_locus_by_position(0, os.path.join(folder, "locus")),
                   lambda: record.remove_loci_by_name(loci[:1], os.path.join(folder, "name"))):
            with harness.rejects():
                op()
    finally:
        record._handle.close()
    return {"loci": loci, "populations": pops, "complete": not more, "text": text}


def walk(obj, depth=0):
    """Touch what a record holds: its text form and its public attributes, a few levels down."""
    str(obj), repr(obj)
    if depth >= 2 or isinstance(obj, (str, bytes, int, float, type(None))):
        return
    if isinstance(obj, dict):
        for value in list(obj.values())[:6]:
            walk(value, depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for value in obj[:6]:
            walk(value, depth + 1)
        return
    for attr in [a for a in dir(obj) if not a.startswith("_")][:40]:
        with harness.rejects():
            value = getattr(obj, attr)
            if not callable(value):
                walk(value, depth + 1)


def use(name, rec, opt, body):
    with harness.rejects():
        walk(rec)
    if name.startswith("phenotype") and hasattr(rec, "id"):
        wells = {w.id: sorted(w._signals.items()) for w in rec}
        for op in (lambda: rec.subtract_control(), lambda: rec.get_row("A"), lambda: rec.get_column("01"), lambda: rec[0], lambda: rec + rec,
                   lambda: rec - rec, lambda: [w[1.5] for w in rec],
                   lambda: [w.fit() for w in list(rec)[:2]]):
            with harness.rejects():
                op()
        for w in rec:
            signals = list(w._signals.values())
            if signals and all(isinstance(v, (int, float)) and abs(v) < 1e100 for v in signals):
                want = (min(signals), max(signals), sum(signals) / len(signals))
                w.fit(None)  # sets the three values without fitting a curve
                got = (w.min, w.max, float(w.average_height))
                harness.check(all(abs(a - b) <= 1e-9 * max(1.0, abs(b)) for a, b in zip(got, want)), "The min, max or average_height of a well differ from its signals",
                              check="well statistics", expected=want, got=got, why="Phenotypes are called from these values.")
        handle = io.StringIO()
        with harness.rejects() as w:
            phenotype.write([rec], handle, "pm-json")
        if w.ok:
            with harness.rejects() as rb:
                back = list(phenotype.parse(io.StringIO(handle.getvalue()), "pm-json"))
            complete = len({len(v) for v in wells.values()}) == 1 and all(t == t and v == v and abs(v) < 1e300 for sig in wells.values() for t, v in sig)
            if rb.ok and len(back) == 1 and complete and all(isinstance(k, str) and re.fullmatch(r"[A-Z]+\d+", k) for k in wells):
                have = {x.id: sorted(x._signals.items()) for x in back[0]}
                harness.check(have == wells, "A phenotype-microarray plate changes when written as JSON and read back",
                              check="phenotype JSON keeps signals", expected=sorted(wells.items())[:4], got=sorted(have.items())[:4],
                              why="Growth curves that change between files change which phenotypes are called.")
    if name == "genepop-file" and isinstance(rec, dict) and rec["complete"]:
        # Biopython has two readers for this format: one keeps the file in memory, one reads it step by step.
        with harness.rejects() as r:
            mod, _ = reader("genepop")
            whole = mod(io.TextIOWrapper(io.BytesIO(body)))  # the same encoding and line ends as open(), which the other reader uses
        # The format wants a name for every individual; the readers are free to differ on a line without one.
        if r.ok and all(name.strip() for pop in whole.populations for name, _ in pop):
            harness.check([len(p) for p in whole.populations] == [len(p) for p in rec["populations"]],
                          "The two GenePop readers find different numbers of individuals in the same file",
                          check="GenePop readers agree on individuals", expected=[len(p) for p in whole.populations],
                          got=[len(p) for p in rec["populations"]],
                          why="The step-by-step reader is the one for large files, so large studies get other allele counts than small ones.")
            if [len(p) for p in whole.populations] == [len(p) for p in rec["populations"]]:
                a = [[(n, [tuple(m) for m in ms]) for n, ms in p] for p in whole.populations]
                b = [[(n, [tuple(m) for m in ms]) for n, ms in p] for p in rec["populations"]]
                harness.check(a == b, "The two GenePop readers read different alleles from the same file",
                              check="GenePop readers agree on alleles", expected=a[:1], got=b[:1],
                              why="The step-by-step reader is the one for large files, so large studies get other allele counts than small ones.")
    if name == "genepop" and hasattr(rec, "populations"):
        why = "Studies are split by population and by locus before the statistics are computed."
        pops, loci = [[(name, list(alleles)) for name, alleles in pop] for pop in rec.populations], list(rec.loci_list)
        whole = all(len(alleles) == len(loci) for pop in pops for _, alleles in pop) and len(set(loci)) == len(loci)
        with harness.rejects() as r:
            by_pop = rec.split_in_pops([str(i) for i in range(len(pops))])
        if r.ok:
            got = [by_pop[str(i)].populations for i in range(len(pops))]
            harness.check(got == [[pop] for pop in pops], "split_in_pops does not give each population its own individuals", check="GenePop split by population",
                          expected=pops[:2], got=got[:2], why=why)
        with harness.rejects() as r:
            by_locus = rec.split_in_loci(rec)
        if r.ok and whole:
            got = [by_locus[locus].populations for locus in loci]
            want = [[[(name, [alleles[i]]) for name, alleles in pop] for pop in pops] for i in range(len(loci))]
            harness.check(got == want, "split_in_loci does not give each locus its own alleles", check="GenePop split by locus", expected=want[:1], got=got[:1], why=why)
        with harness.rejects() as r:
            rec.remove_population(0)
            rec.remove_locus_by_position(0)
        if r.ok and whole:
            want = [[(name, alleles[1:]) for name, alleles in pop] for pop in pops[1:]]
            harness.check((rec.loci_list, rec.populations) == (loci[1:], want), "Removing the first population and locus changes the rest of a GenePop record",
                          check="GenePop removal", expected=(loci[1:], want[:1]), got=(rec.loci_list, rec.populations[:1]), why=why)
        with harness.rejects() as w:
            text = str(rec)
        clean = all(isinstance(x, str) and x.isalnum() for x in rec.loci_list) and all(
            isinstance(ind[0], str) and ind[0].isalnum() for pop in rec.populations for ind in pop)
        if w.ok and clean and rec.loci_list and all(rec.populations):
            with harness.rejects() as rb:
                mod, _ = reader("genepop")
                back = mod(io.StringIO(text))
            if rb.ok:
                harness.check(back.loci_list == rec.loci_list and back.populations == rec.populations,
                              "A GenePop record changes when written out and read back", check="GenePop keeps populations",
                              expected=(rec.loci_list, rec.populations[:2]), got=(back.loci_list, back.populations[:2]),
                              why="Allele tables that change between files change every population statistic.")
    if name == "cluster" and hasattr(rec, "data") and rec.data is not None and rec.data.size <= 400:
        for op in (lambda: rec.kcluster(nclusters=2, npass=2), lambda: rec.treecluster(method="a"), lambda: rec.somcluster(nxgrid=2, nygrid=1, niter=2),
                   lambda: rec.clustercentroids(), lambda: rec.distancematrix(), lambda: rec.clusterdistance(index1=[0], index2=[0]),
                   lambda: rec.treecluster(transpose=True, method="s", dist="c")):
            with harness.rejects():
                op()
    if name == "entrez-read":
        with harness.rejects():
            walk(dict(rec) if hasattr(rec, "keys") else list(rec))
            rec.attributes


def bgzf_round_trip(body):
    class Kept(io.BytesIO):
        def close(self):  # BgzfWriter closes the file it was given; keep the bytes
            pass

    handle = Kept()
    writer = bgzf.BgzfWriter(fileobj=handle, mode="wb", compresslevel=body[0] % 10 if body else 6)
    cut = len(body) // 3
    writer.write(body[:cut])
    writer.flush()
    writer.write(body[cut:])
    writer.close()
    packed = handle.getvalue()
    got = bgzf.BgzfReader(fileobj=io.BytesIO(packed), mode="rb").read(len(body) + 1)
    harness.check(got == body, "BGZF data written by Biopython reads back as different bytes", check="BGZF round trip",
                  expected=body[:60], got=got[:60], why="BGZF is the container of BAM and indexed FASTA files.")
    blocks = list(bgzf.BgzfBlocks(io.BytesIO(packed)))
    harness.check(sum(b[3] for b in blocks) == len(body), "BGZF block sizes do not add up to the data that was written",
                  check="BGZF block sizes", expected=len(body), got=sum(b[3] for b in blocks))
    if len(body) > 4:
        reader_ = bgzf.BgzfReader(fileobj=io.BytesIO(packed), mode="rb")
        reader_.read(cut)
        mark = reader_.tell()
        rest = reader_.read(7)
        reader_.seek(mark)
        harness.check(reader_.read(7) == rest == body[cut:cut + 7], "Seeking to a BGZF virtual offset returns different bytes",
                      check="BGZF seek", expected=body[cut:cut + 7], got=rest)


def test_one_input(data: bytes) -> None:
    got = filefuzz.split(data, NAMES)
    if got is None:
        return
    name, opt, body = got
    if not filefuzz.plausible(name, body):
        return
    _, module, func, _how = READERS[NAMES.index(name)]
    harness.feature("reader", name)
    harness.note("reader", f"{module}.{func}")
    harness.note("file", body[:400])
    harness.attach("input.txt", filefuzz.text(body))
    call = f"{module}.{func}(open('input.txt'))"
    harness.code(f"import {module}", f"print({'list(' + call + ')' if func == 'parse' else call})")
    if name == "bgzf" and opt & 1:
        bgzf_round_trip(body[:3000])
        return
    with harness.rejects() as r:
        found = parse(name, body)
    if not r.ok or not found:
        return
    harness.feature("parsed", name)
    for rec in found:
        use(name, rec, opt, body)


def accepts(name, body):
    found = parse(name, body, limit=1)
    if not found or found[0] is None:
        return False
    first = found[0]
    if isinstance(first, (list, dict, str, bytes)) and not first:
        return False
    return True


def seeds():
    files = filefuzz.test_files("SwissProt", "GenBank", "Entrez", "Medline", "KEGG", "Enzymes", "Prosite", "ExPASy", "Cellosaurus",
                                "SCOP", "UniGene", "Compass", "Emboss", "Geo", "Affy", "phenotype", "PopGen", "Ace", "Phd",
                                "UniProt", "NMR", "Cluster", "SamBam", "GenBank/cor6_6.gb")
    out = filefuzz.seeds(NAMES, accepts, files, per_format=12, seconds=400)
    out += [bytes([NAMES.index("bgzf"), 1]) + b"hello bgzf " * n for n in (1, 40)]
    return out + built_seeds()


def built_seeds():
    """Seeds for the readers that no test file seeds as it is.

    The SCOP hierarchy is built from three files at once. The RAF test file starts with comment
    lines that the reader refuses. The KGML and plate files are too long to be a seed, so they are
    cut down to a few entries and wells, and stay well-formed.
    """
    import json
    import re

    root = harness.upstream("Tests")
    if root is None:
        return []
    out = []

    def seed(name, body, count=3):
        out.extend(bytes([NAMES.index(name), i * 53 % 256]) + body for i in range(count))

    scop = [root / "SCOP" / f"dir.{part}.scop.txt_test" for part in ("cla", "des", "hie")]
    if all(p.is_file() for p in scop):
        seed("scop-scop", b"\n%%\n".join(p.read_bytes() for p in scop), 6)
    raf = root / "SCOP" / "raftest.txt"
    if raf.is_file():
        lines = [ln for ln in raf.read_bytes().splitlines(keepends=True) if not ln.startswith(b"#")]
        seed("scop-raf", b"".join(ln[:1500].rstrip(b"\n") + b"\n" for ln in lines[:4]))
    for path in sorted((root / "KEGG").glob("*.xml"))[:3] if (root / "KEGG").is_dir() else []:
        text = path.read_text()
        head_, sep, _ = text.partition("<entry")
        ident = lambda tag, key="id": re.search(rf'{key}="(\d+)"', tag).group(1)  # noqa: E731
        reactions = re.findall(r"<reaction.*?</reaction>", text, re.S)[:3]
        all_entries = re.findall(r"<entry.*?</entry>", text, re.S)
        wanted = {ident(r) for r in reactions}
        entries = all_entries[:4] + [e for e in all_entries[4:] if ident(e) in wanted]
        ids = {ident(e) for e in entries}
        reactions = [r for r in reactions if ident(r) in ids]
        relations = [r for r in re.findall(r"<relation.*?</relation>", text, re.S)
                     if ident(r, "entry1") in ids and ident(r, "entry2") in ids][:3]
        if sep and entries:
            seed("kegg-kgml", (head_ + "\n".join(entries + relations + reactions) + "\n</pathway>\n").encode(), 2)
    for path in sorted((root / "phenotype").glob("*.json"))[:3] if (root / "phenotype").is_dir() else []:
        try:
            plate = json.loads(path.read_text())
        except ValueError:
            continue
        for item in plate if isinstance(plate, list) else [plate]:
            if isinstance(item, dict) and isinstance(item.get("measurements"), dict):
                keep = ["Hour"] + [k for k in item["measurements"] if k != "Hour"][:4]
                item["measurements"] = {k: item["measurements"][k][:12] for k in keep if k in item["measurements"]}
        seed("phenotype-json", json.dumps(plate).encode(), 2)
    return [s for s in out if len(s) <= 16000]


def tokens():
    mods = sorted({r[1] for r in READERS}) + ["Bio.Entrez.Parser", "Bio.phenotype.phen_micro", "Bio.PopGen.GenePop.FileParser"]
    return harness.literals(*mods, limit=1500)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, tokens=tokens, time_limit=5)
