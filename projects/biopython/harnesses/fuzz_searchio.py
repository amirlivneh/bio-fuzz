#!/usr/bin/env python3
"""Fuzz Biopython's search-result parsers (BLAST, BLAT, HMMER, Exonerate, FASTA, HH-suite,
Infernal, InterProScan) with file bytes, starting from its own test files.

Each input is a file and one of the 18 formats ``SearchIO.parse`` reads. A damaged file may be
refused; for a file that is accepted:

1. Every hit of a query result is found under its id, and ``len`` agrees with iteration.
2. Filtering hits with a test that accepts everything keeps every hit.
3. A result written in a writable format and read back has the same query and hit ids.

Sorting, slicing, mapping, ``SearchIO.index`` and the legacy ``Bio.Blast`` readers also run on
every accepted file, for hangs and crashes of the interpreter.
"""

import io
import os
import tempfile

import filefuzz
from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio import Blast, SearchIO
    from Bio.Blast import NCBIXML

SEARCH = sorted(SearchIO._ITERATOR_MAP)
WRITERS = sorted(SearchIO._WRITER_MAP)
INDEXED = sorted(SearchIO._INDEXER_MAP)
FORMATS = [("SearchIO", f) for f in SEARCH] + [("Blast", "xml"), ("NCBIXML", "xml")]
WHY = ("Search results decide which genes and proteins are called homologous. A hit that is lost or renamed "
       "between reading and writing changes that call.")


def reader_options(fmt, body):
    """BLAST writes tabular output with or without comment lines (-outfmt 7 or 6); the reader must be told which."""
    return {"comments": True} if fmt == "blast-tab" and body.lstrip().startswith(b"#") else {}


def parse(kind, fmt, body, limit=4):
    def run(handle):
        out = []
        it = SearchIO.parse(handle, fmt, **reader_options(fmt, body)) if kind == "SearchIO" else Blast.parse(handle) if kind == "Blast" else NCBIXML.parse(handle)
        for rec in it:
            out.append(rec)
            if len(out) >= limit:
                break
        return out
    if kind != "SearchIO":
        return run(io.BytesIO(body))
    return filefuzz.open_both(run, body)


def ids(results):
    return [(q.id, [h.id for h in q.hits]) for q in results]


def use(q, opt):
    hits = list(q)
    harness.check(len(hits) == len(q), "len() of a query result differs from the number of hits it iterates over",
                  check="len equals iteration", expected=len(hits), got=len(q), priority=harness.MID)
    for h in hits[:6]:
        harness.check(h.id in q and q[h.id] is not None, "A hit is not found under its own id in its query result",
                      check="hit found by id", got=h.id, why=WHY)
    kept = q.hit_filter(lambda hit: True)
    harness.check([h.id for h in kept] == [h.id for h in hits], "hit_filter with a test that accepts everything drops or reorders hits",
                  check="accept-all filter keeps hits", expected=[h.id for h in hits], got=[h.id for h in kept], why=WHY)
    inside = [(h.id, len(h.hsps)) for h in hits]
    for name, call in (("hsp_filter", lambda: q.hsp_filter(lambda hsp: True)), ("hit_map", lambda: q.hit_map(lambda hit: hit)),
                       ("hsp_map", lambda: q.hsp_map(lambda hsp: hsp))):
        with harness.rejects() as r:
            got = [(h.id, len(h.hsps)) for h in call()]
        harness.check(not r.ok or got == inside, f"{name} with a function that changes nothing drops or reorders hits", check=f"{name} keeps hits",
                      expected=inside, got=got if r.ok else None, why=WHY)
    for op in (lambda: str(q), lambda: q.sort(), lambda: q[: len(q) // 2], lambda: q.hsps, lambda: q.fragments,
               lambda: [str(h) for h in hits[:3]], lambda: [str(hsp) for h in hits[:3] for hsp in h.hsps[:2]],
               lambda: [hsp.aln for h in hits[:3] for hsp in h.hsps[:2]],
               lambda: [(f.query, f.hit, f.aln_span, f.query_strand, f.hit_frame) for h in hits[:3] for f in h.fragments[:3]],
               lambda: [h.sort() for h in hits[:3]], lambda: [h[::-1] for h in hits[:3]]):
        with harness.rejects():
            op()


def test_one_input(data: bytes) -> None:
    got = filefuzz.split(data, FORMATS)
    if got is None:
        return
    (kind, fmt), opt, body = got
    harness.feature("format", kind, fmt)
    harness.note("reader", f"SearchIO.parse(..., {fmt!r})" if kind == "SearchIO" else f"{kind}.parse(...)")
    harness.note("file", body[:300])
    harness.attach("input.bin", filefuzz.text(body))
    extra = "".join(f", {k}={v!r}" for k, v in reader_options(fmt, body).items())
    harness.code(f"results = list(SearchIO.parse('input.bin', {fmt!r}{extra}))" if kind == "SearchIO" else
                 f"results = list({kind}.parse(open('input.bin', 'rb')))", imports=["from Bio import Blast, SearchIO", "from Bio.Blast import NCBIXML"])
    with harness.rejects() as r:
        results = parse(kind, fmt, body)
    if not r.ok or not results:
        return
    harness.feature("parsed", kind, fmt, min(len(results), 3))
    if kind == "Blast":
        for rec in results:
            with harness.rejects():
                str(rec), len(rec), rec.keys(), rec[:1]
                for hit in list(rec)[:3]:
                    str(hit), hit.target, hit[:1]
                    for aln in list(hit)[:2]:
                        str(aln), aln.shape, aln.score, aln.annotations, aln.format("psl")
        return
    if kind == "NCBIXML":
        for rec in results:
            with harness.rejects():
                for aln in rec.alignments[:3]:
                    str(aln)
                    for hsp in aln.hsps[:2]:
                        str(hsp)
                [str(d) for d in rec.descriptions[:3]]
        return
    for q in results:
        with harness.rejects():  # a damaged file can give results whose own methods refuse them
            use(q, opt)
    out_fmt = WRITERS[opt % len(WRITERS)]
    harness.note("then written as", out_fmt)
    handle = io.StringIO()
    with harness.rejects() as w:
        SearchIO.write(results, handle, out_fmt)
    if w.ok and out_fmt == fmt:
        with harness.rejects() as rb:
            back = parse("SearchIO", out_fmt, handle.getvalue().encode("latin-1", "replace"), limit=len(results))
        clean = all(isinstance(x, str) and x.isascii() and x.isalnum() for q, hs in ids(results) for x in [q, *hs])
        if rb.ok and clean and all(hs for _, hs in ids(results)):
            harness.check(ids(back) == ids(results), f"Query and hit ids change when {fmt} results are written and read back",
                          check=f"ids kept in {fmt}", expected=ids(results), got=ids(back), why=WHY)
    if opt & 128 and fmt in INDEXED:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f")
            with open(path, "wb") as fh:
                fh.write(body)
            with harness.rejects():
                idx = SearchIO.index(path, fmt, **reader_options(fmt, body))
                try:
                    for key in list(idx)[:3]:
                        idx[key], idx.get_raw(key)
                finally:
                    idx.close()


def accepts(fmt, body):
    return bool(parse(fmt[0], fmt[1], body, limit=1))


def seeds():
    files = filefuzz.test_files("Blast", "Blat", "Hmmer", "Exonerate", "Fasta", "HHsuite", "Infernal", "InterProScan")
    return filefuzz.seeds(FORMATS, accepts, files, per_format=20)


def tokens():
    mods = ["Bio.SearchIO.BlastIO.blast_tab", "Bio.SearchIO.BlastIO.blast_xml", "Bio.SearchIO.BlatIO", "Bio.SearchIO.FastaIO",
            "Bio.SearchIO.HmmerIO.hmmer2_text", "Bio.SearchIO.HmmerIO.hmmer3_text", "Bio.SearchIO.HmmerIO.hmmer3_tab",
            "Bio.SearchIO.HmmerIO.hmmer3_domtab", "Bio.SearchIO.ExonerateIO._base", "Bio.SearchIO.ExonerateIO.exonerate_text",
            "Bio.SearchIO.ExonerateIO.exonerate_vulgar", "Bio.SearchIO.ExonerateIO.exonerate_cigar", "Bio.SearchIO.HHsuiteIO.hhsuite2_text",
            "Bio.SearchIO.InfernalIO.infernal_tab", "Bio.SearchIO.InfernalIO.infernal_text", "Bio.SearchIO.InterproscanIO.interproscan_xml",
            "Bio.Blast._parser", "Bio.Blast.NCBIXML"]
    return harness.literals(*mods, limit=1500)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, tokens=tokens, time_limit=5)
