#!/usr/bin/env python3
"""Fuzz Biopython's clients of online databases against a server that lives inside the harness.

Biopython fetches records from NCBI Entrez, NCBI BLAST, TogoWS, KEGG, ExPASy, UniProt, the wwPDB
file server and the AlphaFold database. No request leaves the process here: the functions that
open a URL are replaced with a small server written for this harness, and the clock is replaced
too, so a pause of 60 seconds takes no time. The server knows the layout of each real service. It
records every request, answers it, and can fail on purpose.

Each input picks one service:

1. ``entrez``: every E-utility call sends the parameters it was given, with the identifiers joined
   by commas, to the right address; it uses POST for 200 identifiers or a long request; it retries
   after a server error and gives up at once after a client error; it keeps NCBI's limit on
   requests per second, also between retries.
2. ``togows``: ``entry``, ``search``, ``search_count``, ``search_iter`` and ``convert``. Paging
   through a search returns every identifier once, in order.
3. ``kegg``: each KEGG call asks for the documented address.
4. ``expasy``: PROSITE and Swiss-Prot fetches, missing entries, and ScanProsite results read back.
5. ``uniprot``: a search result behaves like the list of all results (length, order, indexing,
   slicing) while it is fetched page by page.
6. ``pdb``: ``PDBList`` downloads structures, bundles and assemblies into the documented folders
   with the content that the server holds, reports a missing entry, lists entries, and keeps a
   local copy of the archive up to date.
7. ``alphafold``: predictions are listed, downloaded once and parsed.
8. ``blast``: ``qblast`` (both implementations) submits the search with the given options, polls
   no faster than NCBI allows, and returns the results that the server sent.
"""

import contextlib
import email.message
import gzip
import io
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import types
import urllib.error
import urllib.parse
import warnings
from xml.sax.saxutils import escape

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    import Bio.Blast
    import Bio.Blast.NCBIWWW
    import Bio.Entrez
    import Bio.ExPASy
    import Bio.ExPASy.ScanProsite
    import Bio.KEGG.REST
    import Bio.PDB.alphafold_db
    import Bio.PDB.PDBList
    import Bio.TogoWS
    import Bio.UniProt
    from Bio import Entrez, ExPASy, TogoWS, UniProt
    from Bio.Blast import NCBIWWW
    from Bio.ExPASy import ScanProsite
    from Bio.KEGG import REST
    from Bio.PDB import alphafold_db
    from Bio.PDB.PDBList import PDBList

WHY = ("These functions decide which record a script downloads and how often it asks. A wrong address or a dropped parameter fetches other "
       "data than the user asked for, and requests that come too fast get the user's address blocked by the service.")
TEXT = "abcXYZ019 _-.,:;+&=?#%/|[]()'\"é"
NAME = "abcdxyz019_"


# --------------------------------------------------------------------------- the server


class Reply(io.BufferedReader):
    """An HTTP response: bytes to read, headers, the final URL."""

    def __init__(self, body: bytes, url: str, content_type: str = "text/plain", headers: dict | None = None):
        super().__init__(io.BytesIO(body))
        self.headers = email.message.Message()
        self.headers["Content-Type"] = content_type
        for key, value in (headers or {}).items():
            self.headers[key] = value
        self.url = url
        self.status = self.code = 200

    def geturl(self):
        return self.url

    def info(self):
        return self.headers


class Call:
    def __init__(self, when, method, url, body, headers):
        self.when, self.method, self.url, self.body, self.headers = when, method, url, body, headers

    def __repr__(self):
        return f"{self.method} {self.url}" + (f" body={self.body[:200]!r}" if self.body else "")


class Net:
    """The stand-in for the network and the clock."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.now = 1_000_000.0
        self.calls: list[Call] = []
        self.handler = lambda call: Reply(b"", call.url)

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(float(seconds), 0.0)

    def urlopen(self, request, data=None, *args, **kwargs):
        if isinstance(request, str):
            url, body, method, headers = request, data, "POST" if data is not None else "GET", {}
        else:
            url, body, method, headers = request.full_url, request.data, request.get_method(), dict(request.header_items())
        call = Call(self.now, method, url, body, headers)
        self.calls.append(call)
        self.now += 0.001
        return self.handler(call)

    def urlretrieve(self, url, filename):
        with self.urlopen(url) as reply, open(filename, "wb") as out:
            out.write(reply.read())
        return filename, None

    def urlcleanup(self):
        pass


def _no_network(*args, **kwargs):
    raise RuntimeError("the harness must never open a real connection")


socket.socket.connect = socket.socket.connect_ex = socket.create_connection = _no_network  # a request that misses the stand-in fails at once

NET = Net()
CLOCK = types.SimpleNamespace(time=NET.time, sleep=NET.sleep)
PDB_LIST = sys.modules["Bio.PDB.PDBList"]  # Bio.PDB.PDBList itself is the class
for _name in ("Bio.Entrez", "Bio.TogoWS", "Bio.KEGG.REST", "Bio.ExPASy", "Bio.ExPASy.ScanProsite", "Bio.UniProt", "Bio.PDB.PDBList",
              "Bio.PDB.alphafold_db", "Bio.Blast", "Bio.Blast.NCBIWWW"):
    _module = sys.modules.get(_name)
    if not isinstance(_module, types.ModuleType) or not hasattr(_module, "urlopen"):
        continue  # an older version, replayed by `biofuzz bisect`; _no_network still refuses every connection
    _module.urlopen = NET.urlopen
    if hasattr(_module, "time"):
        _module.time = CLOCK
PDB_LIST.urlretrieve = NET.urlretrieve
PDB_LIST.urlcleanup = NET.urlcleanup
Bio.Blast.install_opener = Bio.Blast.NCBIWWW.install_opener = lambda opener: None  # keep urllib's global state as it is


def not_found(call):
    raise urllib.error.HTTPError(call.url, 404, "Not Found", email.message.Message(), io.BytesIO(b""))


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def word(p, max_len, letters=NAME, min_len=1):
    return "".join(p.pick(letters) for _ in range(p.int(min_len, max_len)))


def sent():
    harness.note("requests sent", [repr(c) for c in NET.calls[:8]])


def query_of(call):
    """The parameters of a request as {name: [values]}, from the URL or from the POST body."""
    text = call.body.decode() if call.body is not None else urllib.parse.urlsplit(call.url).query
    return urllib.parse.parse_qs(text, keep_blank_values=True)


# --------------------------------------------------------------------------- Entrez

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
ENTREZ = {"efetch": "efetch.fcgi", "esearch": "esearch.fcgi", "elink": "elink.fcgi", "einfo": "einfo.fcgi", "esummary": "esummary.fcgi",
          "espell": "espell.fcgi", "epost": "epost.fcgi", "ecitmatch": "ecitmatch.cgi"}
CITATION_KEYS = ("journal_title", "year", "volume", "first_page", "author_name", "key")


def entrez_ids(p):
    kind = p.pick(["none", "int", "str", "csv", "list", "ints", "tuple", "many", "empty"])
    harness.feature("ids", kind)
    if kind == "none":
        return None, None
    if kind == "int":
        n = p.int(1, 99999)
        return n, str(n)
    if kind == "str":
        s = str(p.int(1, 99999))
        return s, s
    if kind == "csv":
        parts = [str(p.int(1, 999)) for _ in range(p.int(2, 4))]
        return p.pick([", ", ",", " , "]).join(parts), ",".join(parts)
    if kind == "empty":
        return [], ""
    n = p.int(198, 202) if kind == "many" else p.int(1, 4)
    first = p.int(1, 9999)
    values = [first + i for i in range(n)]
    if kind == "ints":
        return values, ",".join(map(str, values))
    strings = [str(v) for v in values]
    return (tuple(strings) if kind == "tuple" else strings), ",".join(strings)


def mode_entrez(p):
    Entrez.max_tries, Entrez.sleep_between_tries, Entrez.local_cache = 3, 15, None
    Entrez.email = harness.setting("Entrez.email", p.pick(["user@example.org", "user@example.org", None]), "user@example.org")
    Entrez.api_key = harness.setting("Entrez.api_key", p.pick([None, None, "0123abcd"]), None)
    Entrez.tool = harness.setting("Entrez.tool", p.pick(["biopython", "biopython", "my tool"]), "biopython")
    Entrez._open.previous = 0
    single_try = [True]
    for step in range(p.int(1, 3)):
        entrez_call(p, step, single_try)


def entrez_call(p, step, single_try):
    name = p.pick(list(ENTREZ))
    harness.feature("entrez", name)
    kw, want = {}, {}
    db = p.pick(["pubmed", "nucleotide", "protein", "gene"])
    args = []
    if name in ("efetch", "epost"):
        args, want["db"] = [db], [db]
    elif name == "esearch":
        term = word(p, 12, TEXT)
        args, want["db"], want["term"] = [db, term], [db], [term]
    elif p.bool():
        kw["db"], want["db"] = db, [db]
    if name == "ecitmatch":
        kw.setdefault("db", "pubmed")
        want["db"] = [kw["db"]]
        want["retmode"] = ["xml"]
        if p.bool():
            kw["bdata"] = "|".join(word(p, 6, NAME + " ", 0) for _ in CITATION_KEYS) + "|"
            want["bdata"] = [kw["bdata"]]
        else:
            citations = [{key: word(p, 6, NAME + " ", 0) for key in CITATION_KEYS if p.int(0, 5)} for _ in range(p.int(1, 3))]
            kw["bdata"] = citations
            want["bdata"] = ["\r".join("|".join(c.get(key, "") for key in CITATION_KEYS) for c in citations)]
    else:
        ids, joined = entrez_ids(p)
        if ids is not None:
            kw["id"] = ids
            if name != "elink":
                want["id"] = [joined]
            elif isinstance(ids, (list, tuple)):  # elink keeps the identifiers apart: one "id" per identifier
                if ids:
                    want["id"] = [str(i) for i in ids]
            else:
                want["id"] = [str(ids)]
        for key, values in (("retmax", [0, 5, 100000]), ("retmode", ["xml", "text", "json"]), ("rettype", ["gb", "fasta", "abstract"]),
                            ("usehistory", ["y"]), ("WebEnv", ["MCID_5f3a", "a b&c=d"]), ("query_key", [1, "2"]), ("dbfrom", ["pubmed", "gene"]),
                            ("term", ["biopython", "a+b c", "é%"]), ("linkname", [["pubmed_pubmed", "pubmed_gene"]]), ("retstart", [None])):
            if p.int(0, 4) == 0 and key not in want:
                value = p.pick(values)
                kw[key] = value
                if value is not None:
                    want[key] = [str(v) for v in value] if isinstance(value, list) else [str(value)]
    for key, own in (("tool", Entrez.tool), ("email", Entrez.email), ("api_key", Entrez.api_key)):
        if p.int(0, 9) == 0 and name != "ecitmatch":  # ecitmatch documents only db and bdata
            kw[key] = "mine"
            want[key] = ["mine"]
        elif own is not None:
            want[key] = [own]
    encoded = urllib.parse.urlencode({k: v if len(v) > 1 else v[0] for k, v in want.items()}, doseq=True)
    many = "id" in want and (len(want["id"]) >= 200 or want["id"][0].count(",") + 1 >= 200)
    want_post = name == "epost" or len(encoded) > 1000 or many
    outcomes = [p.pick(["ok", "ok", "ok", "ok", 500, 502, 503, 429, 400, 404, "unreachable"]) for _ in range(3)]
    body = p.pick([b"<?xml version='1.0'?><eInfoResult/>", b"LOCUS       AY851612\n", "é\n".encode(), b""])
    content_type = p.pick(["text/xml", "text/plain", "text/plain; charset=UTF-8", "application/json"])
    first = len(NET.calls)

    def serve(call):
        outcome = outcomes[min(len(NET.calls) - first - 1, 2)]
        if outcome == "ok":
            return Reply(body, call.url, content_type)
        if outcome == "unreachable":
            raise urllib.error.URLError("unreachable")
        raise urllib.error.HTTPError(call.url, outcome, "error", email.message.Message(), io.BytesIO(b""))

    NET.handler = serve
    shown = ", ".join([repr(a) for a in args] + [f"{k}={v!r}" for k, v in kw.items()])
    harness.note(f"call {step + 1}", f"Entrez.{name}({shown[:300]}); the server answers {outcomes}")
    harness.code(f"handle = Entrez.{name}({shown})  # the server answers {outcomes}", imports=["from Bio import Entrez"])
    tries = 0
    for i, outcome in enumerate(outcomes):
        tries = i + 1
        if outcome == "ok" or (isinstance(outcome, int) and outcome // 100 == 4 and outcome != 429):
            break
    fails = outcomes[tries - 1] != "ok"
    result = error = None
    with harness.rejects(strict=True) as r:
        try:
            result = getattr(Entrez, name)(*args, **kw)
        except urllib.error.URLError as e:  # the server's own error, passed on: not a refusal of the call
            error = e
    sent()
    if not r.ok:
        single_try[0] = False
        return
    calls = NET.calls[first:]
    check(len(calls) == tries, f"Entrez.{name} sends another number of requests than its retry rule gives", "entrez: number of tries",
          f"{tries} requests for the answers {outcomes}", f"{len(calls)} requests", harness.MID)
    check((error is not None) == fails, f"Entrez.{name} does not pass on the error of its last try, or raises after an answer", "entrez: error passed on",
          "an error" if fails else "a result", repr(error) if error else "a result", harness.MID)
    for call in calls:
        base = call.url.split("?")[0]
        check(base == EUTILS + ENTREZ[name], f"Entrez.{name} asks another address than its E-utility", "entrez: address", EUTILS + ENTREZ[name], base)
        got = query_of(call)
        check(got == want, f"Entrez.{name} does not send the parameters it was given", "entrez: parameters sent", want, got)
        check((call.method == "POST") == want_post, f"Entrez.{name} uses {call.method} where NCBI's rule gives {'POST' if want_post else 'GET'}",
              "entrez: GET or POST", "POST" if want_post else "GET", call.method, harness.MID)
    delay = 0.1 if "api_key" in want else 0.37
    if step and single_try[0]:  # after a call that was retried, the gap is the retry's, checked below
        gap = calls[0].when - NET.calls[first - 1].when
        check(gap >= delay - 1e-6, "Two Entrez requests are sent closer together than NCBI's limit on requests per second allows",
              "entrez: requests per second", f"at least {delay} s between requests", f"{gap:.3f} s")
    single_try[0] = len(calls) == 1
    if result is not None:
        with result:
            data = result.read()
        plain = content_type.startswith("text/plain")
        check(data == (body.decode() if plain else body), f"Entrez.{name} returns other data than the server sent", "entrez: data returned",
              body.decode() if plain else body, data)
        if plain:
            check(result.url == calls[-1].url, "The text result of an Entrez call does not carry the address it came from", "entrez: url kept",
                  calls[-1].url, result.url, harness.LOW)
    for i, (before, after) in enumerate(zip(calls, calls[1:])):
        if outcomes[i] == 429:
            gap = after.when - before.when
            check(gap >= delay - 1e-6, "After NCBI answers 'too many requests' (429), Entrez repeats the request at once, without a pause",
                  "entrez: pause after too many requests", f"at least {delay} s before the next try", f"{gap:.3f} s", harness.LOW)


# --------------------------------------------------------------------------- TogoWS

TOGO = "http://togows.dbcls.jp"


class TogoServer:
    def __init__(self, p):
        self.dbs = ["pubmed", "nuccore", "uniprot"][: p.int(1, 3)]
        self.fields = ["title", "au", "seq", "abstract"][: p.int(1, 4)]
        self.formats = ["fasta", "gff", "json"][: p.int(1, 3)]
        self.pairs = [("genbank", "fasta"), ("genbank", "gff"), ("embl", "fasta")][: p.int(1, 3)]
        self.ids = [f"ID{i:03d}" for i in range(p.int(0, 12))]
        self.record = b"record text\n"
        self.posted = None

    def __call__(self, call):
        path = urllib.parse.urlsplit(call.url)
        rest, query = path.path, path.query
        if call.url == TOGO + "/entry":
            return Reply("\n".join(self.dbs).encode(), call.url)
        if call.url == TOGO + "/search":
            return Reply("\n".join(self.dbs).encode(), call.url)
        if call.url == TOGO + "/convert/":
            return Reply("\n".join(f"{a}.{b}" for a, b in self.pairs).encode(), call.url)
        if rest.startswith("/entry/") and query in ("fields", "formats"):
            return Reply("\n".join(self.fields if query == "fields" else self.formats).encode(), call.url)
        if rest.startswith("/search/"):
            if rest.endswith("/count"):
                return Reply(f"{len(self.ids)}\n".encode(), call.url)
            page = re.search(r"/(\d+),(\d+)(\.\w+)?$", rest)
            if page:
                offset, limit = int(page.group(1)), int(page.group(2))
                return Reply("\n".join(self.ids[offset - 1:offset - 1 + limit]).encode(), call.url)
            return Reply("\n".join(self.ids).encode(), call.url)
        if rest.startswith("/convert/"):
            self.posted = call.body
            return Reply(b">converted\nACGT\n", call.url)
        if rest.startswith("/entry/"):
            return Reply(self.record, call.url)
        return not_found(call)


def mode_togows(p):
    TogoWS._search_db_names = TogoWS._entry_db_names = None
    TogoWS._entry_db_fields.clear()
    TogoWS._entry_db_formats.clear()
    TogoWS._convert_formats = []
    TogoWS._open.previous = 0
    server = NET.handler = TogoServer(p)
    imports = ["from Bio import TogoWS"]
    for _ in range(p.int(1, 3)):
        op = p.pick(["entry", "search_count", "search", "search_iter", "convert"])
        harness.feature("togows", op)
        db = p.pick(["pubmed", "nuccore", "uniprot", "other"])
        query = word(p, 10, TEXT.replace("/", ""))
        first = len(NET.calls)
        if op == "entry":
            ident = p.pick(["123", ["1", "22"], "AB 1", "x,y"])
            fmt, field = p.pick([None, "fasta", "gff", "json", "xml"]), p.pick([None, "title", "au", "seq", "ti", "zz"])
            harness.note("call", f"TogoWS.entry({db!r}, {ident!r}, format={fmt!r}, field={field!r})")
            harness.code(f"TogoWS.entry({db!r}, {ident!r}, format={fmt!r}, field={field!r})", imports=imports)
            with harness.rejects(strict=True) as r:
                handle = TogoWS.entry(db, ident, format=fmt, field=field)
            sent()
            supported = db in server.dbs and (not field or field in server.fields or (db == "pubmed" and field == "ti" and "title" in server.fields)) \
                and (not fmt or fmt in server.formats)
            check(r.ok == supported, "TogoWS.entry accepts a database, field or format that the server does not list, or refuses a listed one",
                  "togows: entry support", "accepted" if supported else "refused", "accepted" if r.ok else f"refused: {r.error}", harness.MID)
            if not r.ok:
                continue
            joined = ",".join(ident) if isinstance(ident, list) else ident
            use = "title" if field == "ti" else field
            want = TOGO + f"/entry/{db}/{urllib.parse.quote(joined)}" + (f"/{use}" if use else "") + (f".{fmt}" if fmt else "")
            check(NET.calls[-1].url == want, "TogoWS.entry asks another address than the documented one", "togows: entry address", want, NET.calls[-1].url)
            check(handle.read() == server.record.decode(), "TogoWS.entry returns other text than the server sent", "togows: entry text",
                  server.record.decode(), None)
        elif op == "search_count":
            harness.code(f"print(TogoWS.search_count({db!r}, {query!r}))", imports=imports)
            with harness.rejects(strict=True) as r:
                n = TogoWS.search_count(db, query)
            sent()
            if r.ok:
                check(n == len(server.ids), "TogoWS.search_count returns another number than the server sent", "togows: count", len(server.ids), n)
                tail = NET.calls[-1].url[len(TOGO):]
                check(urllib.parse.unquote(tail) == f"/search/{db}/{query}/count", "TogoWS.search_count asks for another query than it was given",
                      "togows: count address", f"/search/{db}/{query}/count", urllib.parse.unquote(tail))
        elif op == "search":
            offset, limit = p.pick([None, 1, 2, 5, 0, "3", "x"]), p.pick([None, 1, 3, 10, 0, "2"])
            fmt = p.pick([None, "json"])
            harness.code(f"print(TogoWS.search({db!r}, {query!r}, offset={offset!r}, limit={limit!r}, format={fmt!r}).read())", imports=imports)
            with harness.rejects(strict=True) as r:
                handle = TogoWS.search(db, query, offset, limit, fmt)
            sent()
            valid = (offset is None and limit is None) or (offset not in (None, 0, "x") and limit not in (None, 0))
            check(r.ok == valid, "TogoWS.search accepts an offset and limit that its documentation rules out, or refuses a valid pair",
                  "togows: search arguments", "accepted" if valid else "refused", "accepted" if r.ok else f"refused: {r.error}", harness.MID)
            if r.ok:
                want = server.ids if offset is None else server.ids[int(offset) - 1:int(offset) - 1 + int(limit)]
                got = handle.read().split()
                check(got == want, "TogoWS.search returns other identifiers than the requested page holds", "togows: search page", want, got)
        elif op == "search_iter":
            limit, batch = p.pick([None, None, 0, 1, 3, 7, 50]), p.pick([100, 1, 2, 5])
            harness.code(f"print(list(TogoWS.search_iter({db!r}, {query!r}, limit={limit!r}, batch={batch!r})))", imports=imports)
            with harness.rejects(strict=True) as r:
                got = list(TogoWS.search_iter(db, query, limit, batch))
            sent()
            if r.ok:
                want = server.ids if limit is None else server.ids[:limit]
                check(got == want, "TogoWS.search_iter does not return every identifier of the search once, in order", "togows: all pages", want, got)
        else:
            a, b = p.pick(["genbank", "embl", "fasta"]), p.pick(["fasta", "gff", "genbank"])
            data = word(p, 20, TEXT, 0)
            source = io.StringIO(data) if p.bool() else data
            harness.code(f"TogoWS.convert({data!r}, {a!r}, {b!r})", imports=imports)
            with harness.rejects(strict=True) as r:
                TogoWS.convert(source, a, b)
            sent()
            check(r.ok == ((a, b) in server.pairs), "TogoWS.convert accepts a conversion that the server does not list, or refuses a listed one",
                  "togows: convert support", "accepted" if (a, b) in server.pairs else "refused", "accepted" if r.ok else "refused", harness.MID)
            if r.ok:
                check(NET.calls[-1].url == TOGO + f"/convert/{a}.{b}", "TogoWS.convert asks another address than the documented one",
                      "togows: convert address", TOGO + f"/convert/{a}.{b}", NET.calls[-1].url)
                check((NET.calls[-1].body or b"") == data.encode(), "TogoWS.convert does not send the data it was given", "togows: convert data",
                      data.encode(), NET.calls[-1].body)
        spacing(NET.calls[max(first - 1, 0):], 1 / 3 - 1e-6, "TogoWS", "togows")


def spacing(calls, delay, service, tag):
    for before, after in zip(calls, calls[1:]):
        gap = after.when - before.when
        check(gap >= delay, f"Two {service} requests are sent closer together than the service's limit of three requests per second allows",
              f"{tag}: requests per second", f"at least {delay:.3f} s between requests", f"{gap:.3f} s")


# --------------------------------------------------------------------------- KEGG

KEGG = "https://rest.kegg.jp/"


def mode_kegg(p):
    REST._q.previous = 0
    served = b"hsa:10458\tBAIAP2\n"
    NET.handler = lambda call: Reply(served, call.url)
    imports = ["from Bio.KEGG import REST"]
    for _ in range(p.int(1, 3)):
        op = p.pick(["info", "list", "find", "get", "conv", "link"])
        harness.feature("kegg", op)
        first = len(NET.calls)
        want = None  # None: the documentation rules the call out
        if op == "info":
            db = p.pick(["kegg", "pathway", "hsa", "genes"])
            call_, text, want = (lambda: REST.kegg_info(db)), f"REST.kegg_info({db!r})", f"info/{db}"
        elif op == "list":
            db = p.pick(["pathway", "module", "organism", "hsa", ["hsa:10458", "ece:Z5100"], ["cpd:C01290"] * p.int(1, 102)])
            org = p.pick([None, None, "hsa"])
            call_, text = (lambda: REST.kegg_list(db, org)), f"REST.kegg_list({db!r}, {org!r})"
            if isinstance(db, list):
                if org:
                    return  # an organism with a list of entries is not documented either way
                want = "list/" + "+".join(db) if len(db) <= 100 else None
            elif org:
                want = f"list/{db}/{org}" if db in ("pathway", "module") else None
            else:
                want = f"list/{db}"
        elif op == "find":
            db = p.pick(["genes", "compound", "drug"])
            query = p.pick(["shiga+toxin", ["shiga", "toxin"], "C7H10O5", "174.05"])
            option = p.pick([None, None, "formula", "exact_mass", "mol_weight", "bad"])
            call_, text = (lambda: REST.kegg_find(db, query, option)), f"REST.kegg_find({db!r}, {query!r}, {option!r})"
            if option is None:
                want = f"find/{db}/" + ("+".join(query) if isinstance(query, list) else query)
            elif option != "bad" and db in ("compound", "drug"):
                if isinstance(query, list):
                    return
                want = f"find/{db}/{query}/{option}"
        elif op == "get":
            entries = p.pick(["hsa:10458", ["hsa:10458", "ece:Z5100"], ["cpd:C01290"] * p.int(1, 12)])
            option = p.pick([None, None, "aaseq", "ntseq", "mol", "kcf", "image", "kgml", "json", "bad"])
            call_, text = (lambda: REST.kegg_get(entries, option)), f"REST.kegg_get({entries!r}, {option!r})"
            if option != "bad" and not (isinstance(entries, list) and len(entries) > 10):
                want = "get/" + ("+".join(entries) if isinstance(entries, list) else entries) + (f"/{option}" if option else "")
        else:
            target = p.pick(["ncbi-geneid", "uniprot", "eco", "drug", "pubchem", "pathway", "hsa"])
            source = p.pick(["eco", "ncbi-gi", "hsa:10458", ["hsa:10458", "ece:Z5100"], "pubchem", "drug", "compound"])
            option = p.pick([None, None, "turtle", "n-triple", "bad"])
            fn = REST.kegg_conv if op == "conv" else REST.kegg_link
            call_, text = (lambda: fn(target, source, option)), f"REST.kegg_{op}({target!r}, {source!r}, {option!r})"
            joined = "+".join(source) if isinstance(source, list) else source
            outside = ("ncbi-gi", "ncbi-geneid", "uniprot")
            convertible = (target in outside or joined in outside or (target in ("drug", "compound", "glycan") and joined in ("pubchem", "glycan"))
                           or (target in ("pubchem", "glycan") and joined in ("drug", "compound", "glycan")))
            if option != "bad" and (op == "link" or convertible):
                want = f"{op}/{target}/{joined}" + (f"/{option}" if option else "")
        harness.note("call", text)
        harness.code(f"print({text}.url)", imports=imports)
        with harness.rejects(strict=True) as r:
            handle = call_()
        sent()
        check(r.ok == (want is not None), f"KEGG {op}: a call that the documentation rules out is sent, or a documented call is refused",
              f"kegg: {op} accepted", "sent" if want is not None else "refused", "sent" if r.ok else f"refused: {r.error}", harness.MID)
        if not r.ok:
            continue
        check(NET.calls[-1].url == KEGG + want, f"KEGG {op} asks another address than the documented one", f"kegg: {op} address", KEGG + want,
              NET.calls[-1].url)
        data = handle.read()
        image = op == "get" and option == "image"
        check(data == (served if image else served.decode()), f"KEGG {op} returns other data than the server sent", "kegg: data returned")
        spacing(NET.calls[max(first - 1, 0):], 1 / 3 - 1e-6, "KEGG", "kegg")


# --------------------------------------------------------------------------- ExPASy


def mode_expasy(p):
    op = p.pick(["prodoc", "prosite", "prosite_raw", "sprot_raw", "scan"])
    harness.feature("expasy", op)
    ident = p.pick(["PDOC00001", "PS00001", "O23729", "zz"])
    imports = ["from Bio import ExPASy", "from Bio.ExPASy import ScanProsite"]
    if op in ("prodoc", "prosite"):
        fn = ExPASy.get_prodoc_entry if op == "prodoc" else ExPASy.get_prosite_entry
        cgi = f"https://prosite.expasy.org/cgi-bin/prosite/get-{op}-entry"
        NET.handler = lambda call: Reply(b"<html>entry</html>", call.url)
        harness.code(f"ExPASy.get_{op}_entry({ident!r})", imports=imports)
        handle = fn(ident)
        sent()
        check(NET.calls[-1].url == f"{cgi}?{ident}", f"get_{op}_entry asks another address than the documented one", f"expasy: {op} address",
              f"{cgi}?{ident}", NET.calls[-1].url)
        check(handle.read() == "<html>entry</html>" and handle.url == NET.calls[-1].url, f"get_{op}_entry returns other text than the server sent",
              f"expasy: {op} text")
        return
    if op in ("prosite_raw", "sprot_raw"):
        outcome = p.pick(["ok", "ok", 404, 400, 500, "redirect"])
        fn = ExPASy.get_prosite_raw if op == "prosite_raw" else ExPASy.get_sprot_raw
        want_url = f"https://prosite.expasy.org/{ident}.txt" if op == "prosite_raw" else f"http://www.uniprot.org/uniprot/{ident}.txt"

        def serve(call):
            if outcome == "ok":
                return Reply(b"ID   TEST\n//\n", call.url)
            if outcome == "redirect":
                return Reply(b"<html>home</html>", "https://www.expasy.org/")
            raise urllib.error.HTTPError(call.url, outcome, "error", email.message.Message(), io.BytesIO(b""))

        NET.handler = serve
        harness.note("call", f"ExPASy.get_{op}({ident!r}); the server answers {outcome}")
        harness.code(f"ExPASy.get_{op}({ident!r})  # the server answers {outcome}", imports=imports)
        error = handle = None
        try:
            handle = fn(ident)
        except (ValueError, urllib.error.HTTPError) as e:
            error = e
        sent()
        check(NET.calls[-1].url == want_url, f"get_{op} asks another address than the documented one", f"expasy: {op} address", want_url, NET.calls[-1].url)
        missing = outcome == 404 or (op == "sprot_raw" and outcome == 400) or (op == "prosite_raw" and outcome == "redirect")
        if missing:
            check(isinstance(error, ValueError), f"get_{op} does not report a missing entry as the documented ValueError", f"expasy: {op} missing entry",
                  "ValueError", repr(error), harness.MID)
        elif outcome in ("ok", "redirect"):
            check(error is None and handle.read() in ("ID   TEST\n//\n", "<html>home</html>"), f"get_{op} does not return the text that the server sent",
                  f"expasy: {op} text", None, repr(error))
        else:
            check(isinstance(error, urllib.error.HTTPError), f"get_{op} hides a server error", f"expasy: {op} server error", outcome, repr(error), harness.MID)
        return
    matches = [{"sequence_ac": word(p, 6), "start": p.int(1, 500), "stop": p.int(1, 900), "signature_ac": "PS" + str(p.int(10000, 99999)),
                "score": str(p.int(0, 99)), "level": p.pick(["0", "-1"]), "level_tag": p.pick(["(0)", "a<b&c"])} for _ in range(p.int(0, 4))]
    for m in matches:
        for key in [k for k in list(m) if k not in ("start", "stop") and p.int(0, 5) == 0]:
            del m[key]
    n_seq = p.int(0, 5)
    xml = f'<scanprosite_response>\n<matchset n_match="{len(matches)}" n_seq="{n_seq}">\n' + "".join(
        "<match>\n" + "".join(f"<{k}>{escape(str(v))}</{k}>\n" for k, v in m.items()) + "</match>\n" for m in matches) + "</matchset>\n</scanprosite_response>\n"
    seq = word(p, 12, "ACDEFGHIKLMNPQRSTVWY")
    kw = {k: v for k, v in (("skip", p.pick([None, "on"])), ("lineage", p.pick([None, "9606", "a b&c"])), ("max_x", p.pick([None, 2])),
                            ("sig", p.pick([None, "PS50240"]))) if p.bool()}
    mirror = p.pick([ScanProsite.PROSITE_URL, "https://mirror.example.org"])
    NET.handler = lambda call: Reply(xml.encode(), call.url, "text/xml")
    harness.attach("served.xml", xml)
    harness.code(f"handle = ScanProsite.scan({seq!r}, mirror={mirror!r}, **{kw!r})  # the server answers with served.xml", "print(ScanProsite.read(handle))",
                 imports=imports)
    handle = ScanProsite.scan(seq, mirror=mirror, **kw)
    sent()
    call = NET.calls[-1]
    check(call.url.split("?")[0] == f"{mirror}/cgi-bin/prosite/scanprosite/PSScan.cgi", "ScanProsite.scan asks another address than the mirror's scan page",
          "scanprosite: address", f"{mirror}/cgi-bin/prosite/scanprosite/PSScan.cgi", call.url.split("?")[0])
    want = {"seq": [seq], "output": ["xml"], **{k: [str(v)] for k, v in kw.items() if v is not None}}
    check(query_of(call) == want, "ScanProsite.scan does not send the options it was given", "scanprosite: parameters sent", want, query_of(call))
    record = ScanProsite.read(handle)
    check(record.n_match == len(matches) and record.n_seq == n_seq, "A ScanProsite result reads back with other counts than the server sent",
          "scanprosite: counts", (len(matches), n_seq), (record.n_match, record.n_seq))
    check(list(record) == matches, "A ScanProsite result reads back with other matches than the server sent", "scanprosite: matches", matches, list(record))


# --------------------------------------------------------------------------- UniProt


def mode_uniprot(p):
    total = p.int(0, 14)
    everything = [{"primaryAccession": f"P{i:05d}"} for i in range(total)]
    size = harness.setting("batch_size", p.pick([500, 1, 2, 3, 5]), 500)
    count_header = p.int(0, 9) != 0
    query = word(p, 10, TEXT)
    fields = p.pick([None, ["accession"], ["accession", "gene_names"]])
    start_urls = []

    def serve(call):
        q = query_of(call)
        at = int(q.get("cursor", ["0"])[0])
        page = everything[at:at + size]
        headers = {"x-total-results": str(total)} if count_header else {}
        if at + size < total:
            headers["Link"] = f'<https://rest.uniprot.org/uniprotkb/search?cursor={at + size}&size={size}>; rel="next"'
        if "cursor" not in q:
            start_urls.append(call)
        return Reply(json.dumps({"results": page}).encode(), call.url, "application/json", headers)

    NET.handler = serve
    harness.note("server", f"{total} results in pages of {size}" + ("" if count_header else ", without the x-total-results header"))
    harness.code(f"results = UniProt.search({query!r}, fields={fields!r}, batch_size={size})  # the server holds {total} results",
                 imports=["from Bio import UniProt"])
    results = UniProt.search(query, fields=fields, batch_size=size)
    sent()
    want = {"query": [query], "size": [str(size)], "format": ["json"], **({"fields": [",".join(fields)]} if fields else {})}
    check(query_of(start_urls[0]) == want, "UniProt.search does not send the query, fields and page size it was given", "uniprot: parameters sent", want,
          query_of(start_urls[0]))
    if not count_header:
        check(len(results) == 0, "A UniProt search without a result count does not report zero results", "uniprot: no count", 0, len(results), harness.LOW)
        return
    check(len(results) == total, "len() of a UniProt search is not the number of results that the server reports", "uniprot: length", total, len(results))
    model = list(everything)
    taken = 0
    for _ in range(p.int(1, 5)):
        op = p.pick(["index", "slice", "next", "rest"])
        harness.feature("uniprot", op)
        if op == "index":
            i = p.int(-total - 1, total)
            harness.code(f"print(results[{i}])")
            try:
                want_item = model[i]
            except IndexError:
                want_item = IndexError
            try:
                with harness.rejects(IndexError, strict=True) as r:
                    got = results[i]
            except AssertionError as e:  # an assert is not a refusal: the same index works on a list
                got, r = e, None
            if r is not None and not r.ok:
                got = IndexError
            check(got == want_item, "Indexing a UniProt search result gives another item than the same index of the list of all results",
                  "uniprot: index", want_item, got)
        elif op == "slice":
            s = slice(p.pick([None, 0, 1, 3, total, -2]), p.pick([None, 0, 2, 5, total, -1]), p.pick([None, 1, 2, -1]))
            harness.code(f"print(results[{s.start}:{s.stop}:{s.step}])")
            try:
                got = results[s]
            except AssertionError:
                check(False, "A UniProt search result refuses a slice that a list accepts", "uniprot: slice accepted", model[s], "AssertionError", harness.MID)
            check(got == model[s], "Slicing a UniProt search result gives other items than the same slice of the list of all results",
                  "uniprot: slice", model[s], got)
        elif op == "next":
            harness.code("print(next(results, None))")
            got = next(results, None)
            want_item = model[taken] if taken < total else None
            taken = min(taken + 1, total)
            check(got == want_item, "next() on a UniProt search result skips or repeats a result", "uniprot: next", want_item, got)
        else:
            harness.code("print(list(results))")
            got = list(results)
            check(got == model[taken:], "Iterating a UniProt search result does not give every remaining result once, in order", "uniprot: iteration",
                  model[taken:], got)
            taken = total
    sent()


# --------------------------------------------------------------------------- wwPDB

PDB_SERVER = "https://files.wwpdb.org"
CODES = ["1abc", "2xyz", "3def", "104l", "4hhb"]
LAYOUT = {"pdb": ("pdb", "pdb{c}.ent.gz", "pdb{c}.ent"), "mmCif": ("mmCIF", "{c}.cif.gz", "{c}.cif"), "xml": ("XML", "{c}.xml.gz", "{c}.xml")}


class PdbServer:
    """The wwPDB file server: current and obsolete entries, bundles, assemblies and the status lists."""

    def __init__(self, p):
        self.current = [c for c in CODES if p.int(0, 3)]
        self.obsolete = [c for c in CODES if c not in self.current and p.bool()]
        self.added = [c for c in self.current if p.int(0, 2) == 0]
        self.modified = [c for c in self.current if c not in self.added and p.int(0, 2) == 0]
        self.newly_obsolete = [c for c in self.obsolete if p.bool()]
        self.assemblies = [(c, str(n + 1)) for c in self.current for n in range(p.int(0, 2))]
        self.version = 1

    def content(self, name):
        return f"{name} version {self.version}\nsecond line\n".encode()

    def __call__(self, call):
        url = call.url
        if url == "https://search.rcsb.org/rcsbsearch/v2/query":
            return Reply(json.dumps({"result_set": [{"identifier": f"{c.upper()}-{n}"} for c, n in self.assemblies]}).encode(), url, "application/json")
        mmtf = re.fullmatch(r"http://mmtf\.rcsb\.org/v1\.0/full/(\w{4})", url)
        if mmtf:
            return Reply(gzip.compress(self.content(mmtf.group(1) + ".mmtf")), url) if mmtf.group(1) in self.current else not_found(call)
        if not url.startswith(PDB_SERVER + "/pub/pdb/"):
            return not_found(call)
        path = url[len(PDB_SERVER + "/pub/pdb/"):]
        status = {"data/status/latest/added.pdb": self.added, "data/status/latest/modified.pdb": self.modified,
                  "data/status/latest/obsolete.pdb": self.newly_obsolete}
        if path in status:
            return Reply("".join(c + "\n" for c in status[path]).encode(), url)
        if path == "derived_data/index/entries.idx":
            return Reply(("IDCODE, HEADER, ACCESSION DATE, COMPOUND, SOURCE, AUTHOR LIST, RESOLUTION, EXPERIMENT TYPE (IF NOT X-RAY)\n"
                          "------- ------- --------------- --------- ------- ------------ ----------- ---------------------------\n"
                          + "".join(f"{c.upper()}\tHYDROLASE\t01/01/90\tTITLE\n" for c in self.current)).encode(), url)
        if path == "data/status/obsolete.dat":
            return Reply((" LIST OF OBSOLETE COORDINATE ENTRIES AND SUCCESSORS\n"
                          + "".join(f"OBSLTE    31-JUL-94 {c.upper()}      {CODES[0].upper()}\n" for c in self.obsolete)).encode(), url)
        if path == "derived_data/pdb_seqres.txt":
            return Reply(self.content("seqres"), url)
        m = re.fullmatch(r"data/structures/(divided|obsolete)/(pdb|mmCIF|XML)/(\w\w)/([\w.]+)\.gz", path)
        if m:
            held = self.current if m.group(1) == "divided" else self.obsolete
            for code in held:
                for kind, archive, final in LAYOUT.values():
                    if kind == m.group(2) and m.group(3) == code[1:3] and m.group(4) + ".gz" == archive.format(c=code):
                        return Reply(gzip.compress(self.content(final.format(c=code))), url)
            return not_found(call)
        m = re.fullmatch(r"compatible/pdb_bundle/(\w\w)/(\w{4})/(\w{4})-pdb-bundle\.tar\.gz", path)
        if m and m.group(2) == m.group(3) and m.group(2) in self.current and m.group(1) == m.group(2)[1:3]:
            return Reply(gzip.compress(self.content(m.group(2) + "-pdb-bundle.tar")), url)
        m = re.fullmatch(r"data/assemblies/mmCIF/all/(\w{4})-assembly(\d+)\.cif\.gz", path) or re.fullmatch(r"data/biounit/PDB/all/(\w{4})\.pdb(\d+)\.gz", path)
        if m and (m.group(1), m.group(2)) in self.assemblies:
            return Reply(gzip.compress(self.content(path.rsplit("/", 1)[1][:-3])), url)
        return not_found(call)


def read(path):
    with open(path, "rb") as fh:
        return fh.read()


def mode_pdb(p):
    server = NET.handler = PdbServer(p)
    root = tempfile.mkdtemp(prefix="biofuzz-pdb-")
    quiet = io.StringIO()
    try:
        with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            pdb_steps(p, server, root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def pdb_steps(p, server, root):
    local = os.path.join(root, "pdb")
    os.makedirs(local)
    own_obsolete = p.bool()
    pl = PDBList(pdb=local, obsolete_pdb=os.path.join(root, "old") if own_obsolete else None, verbose=p.bool())
    pl.flat_tree = harness.setting("flat_tree", p.int(0, 3) == 3, False)
    obsolete_dir = os.path.join(root, "old") if own_obsolete else os.path.join(local, "obsolete")
    harness.note("server", f"current {server.current}, obsolete {server.obsolete}, added {server.added}, modified {server.modified}, "
                           f"newly obsolete {server.newly_obsolete}, assemblies {server.assemblies}")
    imports = ["from Bio.PDB.PDBList import PDBList"]
    harness.code(f"pl = PDBList(pdb='pdb'); pl.flat_tree = {pl.flat_tree}", imports=imports)

    def folder(code, obsolete=False, pdir=None):
        if pdir:
            return pdir
        base = obsolete_dir if obsolete else local
        return base if pl.flat_tree else os.path.join(base, code[1:3])

    for _ in range(p.int(1, 4)):
        op = p.pick(["retrieve", "retrieve", "many", "lists", "assembly", "all_assemblies", "everything", "all_obsolete", "update", "seqres"])
        harness.feature("pdb", op)
        fmt = harness.setting("file_format", p.pick([None, "mmCif", "pdb", "xml", "bundle", "mmtf"]), None)
        first = len(NET.calls)
        if op == "retrieve":
            code = p.pick(CODES)
            given = code.upper() if p.bool() else code
            obsolete, overwrite = p.int(0, 3) == 3, p.bool()
            pdir = os.path.join(root, "chosen") if p.int(0, 3) == 3 else None
            harness.code(f"print(pl.retrieve_pdb_file({given!r}, obsolete={obsolete}, pdir={'None' if pdir is None else repr('chosen')}, "
                         f"file_format={fmt!r}, overwrite={overwrite}))")
            use = fmt or "mmCif"
            final_name = {"mmtf": f"{code}.mmtf", "bundle": f"{code}-pdb-bundle.tar"}.get(use) or LAYOUT[use][2].format(c=code)
            want_path = os.path.join(folder(code, obsolete, pdir), final_name)
            had = read(want_path) if os.path.exists(want_path) else None
            if p.bool():
                server.version += 1
            held = (server.obsolete if obsolete and use in LAYOUT else server.current)
            got = pl.retrieve_pdb_file(given, obsolete=obsolete, pdir=pdir, file_format=fmt, overwrite=overwrite)
            sent()
            if had is not None and not overwrite:
                check(got == want_path and read(want_path) == had and len(NET.calls) == first,
                      "retrieve_pdb_file downloads again, or changes a file that exists, without overwrite=True", "pdb: existing file kept", want_path, got,
                      harness.MID)
            elif code in held:
                check(got == want_path, "retrieve_pdb_file saves a structure in another place than the documented one", "pdb: file path", want_path, got)
                check(os.path.exists(want_path) and read(want_path) == server.content(final_name),
                      "The file that retrieve_pdb_file saves does not hold what the server sent", "pdb: file content", server.content(final_name),
                      read(want_path) if os.path.exists(want_path) else "no file")
                left = [f for f in os.listdir(os.path.dirname(want_path)) if f.endswith(".gz")]
                check(not left, "retrieve_pdb_file leaves the compressed download next to the structure", "pdb: download removed", [], left, harness.LOW)
            else:
                check(got is None, "retrieve_pdb_file returns a path for an entry that the server does not have", "pdb: missing entry", None, got)
                check(had is not None or not os.path.exists(want_path), "retrieve_pdb_file leaves a file for an entry that the server does not have",
                      "pdb: no file for a missing entry", priority=harness.MID)
        elif op == "many":
            codes = [c for c in CODES if p.bool()]
            use = fmt or "mmCif"
            harness.code(f"pl.download_pdb_files({codes!r}, file_format={fmt!r})")
            pl.download_pdb_files(codes, file_format=fmt, max_num_threads=1)
            sent()
            for code in codes:
                if code in server.current:
                    final_name = {"mmtf": f"{code}.mmtf", "bundle": f"{code}-pdb-bundle.tar"}.get(use) or LAYOUT[use][2].format(c=code)
                    check(os.path.exists(os.path.join(folder(code), final_name)), "download_pdb_files does not save an entry that the server has",
                          "pdb: every file downloaded", final_name)
        elif op == "lists":
            harness.code("print(pl.get_recent_changes(), pl.get_all_entries(), pl.get_all_obsolete())")
            got = pl.get_recent_changes()
            check(got == [server.added, server.modified, server.newly_obsolete], "get_recent_changes returns other lists than the server's status files",
                  "pdb: recent changes", [server.added, server.modified, server.newly_obsolete], got)
            got = pl.get_all_entries()
            check(got == [c.upper() for c in server.current], "get_all_entries returns other codes than the server's index", "pdb: all entries",
                  [c.upper() for c in server.current], got)
            got = pl.get_all_obsolete()
            check(got == [c.upper() for c in server.obsolete], "get_all_obsolete returns other codes than the server's list of obsolete entries",
                  "pdb: all obsolete", [c.upper() for c in server.obsolete], got)
        elif op == "assembly":
            code, num = p.pick(CODES), p.pick(["1", "2", 1])
            afmt = harness.setting("assembly file_format", p.pick([None, "mmCif", "pdb", "mmcif", "PDB"]), None)
            overwrite = p.bool()
            harness.code(f"print(pl.retrieve_assembly_file({code!r}, {num!r}, file_format={afmt!r}, overwrite={overwrite}))")
            name = f"{code}.pdb{num}" if (afmt or "mmCif").lower() == "pdb" else f"{code}-assembly{num}.cif"
            want_path = os.path.join(folder(code), name)
            had = os.path.exists(want_path)
            got = pl.retrieve_assembly_file(code, num, file_format=afmt, overwrite=overwrite)
            sent()
            if (code, str(num)) in server.assemblies or had:
                check(got == want_path and os.path.exists(want_path), "retrieve_assembly_file does not save an assembly that the server has",
                      "pdb: assembly saved", want_path, got)
                if not had or overwrite:
                    check(read(want_path) == server.content(name), "The assembly file does not hold what the server sent", "pdb: assembly content")
            else:
                check(got is None or os.path.exists(got), "retrieve_assembly_file returns the path of a file that it did not save, for an assembly "
                      "that the server does not have", "pdb: missing assembly", "None, as retrieve_pdb_file returns", got, harness.MID)
        elif op == "all_assemblies":
            listfile = os.path.join(root, "assemblies.txt") if p.bool() else None
            afmt = p.pick([None, "pdb"])
            harness.code("print(pl.get_all_assemblies())", f"pl.download_all_assemblies(listfile={'None' if listfile is None else repr('assemblies.txt')}, "
                         f"file_format={afmt!r})")
            got = pl.get_all_assemblies()
            check(got == server.assemblies, "get_all_assemblies returns other assemblies than the server's search result", "pdb: assembly list",
                  server.assemblies, got)
            pl.download_all_assemblies(listfile=listfile, file_format=afmt, max_num_threads=1)
            sent()
            for code, num in server.assemblies:
                name = f"{code}.pdb{num}" if afmt == "pdb" else f"{code}-assembly{num}.cif"
                check(os.path.exists(os.path.join(folder(code), name)), "download_all_assemblies does not save an assembly that the server lists",
                      "pdb: every assembly downloaded", name)
            if listfile:
                want = [f"{code}.{num}" for code, num in server.assemblies]
                got = read(listfile).decode().split() if os.path.exists(listfile) else None
                check(got == want, "The list file of download_all_assemblies does not name the assemblies that were downloaded", "pdb: assembly list file",
                      want, got)
        elif op in ("everything", "all_obsolete"):
            listfile = os.path.join(root, f"{op}.txt") if p.bool() else None
            fn = pl.download_entire_pdb if op == "everything" else pl.download_obsolete_entries
            harness.code(f"pl.{fn.__name__}(listfile={'None' if listfile is None else repr(op + '.txt')}, file_format={fmt!r})")
            fn(listfile=listfile, file_format=fmt, max_num_threads=1)  # one thread: the same order every time
            sent()
            codes = server.current if op == "everything" else server.obsolete
            use = fmt or "mmCif"
            for code in codes:
                if use in LAYOUT:
                    path = os.path.join(folder(code, op == "all_obsolete"), LAYOUT[use][2].format(c=code))
                    check(os.path.exists(path), f"{fn.__name__} does not save an entry that the server lists", f"pdb: {op} downloaded", path)
            if listfile:
                got = read(listfile).decode().split() if os.path.exists(listfile) else None
                check(got == [c.upper() for c in codes], f"The list file of {fn.__name__} does not name the entries of the server's list",
                      f"pdb: {op} list file", [c.upper() for c in codes], got)
        elif op == "update":
            use = harness.setting("update file_format", p.pick([None, "mmCif", "pdb", "xml"]), None) or "mmCif"
            with_assemblies = p.bool()
            mirrored = [c for c in server.modified + server.newly_obsolete if p.bool()]  # entries that the local copy already holds
            was_current = list(server.current)
            server.current = was_current + [c for c in server.newly_obsolete if c not in was_current]
            for code in mirrored:
                pl.retrieve_pdb_file(code, file_format=use)
            server.current = was_current
            server.version += 1
            names = {c: LAYOUT[use][2].format(c=c) for c in CODES}
            harness.note("local copy before the update", mirrored)
            harness.code(f"# the local copy holds {mirrored}; then the server changes the modified entries",
                         f"pl.update_pdb(file_format={use!r}, with_assemblies={with_assemblies})")
            pl.update_pdb(file_format=use, with_assemblies=with_assemblies)
            sent()
            for code in server.added + server.modified:
                path = os.path.join(folder(code), names[code])
                check(os.path.exists(path), "update_pdb does not download an entry that the server lists as added or modified", "pdb: update downloads", path)
                check(read(path) == server.content(names[code]), "After update_pdb, a modified entry still has its old content in the local copy",
                      "pdb: update refreshes modified entries", server.content(names[code]), read(path))
                if with_assemblies:
                    for c, num in server.assemblies:
                        if c == code:
                            name = f"{code}.pdb{num}" if use == "pdb" else f"{code}-assembly{num}.cif"
                            check(os.path.exists(os.path.join(folder(code), name)) or use == "xml",
                                  "update_pdb(with_assemblies=True) does not download the assemblies of a new entry", "pdb: update downloads assemblies", name)
            for code in server.newly_obsolete:
                if code in mirrored:
                    old, new = os.path.join(folder(code), names[code]), os.path.join(folder(code, obsolete=True), names[code])
                    check(os.path.exists(new) and not os.path.exists(old), "update_pdb leaves an obsolete entry among the current entries of the local copy",
                          "pdb: update moves obsolete entries", f"{names[code]} moved to the obsolete folder",
                          "still among the current entries" if os.path.exists(old) else "gone")
        else:
            target = os.path.join(root, "seqres.txt")
            harness.code("pl.get_seqres_file('seqres.txt')")
            pl.get_seqres_file(target)
            check(read(target) == server.content("seqres"), "get_seqres_file saves other content than the server sent", "pdb: seqres")


# --------------------------------------------------------------------------- AlphaFold

CIF = """data_AF-{q}-F1
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
{rows}#
"""


def mode_alphafold(p):
    qualifier = p.pick(["P00520", "Q5VSL9", "A0A0C5B5G6"])
    count = p.int(0, 3)
    atoms = p.int(1, 6)
    rows = "".join(f"ATOM {i + 1} C CA . GLY A 1 {i + 1} ? {i * 3.8:.3f} 0.000 1.000 1.00 90.00 {i + 1} A 1\n" for i in range(atoms))
    cif = CIF.format(q=qualifier, rows=rows).encode()
    predictions = [{"entryId": f"AF-{qualifier}-F{i + 1}", "cifUrl": f"https://alphafold.ebi.ac.uk/files/AF-{qualifier}-F{i + 1}-model_v4.cif"}
                   for i in range(count)]

    def serve(call):
        if call.url == f"https://alphafold.com/api/prediction/{qualifier}":
            return Reply(json.dumps(predictions).encode(), call.url, "application/json")
        if any(call.url == pred["cifUrl"] for pred in predictions):
            return Reply(cif, call.url)
        return not_found(call)

    NET.handler = serve
    root = tempfile.mkdtemp(prefix="biofuzz-af-")
    harness.note("server", f"{count} predictions for {qualifier}, {atoms} atoms each")
    harness.code(f"print(list(alphafold_db.get_predictions({qualifier!r})))", f"print(list(alphafold_db.get_structural_models_for({qualifier!r}, directory='af')))",
                 imports=["from Bio.PDB import alphafold_db"])
    try:
        got = list(alphafold_db.get_predictions(qualifier))
        check(got == predictions, "get_predictions returns other predictions than the server sent", "alphafold: predictions", predictions, got)
        order = p.pick(["download first", "models first"])
        if order == "download first":
            for pred in predictions:
                path = alphafold_db.download_cif_for(pred, directory=root)
                want = os.path.join(root, pred["cifUrl"].rsplit("/", 1)[1])
                check(path == want and read(path) == cif, "download_cif_for does not save the file that the server sent under its own name",
                      "alphafold: file saved", want, path)
            before = len(NET.calls)
            with contextlib.redirect_stdout(io.StringIO()):
                for pred in predictions:
                    alphafold_db.download_cif_for(pred, directory=root)
            check(len(NET.calls) == before, "download_cif_for downloads a file again that it already saved", "alphafold: no second download",
                  priority=harness.MID)
        models = list(alphafold_db.get_structural_models_for(qualifier, directory=root))
        sent()
        check(len(models) == count, "get_structural_models_for does not give one structure for each prediction", "alphafold: one model per prediction",
              count, len(models))
        for model in models:
            n = len(list(model.get_atoms()))
            check(n == atoms, "A structure from get_structural_models_for has another number of atoms than the downloaded file", "alphafold: atoms", atoms, n)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------- BLAST

BLAST_OPTIONS = {"auto_format": ["Semiauto"], "composition_based_statistics": [1], "db_genetic_code": [1], "entrez_query": ["all[filter]", "a b&c"],
                 "expect": [0.001, 1000], "filter": ["L", "none"], "gapcosts": ["11 1"], "genetic_code": [1, 11], "hitlist_size": [5, 5000],
                 "matrix_name": ["BLOSUM62"], "nucl_penalty": [-3], "nucl_reward": [2], "megablast": ["on"], "word_size": [11, 28], "lcase_mask": ["yes"],
                 "perc_ident": [95], "service": ["plain", "megablast"], "threshold": [11], "short_query": [True, False], "query_from": [1], "query_to": [20]}
FORMAT_OPTIONS = {"alignments": [10], "descriptions": [10], "alignment_view": ["Pairwise"], "expect_low": [0.0], "expect_high": [1.0], "ncbi_gi": ["on"],
                  "show_overview": ["on"], "format_object": ["Alignment"], "results_file": ["on"], "format_entrez_query": ["x[orgn]"]}
PUT = {"entrez_query": "(none)", "expect": 10.0, "hitlist_size": 50}
GET = {"alignments": 500, "descriptions": 500, "format_type": "XML"}
NCBI = "https://blast.ncbi.nlm.nih.gov/Blast.cgi"


class StillPolling(Exception):
    """The server sent the results three requests ago and the client still asks."""


def mode_blast(p):
    new = harness.setting("implementation", p.pick(["Bio.Blast.qblast", "Bio.Blast.NCBIWWW.qblast"]), "Bio.Blast.qblast") == "Bio.Blast.qblast"
    module = Bio.Blast if new else NCBIWWW
    module.qblast.previous = 0
    module.email, module.tool = p.pick([None, "user@example.org"]), "biopython"
    program = p.pick(["blastn", "blastn", "blastp", "blastx", "tblastn", "tblastx", "megablast"])
    database = p.pick(["nt", "nr", "refseq_rna"])
    sequence = word(p, 40, "ACGT", 1)
    url_base = harness.setting("url_base", p.pick([NCBI, NCBI, "https://blast.example.org/Blast.cgi"]), NCBI)
    kw = {}
    for name, values in list(BLAST_OPTIONS.items()) + list(FORMAT_OPTIONS.items()):
        if p.int(0, 5) == 0:
            kw[name] = p.pick(values)
    fmt = harness.setting("format_type", p.pick(["XML", "XML", "Text", "Tabular", "HTML", "XML2"]) if new else p.pick(["XML", "XML", "Text"]), "XML")
    kw["format_type"] = fmt
    if p.int(0, 7) == 0:
        kw["password"] = "secret"
    rid = p.pick(["ABC123XYZ", "ABC123XYZ", "", None])
    rtoe = p.pick(["12", "12", "0", "soon", None])
    message = p.pick([None, '<div class="error msInf">Bad query</div>', '<p class="error">Too long</p>', "Message ID#24 Error"])
    waits = p.int(0, 3)
    final = {"XML": b"<?xml version=\"1.0\"?>\n<BlastOutput/>\n", "HTML": b"<!DOCTYPE html PUBLIC>\n<html>results</html>\n", "XML2": b"PK\x03\x04zip",
             "Text": b"<p><!--\nQBlastInfoBegin\n\tStatus=READY\nQBlastInfoEnd\n--><p>\n<PRE>\nBLASTN\n", "Tabular": b"<p><!--\nQBlastInfoBegin\n\tStatus=READY\n"}[fmt]
    if new:
        waiting = b"<!DOCTYPE html>\n<html>wait</html>\n" if fmt != "HTML" else b"<!DOCTYPE html>\n<title>NCBI Blast:</title>\n"
    else:
        waiting = p.pick([b"<!--\nQBlastInfoBegin\n\tStatus=WAITING\nQBlastInfoEnd\n-->\n", b"\n\n"])
    polls = []

    def serve(call):
        q = query_of(call)
        if q.get("CMD") == ["Put"]:
            page = "<html>\n" + (f"    RID = {rid}\n" if rid is not None else "") + (f"    RTOE = {rtoe}\n" if rtoe is not None else "") + (message or "") + "\n</html>\n"
            return Reply(page.encode(), call.url, "text/html")
        polls.append(call)
        if len(polls) > waits + 3:
            raise StillPolling
        return Reply(waiting if len(polls) <= waits else final, call.url)

    NET.handler = serve
    shown = ", ".join(f"{k}={v!r}" for k, v in kw.items())
    name = "Blast.qblast" if new else "NCBIWWW.qblast"
    harness.note("call", f"{name}({program!r}, {database!r}, {sequence!r}, url_base={url_base!r}, {shown})")
    harness.note("server", f"answers RID = {rid!r}, RTOE = {rtoe!r}, then {waits} times 'not ready', then the results")
    harness.code(f"stream = {name}({program!r}, {database!r}, {sequence!r}, url_base={url_base!r}, {shown})",
                 imports=["from Bio import Blast", "from Bio.Blast import NCBIWWW"])
    endless = False
    with harness.rejects(strict=True) as r:
        try:
            stream = module.qblast(program, database, sequence, url_base=url_base, **kw)
        except StillPolling:
            endless = True
    sent()
    check(not endless, f"{name} keeps asking for the results after the server sent them, without end", "blast: polling ends",
          f"the results after {waits + 1} requests", f"{len(polls)} requests and no result")
    valid = program != "megablast" and rid and rtoe in ("12", "0")
    check(r.ok == bool(valid), f"{name} accepts a program or a submission answer that it documents as an error, or refuses a valid one", "blast: accepted",
          "accepted" if valid else "refused", "accepted" if r.ok else f"refused: {r.error}", harness.MID)
    if not r.ok:
        return
    put = {k.upper(): v for k, v in {**PUT, **{k: v for k, v in kw.items() if k in BLAST_OPTIONS}}.items()}
    put.update(PROGRAM=program, DATABASE=database, QUERY=sequence, CMD="Put")
    short = put.pop("SHORT_QUERY", None)
    if short and program == "blastn":
        if len(sequence) < 31:  # the documented stand-in for NCBI's short-query adjustment
            put.update(EXPECT=1000, WORD_SIZE=7, NUCL_REWARD=1)
            put.pop("FILTER", None), put.pop("LCASE_MASK", None)
    elif short is not None:
        put["SHORT_QUERY_ADJUST"] = short
    if url_base == NCBI:
        put["tool"] = "biopython"
        if module.email:
            put["email"] = module.email
    want_put = {k: [str(v)] for k, v in put.items()}
    got_put = query_of(NET.calls[0])
    check(got_put == want_put, f"{name} does not submit the search with the options it was given", "blast: options submitted", want_put, got_put)
    get = {k.upper(): v for k, v in {**GET, **{k: v for k, v in kw.items() if k in FORMAT_OPTIONS or k == "format_type"}}.items()}
    if "service" in kw:
        get["SERVICE"] = kw["service"]
    get.update(RID=rid, CMD="Get")
    want_get = {k: [str(v)] for k, v in get.items()}
    check(all(query_of(c) == want_get for c in polls), f"{name} does not ask for the results with the options it was given", "blast: result options",
          want_get, query_of(polls[-1]))
    check(all(c.url == url_base and c.method == "POST" for c in NET.calls), f"{name} sends a request to another address than url_base", "blast: address",
          url_base, [c.url for c in NET.calls])
    check(len(polls) == waits + 1, f"{name} asks for the results another number of times than the server needed", "blast: number of polls", waits + 1,
          len(polls), harness.MID)
    for i, (before, after) in enumerate(zip(polls, polls[1:])):
        gap, limit = after.when - before.when, 60 if url_base == NCBI else 20
        check(gap >= limit - 1e-6, f"{name} asks NCBI for unfinished results more often than NCBI allows (once a minute)", "blast: pause between polls",
              f"at least {limit} s", f"{gap:.1f} s", harness.MID)
    data = stream.read()
    check(data == (final if new else final.decode()), f"{name} returns other results than the server sent", "blast: results", final, data)
    if new:
        check(stream.rid == rid and stream.rtoe == int(rtoe), "The result of Blast.qblast does not carry the request id and the estimated time of the search",
              "blast: rid and rtoe", (rid, int(rtoe)), (stream.rid, stream.rtoe), harness.LOW)


MODES = {"entrez": mode_entrez, "togows": mode_togows, "kegg": mode_kegg, "expasy": mode_expasy, "uniprot": mode_uniprot, "pdb": mode_pdb,
         "alphafold": mode_alphafold, "blast": mode_blast}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(list(MODES))
    harness.feature("mode", mode)
    NET.reset()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a missing e-mail address, an unlisted database
        MODES[mode](p)


def seeds():
    return [bytes([(j * 37 + i * 11 + k) % 256 for k in range(8 + 6 * j)]) + bytes([mode]) for mode in range(len(MODES)) for j in range(10) for i in range(2)]


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=20)
