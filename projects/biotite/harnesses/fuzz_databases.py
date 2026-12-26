#!/usr/bin/env python3
"""Fuzz Biotite's clients of online databases against servers that live inside the harness.

``biotite.database`` downloads files and runs searches at the RCSB PDB, the AlphaFold database,
UniProt, NCBI Entrez and PubChem. No request leaves the process here (see ``fakeweb.py``): a
stand-in server gets each request and answers in the layout of the real service, with content that
the harness chose. So the harness sees both sides: what the client asks for and what it makes of
the answer.

Each input picks one client:

1. ``rcsb_search``: a small PDB lives in the stand-in server, which evaluates the query that it
   gets. ``search`` and ``count`` must give the entries that match the query as it was written with
   Biotite's query objects (operators, negation, ``&`` and ``|``, sorting, ranges, groups).
2. ``rcsb_fetch``, ``afdb_fetch``, ``uniprot_fetch``, ``entrez_fetch``, ``pubchem_fetch``: each
   requested entry is asked for once at the address of its format; the result holds the served
   content; a file that exists is kept unless ``overwrite`` is set; an unknown entry is a
   ``RequestError``.
3. ``uniprot_search`` and ``entrez_search``: the query text keeps the meaning of the query objects,
   the server gets the chosen database and number, and the result holds the identifiers of the
   answer.
4. ``pubchem_search``: every kind of query reaches the address and the values of its search, and
   the pause between requests follows the load that the server reports.
"""

import gzip
import io
import itertools
import json
import os
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import btgen
import numpy as np
import requests

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.database as database
    import biotite.database.afdb as afdb
    import biotite.database.entrez as entrez
    import biotite.database.pubchem as pubchem
    import biotite.database.rcsb as rcsb
    import biotite.database.uniprot as uniprot
    import biotite.sequence as seq
    import biotite.setup_ccd as setup_ccd
    import biotite.structure.info as info
    import biotite.structure.io.mol as mol
    import biotite.structure.io.pdbx as pdbx

import fakeweb
from fakeweb import WEB, Reply

btgen.use_ccd()
IMPORTS = ["import biotite.database.rcsb as rcsb", "import biotite.database.afdb as afdb", "import biotite.database.uniprot as uniprot", "import biotite.database.entrez as entrez",
           "import biotite.database.pubchem as pubchem", "import datetime", "from numpy import array"]
WHY = ("Scripts use these clients to collect their input data. A search that asks the server for something else than the query says, or a "
       "download that returns the content of another entry, gives data that looks valid and is wrong.")
RequestError = database.RequestError
WORK: list = []  # the folder of the current input


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    WEB.reset()
    entrez.set_api_key(None)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    WORK[:] = [tempfile.mkdtemp(prefix="biofuzz-db-")]
    try:
        mode(p)
    finally:
        shutil.rmtree(WORK[0], ignore_errors=True)


def page(p, lines: int = 6) -> str:
    """Text of a served file."""
    return "".join(btgen.letters(p, "ACGTNacdefghik 0123456789.;_-", 1, 30) + "\n" for _ in range(p.int(1, lines)))


# --------------------------------------------------------------------------- downloads


def downloads(p, name, ids, known, fetch, file_name, binary, requests_of, code, error_ok=lambda i: False, errors=(RequestError,)):
    """Run one ``fetch`` and check the result against the entries that the server holds.

    ``known`` maps an identifier to served content, ``file_name`` gives the expected file name,
    ``requests_of`` the requests that the download of one entry takes, ``fetch(ids, path,
    overwrite)`` calls Biotite. ``error_ok`` names identifiers that the client may refuse.
    """
    single = len(ids) == 1 and p.bool()
    overwrite = p.int(0, 3) == 3
    where = p.pick([None, "folder", "new folder", "old files"])
    folder = None if where is None else Path(WORK[0], "a", "b") if where == "new folder" else Path(WORK[0])
    old = {}
    if where == "old files":
        for i in dict.fromkeys(ids):
            kind = p.pick(["full", "none", "empty"])
            if kind != "none":
                old[i] = "old content\n" if kind == "full" else ""
                mode, text = ("wb", old[i].encode()) if binary else ("w", old[i])
                with open(folder / file_name(i), mode) as f:
                    f.write(text)
    harness.note("identifiers", ids)
    harness.note("target", where)
    harness.note("files before the call", old)
    harness.note("overwrite", overwrite)
    harness.code(f"# the server knows {sorted(map(str, known))}", code.format(ids=repr(ids[0] if single else ids), path="None" if folder is None else repr("downloads"), overwrite=overwrite), imports=IMPORTS)
    harness.feature(name, where, overwrite, single, len(ids))

    # What must happen, entry by entry.
    have = {i: bool(text) for i, text in old.items()}
    expected_calls, expected, failure = [], [], None
    for i in ids:
        if folder is not None and have.get(i) and not overwrite:
            expected.append(old[i] if i in old and i not in [e for e, _ in expected_calls] else known[i])
            continue
        expected_calls.append((i, requests_of(i)))
        if i not in known:
            failure = i
            break
        have[i] = True
        expected.append(known[i])

    try:
        result = fetch(ids[0] if single else ids, folder, overwrite)
    except errors as e:
        check(failure is not None, f"{name} reports a request error for entries that the server holds", f"{name}: error for a known entry", "the content", repr(e))
        return
    except (ValueError, TypeError) as e:
        if not harness.is_refusal(e) or not any(error_ok(i) for i in ids):
            raise
        return
    want_calls = [c for _, calls in expected_calls for c in calls]
    got_calls = [(c.method, c.url, c.params or c.form) for c in WEB.calls]
    check(failure is None, f"{name} returns although the server does not hold an entry", f"{name}: unknown entry accepted", f"RequestError for {failure!r}", repr(result))
    check(got_calls == want_calls, f"{name} does not send one request per entry that it has to download, at the address of the format", f"{name}: requests", want_calls, got_calls)
    check(isinstance(result, list) != single, f"{name} returns a list for a single identifier, or a single object for a list", f"{name}: single or list", priority=harness.MID)
    results = [result] if single else result
    got = []
    for i, r in zip(ids, results):
        if folder is None:
            check(isinstance(r, io.BytesIO if binary else io.StringIO), f"{name} returns the wrong kind of file object for the format", f"{name}: kind of file object",
                  "BytesIO" if binary else "StringIO", type(r).__name__, harness.MID)
            got.append(r.getvalue())
        else:
            check(Path(r) == folder / file_name(i), f"{name} does not name the file after the identifier and the format", f"{name}: file name", str(folder / file_name(i)), str(r), harness.MID)
            got.append(Path(r).read_bytes() if binary else Path(r).read_text())
    want = [w.encode() if binary and isinstance(w, str) else w for w in expected]
    check(got == want, f"{name} does not give the content that the server holds for each identifier (a file that exists stays unless overwrite is set)", f"{name}: content", want, got)


def some_ids(p, known: list, unknown: list) -> list:
    ids = [p.pick(known) for _ in range(p.int(1, 4))]
    if p.int(0, 7) == 7:
        ids.insert(p.int(0, len(ids)), p.pick(unknown))
    return ids


def mode_rcsb_fetch(p):
    fmt = p.pick(["cif", "pdb", "bcif", "fasta", "pdbx", "mmcif"])
    zipped = fmt != "fasta" and p.int(0, 3) == 0
    ids = some_ids(p, ["1l2y", "1AKI", "4HHB", "101m"], ["0000", "9zzz"])
    served = {i: page(p) for i in dict.fromkeys(ids) if i not in ("0000", "9zzz")}
    binary = zipped or fmt == "bcif"
    known = {i: (gzip.compress(t.encode(), mtime=0) if zipped else t.encode() if binary else t) for i, t in served.items()}
    suffix = ".gz" if zipped else ""

    def address(i):
        if fmt == "fasta":
            return "https://www.rcsb.org/fasta/entry/" + i
        if fmt == "bcif":
            return f"https://models.rcsb.org/{i}.bcif{suffix}"
        return f"https://files.rcsb.org/download/{i}.{'pdb' if fmt == 'pdb' else 'cif'}{suffix}"

    pages = {address(i): content for i, content in known.items()}
    error_style = p.int(0, 2)

    def handler(call):
        if call.url in pages:
            return Reply(200, pages[call.url], "application/octet-stream" if binary else "text/plain")
        if "fasta" in call.url:
            return Reply(200, "No valid PDB IDs were submitted.", "text/plain;charset=UTF-8")
        if error_style == 0:
            return Reply(404, "<html><head><title>404 Not Found</title></head></html>", "text/html")
        if error_style == 1:
            return Reply(200, "<html><title>RCSB Protein Data Bank Error Page</title></html>", "text/html")
        return Reply(503, "busy", "text/html")

    WEB.handler = handler
    downloads(p, "rcsb.fetch", ids, known, lambda i, path, ow: rcsb.fetch(i, fmt, path, overwrite=ow, gzip=zipped), lambda i: f"{i}.{fmt}{suffix}", binary,
              lambda i: [("GET", address(i), {})], f"rcsb.fetch({{ids}}, {fmt!r}, {{path}}, overwrite={{overwrite}}, gzip={zipped})")


AF_KEYS = ["bcifUrl", "cifUrl", "pdbUrl", "paeImageUrl", "plddtDocUrl", "paeDocUrl", "amAnnotationsUrl"]  # as the service answered in December 2026


def mode_afdb_fetch(p):
    fmt = p.pick(["cif", "pdb", "bcif", "pdbx", "mmcif", "fasta"])
    real = "cif" if fmt in ("pdbx", "mmcif") else fmt
    accessions = ["P69905", "Q8WZ42", "A0A024R161", "O15552"]
    spell = lambda a, k: [a, "AF-" + a + "-F1", "AF_AF" + a + "F1", "AF-" + a, a + "-F1"][k]  # noqa: E731
    ids = [spell(p.pick(accessions), p.int(0, 4)) for _ in range(p.int(1, 3))]
    missing = "P00001"
    if p.int(0, 7) == 7:
        ids.insert(p.int(0, len(ids)), missing)
    bad = p.int(0, 9) == 9
    if bad:
        ids.append(p.pick(["1l2y", "AF-", "P6990", "p69905"]))
    accession_of = lambda i: next((a for a in accessions if a in i), missing)  # noqa: E731
    binary = real == "bcif"
    text = {a: page(p) for a in accessions}
    known = {i: text[accession_of(i)].encode() if binary else text[accession_of(i)] for i in ids if accession_of(i) != missing and not (bad and i == ids[-1])}
    version = p.int(1, 9)
    error_style = p.int(0, 2)

    def handler(call):
        if call.url.startswith("https://alphafold.com/api/prediction/"):
            a = call.url.rsplit("/", 1)[1]
            if a not in accessions:
                return [Reply(200, "[]", "application/json"), Reply(404, "{}", "application/json"), Reply(200, "<html>busy</html>", "text/html")][error_style]
            return Reply(200, json.dumps([{"modelEntityId": f"AF-{a}-F1", "uniprotAccession": a, **{k: f"https://alphafold.ebi.ac.uk/files/AF-{a}-F1-{k}_v{version}" for k in AF_KEYS}}]),
                         "application/json")
        a = call.url.split("AF-")[1].split("-F1")[0]
        if call.url.endswith(f"{real}Url_v{version}") and a in accessions:
            return Reply(200, text[a], "application/octet-stream" if binary else "text/plain")
        return Reply(404, "<?xml version='1.0' encoding='UTF-8'?><Error><Code>NoSuchKey</Code><Message>The specified key does not exist.</Message></Error>", "application/xml")

    WEB.handler = handler
    try:
        downloads(p, "afdb.fetch", ids, known, lambda i, path, ow: afdb.fetch(i, fmt, path, overwrite=ow), lambda i: f"{i}.{real}", binary,
                  lambda i: [("GET", "https://alphafold.com/api/prediction/" + accession_of(i), {})]
                  + ([("GET", f"https://alphafold.ebi.ac.uk/files/AF-{accession_of(i)}-F1-{real}Url_v{version}", {})] if accession_of(i) != missing else []),
                  f"afdb.fetch({{ids}}, {fmt!r}, {{path}}, overwrite={{overwrite}})", error_ok=lambda i: bad and i == ids[-1], errors=(RequestError, requests.HTTPError))
    except KeyError as e:
        check(fmt != "fasta", "afdb.fetch offers the format 'fasta', but the AlphaFold database names no sequence file for an entry, so the call ends in a KeyError", "afdb.fetch: fasta",
              "a sequence file, or a clear refusal", repr(e), harness.MID)
        raise


def mode_uniprot_fetch(p):
    fmt = p.pick(["fasta", "txt", "xml", "gff", "rdf", "tab"])
    names = {"P69905": "uniprotkb", "A0A024R161": "uniprotkb", "UPI000000001F": "uniparc", "UniRef90_P99999": "uniref", "UniRef100_Q8WZ42": "uniref"}
    ids = some_ids(p, list(names), ["P00000", "UPI0000000000"])
    known = {i: page(p) for i in dict.fromkeys(ids) if i in names}
    db = lambda i: "uniparc" if i.startswith("UPI") else "uniref" if i.startswith("UniRef") else "uniprotkb"  # noqa: E731
    address = lambda i: f"https://rest.uniprot.org/{db(i)}/{i}.{fmt}"  # noqa: E731
    pages = {address(i): t for i, t in known.items()}
    status = p.pick([404, 400, 410, 500, 503, 404, 429, 502])
    harness.note("status of the server for an unknown entry", status)
    WEB.handler = lambda call: Reply(200, pages[call.url]) if call.url in pages else Reply(status, "Error messages\nThe 'accession' value has invalid format.")
    downloads(p, "uniprot.fetch", ids, known, lambda i, path, ow: uniprot.fetch(i, fmt, path, overwrite=ow), lambda i: f"{i}.{fmt}", False, lambda i: [("GET", address(i), {})],
              f"uniprot.fetch({{ids}}, {fmt!r}, {{path}}, overwrite={{overwrite}})")


ENTREZ_DBS = {"Nucleotide": "nuccore", "Protein": "protein", "PubMed": "pubmed", "Structure": "structure", "nuccore": "nuccore", "protein": "protein", "PubChem Compound": "pccompound", "sra": "sra"}
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


def entrez_key(p):
    key = p.pick([None, None, "0123456789abcdef"])
    entrez.set_api_key(key)
    if key is not None:
        harness.code(f"entrez.set_api_key({key!r})", imports=IMPORTS)
        check(entrez.get_api_key() == key, "get_api_key does not return the key that was set", "entrez: api key", key, entrez.get_api_key(), harness.MID)
    return {} if key is None else {"api_key": key}


def mode_entrez_fetch(p):
    key = entrez_key(p)
    db_name = p.pick(list(ENTREZ_DBS))
    ret_type, ret_mode = p.pick([("fasta", "text"), ("gb", "text"), ("gp", "xml"), ("docsum", "json"), ("uilist", "text"), ("native", "asn.1")])
    suffix = p.pick(["fa", "gb", "txt"])
    uids = some_ids(p, ["NC_001416", "1L2Y_A", "CAC34569", "568815587"], ["zzzz", "0"])
    kind = p.pick(["page", "page", "page", "number", "list"])
    harness.feature("entrez content", kind, ret_type)
    known = {i: page(p) if kind == "page" else "568815587\n" if kind == "number" and ret_mode != "json" else "[568815587, 12]\n" for i in dict.fromkeys(uids) if i not in ("zzzz", "0")}
    values = lambda i: {"db": ENTREZ_DBS[db_name], "id": i, "rettype": ret_type, "retmode": ret_mode, "tool": "Biotite", **key}  # noqa: E731
    error_style = p.int(0, 2)

    def handler(call):
        wanted = call.params.get("id", "").split(",")
        if call.url != EFETCH or call.params.get("db") != ENTREZ_DBS[db_name] or call.params.get("rettype") != ret_type or call.params.get("retmode") != ret_mode:
            return Reply(400, '{"error":"unexpected request"}', "application/json")
        if all(i in known for i in wanted):
            return Reply(200, "".join(known[i] for i in wanted))
        return [Reply(400, "Error: F a i l e d  t o  u n d e r s t a n d  i d :  z z z z \n\n\n"), Reply(429, '{"error":"API rate limit exceeded","count":"4"}', "application/json"),
                Reply(502, "<html><body><h1>Bad Gateway</h1></body></html>", "text/html")][error_style]

    WEB.handler = handler

    def calls(i):
        return [("GET", EFETCH, values(i))]

    def strip(calls_):
        for c in WEB.calls:
            c.params.pop("mail", None)

    if p.int(0, 3) == 0:  # all entries into one file
        target = p.pick([None, "new", "full", "empty"])
        overwrite = p.bool()
        path = None if target is None else Path(WORK[0], "all." + suffix)
        if target in ("full", "empty"):
            path.write_text("old\n" if target == "full" else "")
        harness.code(f"entrez.fetch_single_file({uids!r}, {None if path is None else 'all.' + suffix!r}, {db_name!r}, {ret_type!r}, {ret_mode!r}, overwrite={overwrite})  # the file is {target}",
                     imports=IMPORTS)
        harness.feature("entrez single file", target, overwrite)
        try:
            result = entrez.fetch_single_file(uids, path, db_name, ret_type, ret_mode, overwrite=overwrite)
        except (RequestError, requests.HTTPError) as e:
            check(not all(i in known for i in uids), "entrez.fetch_single_file reports a request error for entries that the server holds", "entrez.fetch_single_file: error for known entries",
                  "the content", repr(e))
            return
        kept = target == "full" and not overwrite
        strip(WEB.calls)
        got_calls = [(c.method, c.url, c.params) for c in WEB.calls]
        want_calls = [] if kept else calls(",".join(uids))
        check(got_calls == want_calls, "entrez.fetch_single_file does not ask once for all identifiers (and not at all for a file that exists)", "entrez.fetch_single_file: requests",
              want_calls, got_calls)
        check(kept or all(i in known for i in uids), "entrez.fetch_single_file returns although the server does not hold an entry", "entrez.fetch_single_file: unknown entry accepted")
        text = result.getvalue() if path is None else Path(result).read_text()
        want = "old\n" if kept else "".join(known[i] for i in uids)
        check(text == want and (path is None or Path(result) == path), "entrez.fetch_single_file does not give the served content of all identifiers", "entrez.fetch_single_file: content", want, text)
        return

    def fetch(i, path, ow):
        try:
            return entrez.fetch(i, path, suffix, db_name, ret_type, ret_mode, overwrite=ow)
        finally:
            strip(WEB.calls)

    downloads(p, "entrez.fetch", uids, known, fetch, lambda i: f"{i}.{suffix}", False, calls,
              f"entrez.fetch({{ids}}, {{path}}, {suffix!r}, {db_name!r}, {ret_type!r}, {ret_mode!r}, overwrite={{overwrite}})", errors=(RequestError, requests.HTTPError))


def throttle_header(p) -> tuple[dict, tuple]:
    if p.int(0, 5) == 0:
        return {}, (0.0, 0.0, 0.0)
    load = [p.pick([0, 0, 12, 50, 51, 75, 100]) for _ in range(3)]
    color = lambda v: "Green" if v < 50 else "Yellow" if v < 75 else "Red" if v < 100 else "Black"  # noqa: E731
    text = f"Request Count status: {color(load[0])} ({load[0]}%), Request Time status: {color(load[1])} ({load[1]}%), Service status: {color(load[2])} ({load[2]}%)"
    return {"X-Throttling-Control": text}, tuple(v / 100 for v in load)


def check_throttle(name, status, load, threshold, requests_made):
    if status is not None:
        got = (status.count, status.time, status.service)
        check(got == load, f"{name} does not report the load that the server sent", f"{name}: throttle status", load, got, harness.MID)
    want = [1.0] * requests_made if threshold is not None and (load[0] > threshold or load[1] > threshold) else []
    check(WEB.sleeps == want, f"{name} does not pause for one second after each request when, and only when, the load is above the threshold", f"{name}: pause", want, WEB.sleeps, harness.MID)


PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/"
NOT_FOUND = "Status: 404\nCode: PUGREST.NotFound\nMessage: No CID found\nDetail: No CID found that matches the given ID\n"


def mode_pubchem_fetch(p):
    header, load = throttle_header(p)
    threshold = p.pick([0.5, 0.5, None, 0.0, 0.9])
    if p.int(0, 3) == 0:  # properties
        cids = [p.pick([2244, 241, 5950, 962]) for _ in range(p.int(1, 4))]
        name = p.pick(["IsomericSMILES", "MolecularFormula", "InChIKey", "XLogP", "Molecular Weight", "a/b", ""])
        values = {c: f"value-{c}-{name}" for c in cids}
        single = len(cids) == 1 and p.bool()
        numpy_number = single and p.int(0, 9) == 9
        unknown = p.int(0, 7) == 7
        if unknown:
            cids.append(999999999)

        def handler(call):
            wanted = [int(c) for c in call.form.get("cid", "").split(",")]
            if call.method != "POST" or call.url != PUG + f"compound/cid/property/{name}/TXT" or any(c not in values for c in wanted):
                return Reply(404, NOT_FOUND, headers=header)
            return Reply(200, "".join(values[c] + "\n" for c in wanted), headers=header)

        WEB.handler = handler
        argument = (np.int64(cids[0]) if numpy_number else cids[0]) if single and not unknown else cids
        harness.code(f"pubchem.fetch_property({argument!r}, {name!r}, throttle_threshold={threshold})", imports=IMPORTS)
        harness.feature("pubchem property", single, unknown, name.isalnum())
        try:
            result, status = pubchem.fetch_property(argument, name, threshold, return_throttle_status=True)
        except RequestError:
            check(unknown, "pubchem.fetch_property reports a request error for compounds that the server holds", "pubchem.fetch_property: error for known compounds")
            return
        except ValueError as e:
            if name.isalnum() or not harness.is_refusal(e):
                raise
            return
        want = [values[c] for c in cids]
        check(not unknown and name.isalnum(), "pubchem.fetch_property accepts an unknown compound or a property name with other characters than letters and digits",
              "pubchem.fetch_property: accepted", priority=harness.MID)
        check(result == (want[0] if single else want), "pubchem.fetch_property does not give the value of each compound, in the given order", "pubchem.fetch_property: values",
              want[0] if single else want, result)
        check_throttle("pubchem.fetch_property", status, load, threshold, 1)
        return
    fmt = p.pick(["sdf", "json", "xml", "asnt", "png", "asnb", "jsonp"])
    flat = p.bool()
    cids = some_ids(p, [2244, 241, 5950, 962], [999999999])
    binary = fmt in ("png", "asnb")
    known = {c: page(p).encode() if binary else page(p) for c in dict.fromkeys(cids) if c != 999999999}
    address = lambda c: PUG + f"compound/cid/{c}/{fmt.upper()}"  # noqa: E731
    pages = {address(c): t for c, t in known.items()}
    WEB.handler = lambda call: (Reply(200, pages[call.url], "application/octet-stream" if binary else "text/plain", header)
                                if call.url in pages and call.params == {"record_type": "2d" if flat else "3d"} else Reply(404, NOT_FOUND, headers=header))
    seen = []

    def fetch(i, path, ow):
        result, status = pubchem.fetch(i, fmt, path, as_structural_formula=flat, overwrite=ow, throttle_threshold=threshold, return_throttle_status=True)
        seen.append(status)
        return result

    downloads(p, "pubchem.fetch", cids, known, fetch, lambda c: f"{c}.{fmt}", binary, lambda c: [("GET", address(c), {"record_type": "2d" if flat else "3d"})],
              f"pubchem.fetch({{ids}}, {fmt!r}, {{path}}, as_structural_formula={flat}, overwrite={{overwrite}}, throttle_threshold={threshold})")
    if seen:
        check((seen[0] is None) == (not WEB.calls), "pubchem.fetch reports a throttle status without a request, or none after a request", "pubchem.fetch: throttle status present",
              priority=harness.LOW)
        check_throttle("pubchem.fetch", seen[0], load, threshold, len(WEB.calls))


# --------------------------------------------------------------------------- RCSB search

WORDS = ["Lysozyme", "kinase", "HUMAN", "zinc", "finger", "beta", "Barrel"]
START = datetime(2000, 1, 1)
SUFFIX = {"entry": "", "assembly": "-1", "polymer_entity": "_1", "non_polymer_entity": "_2", "polymer_instance": ".A"}


def little_pdb(p) -> list[dict]:
    entries = []
    for k in range(p.int(1, 10)):
        entry = {"id": f"{k + 1}ABC", "f.count": p.int(0, 6), "f.text": " ".join(p.pick(WORDS) for _ in range(p.int(1, 3))), "f.date": START + timedelta(days=p.int(0, 6)),
                 "group": "G" + str(p.int(0, 2)), "computed": p.int(0, 4) == 0}
        if p.bool():
            entry["f.optional"] = p.pick(WORDS)
        entries.append(entry)
    return entries


def field_matches(entry: dict, parameters: dict) -> bool:
    """One field condition as the RCSB search service documents it."""
    field, operator, value = parameters["attribute"], parameters["operator"], parameters.get("value")
    have = entry.get(field)
    fold = (lambda s: s) if parameters.get("case_sensitive") else str.lower
    if operator == "exists":
        result = have is not None
    elif have is None:
        result = False
    elif field == "f.date":
        when = lambda text: datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
        result = compare(have, operator, {k: when(v) if k in ("from", "to") else v for k, v in value.items()} if isinstance(value, dict) else when(value))
    elif operator == "exact_match":
        result = fold(have) == fold(value)
    elif operator == "in":
        result = fold(have) in [fold(v) for v in value]
    elif operator == "contains_words":
        result = bool(set(fold(have).split()) & set(fold(value).split()))
    elif operator == "contains_phrase":
        words, phrase = fold(have).split(), fold(value).split()
        result = any(words[i:i + len(phrase)] == phrase for i in range(len(words)))
    else:
        result = compare(have, operator, value)
    return result != bool(parameters.get("negation"))


def compare(have, operator, value) -> bool:
    if operator == "range":
        low = have >= value["from"] if value["include_lower"] else have > value["from"]
        return low and (have <= value["to"] if value["include_upper"] else have < value["to"])
    return {"greater": have > value, "less": have < value, "greater_or_equal": have >= value, "less_or_equal": have <= value, "equals": have == value}[operator]


def node_matches(entry: dict, node: dict) -> bool:
    if node["type"] == "group":
        results = [node_matches(entry, n) for n in node["nodes"]]
        return all(results) if node["logical_operator"] == "and" else any(results)
    if node["service"] in ("text", "text_chem"):
        return field_matches(entry, node["parameters"])
    return str(node["parameters"]["value"]) != ""  # other services: every entry matches a search that is not empty


def search_server(entries: list[dict], seen: list):
    """The search service: it evaluates the query over ``entries`` and answers as the real one does."""

    def handler(call):
        if call.method != "GET" or call.url != "https://search.rcsb.org/rcsbsearch/v2/query" or list(call.params) != ["json"]:
            return Reply(404, "not found")
        try:
            request = json.loads(call.params["json"])
            seen.append(request)
            options = request["request_options"]
            unknown = set(request) - {"query", "return_type", "request_options"} | set(options) - {"results_content_type", "group_by", "group_by_return_type", "sort", "paginate", "return_all_hits",
                                                                                                    "return_counts"}
            if unknown:
                raise ValueError(f"unknown keys {sorted(unknown)}")
            kinds = options.get("results_content_type", ["experimental"])
            hits = [e for e in entries if ("computational" if e["computed"] else "experimental") in kinds and node_matches(e, request["query"])]
            for sort in reversed(options.get("sort", [])):
                hits.sort(key=lambda e: e.get(sort["sort_by"]) if sort["sort_by"] != "score" else 0, reverse={"desc": True, "asc": False}[sort["direction"]])
            name = lambda e: e["id"] + SUFFIX[request["return_type"]]  # noqa: E731
            answer = {"query_id": "0", "result_type": request["return_type"], "total_count": len(hits)}
            groups = {}
            if "group_by" in options:
                if options["group_by"]["aggregation_method"] not in ("matching_deposit_group_id", "sequence_identity", "matching_uniprot_accession"):
                    raise ValueError("unknown aggregation method")
                if (options["group_by"]["aggregation_method"] == "sequence_identity") != ("similarity_cutoff" in options["group_by"]):
                    raise ValueError("similarity cutoff")
                for e in hits:
                    groups.setdefault(e["group"], []).append(e)
                answer["group_by_count"] = len(groups)
            if not hits:
                return Reply(204, b"")
            if options.get("return_counts"):
                return Reply(200, json.dumps(answer), "application/json")
            window = slice(None) if options.get("return_all_hits") else slice(options["paginate"]["start"], options["paginate"]["start"] + options["paginate"]["rows"])
            if groups and options.get("group_by_return_type") == "groups":
                answer["group_set"] = [{"identifier": g, "count": len(es), "result_set": [{"identifier": name(e), "score": 1.0} for e in es]} for g, es in groups.items()][window]
            elif groups:
                answer["result_set"] = [{"identifier": name(es[0]), "score": 1.0} for es in groups.values()][window]
            else:
                answer["result_set"] = [{"identifier": name(e), "score": 1.0} for e in hits][window]
            return Reply(200, json.dumps(answer), "application/json")
        except (KeyError, ValueError, TypeError, AttributeError) as e:
            return Reply(400, json.dumps({"status": 400, "message": f"JSON schema validation failed for query: {e!r}"}), "application/json")

    return handler


def field_query(p):
    """A random field condition: Biotite's object, its source text, and the same condition as a Python function."""
    kind = p.pick(["count", "text", "date", "exists", "words", "phrase", "in", "count range", "date range"])
    sensitive = kind in ("text", "words", "phrase", "in") and p.int(0, 3) == 0
    fold = (lambda s: s) if sensitive else str.lower
    extra = ", case_sensitive=True" if sensitive else ""
    make = lambda field, **kw: rcsb.FieldQuery(field, case_sensitive=sensitive, **kw)  # noqa: E731
    if kind in ("count", "date"):
        field = "f." + kind
        value = p.int(0, 6) if kind == "count" else START + timedelta(days=p.int(0, 6))
        op, test = p.pick([("greater", lambda a, b: a > b), ("less", lambda a, b: a < b), ("greater_or_equal", lambda a, b: a >= b), ("less_or_equal", lambda a, b: a <= b),
                           ("equals", lambda a, b: a == b)])
        return make(field, **{op: value}), f"rcsb.FieldQuery({field!r}, {op}={value!r})", lambda e: test(e[field], value)
    if kind in ("count range", "date range"):
        field = "f." + kind.split()[0]
        a, b = sorted([p.int(0, 6), p.int(0, 6)])
        low, high = (a, b) if field == "f.count" else (START + timedelta(days=a), START + timedelta(days=b))
        closed = p.bool()
        container = p.pick([tuple, tuple, list, np.array]) if field == "f.count" else tuple
        op = "range_closed" if closed else "range"
        harness.feature("range container", container.__name__)
        return (make(field, **{op: container([low, high])}), f"rcsb.FieldQuery({field!r}, {op}={container([low, high])!r})",
                lambda e: low <= e[field] <= high if closed else low < e[field] < high)
    if kind == "exists":
        return rcsb.FieldQuery("f.optional"), "rcsb.FieldQuery('f.optional')", lambda e: "f.optional" in e
    if kind == "text":
        value = " ".join(p.pick(WORDS) for _ in range(p.int(1, 2)))
        value = value.lower() if p.bool() else value
        return make("f.text", exact_match=value), f"rcsb.FieldQuery('f.text', exact_match={value!r}{extra})", lambda e: fold(e["f.text"]) == fold(value)
    if kind == "in":
        values = [p.pick(WORDS) for _ in range(p.int(1, 3))]
        container = p.pick([list, tuple, np.array])
        return (make("f.optional", is_in=container(values)), f"rcsb.FieldQuery('f.optional', is_in={container(values)!r}{extra})",
                lambda e: "f.optional" in e and fold(e["f.optional"]) in [fold(v) for v in values])
    value = " ".join(p.pick(WORDS) for _ in range(p.int(1, 2)))
    value = value.lower() if p.bool() else value
    if kind == "words":
        return (make("f.text", contains_words=value), f"rcsb.FieldQuery('f.text', contains_words={value!r}{extra})",
                lambda e: bool(set(fold(e["f.text"]).split()) & set(fold(value).split())))
    phrase = fold(value).split()
    return (make("f.text", contains_phrase=value), f"rcsb.FieldQuery('f.text', contains_phrase={value!r}{extra})",
            lambda e: any(fold(e["f.text"]).split()[i:i + len(phrase)] == phrase for i in range(len(e["f.text"].split()))))


def query_tree(p, depth: int = 0):
    kind = p.pick(["field", "field", "not", "and", "or", "list"]) if depth < 3 else "field"
    if kind == "field":
        return field_query(p)
    if kind == "not":
        q, text, test = field_query(p)
        return ~q, f"~{text}", lambda e: not test(e)
    if kind in ("and", "or"):
        (qa, ta, fa), (qb, tb, fb) = query_tree(p, depth + 1), query_tree(p, depth + 1)
        if kind == "and":
            return qa & qb, f"({ta} & {tb})", lambda e: fa(e) and fb(e)
        return qa | qb, f"({ta} | {tb})", lambda e: fa(e) or fb(e)
    parts = [query_tree(p, depth + 1) for _ in range(p.int(1, 3))]
    operator = p.pick(["and", "or"])
    container = p.pick(["list", "list", "tuple", "generator"])
    harness.feature("composite container", container)
    queries = [q for q, _, _ in parts]
    group = rcsb.CompositeQuery(queries if container == "list" else tuple(queries) if container == "tuple" else (q for q in queries), operator)
    inner = ", ".join(t for _, t, _ in parts)
    text = f"rcsb.CompositeQuery([{inner}], {operator!r})" if container != "generator" else f"rcsb.CompositeQuery((q for q in [{inner}]), {operator!r})"
    return group, text, lambda e: (all if operator == "and" else any)(f(e) for _, _, f in parts)


def mode_rcsb_search(p):
    entries = little_pdb(p)
    seen: list = []
    WEB.handler = search_server(entries, seen)
    show = [{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in e.items()} for e in entries]
    harness.note("entries of the server", show, limit=3000)
    other = p.int(0, 5)
    if other == 5:
        return other_services(p, entries, seen)
    query, text, test = query_tree(p)
    return_type = p.pick(["entry", "polymer_entity", "assembly", "polymer_instance", "non_polymer_entity"])
    kinds = p.pick([("experimental",), ("experimental",), ("computational",), ("experimental", "computational"), ["computational", "experimental"]])
    grouping = p.pick([None, None, None, "deposit", "identity", "uniprot"])
    if grouping in ("identity", "uniprot") and p.int(0, 5):
        return_type = "polymer_entity"
    if grouping == "deposit" and p.int(0, 5):
        return_type = "entry"
    group_sort = p.pick([None, "f.count", rcsb.Sorting("f.count", descending=False)])
    group_text = {None: "None", "deposit": "rcsb.DepositGrouping({s})", "identity": "rcsb.IdentityGrouping(95, {s})", "uniprot": "rcsb.UniprotGrouping({s})"}[grouping].format(
        s="" if group_sort is None else "'f.count'" if isinstance(group_sort, str) else "rcsb.Sorting('f.count', descending=False)")
    group_by = (None if grouping is None else rcsb.DepositGrouping(group_sort) if grouping == "deposit" else rcsb.IdentityGrouping(95, group_sort) if grouping == "identity"
                else rcsb.UniprotGrouping(group_sort))
    compatible = grouping is None or (return_type == "entry") == (grouping == "deposit") and (grouping == "deposit" or return_type == "polymer_entity")
    return_groups = grouping is not None and p.bool()
    sort = p.pick([None, None, "f.count", "f.date", "desc", "asc"])
    sort_by = None if sort is None else sort if sort.startswith("f.") else rcsb.Sorting("f.count", descending=sort == "desc")
    sort_text = repr(sort) if sort is None or sort.startswith("f.") else f"rcsb.Sorting('f.count', descending={sort == 'desc'})"
    window = None if p.int(0, 2) else (p.int(0, 4), p.int(0, 12))
    harness.code(f"query = {text}", f"rcsb.count(query, {return_type!r}, {group_text}, {kinds!r})",
                 f"rcsb.search(query, {return_type!r}, range={window}, sort_by={sort_text}, group_by={group_text}, return_groups={return_groups}, content_types={kinds!r})", imports=IMPORTS)
    harness.feature("rcsb search", grouping, return_groups, sort, window is None, return_type)

    hits = [e for e in entries if ("computational" if e["computed"] else "experimental") in kinds and test(e)]
    groups: dict = {}
    for e in hits:
        groups.setdefault(e["group"], []).append(e)
    try:
        counted = rcsb.count(query, return_type, group_by, kinds)
    except ValueError as e:
        check(not compatible and harness.is_refusal(e), "rcsb.count refuses a grouping that fits the return type", "rcsb.count: grouping refused", "a count", repr(e), harness.MID)
        return
    except RequestError as e:
        check(False, "The search service rejects the request that rcsb.count sends for a valid query", "rcsb.count: request rejected", "a count", repr(e))
    check(compatible, "rcsb.count accepts a grouping that does not fit the return type", "rcsb.count: grouping accepted", priority=harness.LOW)
    want = len(groups) if group_by is not None else len(hits)
    check(counted == want, "rcsb.count is not the number of entries (or groups) of the server that match the query", "rcsb.count: number", want, counted)

    if sort is not None:
        key = sort if sort.startswith("f.") else "f.count"
        hits.sort(key=lambda e: e[key], reverse=sort != "asc")
        groups = {}
        for e in hits:
            groups.setdefault(e["group"], []).append(e)
    name = lambda e: e["id"] + SUFFIX[return_type]  # noqa: E731
    try:
        found = rcsb.search(query, return_type, window, sort_by, group_by, return_groups, kinds)
    except ValueError as e:
        check(window is not None and window[1] <= window[0] and harness.is_refusal(e), "rcsb.search refuses a valid range", "rcsb.search: range refused", "results", repr(e), harness.MID)
        return
    except RequestError as e:
        check(False, "The search service rejects the request that rcsb.search sends for a valid query", "rcsb.search: request rejected", "results", repr(e))
    check(seen[0]["query"] == seen[-1]["query"], "A CompositeQuery sends another query the second time it is used: queries that are given as a generator are used up by the first search",
          "rcsb query: second use", seen[0]["query"], seen[-1]["query"], harness.LOW)
    check(window is None or window[1] > window[0], "rcsb.search accepts a range that ends before it starts", "rcsb.search: range accepted", priority=harness.LOW)
    cut = slice(None) if window is None else slice(window[0], window[1])
    if return_groups:
        want = dict(list({g: [name(e) for e in es] for g, es in groups.items()}.items())[cut]) if hits else []
        check(found == want or (not hits and found in ([], {})), "rcsb.search does not return the groups of matching entries that the range selects", "rcsb.search: groups", want, found)
        check(hits or found == {}, "rcsb.search with return_groups returns a list, not a dictionary, when nothing matches", "rcsb.search: no groups", {}, found, harness.LOW)
    elif group_by is not None:
        want = [name(es[0]) for es in groups.values()][cut]
        check(found == want, "rcsb.search does not return the representative of each group of matching entries", "rcsb.search: representatives", want, found)
    else:
        want = [name(e) for e in hits][cut]
        check(found == want, "rcsb.search does not return the matching entries of the server, in the requested order and range", "rcsb.search: results", want, found)


def other_services(p, entries, seen):
    """Queries of the full-text, sequence, motif and structure services: the server must get the values of the query."""
    kind = p.pick(["basic", "sequence", "motif", "structure"])
    harness.feature("rcsb service", kind)
    if kind == "basic":
        term = btgen.letters(p, "abc XYZ12", 1, 8)
        query, text = rcsb.BasicQuery(term), f"rcsb.BasicQuery({term!r})"
        want = {"type": "terminal", "service": "full_text", "parameters": {"value": f'"{term}"'}}
    elif kind == "sequence":
        scope = p.pick(["protein", "dna", "rna", "Protein", "RNA", "peptide"])
        letters = btgen.letters(p, "ACGT", 4, 20)
        as_object = p.bool()
        identity, expect = p.pick([0.0, 0.5, 0.95]), p.pick([1e7, 1.0, 1e-10])
        text = f"rcsb.SequenceQuery({'seq.NucleotideSequence(' + repr(letters) + ')' if as_object else repr(letters)}, {scope!r}, {identity}, {expect})"
        harness.code(text, imports=IMPORTS + ["import biotite.sequence as seq"])
        try:
            query = rcsb.SequenceQuery(seq.NucleotideSequence(letters) if as_object else letters, scope, identity, expect)
        except ValueError as e:
            check(scope == "peptide" and harness.is_refusal(e), "SequenceQuery refuses a valid scope", "rcsb query: scope refused", "a query", repr(e), harness.MID)
            return
        check(scope != "peptide", "SequenceQuery accepts an unknown scope", "rcsb query: scope accepted", priority=harness.LOW)
        value = letters.replace("T", "U") if as_object and scope.lower() == "rna" else letters
        want = {"type": "terminal", "service": "sequence", "parameters": {"value": value, "target": f"pdb_{scope.lower()}_sequence", "identity_cutoff": identity, "evalue_cutoff": expect}}
    elif kind == "motif":
        pattern, style, scope = p.pick([("C-x(2,4)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H.", "prosite"), ("CXCXXH", "simple"), ("C.{2,4}C", "regex")]) + (p.pick(["protein", "dna", "rna"]),)
        query, text = rcsb.MotifQuery(pattern, style, scope), f"rcsb.MotifQuery({pattern!r}, {style!r}, {scope!r})"
        want = {"type": "terminal", "service": "seqmotif", "parameters": {"value": pattern, "pattern_type": style, "target": f"pdb_{scope}_sequence"}}
    else:
        chain, assembly, strict = p.pick([("A", None), (None, "1"), ("B", None), (None, None), ("A", "1")]) + (p.bool(),)
        text = f"rcsb.StructureQuery('1ABC', chain={chain!r}, assembly={assembly!r}, strict={strict})"
        harness.code(text, imports=IMPORTS)
        try:
            query = rcsb.StructureQuery("1ABC", chain, assembly, strict)
        except TypeError as e:
            check((chain is None) == (assembly is None) and harness.is_refusal(e), "StructureQuery refuses a chain or an assembly alone", "rcsb query: structure refused", "a query", repr(e),
                  harness.MID)
            return
        check((chain is None) != (assembly is None), "StructureQuery accepts a chain together with an assembly, or neither", "rcsb query: structure accepted", priority=harness.LOW)
        want = {"type": "terminal", "service": "structure",
                "parameters": {"value": {"entry_id": "1ABC", **({"asym_id": chain} if chain else {"assembly_id": assembly})}, "operator": "strict_shape_match" if strict else "relaxed_shape_match"}}
    harness.code(f"query = {text}", "rcsb.search(query)", imports=IMPORTS)
    found = rcsb.search(query)
    names = [e["id"] for e in entries if not e["computed"]]
    check(seen and seen[-1]["query"] == want, "The search service does not get the values of the query", f"rcsb query: {kind}", want, seen[-1]["query"] if seen else None)
    check(found == names, "rcsb.search does not return the entries of the answer", "rcsb.search: results", names, found)


# --------------------------------------------------------------------------- UniProt and Entrez search


def truth_table(tree, names) -> tuple:
    def value(node, row):
        if isinstance(node, str):
            return row[node]
        op, a, b = node
        x, y = value(a, row), value(b, row)
        return x and y if op == "AND" else x or y if op == "OR" else x and not y

    return tuple(value(tree, dict(zip(names, bits))) for bits in itertools.product([False, True], repeat=len(names)))


def logic_tree(p, leaves: list, depth: int = 0):
    """A random tree of AND, OR and NOT over terms; ``leaves`` collects the terms."""
    if depth == 3 or (depth and p.int(0, 2) == 0):
        leaves.append(f"t{len(leaves)}")
        return leaves[-1]
    op = p.pick(["AND", "OR", "NOT"])
    return (op, logic_tree(p, leaves, depth + 1), logic_tree(p, leaves, depth + 1))


def parse_logic(text: str, and_first: bool):
    """Read a query text back: brackets group, and without brackets either AND binds first or the text is read left to right."""
    tokens = text.replace("(", " ( ").replace(")", " ) ").split()
    pos = 0

    def atom():
        nonlocal pos
        token = tokens[pos]
        pos += 1
        if token == "(":
            node = expression()
            pos += 1
            return node
        return token

    def chain(operators, operand):
        nonlocal pos
        node = operand()
        while pos < len(tokens) and tokens[pos] in operators:
            op = tokens[pos]
            pos += 1
            node = (op, node, operand())
        return node

    def expression():
        if and_first:
            return chain(("OR",), lambda: chain(("AND", "NOT"), atom))
        return chain(("AND", "OR", "NOT"), atom)

    return expression()


def build(tree, leaf):
    if isinstance(tree, str):
        return leaf(tree)
    op, a, b = tree
    x, y = build(a, leaf), build(b, leaf)
    return x & y if op == "AND" else x | y if op == "OR" else x ^ y


def show(tree, leaf_text) -> str:
    if isinstance(tree, str):
        return leaf_text(tree)
    return f"({show(tree[1], leaf_text)} {dict(AND='&', OR='|', NOT='^')[tree[0]]} {show(tree[2], leaf_text)})"


def mode_uniprot_search(p):
    if p.int(0, 4) == 0:  # one term: what is accepted
        field = p.pick(["accession", "gene", "organism_name", "ec", "length", "protein_name", "Accession", "nope"])
        term = p.pick(["P69905", "insulin", "Homo sapiens", "[1 TO 100]", "(a)", "((a)", "a]", "x AND y", 'say "x"', "a\tb", "ORGANISM", "", "NOTCH1", "sp(ace) x"])
        harness.code(f"str(uniprot.SimpleQuery({field!r}, {term!r}))", imports=IMPORTS)
        balanced = term not in ("((a)", "a]")
        banned = [w for w in ('"', "AND", "OR", "NOT", "\t", "\n") if w in term]
        try:
            text = str(uniprot.SimpleQuery(field, term))
        except ValueError as e:
            check(field in ("Accession", "nope") or not balanced or banned, "uniprot.SimpleQuery refuses a valid field and term", "uniprot query: refused", "a query", repr(e), harness.MID)
            return
        check(field not in ("Accession", "nope") and balanced and not banned, "uniprot.SimpleQuery accepts an unknown field or a term that it documents as illegal", "uniprot query: accepted",
              priority=harness.LOW)
        want = f'{field}:"{term}"' if " " in term else f"{field}:{term}"
        check(text == want, "The text of a uniprot.SimpleQuery is not field:term, with quotes around a term with spaces", "uniprot query: text", want, text, harness.MID)
        return
    leaves: list = []
    tree = logic_tree(p, leaves)
    query = build(tree, lambda name: uniprot.SimpleQuery("gene", name))
    code = show(tree, lambda name: f"uniprot.SimpleQuery('gene', {name!r})")
    number = p.pick([500, 1, 3, 25])
    accessions = [f"P{k:05d}" for k in range(p.int(0, 4))]
    text = str(query)
    harness.code(f"query = {code}", "print(query)", f"uniprot.search(query, {number})  # the server finds {accessions}", imports=IMPORTS)
    harness.note("query text", text)
    harness.feature("uniprot tree", len(leaves), bool(accessions))
    names = [f"gene:{n}" for n in leaves]
    want = truth_table(build_names(tree), names)
    readings = [truth_table(parse_logic(text, first), names) for first in (True, False)]
    check(want in readings, "The text of a combined UniProt query does not keep the grouping of the query objects: no reading of the text (AND first, or left to right) has the meaning "
          "of the objects, so the server answers another question", "uniprot query: grouping lost", code, text)
    status = p.pick([200, 200, 200, 200, 400, 500, 503, 429])
    WEB.handler = lambda call: Reply(status, "".join(a + "\n" for a in accessions) if status == 200 else "Error messages\nbad")
    try:
        found = uniprot.search(query, number)
    except RequestError as e:
        check(status != 200 or not accessions, "uniprot.search reports a request error for a valid answer", "uniprot.search: error", accessions, repr(e))
        check(status != 200, "uniprot.search raises a request error when the search has no hit: the server answers with an empty list, which is a valid answer", "uniprot.search: no hit",
              [], repr(e), harness.MID)
        return
    check(status == 200, "uniprot.search returns the lines of an error page as accessions when the server reports an error", "uniprot.search: error ignored", f"RequestError for status {status}", found, harness.MID)
    got_calls = [(c.method, c.url, c.params) for c in WEB.calls]
    want_calls = [("GET", "https://rest.uniprot.org/uniprotkb/search/", {"query": text, "format": "list", "size": str(number)})]
    check(got_calls == want_calls, "uniprot.search does not send the query text, the list format and the number", "uniprot.search: request", want_calls, got_calls)
    check(found == accessions, "uniprot.search does not return the accessions of the answer", "uniprot.search: results", accessions, found)


def build_names(tree):
    if isinstance(tree, str):
        return "gene:" + tree
    return (tree[0], build_names(tree[1]), build_names(tree[2]))


def mode_entrez_search(p):
    key = entrez_key(p)
    if p.int(0, 4) == 0:
        field = p.pick([None, "Organism", "Gene Name", "All Fields", "Title", "organism", "nope"])
        term = p.pick(["lysozyme", "Homo sapiens", "x AND y", "a[b", "(a)", 'say "x"', "a\tb", "ORGANISM", "1:100", ""])
        harness.code(f"str(entrez.SimpleQuery({term!r}, {field!r}))", imports=IMPORTS)
        banned = [w for w in ('"', "AND", "OR", "NOT", "[", "]", "(", ")", "\t", "\n") if w in term]
        try:
            text = str(entrez.SimpleQuery(term, field))
        except ValueError as e:
            check(field in ("organism", "nope") or banned, "entrez.SimpleQuery refuses a valid field and term", "entrez query: refused", "a query", repr(e), harness.MID)
            return
        check(field not in ("organism", "nope") and not banned, "entrez.SimpleQuery accepts an unknown field or a term that it documents as illegal", "entrez query: accepted", priority=harness.LOW)
        want = (f'"{term}"' if " " in term else term) + (f"[{field}]" if field else "")
        check(text == want, "The text of an entrez.SimpleQuery is not term[field], with quotes around a term with spaces", "entrez query: text", want, text, harness.MID)
        return
    leaves: list = []
    tree = logic_tree(p, leaves)
    plain = p.int(0, 3) == 0  # plain text as the right operand
    fields = [p.pick(["Organism", "Gene Name", None]) for _ in leaves]

    def leaf(name):
        return entrez.SimpleQuery(name, fields[leaves.index(name)])

    def build_entrez(node, top=True):
        if isinstance(node, str):
            return leaf(node)
        op, a, b = node
        x = build_entrez(a, False)
        y = b if plain and isinstance(b, str) and fields[leaves.index(b)] is None else build_entrez(b, False)
        return x & y if op == "AND" else x | y if op == "OR" else x ^ y

    query = build_entrez(tree) if not isinstance(tree, str) else leaf(tree)
    text = str(query)
    code = show(tree, lambda name: f"entrez.SimpleQuery({name!r}, {fields[leaves.index(name)]!r})")
    db_name = p.pick(list(ENTREZ_DBS) + ["Proteins", "NUCCORE"])
    number = p.pick([20, 1, 5, 100])
    uids = [str(1000 + k) for k in range(p.int(0, 4))]
    answer = p.pick(["ids", "ids", "ids", "error", "broken", "rate"])
    harness.code(f"query = {code}", "print(query)", f"entrez.search(query, {db_name!r}, {number})  # the server finds {uids}", imports=IMPORTS)
    harness.note("query text", text)
    harness.feature("entrez tree", len(leaves), answer, db_name)
    names = [n + (f"[{f}]" if f else "") for n, f in zip(leaves, fields)]

    def rename(node):
        return names[leaves.index(node)] if isinstance(node, str) else (node[0], rename(node[1]), rename(node[2]))

    spaced = text
    for n in sorted(names, key=len, reverse=True):  # field names contain spaces: make each term one token
        spaced = spaced.replace(n, n.replace(" ", "_"))
    tokens = [n.replace(" ", "_") for n in names]
    want = truth_table(rename(tree), names)
    readings = [truth_table(parse_logic(spaced, first), tokens) for first in (True, False)]
    check(want in readings, "The text of a combined Entrez query does not keep the grouping of the query objects", "entrez query: grouping lost", code, text)

    body = ('<?xml version="1.0" encoding="UTF-8" ?>\n<!DOCTYPE eSearchResult PUBLIC "-//NLM//DTD esearch 20060628//EN" "https://eutils.ncbi.nlm.nih.gov/eutils/dtd/20060628/esearch.dtd">\n'
            f"<eSearchResult><Count>{len(uids)}</Count><RetMax>{len(uids)}</RetMax><RetStart>0</RetStart><IdList>\n" + "".join(f"<Id>{u}</Id>\n" for u in uids)
            + f"</IdList><TranslationSet/><QueryTranslation>{text.replace('&', '&amp;').replace('<', '&lt;')}</QueryTranslation></eSearchResult>\n")
    WEB.handler = lambda call: {"ids": Reply(200, body, "text/xml"), "error": Reply(502, "<html><body><h1>Bad Gateway</h1></body></html>", "text/html"),
                                "broken": Reply(200, body[:len(body) // 2], "text/xml"), "rate": Reply(429, '{"error":"API rate limit exceeded","count":"4"}', "application/json")}[answer]
    try:
        found = entrez.search(query, db_name, number)
    except ValueError as e:
        check(db_name in ("Proteins", "NUCCORE") and harness.is_refusal(e), "entrez.search refuses a database that Entrez has", "entrez.search: database refused", "results", repr(e), harness.MID)
        return
    except (RequestError, requests.HTTPError) as e:
        check(answer != "ids", "entrez.search reports a request error for a valid answer", "entrez.search: error", uids, repr(e))
        return
    check(answer == "ids", "entrez.search returns a result although the server reported an error or sent half an answer", "entrez.search: error ignored", "RequestError", found, harness.MID)
    check(db_name not in ("Proteins", "NUCCORE"), "entrez.search accepts a database that Entrez does not have", "entrez.search: database accepted", priority=harness.LOW)
    got_calls = [(c.method, c.url, c.params) for c in WEB.calls]
    want_calls = [("GET", ESEARCH, {"db": ENTREZ_DBS[db_name], "term": text, "retmax": str(number), **key})]
    check(got_calls == want_calls, "entrez.search does not send the database, the query text, the number and the API key", "entrez.search: request", want_calls, got_calls)
    check(found == uids, "entrez.search does not return the identifiers of the answer", "entrez.search: results", uids, found)


# --------------------------------------------------------------------------- PubChem search

OPTIONS = {"match_charges": "MatchCharges", "match_tautomers": "MatchTautomers", "rings_not_embedded": "RingsNotEmbedded", "single_double_bonds_match": "SingleDoubleBondsMatch",
           "chains_match_rings": "ChainsMatchRings", "strip_hydrogen": "StripHydrogen", "stereo": "Stereo"}
DEFAULTS = {"MatchCharges": False, "MatchTautomers": False, "RingsNotEmbedded": False, "SingleDoubleBondsMatch": True, "ChainsMatchRings": True, "StripHydrogen": False, "Stereo": "ignore"}


def mode_pubchem_search(p):
    kind = p.pick(["name", "smiles", "inchi", "inchikey", "formula", "substructure", "superstructure", "similarity", "identity", "formula of atoms", "structure of atoms"])
    harness.feature("pubchem query", kind)
    header, load = throttle_header(p)
    threshold = p.pick([0.5, 0.5, None, 0.0, 0.9])
    number = p.pick([None, None, 1, 20])
    files = None
    if kind in ("name", "smiles", "inchi", "inchikey"):
        value = {"name": "aspirin", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O", "inchi": "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1", "inchikey": "QNAYBMKLOCPYGJ-REOHSBHTSA-N"}[kind]
        value = p.pick([value, "N-(4-hydroxyphenyl)acetamide", "a b&c=d/e"])
        cls = {"name": pubchem.NameQuery, "smiles": pubchem.SmilesQuery, "inchi": pubchem.InchiQuery, "inchikey": pubchem.InchiKeyQuery}[kind]
        query, text = cls(value), f"pubchem.{cls.__name__}({value!r})"
        path, form = f"compound/{kind}", {kind: value}
    elif kind == "formula":
        formula, others = p.pick(["C3H7NO2", "H2O", "C6H12O6", "ClNa"]), p.bool()
        query, text = pubchem.FormulaQuery(formula, others, number), f"pubchem.FormulaQuery({formula!r}, {others}, {number})"
        path, form = f"compound/fastformula/{formula}", {"AllowOtherElements": str(others), **({} if number is None else {"MaxRecords": str(number)})}
    elif kind == "formula of atoms":
        residue = p.pick(["ALA", "GLY", "HOH", "ATP", "HEM", "CL", "NA", "ZN", "SO4", "NH4"])
        atoms, others = info.residue(residue), p.bool()
        query, text = pubchem.FormulaQuery.from_atoms(atoms, others, number), f"pubchem.FormulaQuery.from_atoms(info.residue({residue!r}), {others}, {number})"
        count: dict = {}
        for e in atoms.element.tolist():
            count[e.capitalize()] = count.get(e.capitalize(), 0) + 1
        order = [e for e in ("C", "H") if e in count] + sorted(e for e in count if e not in ("C", "H"))
        formula = "".join(e + (str(count[e]) if count[e] > 1 else "") for e in order)
        path, form = f"compound/fastformula/{formula}", {"AllowOtherElements": str(others), **({} if number is None else {"MaxRecords": str(number)})}
    else:
        key, value = p.pick([("smiles", "CC(=O)O"), ("smarts", "[#6]-[#8]"), ("inchi", "InChI=1S/CH4/h1H4"), ("cid", 2244), ("sdf", "\n  x\n\n  0  0  0     0  0  0  0  0  0999 V2000\nM  END\n$$$$\n")])
        kwargs = {key: value}
        if number is not None:
            kwargs["number"] = number
        form = {} if key in ("cid", "sdf") else {key: value}
        if number is not None:
            form["MaxRecords"] = str(number)
        search = {"substructure": "fastsubstructure", "superstructure": "fastsuperstructure", "identity": "fastidentity"}.get(kind)
        options = {}
        if kind in ("substructure", "superstructure", "structure of atoms"):
            for option in OPTIONS:
                if p.int(0, 5) == 0:
                    options[option] = p.pick(["exact", "relative", "nonconflicting"]) if option == "stereo" else p.bool()
            form.update({k: str(v) for k, v in DEFAULTS.items()})
            form.update({OPTIONS[k]: str(v) for k, v in options.items()})
        if kind == "structure of atoms":
            residue = p.pick(["ALA", "GLY", "HOH", "BNZ", "ACT"])
            atoms = info.residue(residue)
            del kwargs[key]
            form = {k: v for k, v in form.items() if k != key}
            cls = p.pick([pubchem.SubstructureQuery, pubchem.SuperstructureQuery])
            text = f"pubchem.{cls.__name__}.from_atoms(info.residue({residue!r}), **{ {**kwargs, **options}!r})"
            harness.code(f"query = {text}", imports=IMPORTS + ["import biotite.structure.info as info"])
            query = cls.from_atoms(atoms, **kwargs, **options)
            search, key = "fastsubstructure" if cls is pubchem.SubstructureQuery else "fastsuperstructure", "sdf"
            files = atoms
        elif kind == "similarity":
            threshold_, conformation = p.pick([0.9, 0.5, 1.0, 0.855]), p.bool()
            text = f"pubchem.SimilarityQuery({threshold_}, {conformation}, **{kwargs!r})"
            query = pubchem.SimilarityQuery(threshold_, conformation, **kwargs)
            search = "fastsimilarity_3d" if conformation else "fastsimilarity_2d"
            form["Threshold"] = str(int(round(threshold_ * 100)))
        elif kind == "identity":
            identity = p.pick(["same_stereo_isotope", "same_connectivity", "same_tautomer", "same_stereo", "same_isotope", "nonconflicting_stereo", "same_isotope_nonconflicting_stereo"])
            text = f"pubchem.IdentityQuery({identity!r}, **{kwargs!r})"
            query = pubchem.IdentityQuery(identity, **kwargs)
            form["identity_type"] = identity
        else:
            cls = pubchem.SubstructureQuery if kind == "substructure" else pubchem.SuperstructureQuery
            text = f"pubchem.{cls.__name__}(**{ {**kwargs, **options}!r})"
            harness.code(f"query = {text}", imports=IMPORTS)
            query = cls(**kwargs, **options)
        path = f"compound/{search}/{key}" + (f"/{value}" if key == "cid" and files is None else "")
        if key == "sdf" and files is None:
            files = value
    cids = [p.pick([2244, 241, 5950, 962, 1]) for _ in range(p.int(0, 4))]
    unknown = p.int(0, 7) == 7
    WEB.handler = lambda call: Reply(404, NOT_FOUND, headers=header) if unknown else Reply(200, "".join(f"{c}\n" for c in cids), headers=header)
    harness.code(f"query = {text}", f"pubchem.search(query, throttle_threshold={threshold})  # the server finds {cids}", imports=IMPORTS + ["import biotite.structure.info as info"])
    try:
        found, status = pubchem.search(query, threshold, True)
    except RequestError as e:
        check(unknown and "No CID found" in str(e), "pubchem.search reports a request error for a valid answer, or without the detail that the server gave", "pubchem.search: error",
              "the compounds, or the detail of the server", repr(e), harness.MID)
        return
    check(not unknown, "pubchem.search returns a result although the server reported an error", "pubchem.search: error ignored", priority=harness.MID)
    call = WEB.calls[-1]
    check(len(WEB.calls) == 1 and call.method == "POST" and call.url == PUG + path + "/cids/TXT", "pubchem.search does not send one request to the address of the kind of search",
          "pubchem.search: address", "POST " + PUG + path + "/cids/TXT", repr(WEB.calls))
    if files is None:
        check(call.form == form, "pubchem.search does not send the values of the query", "pubchem.search: values", form, call.form)
    else:
        body = call.body.decode(errors="replace")
        for k, v in form.items():
            check(f'name="{k}"\r\n\r\n{v}\r\n' in body, "pubchem.search does not send the values of a query that carries a structure", "pubchem.search: values with a structure", (k, v), body[:600])
        if isinstance(files, str):
            check(files in body, "pubchem.search does not send the structure file of the query", "pubchem.search: structure file", files, body[:600])
        else:
            sent = body.split('name="sdf"', 1)[1].split("\r\n\r\n", 1)[1].split("$$$$")[0]
            back = mol.MOLFile.read(io.StringIO(sent.replace("\r\n", "\n"))).get_structure()
            check(back.element.tolist() == files.element.tolist() and np.allclose(back.coord, files.coord, atol=1e-3), "The structure file that pubchem.search sends does not hold the atoms of the query",
                  "pubchem.search: atoms sent", files.element.tolist(), back.element.tolist())
    check(found == cids, "pubchem.search does not return the compounds of the answer", "pubchem.search: results", cids, found)
    check_throttle("pubchem.search", status, load, threshold, 1)


def mode_ccd_build(p):
    """The builder of the component dictionary joins the rows of every component, in order, with fitting types."""
    columns = {"chem_comp": ["id", "name", "formula_weight", "pdbx_formal_charge", "type"],
               "chem_comp_atom": ["comp_id", "atom_id", "charge", "model_Cartn_x", "type_symbol", "pdbx_ordinal"],
               "chem_comp_bond": ["comp_id", "atom_id_1", "atom_id_2", "value_order"]}
    pools = {"name": ["ALANINE", "zinc", "WATER", "?"], "formula_weight": ["89.093", "65.409", "18.015", "?"], "pdbx_formal_charge": ["0", "2", "-1"],
             "type": ["NON-POLYMER", "L-PEPTIDE"], "atom_id": ["N", "CA", "C", "O", "ZN", "H1"], "charge": ["0", "1", "-1", "?"],
             "model_Cartn_x": ["1.5", "-0.25", "3", "?", "."], "type_symbol": ["N", "C", "O", "ZN"], "pdbx_ordinal": ["1", "2", "3"],
             "atom_id_1": ["N", "CA", "C"], "atom_id_2": ["CA", "C", "O"], "value_order": ["SING", "DOUB"]}
    names = ["ALA", "ZN", "HOH", "GLY", "A1B"][: p.int(1, 5)]
    blocks, text = [], []
    for name in names:
        block = {}
        text.append(f"data_{name}\n#")
        for category, all_columns in columns.items():
            if category != "chem_comp" and p.int(0, 3) == 0:
                continue  # for example an ion without bonds
            kept = [c for c in all_columns if c in ("id", "comp_id") or p.int(0, 4)]
            rows = 1 if category == "chem_comp" else p.int(1, 3)
            table = {c: [name if c in ("id", "comp_id") else p.pick(pools[c]) for _ in range(rows)] for c in kept}
            block[category] = (rows, table)
            if rows == 1 and p.bool():
                text.extend(f"_{category}.{c} {table[c][0]}" for c in kept)
            else:
                text.append("loop_")
                text.extend(f"_{category}.{c}" for c in kept)
                text.extend(" ".join(table[c][i] for c in kept) for i in range(rows))
            text.append("#")
        blocks.append(block)
    source = "\n".join(text) + "\n"
    chosen = None if p.bool() else [c for c in columns if p.bool()] or ["chem_comp"]
    chosen = None if chosen is None else [c for c in chosen if any(c in b for b in blocks)]
    WEB.handler = lambda call: Reply(200, gzip.compress(source.encode()), "application/gzip")
    harness.note("components", names)
    harness.note("categories", chosen)
    harness.attach("components.cif", source)
    harness.code("import biotite.setup_ccd as setup_ccd", f"file = setup_ccd.concatenate_ccd({chosen!r})  # downloads components.cif.gz; here a stand-in serves the attached file",
                 "for name, category in file['components'].items():", "    print(name, {key: column.as_array() for key, column in category.items()})")
    with harness.rejects(strict=True) as r:
        built = setup_ccd.concatenate_ccd(chosen)
    if not r.ok:
        return
    check(len(WEB.calls) == 1 and WEB.calls[0].url == setup_ccd.CCD_URL, "The builder does not ask for the component dictionary once at its address", "ccd build: request",
          setup_ccd.CCD_URL, [repr(c) for c in WEB.calls], harness.LOW)
    why_names = sorted({c for b in blocks for c in b}) if chosen is None else chosen
    block = built["components"]
    check(list(built.keys()) == ["components"] and sorted(block.keys()) == sorted(why_names), "The built dictionary holds other categories than the components have", "ccd build: categories",
          sorted(why_names), sorted(block.keys()))
    if sorted(block.keys()) != sorted(why_names):
        return
    for category in why_names:
        all_names = sorted({c for b in blocks if category in b for c in b[category][1]})
        check(sorted(block[category].keys()) == all_names, f"The {category} category of the built dictionary holds other columns than the components have", "ccd build: columns",
              all_names, sorted(block[category].keys()))
        if sorted(block[category].keys()) != all_names:
            continue
        for column_name in all_names:
            want = []
            for b in blocks:
                if category not in b:
                    continue
                rows, table = b[category]
                want.extend(table[column_name] if column_name in table else ["?"] * rows)
            column = block[category][column_name]
            data = column.data.array
            mask = np.zeros(len(data), dtype=int) if column.mask is None else np.asarray(column.mask.array)
            want_mask = [2 if v == "?" else 1 if v == "." else 0 for v in want]
            check(mask.tolist() == want_mask, f"A column of the built dictionary marks other rows as missing than the components leave out ({category}.{column_name})",
                  "ccd build: missing values", want_mask, mask.tolist())
            if mask.tolist() != want_mask:
                continue
            present = [v for v in want if v not in "?."]
            got = [data[i] for i in range(len(want)) if want[i] not in "?."]
            if present and all(v.lstrip("-").isdigit() for v in present):
                kind, same = "iu", [int(v) for v in present] == [int(g) for g in got]
            elif present and all(v.replace("-", "").replace(".", "").isdigit() for v in present):
                kind, same = "f", np.allclose([float(v) for v in present], np.asarray(got, dtype=float))
            else:
                kind, same = "U", present == [str(g) for g in got]
            check(same and (not present or data.dtype.kind in kind), f"A column of the built dictionary holds other values, or another type, than the rows of the components ({category}.{column_name})",
                  "ccd build: values", present[:8], [str(g) for g in got[:8]] + [str(data.dtype)])
    out = io.BytesIO()
    built.write(out)
    out.seek(0)
    back = pdbx.BinaryCIFFile.read(out)
    check(back == built, "The built dictionary changes when it is written and read again", "ccd build: file round trip")


MODES = [mode_rcsb_search, mode_rcsb_fetch, mode_afdb_fetch, mode_uniprot_fetch, mode_entrez_fetch, mode_pubchem_fetch, mode_uniprot_search, mode_entrez_search, mode_pubchem_search,
         mode_ccd_build]

if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(len(MODES)))
