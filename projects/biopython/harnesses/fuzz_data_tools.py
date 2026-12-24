#!/usr/bin/env python3
"""Fuzz Biopython code that reads from a database or groups records, against data the harness built.

1. ``jaspar``: ``Bio.motifs.jaspar.db.JASPAR5``, the client of the JASPAR motif database. The
   harness fills a small database with the JASPAR tables and gives the client a stand-in for the
   MySQL driver that runs the client's SQL on it (in SQLite, in memory; no server). A motif
   fetched by id or name has the counts and annotations that were stored, and ``fetch_motifs``
   returns exactly the motifs that meet the selection criteria.
2. ``cluster``: ``Bio.Cluster.Record.save`` writes the files of a clustering result (the data
   table, the gene and sample trees, the k-means groups). The data table reads back with every
   value in the row and column of its gene and sample, and the tree files name every node.
3. ``goa``: Gene Ontology annotation files (GAF 1.0, 2.0, 2.1, 2.2). The iterator by protein
   returns every record of the file, grouped by protein; a record written with ``writerec``
   reads back equal.
4. ``matrix``: indexing a motif's position matrix by letter, position, slice and tuple gives the
   values of the counts table.
5. ``pairwise``: ``pairwise2`` with ``score_only=True`` returns the score of the best alignment
   that the same call returns without it.
6. ``paml``: result files of PAML's codeml, baseml and yn00, from Biopython's own test files:
   the readers must end, and refuse a damaged file with an error, not fall over.
"""

import contextlib
import io
import os
import shutil
import sqlite3
import sys
import tempfile
import types
import warnings

from biofuzz import harness

# Bio.motifs.jaspar.db imports the MySQL driver by name. This stand-in passes the client's SQL to SQLite.


class _Cursor:
    def __init__(self, connection):
        self._cursor = connection.cursor()

    def execute(self, sql, params=()):
        return self._cursor.execute(sql.replace("%s", "?"), tuple(params))

    def fetchone(self):
        return self._cursor.fetchone()

    def fetchall(self):
        return self._cursor.fetchall()


class _Connection:
    current = None  # the database of the current input

    def cursor(self):
        return _Cursor(_Connection.current)


def _connect(host=None, user=None, password=None, name=None, *args, **kwargs):
    return _Connection()


if "MySQLdb" not in sys.modules:
    _driver = types.ModuleType("MySQLdb")
    _driver.connect = _connect
    _driver.Error = sqlite3.Error
    sys.modules["MySQLdb"] = _driver

with harness.instrumented_imports("Bio"):
    import numpy as np

    from Bio import Cluster, motifs, pairwise2
    from Bio.motifs import matrix as matrix_module
    from Bio.motifs.jaspar import db as jaspar_db
    from Bio.Phylo.PAML import baseml, codeml, yn00
    from Bio.UniProt import GOA

warnings.filterwarnings("ignore")

HIGH, MID, LOW = harness.HIGH, harness.MID, harness.LOW
WHY = "The harness built the data, so the expected value follows from the data alone."
WORK = tempfile.mkdtemp(prefix="fuzz_data_tools_")


def check(cond, summary, name, expected=None, got=None, priority=HIGH, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, priority=priority, why=why)


def fresh():
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    return WORK


# --- jaspar -----------------------------------------------------------------------------------------------------------

SCHEMA = """
create table MATRIX (ID integer primary key, COLLECTION text, BASE_ID text, VERSION integer, NAME text);
create table MATRIX_DATA (ID integer, row text, col integer, val real);
create table MATRIX_SPECIES (ID integer, TAX_ID text);
create table MATRIX_PROTEIN (ID integer, ACC text);
create table MATRIX_ANNOTATION (ID integer, TAG text, VAL text);
"""
COLLECTIONS = ["CORE", "CORE", "PBM", "FAM"]
TF_NAMES = ["RUNX1", "Arnt", "MAX", "SP1"]
CLASSES = ["Zipper-Type", "Helix-Turn-Helix", "Zinc-coordinating"]
FAMILIES = ["Helix-Loop-Helix", "Homeo", "GATA"]
TAX_GROUPS = ["vertebrates", "insects", "plants"]
SPECIES = ["9606", "10090", "7227"]
TYPES = ["SELEX", "ChIP-seq", "PBM"]
TAGS = {"tf_class": "class", "tf_family": "family", "pazar_id": "pazar_tf_id", "medline": "medline", "data_type": "type", "tax_group": "tax_group"}


def mode_jaspar(p):
    database = sqlite3.connect(":memory:")
    database.executescript(SCHEMA)
    stored, statements = [], []

    def insert(sql, *values):
        database.execute(sql, values)
        statements.append((sql, values))

    for int_id in range(1, p.int(1, 6) + 1):
        base = f"MA{p.int(1, 3):04d}"
        versions = [m["version"] for m in stored if m["base"] == base]
        m = {"int": int_id, "base": base, "version": max(versions, default=0) + 1, "collection": p.pick(COLLECTIONS), "name": p.pick(TF_NAMES)}
        length = p.int(1, 6)
        m["counts"] = {b: [float(p.pick([0, 1, 4, 10, 25])) for _ in range(length)] for b in "ACGT"}
        for col in range(length):  # a motif has one site at least
            if not any(m["counts"][b][col] for b in "ACGT"):
                m["counts"]["A"][col] = 1.0
        m["species"] = sorted({p.pick(SPECIES) for _ in range(p.int(0, 2))})
        m["acc"] = [f"P{p.int(10000, 10003)}" for _ in range(p.int(0, 2))]
        m["tf_class"] = [p.pick(CLASSES)]
        m["tf_family"] = [p.pick(FAMILIES) for _ in range(p.int(0, 2))]
        m["tax_group"] = p.pick(TAX_GROUPS)
        m["data_type"] = p.pick(TYPES)
        m["pazar_id"] = p.pick([None, "TF0000001", "TF0000002"])
        m["medline"] = p.pick([None, "7592839", "1692833"])
        insert("insert into MATRIX values (?, ?, ?, ?, ?)", int_id, m["collection"], base, m["version"], m["name"])
        for b in "ACGT":
            for col, v in enumerate(m["counts"][b], 1):
                insert("insert into MATRIX_DATA values (?, ?, ?, ?)", int_id, b, col, v)
        for tax in m["species"]:
            insert("insert into MATRIX_SPECIES values (?, ?)", int_id, tax)
        for acc in m["acc"]:
            insert("insert into MATRIX_PROTEIN values (?, ?)", int_id, acc)
        for key, tag in TAGS.items():
            values = m[key] if isinstance(m[key], list) else [m[key]]
            for v in values:
                if v is not None:
                    insert("insert into MATRIX_ANNOTATION values (?, ?, ?)", int_id, tag, v)
        stored.append(m)
    database.commit()
    _Connection.current = database
    harness.note("motifs in the database", [{k: v for k, v in m.items() if k != "counts"} for m in stored])
    harness.attach("jaspar.sql", SCHEMA + "".join(sql.replace("?", "{}").format(*[repr(v) for v in values]) + ";\n" for sql, values in statements))
    harness.code("# jaspar.sql holds the tables; the calls below ran on it through a stand-in for the MySQL driver", "db = JASPAR5(host='localhost', name='JASPAR', user='user', password='')",
                 imports=["from Bio.motifs.jaspar.db import JASPAR5"])
    client = jaspar_db.JASPAR5(host="localhost", name="JASPAR", user="user", password="")
    check("user" in str(client) and "JASPAR" in str(client), "str() of the database client does not name the user and the database", "jaspar: str", priority=LOW)

    def full_id(m):
        return f"{m['base']}.{m['version']}"

    def latest(m):
        return m["version"] == max(x["version"] for x in stored if x["base"] == m["base"])

    def same(motif, m):
        counts = {b: [float(x) for x in motif.counts[b]] for b in "ACGT"}
        return (motif.matrix_id == full_id(m) and motif.name == m["name"] and motif.collection == m["collection"] and counts == m["counts"] and sorted(motif.species) == m["species"]
                and sorted(motif.acc) == sorted(m["acc"]) and motif.tf_class == m["tf_class"] and sorted(motif.tf_family) == sorted(m["tf_family"]) and motif.tax_group == m["tax_group"]
                and motif.data_type == m["data_type"] and motif.pazar_id == m["pazar_id"] and motif.medline == m["medline"])

    try:
        target = stored[p.int(0, len(stored) - 1)]
        by_version = p.bool()
        asked = full_id(target) if by_version else target["base"]
        harness.code(f"print(db.fetch_motif_by_id({asked!r}))")
        motif = client.fetch_motif_by_id(asked)
        want = target if by_version else next(m for m in stored if m["base"] == target["base"] and latest(m))
        check(motif is not None and same(motif, want), "fetch_motif_by_id returns a motif with other counts or annotations than the database holds under that id", "jaspar: motif by id",
              {k: v for k, v in want.items() if k != "int"}, str(motif)[:600], why="A motif with wrong counts scores every binding site wrongly.")
        if p.int(0, 5) == 5:
            unknown = p.pick(["MA9999", "MA9999.1", "MA0001.99"])
            if all(full_id(m) != unknown and m["base"] != unknown for m in stored):
                harness.code(f"print(db.fetch_motif_by_id({unknown!r}))")
                with harness.rejects(strict=True) as r:
                    missing = client.fetch_motif_by_id(unknown)
                if r.ok:
                    check(missing is None, "fetch_motif_by_id returns a motif for an id that the database does not hold", "jaspar: unknown id", None, str(missing)[:200], MID)
        name = p.pick(TF_NAMES)
        harness.code(f"print(db.fetch_motifs_by_name({name!r}))")
        got = sorted(m.matrix_id for m in client.fetch_motifs_by_name(name))
        want_ids = sorted(full_id(m) for m in stored if m["name"] == name and latest(m))
        check(got == want_ids, "fetch_motifs_by_name does not return the latest version of every motif with that name", "jaspar: motifs by name", want_ids, got)
        # Selection criteria: one value or a list of values for each.
        criteria = {}
        if p.bool():
            criteria["collection"] = p.pick(["CORE", "PBM", ["CORE", "FAM"], None])
        if p.bool():
            criteria["tf_name"] = p.pick([TF_NAMES[0], TF_NAMES[:2]])
        if p.bool():
            criteria["tf_class"] = p.pick([CLASSES[0], CLASSES[:2]])
        if p.int(0, 3) == 3:
            criteria["tf_family"] = p.pick([FAMILIES[0], FAMILIES[:2]])
        if p.int(0, 3) == 3:
            criteria["tax_group"] = p.pick([TAX_GROUPS[0], TAX_GROUPS[:2]])
        if p.int(0, 3) == 3:
            criteria["species"] = p.pick([SPECIES[0], SPECIES[:2], 9606])
        if p.int(0, 3) == 3:
            criteria["data_type"] = p.pick([[TYPES[0]], TYPES[:2], TYPES[0]])
        if p.int(0, 5) == 5:
            criteria["pazar_id"] = p.pick([["TF0000001"], "TF0000001"])
        if p.int(0, 5) == 5:
            criteria["medline"] = p.pick([["7592839"], "7592839"])
        if p.int(0, 5) == 5:
            criteria["matrix_id"] = p.pick([[full_id(target)], [target["base"]], target["base"], [full_id(target), "MA0002"]])
        if p.int(0, 5) == 5:
            criteria["all"] = True
        if p.bool():
            criteria["all_versions"] = True
        if p.int(0, 3) == 3:
            criteria["min_length"] = p.int(1, 6)
        if p.int(0, 3) == 3:
            criteria["min_sites"] = p.pick([1, 10, 40])
        if p.int(0, 5) == 5:
            criteria["min_ic"] = p.pick([0.1, 0.5, 1.5])
        harness.note("selection criteria", criteria)
        harness.code(f"print([m.matrix_id for m in db.fetch_motifs(**{criteria!r})])")
        with harness.rejects(strict=True) as r:
            fetched = client.fetch_motifs(**criteria)
        if not r.ok:
            return

        def listed(v):
            return [str(x) for x in (v if isinstance(v, list) else [v])]

        def selected(m):
            if criteria.get("all"):
                return bool(criteria.get("all_versions") or latest(m))
            if "matrix_id" in criteria:
                for asked_id in listed(criteria["matrix_id"]):
                    if "." in asked_id and full_id(m) == asked_id:
                        return True
                    if m["base"] == asked_id.split(".")[0] and (criteria.get("all_versions") or ("." not in asked_id and latest(m))):
                        return True
                return False
            collection = criteria.get("collection", "CORE")
            if collection is not None and m["collection"] not in listed(collection):
                return False
            if "tf_name" in criteria and m["name"] not in listed(criteria["tf_name"]):
                return False
            if "species" in criteria and not set(m["species"]) & set(listed(criteria["species"])):
                return False
            for key in TAGS:
                if key in criteria:
                    values = m[key] if isinstance(m[key], list) else [m[key]]
                    if not set(v for v in values if v is not None) & set(listed(criteria[key])):
                        return False
            return bool(criteria.get("all_versions") or latest(m))

        def passes(m):
            if "min_length" in criteria and len(m["counts"]["A"]) < criteria["min_length"]:
                return False
            if "min_sites" in criteria and sum(m["counts"][b][0] for b in "ACGT") < criteria["min_sites"]:
                return False
            return True

        if "min_ic" in criteria:
            return  # the information content needs the motif's own arithmetic; the call above ran for crashes
        got = sorted(m.matrix_id for m in fetched)
        if "matrix_id" in criteria:
            got = sorted(set(got))  # an id that is asked for twice comes back twice
        want_ids = sorted(full_id(m) for m in stored if selected(m) and passes(m))
        if criteria.get("all"):
            check(got == want_ids, "fetch_motifs(all=True) does not return the latest version of every motif, or every version with all_versions", "jaspar: all motifs", want_ids, got, MID,
                  why="The documentation of fetch_motifs says that 'all' returns just the latest version of every motif unless all_versions is given.")
            return
        if isinstance(criteria.get("matrix_id"), str):
            check(got == want_ids, "fetch_motifs with one matrix id as a string does not return that motif", "jaspar: one matrix id", want_ids, got, MID,
                  why="The documentation of fetch_motifs says that every selection criterion takes a single value or a list of values.")
            return
        check(got == want_ids, "fetch_motifs does not return exactly the motifs that meet the selection criteria", "jaspar: selection", want_ids, got,
              why="A study that selects motifs by class, species or data type silently works on the wrong set of motifs.")
        by_id = {full_id(m): m for m in stored}
        for motif in fetched:
            check(same(motif, by_id[motif.matrix_id]), "A motif returned by fetch_motifs has other counts or annotations than the database holds", "jaspar: fetched motif",
                  {k: v for k, v in by_id[motif.matrix_id].items() if k != "int"}, str(motif)[:600])
    finally:
        _Connection.current = None
        database.close()


# --- cluster ----------------------------------------------------------------------------------------------------------


def mode_cluster(p):
    ngenes, nexps = p.int(2, 7), p.int(2, 5)
    genes = [f"gene{i}" for i in range(ngenes)]
    samples = [f"exp{j}" for j in range(nexps)]
    data = [[p.pick([0.0, 1.5, -2.25, 3.0, 10.0, 0.125, None]) for _ in range(nexps)] for _ in range(ngenes)]
    for row in data:  # a gene needs one value at least
        if all(v is None for v in row):
            row[0] = 1.0
    for j in range(nexps):
        if all(row[j] is None for row in data):
            data[0][j] = 2.0
    extra = p.pick(["plain", "gweight", "gorder", "eweight", "all"])
    header = ["ORF", "NAME"] + (["GWEIGHT"] if extra in ("gweight", "all") else []) + (["GORDER"] if extra in ("gorder", "all") else []) + samples
    lines = ["\t".join(header)]
    if extra in ("eweight", "all"):
        lines.append("\t".join(["EWEIGHT", ""] + [""] * (len(header) - 2 - nexps) + [str(p.pick([1.0, 0.5, 2.0])) for _ in samples]))
    orders = [p.pick([0, 1, 2, 3, 5, 8]) for _ in genes]
    for i, (gene, row) in enumerate(zip(genes, data)):
        cells = [gene, f"description of {gene}"]
        if extra in ("gweight", "all"):
            cells.append(str(p.pick([1.0, 0.5, 3.0])))
        if extra in ("gorder", "all"):
            cells.append(str(orders[i]))
        lines.append("\t".join(cells + ["" if v is None else repr(v) for v in row]))
    text = "\n".join(lines) + "\n"
    harness.attach("fuzz.txt", text)
    record = Cluster.read(io.StringIO(text))
    genes_kind = p.pick(["none", "tree", "kmeans"])
    samples_kind = p.pick(["none", genes_kind, genes_kind])
    harness.note("clustering of the genes and of the samples", (genes_kind, samples_kind))
    method, dist = p.pick("msca"), p.pick("ecbuasxk")
    k = p.int(1, 2)
    harness.code("record = Cluster.read(open('fuzz.txt'))",
                 f"genes = " + {"none": "None", "tree": f"record.treecluster(method={method!r}, dist={dist!r})", "kmeans": f"record.kcluster(nclusters={k}, npass=1)[0]"}[genes_kind],
                 f"samples = " + {"none": "None", "tree": f"record.treecluster(transpose=True, method={method!r}, dist={dist!r})", "kmeans": f"record.kcluster(nclusters={k}, transpose=True, npass=1)[0]"}[samples_kind],
                 "record.save('job', genes, samples)", imports=["from Bio import Cluster"])
    with harness.rejects(strict=True) as r:
        gene_clusters = None if genes_kind == "none" else record.treecluster(method=method, dist=dist) if genes_kind == "tree" else record.kcluster(nclusters=k, npass=1)[0]
        sample_clusters = None if samples_kind == "none" else record.treecluster(transpose=True, method=method, dist=dist) if samples_kind == "tree" else \
            record.kcluster(nclusters=min(k, nexps), transpose=True, npass=1)[0]
    if not r.ok:
        return
    fresh()
    job = os.path.join(WORK, "job")
    record.save(job, gene_clusters, sample_clusters)
    made = sorted(os.listdir(WORK))
    harness.note("files written", made)
    table = [f for f in made if f.endswith(".cdt")]
    check(len(table) == 1, "Record.save does not write exactly one data table (.cdt)", "cluster: data table", 1, made)
    check((genes_kind == "tree") == ("job.gtr" in made) and (samples_kind == "tree") == ("job.atr" in made), "Record.save writes a tree file for no tree, or none for a tree",
          "cluster: tree files", (genes_kind, samples_kind), made)
    check((genes_kind == "kmeans") == any(f.endswith(".kgg") for f in made) and (samples_kind == "kmeans") == any(f.endswith(".kag") for f in made),
          "Record.save writes a k-means group file for no k-means result, or none for one", "cluster: group files", (genes_kind, samples_kind), made)
    with open(os.path.join(WORK, table[0])) as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh]
    head = rows[0]
    columns = {name: head.index(name) for name in samples if name in head}
    check(len(columns) == nexps, "The data table written by Record.save does not have a column for every sample", "cluster: sample columns", samples, head)
    seen = {}
    for row in rows[1:]:
        for i, gene in enumerate(genes):
            if gene in row[:3]:
                seen[gene] = row
    check(sorted(seen) == sorted(genes), "The data table written by Record.save does not have a row for every gene", "cluster: gene rows", genes, sorted(seen))
    for i, gene in enumerate(genes):
        for j, sample in enumerate(samples):
            cell = seen[gene][columns[sample]] if columns[sample] < len(seen[gene]) else ""
            want = data[i][j]
            ok = (cell == "") if want is None else (cell != "" and abs(float(cell) - want) < 1e-9)
            check(ok, "A value in the data table written by Record.save is not the value of that gene and sample", "cluster: values", (gene, sample, want), cell,
                  why="The saved table is what a viewer shows next to the tree; a value in the wrong cell misleads every reader of the heat map.")
    for name, count, keyword in (("job.gtr", ngenes, "GENE"), ("job.atr", nexps, "ARRY")):
        if name in made:
            with open(os.path.join(WORK, name)) as fh:
                nodes = [line.split("\t") for line in fh.read().splitlines()]
            leaves = sorted(x for node in nodes for x in node[1:3] if x.startswith(keyword))
            check(len(nodes) == count - 1 and leaves == sorted(f"{keyword}{i}X" for i in range(count)), "A tree file written by Record.save does not join every leaf exactly once",
                  "cluster: tree file", count, (len(nodes), leaves))
            check(all(-1e-9 <= 1.0 - float(node[3]) for node in nodes) or dist not in "e", "A tree file holds a similarity above 1", "cluster: similarities", priority=LOW)
    if genes_kind == "kmeans":
        name = next(f for f in made if f.endswith(".kgg"))
        with open(os.path.join(WORK, name)) as fh:
            groups = dict(line.split("\t") for line in fh.read().splitlines()[1:])
        want = {gene: str(int(c)) for gene, c in zip(genes, gene_clusters)}
        check(groups == want, "The k-means group file written by Record.save gives a gene another group than the clustering", "cluster: group file", want, groups)


# --- goa --------------------------------------------------------------------------------------------------------------

GO_TERMS = ["GO:0005524", "GO:0006412", "GO:0016020"]


def mode_goa(p):
    version = harness.setting("gaf version", p.pick(["2.0", "2.1", "2.2", "1.0", "2.0"]), "2.0")
    fields = GOA.GAF10FIELDS if version == "1.0" else GOA.GAF20FIELDS
    proteins = [f"P{10000 + i}" for i in range(p.int(1, 5))]
    records, lines = [], [f"!gaf-version: {version}", "!generated for a test"]
    for protein in proteins:
        for _ in range(p.int(1, 3)):
            rec = {"DB": "UniProtKB", "DB_Object_ID": protein, "DB_Object_Symbol": protein.lower(), "Qualifier": p.pick([[""], ["NOT"], ["NOT", "contributes_to"]]), "GO_ID": p.pick(GO_TERMS),
                   "DB:Reference": p.pick([["PMID:1"], ["PMID:1", "GO_REF:0000002"]]), "Evidence": p.pick(["IEA", "ND", "IDA"]), "With": p.pick([[""], ["InterPro:IPR000001"], ["A:1", "B:2"]]),
                   "Aspect": p.pick("FPC"), "DB_Object_Name": p.pick(["", "A kinase"]), "Synonym": p.pick([[""], ["ABC_YEAST"], ["ABC_YEAST", "YAL019W"]]), "DB_Object_Type": "protein",
                   "Taxon_ID": p.pick([["taxon:559292"], ["taxon:9606", "taxon:10090"]]), "Date": "20200101", "Assigned_By": "UniProt"}
            if version != "1.0":
                rec["Annotation_Extension"] = p.pick(["", "part_of(CL:0000576)"])
                rec["Gene_Product_Form_ID"] = p.pick(["", "UniProtKB:P12345-2"])
            records.append(rec)
            lines.append("\t".join("|".join(rec[f]) if isinstance(rec[f], list) else rec[f] for f in fields))
    if p.int(0, 5) == 5:
        lines.insert(3, "!a comment between the records")
    text = "\n".join(lines) + "\n"
    harness.attach("fuzz.gaf", text)
    harness.note("proteins", proteins)
    harness.code("print(sum(len(group) for group in GOA.gafbyproteiniterator(open('fuzz.gaf'))), len(list(GOA.gafiterator(open('fuzz.gaf')))))", imports=["from Bio.UniProt import GOA"])
    flat = list(GOA.gafiterator(io.StringIO(text)))
    check(flat == records, "gafiterator returns other records than the file holds", "goa: records", len(records), len(flat))
    want = [[r for r in records if r["DB_Object_ID"] == protein] for protein in proteins]
    out = io.StringIO()
    out.write(f"!gaf-version: {version}\n")
    for group in want:
        GOA.writebyproteinrec(group, out, fields=fields)
    back = list(GOA.gafiterator(io.StringIO(out.getvalue())))
    check(back == records, "Records written with writebyproteinrec read back differently", "goa: write and read", priority=MID)
    probe = {"Evidence": {p.pick(["IEA", "ND", "IDA"])}, "Synonym": {p.pick(["ABC_YEAST", "YAL019W", "other"])}}
    for rec in records[:4]:
        expected = rec["Evidence"] in probe["Evidence"] or bool(set(rec["Synonym"]) & probe["Synonym"])
        check(GOA.record_has(rec, probe) == expected, "record_has gives a wrong answer for a record and a set of field values", "goa: record_has", expected, GOA.record_has(rec, probe), MID)
    with harness.rejects(ValueError) as r:
        list(GOA.gafiterator(io.StringIO("!gaf-version: 9.9\n")))
    check(not r.ok, "gafiterator accepts an unknown GAF version", "goa: unknown version", "ValueError", "records", LOW)
    # The two other annotation formats of the same project.
    gpa = "!gpa-version: " + p.pick(["1.1", "1.0", "1.2"]) + "\n" + "".join(
        "\t".join(["UniProtKB", protein, "enables", GO_TERMS[0], "PMID:1|GO_REF:2", "ECO:0000501", "A:1|B:2", "", "20200101", "UniProt", "", "go_evidence=IEA"][: p.pick([12, 12, 11])]) + "\n"
        for protein in proteins)
    with harness.rejects(strict=True) as r:
        got = list(GOA.gpa_iterator(io.StringIO(gpa)))
    if r.ok:
        check([g["DB_Object_ID"] for g in got] == proteins, "gpa_iterator returns other proteins than the file holds", "goa: gpa records", proteins, [g["DB_Object_ID"] for g in got], MID)
    gpi = "!gpi-version: " + p.pick(["1.1", "1.0", "1.2", "2.1"]) + "\n" + "".join(
        "\t".join(["UniProtKB", protein, protein.lower(), "A kinase", "ABC|DEF", "protein", "taxon:9606", "", "db_subset=Swiss-Prot", ""]) + "\n" for protein in proteins)
    with harness.rejects(strict=True) as r:
        got = list(GOA.gpi_iterator(io.StringIO(gpi)))
    if r.ok:
        check(len(got) == len(proteins), "gpi_iterator returns another number of records than the file holds", "goa: gpi records", len(proteins), len(got), MID)

    groups = list(GOA.gafbyproteiniterator(io.StringIO(text)))
    check([[r["DB_Object_ID"] for r in g] for g in groups] == [[r["DB_Object_ID"] for r in g] for g in want], "gafbyproteiniterator does not return every record of the file, grouped by protein",
          "goa: records by protein", [(g[0]["DB_Object_ID"], len(g)) for g in want], [(g[0]["DB_Object_ID"], len(g)) for g in groups if g],
          why="Every annotation of a protein that the iterator skips is missing from the analysis, with no error.")


# --- matrix -----------------------------------------------------------------------------------------------------------


def mode_matrix(p):
    length = p.int(1, 8)
    alphabet = p.pick(["ACGT", "ACGT", "ACGU", "GATC"])
    counts = {letter: [float(p.pick([0, 1, 2, 5, 10])) for _ in range(length)] for letter in alphabet}
    m = motifs.Motif(alphabet=alphabet, counts=counts).counts
    letters = sorted(alphabet)
    harness.note("counts", counts)
    harness.code(f"m = motifs.Motif(alphabet={alphabet!r}, counts={counts!r}).counts", imports=["from Bio import motifs"])
    i, j = p.int(-length, length - 1), p.int(-length, length)
    step = p.pick([1, 1, 2, -1])
    columns = slice(*sorted((i, j))) if step == 1 else slice(None, None, step)
    letter = p.pick(alphabet)
    row = p.int(-len(letters), len(letters) - 1)
    rows = p.pick([slice(0, 2), slice(None), slice(1, None, 2), (0, 2), (3, 1)])
    row_slice = p.pick([slice(0, 2), slice(None), slice(1, None, 2), slice(3, 0, -1)])
    slice_names = [m.alphabet[k] for k in range(*row_slice.indices(4))]
    names = [m.alphabet[k] for k in (range(*rows.indices(4)) if isinstance(rows, slice) else rows)]
    harness.code(f"print(m[{letter!r}], m[{row}], m[{letter!r}, {i}], m[{letter!r}, {columns!r}], m[{row_slice!r}], m[{rows!r}, {i}], m[{rows!r}, {columns!r}])")
    check(list(m[letter]) == counts[letter] and list(m[row]) == counts[m.alphabet[row]], "A row of a position matrix looked up by letter or by number is not that row", "matrix: row",
          counts[letter], list(m[letter]))
    check(m[letter, i] == counts[letter][i] and m[row, i] == counts[m.alphabet[row]][i], "A cell of a position matrix is not the count of that letter at that position", "matrix: cell",
          counts[letter][i], m[letter, i])
    check(list(m[letter, columns]) == counts[letter][columns] and list(m[row, columns]) == counts[m.alphabet[row]][columns], "A slice of a row of a position matrix is not the slice of its counts",
          "matrix: row slice", counts[letter][columns], list(m[letter, columns]))
    got = m[row_slice]
    check({k: list(v) for k, v in got.items()} == {n: counts[n] for n in slice_names}, "Rows of a position matrix picked by a slice are not those rows", "matrix: rows",
          {n: counts[n] for n in slice_names}, {k: list(v) for k, v in got.items()})
    got = m[rows, i]
    check(dict(got) == {n: counts[n][i] for n in names}, "A column of a position matrix for some letters is not their counts at that position", "matrix: column", {n: counts[n][i] for n in names}, dict(got))
    got = m[rows, columns]
    check({k: list(v) for k, v in got.items()} == {n: counts[n][columns] for n in names}, "A block of a position matrix is not the counts of those letters at those positions", "matrix: block",
          {n: counts[n][columns] for n in names}, {k: list(v) for k, v in got.items()})
    check(list(m[(row,)]) == counts[m.alphabet[row]], "A one-element tuple index of a position matrix is not that row", "matrix: tuple of one", priority=MID)
    for bad in ("AC", 2.5, (0, 0, 0), (letter, "x"), (2.5, 0)):
        with harness.rejects(KeyError, IndexError, TypeError) as r:
            m[bad]
        check(not r.ok, "A position matrix accepts an index that names no row or cell", "matrix: bad index", "KeyError", repr(bad), LOW)
    if set(alphabet) == set("ACGT") and length:
        total = sum(sum(counts[x]) for x in "ACGT")
        if total:
            want = sum(sum(counts[x]) for x in "CG") / total
            check(abs(m.gc_content - want) < 1e-9, "gc_content of a position matrix is not the share of C and G counts", "matrix: gc content", want, m.gc_content)
        rc = m.reverse_complement()
        check(list(rc["A"]) == counts["T"][::-1] and list(rc["G"]) == counts["C"][::-1], "reverse_complement of a position matrix does not swap and reverse the rows", "matrix: reverse complement")
    with harness.rejects(strict=True) as r:
        consensus = str(m.consensus), str(m.anticonsensus), str(m.degenerate_consensus)
    if r.ok and all(sum(counts[x][c] for x in alphabet) > 0 for c in range(length)) and "U" not in alphabet:
        best = [max(counts[x][c] for x in alphabet) for c in range(length)]
        check(all(counts[x][c] == best[c] for c, x in enumerate(consensus[0])), "The consensus of a position matrix has a letter that is not the most frequent at its position", "matrix: consensus",
              best, consensus[0])

    whole = m[:, columns]
    check(isinstance(whole, matrix_module.GenericPositionMatrix) and whole.length == len(range(length)[columns]), "A column range of all letters of a position matrix is not a position matrix of that length",
          "matrix: column range", len(range(length)[columns]), type(whole).__name__, MID,
          why="The code of __getitem__ builds a position matrix for this case, as it does for other full selections.")


# --- pairwise ---------------------------------------------------------------------------------------------------------


def mode_pairwise(p):
    a = "".join(p.pick("ACGT") for _ in range(p.int(1, 12)))
    b = "".join(p.pick("ACGT") for _ in range(p.int(1, 12)))
    local = p.bool()
    match, mismatch = p.pick([1, 2, 5]), p.pick([-1, 0, -3, -0.5])
    open_, extend = p.pick([-2, -1, -0.5, -10]), p.pick([-0.1, -1, -0.5, 0])
    extend = max(extend, open_)  # an extension may not cost more than an opening
    scheme = p.pick(["xx", "mx", "ms", "md", "xs", "mc"])
    function = getattr(pairwise2.align, ("local" if local else "global") + scheme)
    args = {"xx": (), "mx": (match, mismatch), "ms": (match, mismatch, open_, extend), "md": (match, mismatch, open_, extend, open_ - 1, extend),
            "xs": (open_, extend), "mc": (match, mismatch, pairwise2.affine_penalty(open_, extend, p.bool()), pairwise2.affine_penalty(open_, extend))}[scheme]
    options = {}
    if p.bool():
        options["penalize_end_gaps"] = p.pick([True, False, (True, False)])
    if p.int(0, 3) == 3:
        options["penalize_extend_when_opening"] = True
    if p.int(0, 3) == 3:
        options["force_generic"] = True
    name = ("local" if local else "global") + scheme
    shown = ", ".join([repr(a), repr(b)] + [repr(x) if not callable(x) else "affine_penalty(...)" for x in args] + [f"{k}={v!r}" for k, v in options.items()])
    harness.note("call", f"pairwise2.align.{name}({shown})")
    harness.code(f"print(pairwise2.align.{name}({shown}, score_only=True))" if scheme != "mc" else f"# pairwise2.align.{name}({shown}, score_only=True)",
                 f"print(pairwise2.align.{name}({shown}, one_alignment_only=True))" if scheme != "mc" else "", imports=["from Bio import pairwise2", "from Bio.pairwise2 import affine_penalty"])
    with harness.rejects(strict=True) as r:
        score = function(a, b, *args, score_only=True, **options)
        alignments = function(a, b, *args, one_alignment_only=True, **options)
    if not r.ok:
        return
    if not alignments:
        check(local and score <= 1e-9, "pairwise2 returns no alignment although score_only reports a score for one", "pairwise: no alignment", "one alignment", (score, alignments), MID)
        return
    best = alignments[0]
    check(abs(best.score - score) < 1e-6, "pairwise2 with score_only=True returns another score than the best alignment has", "pairwise: score only", best.score, score,
          why="score_only is the fast path that large searches use; it must give the score of the alignment that the slow path reports.")
    if not local:
        check(best.seqA.replace("-", "") == a and best.seqB.replace("-", "") == b and len(best.seqA) == len(best.seqB), "A global alignment of pairwise2 does not hold both sequences in full",
              "pairwise: sequences", (a, b), (best.seqA, best.seqB))
    text = pairwise2.format_alignment(*best, full_sequences=p.bool())
    check(text.count("\n") >= 3 and "Score=" in text, "format_alignment does not print the alignment and its score", "pairwise: printed", priority=LOW)
    if p.int(0, 5) == 5:
        with contextlib.redirect_stdout(io.StringIO()):
            pairwise2.print_matrix([[0, 1.5, -2], [3, 4, 5]])


# --- paml -------------------------------------------------------------------------------------------------------------

PAML = [("codeml", codeml), ("baseml", baseml), ("yn00", yn00)]


def mode_paml(p):
    name, module = PAML[p.int(0, len(PAML) - 1)]
    body = p.bytes(p.remaining())
    text = body.decode("latin-1")
    fresh()
    path = os.path.join(WORK, "results.out")
    with open(path, "w", encoding="latin-1", newline="") as fh:
        fh.write(text)
    harness.note("reader", f"Bio.Phylo.PAML.{name}.read")
    harness.attach("results.out", text)
    harness.code(f"print({name}.read('results.out'))", imports=[f"from Bio.Phylo.PAML import {name}"])
    with harness.rejects() as r:
        results = module.read(path)
    if not r.ok:
        return
    check(isinstance(results, dict), f"{name}.read returns something else than a dictionary of results", "paml: result type", "dict", type(results).__name__, MID)
    harness.feature("paml", name, min(len(results), 4), sorted(str(k) for k in results)[:3])
    if name == "yn00":
        for a, others in results.items():
            for b in others:
                if isinstance(results.get(b), dict) and a in results[b]:
                    check(results[b][a] == others[b], "yn00.read gives two different results for the same pair of sequences", "paml: pair symmetry", others[b], results[b][a], MID)


MODES = [mode_jaspar, mode_cluster, mode_goa, mode_matrix, mode_pairwise, mode_paml]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = MODES[p.int(0, len(MODES) - 1)]
    harness.feature("mode", mode.__name__[5:])
    harness.note("mode", mode.__name__[5:])
    mode(p)


def seeds():
    out = []
    for mode in range(len(MODES) - 1):
        for k in range(12):
            out.append(bytes([(7 * k + 13 * j + 5 * k * j + mode) % 256 for j in range(260)]) + bytes([mode]))  # Params reads integers from the end
    root = harness.upstream("Tests", "PAML", "Results")
    if root is not None:
        for index, (name, _module) in enumerate(PAML):
            files = sorted((f for f in (root / name).rglob("*") if f.is_file()), key=lambda f: (f.stat().st_size, str(f)))
            for f in files[:30]:
                out.append(harness.head(f.read_bytes(), 12000) + bytes([index, len(MODES) - 1]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=20)
