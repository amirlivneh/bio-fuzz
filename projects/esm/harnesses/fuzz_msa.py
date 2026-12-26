#!/usr/bin/env python3
"""Fuzz the multiple sequence alignment container: a3m, Stockholm, bytes, selection, stacking.

An MSA is the evidence a folding model reads besides the sequence itself, and the
deletion counts that come with it are a model feature. A row lost, a column shifted or a
deletion count attached to the wrong column quietly changes the prediction, so each input
draws an alignment and checks one group of operations:

1. Round trips: a3m text, Stockholm text, ``to_bytes``, ``to_sequence_bytes``,
   ``state_dict`` and ``FastMSA`` all return the same sequences, headers and deletions.
2. Deletion counts: the counts that ``from_a3m`` derives match a plain count of the
   lowercase insertions before each match column, and they stay attached to their
   columns through every selection.
3. Selection: ``select_positions``, ``select_sequences`` and indexing return exactly the
   rows and columns asked for, in order.
4. Joining: ``concat``, ``stack`` and ``pad_to_depth`` give the expected depth and
   length, keep the first row as the query, and leave the inputs alone.
5. ``seqid`` is the share of columns equal to the query, and ``greedy_select`` returns a
   subset that starts with the query.
"""

import io
import json
import os
import sys
import tempfile

import numpy as np

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import esm.models.esmfold2.paired_msa as paired_msa
    from esm.utils.msa.msa import MSA, FastMSA, a3m_deletion_counts
    from esm.utils.parsing import FastaEntry

import esmgen  # noqa: E402

IMPORTS = ["import io", "from esm.utils.msa.msa import MSA, FastMSA"]

MATCH = "ACDEFGHIKLMNPQRSTVWY-"
INSERT = "acdefghiklmnpqrstvwy."

WHY = (
    "An MSA is the evidence a structure prediction rests on, so a row or column that "
    "moves changes the prediction without any sign that anything went wrong."
)


def alignment(p, depth: int, columns: int, insertions: bool):
    """Rows that all describe the same match columns, with optional a3m insertions."""
    rows = []
    for _ in range(depth):
        out = []
        for _ in range(columns):
            if insertions and p.int(0, 3) == 3:
                for _ in range(p.int(1, 3)):
                    out.append(INSERT[p.int(0, len(INSERT) - 1)])
            out.append(MATCH[p.int(0, len(MATCH) - 1)])
        rows.append("".join(out))
    headers = [f"seq{i} description {i}" for i in range(depth)]
    harness.note("alignment", f"depth {depth}, {columns} match columns, insertions {insertions}")
    harness.profile("msa", "".join(rows))
    return rows, headers


def a3m_text(rows, headers) -> str:
    return "".join(f">{h}\n{s}\n" for h, s in zip(headers, rows))


def build(p, rows, headers):
    """The MSA under test, built the way a caller would."""
    how = p.pick(["a3m", "a3m_stripped", "sequences", "sequences_stripped"])
    harness.feature("build", how)
    text = a3m_text(rows, headers)
    if how.startswith("a3m"):
        strip = how.endswith("stripped")
        harness.code(f"text = {text!r}",
                     f"msa = MSA.from_a3m(io.StringIO(text), remove_insertions={strip})",
                     imports=IMPORTS)
        return MSA.from_a3m(io.StringIO(text), remove_insertions=strip), how
    strip = how.endswith("stripped")
    harness.code(f"msa = MSA.from_sequences({rows!r}, remove_insertions={strip})", imports=IMPORTS)
    return MSA.from_sequences(rows, remove_insertions=strip), how


def ragged(msa) -> bool:
    """True when the rows differ in length, so the operations that build an array cannot run.

    An a3m alignment that keeps its insertions is ragged by design: ``MSA.array`` and
    everything built on it is only defined once the insertions are stripped.
    """
    return len({len(s) for s in msa.sequences}) > 1


def reference_deletions(seq: str) -> list[int]:
    """Insertions before each match column, counted one character at a time."""
    counts, pending = [], 0
    for ch in seq:
        if ch == "." or ch.islower():
            pending += 1
        else:
            counts.append(pending)
            pending = 0
    return counts


def deletions(p, msa, rows, headers, how):
    """The deletion counts describe the insertions the sequences carried."""
    want = [reference_deletions(s) for s in rows]
    got = msa.deletions
    harness.check(got is not None or how == "sequences" or not any(sum(w) for w in want),
                  "an alignment with insertions carries no deletion counts",
                  check="deletions exist", expected=want, got=None,
                  why="The deletion counts are a model feature, so losing them changes what the model reads.")
    if got is None:
        return
    harness.check(np.asarray(got).shape == (len(rows), len(want[0])),
                  "the deletion counts have the wrong shape", check="deletions shape",
                  expected=(len(rows), len(want[0])), got=np.asarray(got).shape, why=WHY)
    harness.check(np.array_equal(np.asarray(got, dtype=int), np.asarray(want, dtype=int)),
                  "the deletion counts differ from the insertions in the alignment",
                  check="deletions vs insertions", expected=want, got=np.asarray(got).tolist(), why=WHY)
    one = a3m_deletion_counts(rows[0])
    harness.check(np.array_equal(np.asarray(one, dtype=int), np.asarray(want[0], dtype=int)),
                  "a3m_deletion_counts differs from a plain count of the insertions",
                  check="a3m_deletion_counts", expected=want[0], got=np.asarray(one).tolist(), why=WHY)


def round_trip(p, msa, rows, headers, how):
    """Writing the alignment out and reading it back gives the same alignment."""
    which = p.pick(["a3m", "bytes", "sequence_bytes", "state_dict", "fast"])
    harness.feature("round trip", which)
    if which != "a3m" and which != "state_dict" and ragged(msa):
        return  # these forms store a rectangular array, which an alignment with insertions is not
    harness.code(f"# {which} round trip of the alignment above", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        if which == "a3m":
            buffer = io.StringIO()
            msa.to_a3m(buffer)
            buffer.seek(0)
            back = MSA.from_a3m(buffer)
        elif which == "bytes":
            back = MSA.from_bytes(msa.to_bytes())
        elif which == "sequence_bytes":
            back = MSA.from_sequence_bytes(msa.to_sequence_bytes())
        elif which == "state_dict":
            serializable = p.bool()
            back = MSA.from_state_dict(msa.state_dict(json_serializable=serializable))
        else:
            back = msa.to_fast_msa().to_msa()
    if not r.ok:
        return
    harness.check(back.sequences == msa.sequences, f"the {which} round trip changes the sequences",
                  check=f"{which} sequences", expected=msa.sequences, got=back.sequences, why=WHY)
    harness.check(back.depth == msa.depth and back.seqlen == msa.seqlen,
                  f"the {which} round trip changes the size of the alignment", check=f"{which} size",
                  expected=(msa.depth, msa.seqlen), got=(back.depth, back.seqlen), why=WHY)
    if which in ("a3m", "bytes") and any(msa.headers):
        harness.check(back.headers == msa.headers, f"the {which} round trip changes the headers",
                      check=f"{which} headers", expected=msa.headers, got=back.headers,
                      why="A header names the organism a row came from, so a lost header makes the "
                          "alignment impossible to trace.")
    if which == "state_dict" and msa.deletions is not None:
        harness.check(back.deletions is not None and np.array_equal(
            np.asarray(back.deletions), np.asarray(msa.deletions)),
            "the state dict round trip loses the deletion counts", check="state_dict deletions",
            expected=np.asarray(msa.deletions).tolist(), got=None if back.deletions is None
            else np.asarray(back.deletions).tolist(), why=WHY)


def stockholm(p, msa, rows, headers, how):
    """Stockholm text is read back with the insertion columns of the query removed."""
    stripped = [s.replace(".", "-").upper() for s in msa.sequences]
    width = max(len(h) for h in headers) + 2
    text = "# STOCKHOLM 1.0\n" + "".join(
        f"{h.split()[0]:<{width}}{s}\n" for h, s in zip(headers, stripped)) + "//\n"
    remove = harness.setting("remove_insertions", p.bool(), True)
    harness.code(f"text = {text!r}",
                 f"msa = MSA.from_stockholm(io.StringIO(text), remove_insertions={remove})",
                 imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        back = MSA.from_stockholm(io.StringIO(text), remove_insertions=remove)
    if not r.ok:
        return
    keep = [i for i, aa in enumerate(stripped[0]) if aa != "-"] if remove else list(range(len(stripped[0])))
    want = ["".join(s[i] for i in keep) for s in stripped]
    harness.check(back.sequences == want, "reading Stockholm text gives different sequences",
                  check="stockholm sequences", expected=want, got=back.sequences, why=WHY)
    harness.check(back.depth == len(rows), "reading Stockholm text loses rows",
                  check="stockholm depth", expected=len(rows), got=back.depth, why=WHY)


def selection(p, msa, rows, headers, how):
    """Selecting rows or columns returns exactly what was asked for."""
    which = p.pick(["positions", "sequences", "getitem_slice", "getitem_int", "getitem_list"])
    harness.feature("selection", which)
    depth = msa.depth
    length = min(len(s) for s in msa.sequences)
    if which in ("positions", "getitem_list"):
        count = p.int(0, max(length, 1))
        idx = [p.int(0, length - 1) for _ in range(count)] if length else []
    elif which == "sequences":
        idx = [p.int(0, depth - 1) for _ in range(p.int(0, depth))]
    elif which == "getitem_int":
        idx = p.int(0, max(length - 1, 0))
    else:
        start, stop = p.int(0, length), p.int(0, length)
        idx = slice(start, stop, p.pick([None, 1, 2]))
    harness.code(f"selected = msa.{'select_positions' if which == 'positions' else 'select_sequences'}({idx!r})"
                 if which in ("positions", "sequences") else f"selected = msa[{idx!r}]", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        if which == "positions":
            got = msa.select_positions(idx)
        elif which == "sequences":
            got = msa.select_sequences(idx)
        else:
            got = msa[idx]
    if not r.ok:
        return
    if which == "sequences":
        want = [msa.sequences[i] for i in idx]
    elif which == "positions" or which == "getitem_list":
        want = ["".join(s[i] for i in idx) for s in msa.sequences]
    elif which == "getitem_int":
        want = [s[idx] for s in msa.sequences]
    else:
        want = [s[idx] for s in msa.sequences]
    harness.check(got.sequences == want, f"{which} selects the wrong part of the alignment",
                  check=f"selection {which}", expected=want, got=got.sequences, why=WHY)
    if msa.deletions is not None and got.deletions is not None and which in ("positions", "getitem_list"):
        want_dels = np.asarray(msa.deletions)[:, idx] if idx else np.asarray(msa.deletions)[:, []]
        if np.asarray(msa.deletions).shape[1] == msa.seqlen:
            harness.check(np.array_equal(np.asarray(got.deletions), want_dels),
                          "selecting columns leaves the deletion counts on the wrong columns",
                          check="selection deletions", expected=want_dels.tolist(),
                          got=np.asarray(got.deletions).tolist(), why=WHY)


def joining(p, msa, rows, headers, how):
    """Concatenating, stacking and padding give the expected size."""
    which = p.pick(["concat", "stack", "pad"])
    harness.feature("joining", which)
    with harness.rejects(strict=True) as r:
        if which == "concat":
            token = harness.setting("join_token", p.pick(["|", "", None, "::"]), "|")
            harness.code(f"joined = MSA.concat([msa, msa], join_token={token!r})", imports=IMPORTS)
            got = MSA.concat([msa, msa], join_token=token)
            width = len(token or "")
            harness.check(got.depth == msa.depth and got.seqlen == 2 * msa.seqlen + width,
                          "concatenating two alignments gives the wrong size", check="concat size",
                          expected=(msa.depth, 2 * msa.seqlen + width), got=(got.depth, got.seqlen), why=WHY)
            harness.check(got.sequences == [s + (token or "") + s for s in msa.sequences],
                          "concatenating two alignments changes the sequences", check="concat sequences",
                          expected=[s + (token or "") + s for s in msa.sequences], got=got.sequences, why=WHY)
            if token == "" and msa.deletions is not None and got.deletions is not None:
                harness.check(np.asarray(got.deletions).shape[1] == 2 * np.asarray(msa.deletions).shape[1],
                              "concatenating alignments gives the wrong number of deletion columns",
                              check="concat deletions", expected=2 * np.asarray(msa.deletions).shape[1],
                              got=np.asarray(got.deletions).shape[1], why=WHY)
        elif which == "stack":
            drop = harness.setting("remove_query_from_later_msas", p.bool(), True)
            harness.code(f"stacked = MSA.stack([msa, msa], remove_query_from_later_msas={drop})", imports=IMPORTS)
            got = MSA.stack([msa, msa], remove_query_from_later_msas=drop)
            want = 2 * msa.depth - (1 if drop and msa.depth else 0)
            harness.check(got.depth == want, "stacking two alignments gives the wrong depth",
                          check="stack depth", expected=want, got=got.depth, why=WHY)
            harness.check(not msa.depth or got.sequences[0] == msa.query,
                          "stacking two alignments moves the query away from the first row",
                          check="stack query first", expected=msa.query if msa.depth else None,
                          got=got.sequences[0] if got.depth else None, why=WHY)
        else:
            depth = msa.depth + p.int(0, 3)
            harness.code(f"padded = msa.pad_to_depth({depth})", imports=IMPORTS)
            got = msa.pad_to_depth(depth)
            harness.check(got.depth == depth and got.seqlen == msa.seqlen,
                          "padding the alignment gives the wrong size", check="pad size",
                          expected=(depth, msa.seqlen), got=(got.depth, got.seqlen), why=WHY)
            harness.check(got.sequences[: msa.depth] == msa.sequences,
                          "padding the alignment changes the rows it already had", check="pad keeps rows",
                          expected=msa.sequences, got=got.sequences[: msa.depth], why=WHY)
            harness.check(all(set(s) <= {"-"} for s in got.sequences[msa.depth:]),
                          "padding adds rows that are not all gaps", check="pad rows are gaps",
                          expected="only gaps", got=got.sequences[msa.depth:],
                          why="A padded row that is not all gaps is read as evidence that does not exist.")
    if not r.ok:
        return
    harness.check(msa.sequences == rows or how.endswith("stripped"),
                  f"{which} changed the alignment it was given", check=f"{which} leaves the input alone",
                  expected=rows, got=msa.sequences, why=WHY)


def identity(p, msa, rows, headers, how):
    """Sequence identity is the share of columns that match the query."""
    if ragged(msa):
        return
    harness.code("got = msa.seqid", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        got = msa.seqid
    if not r.ok:
        return
    query = msa.query
    want = np.array([sum(a == b for a, b in zip(query, s)) / len(query) if len(query) else 0.0
                     for s in msa.sequences])
    harness.check(esmgen.close(want, np.asarray(got), rtol=1e-9, atol=1e-9),
                  "seqid differs from the share of columns that match the query",
                  check="seqid vs hamming", expected=want.tolist(), got=np.asarray(got).tolist(),
                  why="Sequence identity decides which rows are kept, so a wrong value drops the useful ones.")
    harness.check(abs(float(np.asarray(got)[0]) - 1.0) < 1e-9 or not len(query),
                  "the identity of the query with itself is not 1", check="seqid of the query",
                  expected=1.0, got=float(np.asarray(got)[0]), why=WHY)


def greedy(p, msa, rows, headers, how):
    """Greedy selection returns a subset of the rows that starts with the query."""
    if ragged(msa):
        return
    num = p.int(1, msa.depth + 1)
    mode = harness.setting("mode", p.pick(["max", "min"]), "max")
    harness.code(f"selected = msa.greedy_select({num}, mode={mode!r})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        got = msa.greedy_select(num, mode=mode)
    if not r.ok:
        return
    harness.check(got.depth == min(num, msa.depth), "greedy selection returns the wrong number of rows",
                  check="greedy depth", expected=min(num, msa.depth), got=got.depth, why=WHY)
    harness.check(got.sequences[0] == msa.query, "greedy selection drops the query sequence",
                  check="greedy keeps the query", expected=msa.query, got=got.sequences[0],
                  why="Every row is read relative to the query, so an alignment without it is meaningless.")
    pool = list(msa.sequences)
    for s in got.sequences:
        harness.check(s in pool, "greedy selection returns a row that is not in the alignment",
                      check="greedy subset", expected="a row of the alignment", got=s, why=WHY)
        if s in pool:
            pool.remove(s)


def fast(p, msa, rows, headers, how):
    """FastMSA keeps the same alignment as the MSA it came from."""
    if ragged(msa):
        return
    harness.code("fast = FastMSA(msa.array, msa.headers)", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        fast_msa = FastMSA(msa.array, msa.headers)
        which = p.pick(["select", "pad", "concat", "bytes", "stack", "uneven", "refusals"])
        harness.feature("fast", which)
        if which == "select":
            idx = [p.int(0, msa.depth - 1) for _ in range(p.int(0, msa.depth))]
            got = fast_msa.select_sequences(idx).to_msa()
            want = [msa.sequences[i] for i in idx]
        elif which == "pad":
            depth = msa.depth + p.int(0, 3)
            got = fast_msa.pad_to_depth(depth).to_msa()
            want = msa.sequences + ["-" * msa.seqlen] * (depth - msa.depth)
        elif which == "concat":
            got = FastMSA.concat([fast_msa, fast_msa], join_token=None).to_msa()
            want = [s + s for s in msa.sequences]
        elif which == "stack":
            keep_query = p.bool()
            named = p.bool()
            parts = [FastMSA(msa.array, list(msa.headers) if named else None) for _ in range(p.int(1, 3))]
            harness.code(*([] if named else ["fast = FastMSA(msa.array, None)"]), f"stacked = FastMSA.stack([fast] * {len(parts)}, remove_query_from_later_msas={not keep_query})", imports=IMPORTS)
            try:
                stacked = FastMSA.stack(parts, remove_query_from_later_msas=not keep_query)
            except AssertionError as e:
                harness.check(named, "FastMSA.stack cannot stack alignments that have no headers: it passes an empty header list, which the result refuses",
                              check="fast stack without headers", expected="a stacked alignment without headers", got=repr(e), why=WHY, priority=harness.LOW)
                raise
            got = stacked.to_msa()
            later = msa.sequences if keep_query else msa.sequences[1:]
            want = msa.sequences + later * (len(parts) - 1)
            if named:
                later_names = msa.headers if keep_query else msa.headers[1:]
                harness.check(got.headers == list(msa.headers) + list(later_names) * (len(parts) - 1), "FastMSA.stack pairs a sequence with the header of another sequence",
                              check="fast stack headers", expected=list(msa.headers) + list(later_names) * (len(parts) - 1), got=got.headers, why=WHY)
        elif which == "uneven":
            extra = p.int(1, 3)
            deeper = fast_msa.pad_to_depth(msa.depth + extra)
            harness.code(f"deeper = fast.pad_to_depth({msa.depth + extra})", "joined = FastMSA.concat([fast, deeper], allow_depth_mismatch=True)", imports=IMPORTS)
            joined = FastMSA.concat([fast_msa, deeper], allow_depth_mismatch=True)
            got = joined.to_msa()
            want = [s + s for s in msa.sequences] + ["-" * (2 * msa.seqlen)] * extra
            names = [f"{h}|{h}" for h in msa.headers] + ["|"] * extra
            harness.check(got.headers == names, "FastMSA.concat of alignments of different depth pairs the headers of different rows", check="fast uneven headers",
                          expected=names, got=got.headers, why=WHY)
        elif which == "refusals":
            deeper = fast_msa.pad_to_depth(msa.depth + 1)
            call = p.pick([lambda: FastMSA.concat([]), lambda: FastMSA.concat([fast_msa, fast_msa], join_token="|"), lambda: FastMSA.concat([fast_msa, deeper]),
                           lambda: fast_msa.pad_to_depth(msa.depth - 1)])
            with harness.rejects(ValueError, NotImplementedError) as refusal:
                call()
            harness.check(not refusal.ok, "FastMSA accepts a join that it documents as an error (no alignment, a join token, different depths, a smaller depth)",
                          check="fast refusals", expected="ValueError or NotImplementedError", got="accepted", why=WHY)
            return
        else:
            # FastMSA reads the bytes MSA writes; it has no writer of its own.
            if p.bool():
                got = FastMSA.from_bytes(msa.to_bytes()).to_msa()
            else:
                got = FastMSA.from_sequence_bytes(msa.to_sequence_bytes()).to_msa()
            want = msa.sequences
    if not r.ok:
        return
    harness.check(got.sequences == want, f"FastMSA {which} gives a different alignment",
                  check=f"fast {which}", expected=want, got=got.sequences, why=WHY)


def pairing(p, msa, rows, headers, how):
    """The paired alignment of several chains: rows join sequences of one species, the others follow one chain at a time."""
    letters = paired_msa.protein_letter_to_res_type()
    gap = letters["-"]
    n_chains = p.int(1, 4)
    chains, query_types, asym, res, text = {}, {}, [], [], []
    tables = {}  # chain -> list of (residue types, deletion counts, species) per sequence
    for c in range(n_chains):
        length = p.int(1, 5)
        depth = p.int(0, 5)
        query = [p.pick("ACDEFGHIKLMNPQRSTVWY") for _ in range(length)]
        query_types[c] = np.array([letters[x] for x in query], dtype=np.int64)
        asym += [c] * length
        res += list(range(length))
        if p.int(0, 5) == 0:  # a token of a modified residue past the query length
            asym.append(c)
            res.append(length + p.int(0, 1))
        if depth == 0:
            chains[c] = None if p.bool() else MSA([])
            tables[c] = [(tuple(query_types[c]), tuple([0.0] * length), -1)]
            text.append(f"chain {c}: no alignment, query {''.join(query)}")
            continue
        entries, table = [], []
        for i in range(depth):
            matches = query if i == 0 else [p.pick("ACDEFGHIKLMNPQRSTVWY-X") for _ in range(length)]
            sequence, counts = "", []
            for x in matches:
                inserted = p.int(1, 2) if p.int(0, 7) == 0 else 0
                sequence += "".join(p.pick("acdy.") for _ in range(inserted)) + x
                counts.append(float(inserted))
            species = p.pick([-1, None, 1, 2, 3])
            header = f"seq{i}" + ("" if species is None else f" key={species}") + (" extra" if p.bool() else "")
            entries.append(FastaEntry(header, sequence))
            table.append((tuple(letters[x] for x in matches), tuple(counts), -1 if species is None else species))
        chains[c] = MSA(entries)
        tables[c] = table
        text.append(f"chain {c}: " + "; ".join(f">{e.header} {e.sequence}" for e in entries))
    limits = {}
    if p.int(0, 4) == 0:
        limits = {p.pick(["max_pairs", "max_total", "max_seqs"]): p.int(1, 6)}
    token_asym, token_res = np.array(asym, dtype=np.int64), np.array(res, dtype=np.int64)
    harness.note("chains", text)
    harness.note("tokens", {"asym": asym, "residue": res, **limits})
    harness.code("from esm.models.esmfold2.paired_msa import construct_paired_msa", "from esm.utils.parsing import FastaEntry",
                 "# chains: one MSA([FastaEntry(header, sequence), ...]) per chain as listed, None for a chain without alignment",
                 f"residues, deletions, paired = construct_paired_msa(chains, query_types, np.array({asym}), np.array({res}), **{limits!r})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        residues, deleted, paired = paired_msa.construct_paired_msa(chains, query_types, token_asym, token_res, **limits)
    if not r.ok:
        return
    rows_out, tokens = residues.shape
    harness.check(residues.shape == deleted.shape == paired.shape and tokens == len(asym) and rows_out >= 1, "The paired alignment does not have one column per token",
                  check="paired: shape", expected=(">= 1", len(asym)), got=[residues.shape, deleted.shape, paired.shape], why=WHY)
    if "max_seqs" in limits:
        harness.check(rows_out <= limits["max_seqs"], "The paired alignment has more rows than max_seqs", check="paired: max_seqs", expected=limits["max_seqs"], got=rows_out, why=WHY)
    again = paired_msa.construct_paired_msa(dict(reversed(list(chains.items()))), query_types, token_asym, token_res, **limits)
    harness.check(all(np.array_equal(a, b) for a, b in zip((residues, deleted, paired), again)), "The paired alignment depends on the order in which the chains are given",
                  check="paired: chain order", why=WHY)
    # Which sequence of each chain does each row show? Only decided when the rows of a chain differ.
    shared: dict[int, int] = {}
    for c, table in tables.items():
        for i, (_, _, species) in enumerate(table):
            if i and species != -1:
                shared[species] = shared.get(species, 0) + 1
    shared_species = {s for s, count in shared.items() if count > 1}
    seen: dict[tuple, int] = {}
    last_paired_row, first_unpaired_row = 0, None
    for row in range(rows_out):
        species_of_row = set()
        for c, table in tables.items():
            columns = np.flatnonzero(token_asym == c)
            width = len(table[0][0])
            source = np.minimum(token_res[columns], width - 1)
            flags = set(paired[row, columns].tolist())
            harness.check(len(flags) == 1 and flags <= {0.0, 1.0}, "The paired flag is not one value of 0 or 1 for all tokens of a chain", check="paired: flag per chain",
                          expected="0 or 1", got=sorted(flags), why=WHY)
            flag = paired[row, columns[0]] == 1
            shown = (tuple(residues[row, columns].tolist()), tuple(deleted[row, columns].tolist()))
            options = [i for i, (types, counts, _) in enumerate(table) if (tuple(types[k] for k in source), tuple(counts[k] for k in source)) == shown]
            empty = all(x == gap for x in shown[0]) and not any(shown[1])
            harness.check(bool(options) or empty, "A row of the paired alignment shows residues or deletion counts that no sequence of the chain has", check="paired: row from the chain",
                          expected=[t[0] for t in table], got=shown, why=WHY)
            if row == 0:
                harness.check(0 in options and flag, "The first row of the paired alignment is not the query of every chain, marked as paired", check="paired: query row",
                              expected=table[0][0], got=shown, why=WHY)
                continue
            if len(options) != 1 or (empty and options):
                if flag:
                    species_of_row.add(None)  # cannot tell which sequence this is
                continue
            i = options[0]
            seen[(c, i)] = seen.get((c, i), 0) + 1
            species = table[i][2]
            harness.check(i != 0, "A later row of the paired alignment shows the query of a chain again", check="paired: query once", got=row, why=WHY)
            if flag:
                species_of_row.add(species)
                harness.check(species in shared_species, "A row marks a chain as paired, but its sequence there has no species that another sequence shares", check="paired: flag needs species",
                              expected=sorted(shared_species), got=species, why=WHY)
            else:
                harness.check(species not in shared_species, "A sequence whose species another sequence shares is shown as not paired", check="paired: species gets the flag",
                              expected="paired", got={"chain": c, "sequence": i, "species": species}, why=WHY)
        if row == 0:
            continue
        known = species_of_row - {None}
        harness.check(len(known) <= 1, "One row of the paired alignment joins sequences of different species as paired", check="paired: one species per row", expected="one species",
                      got=sorted(known), why=WHY)
        if paired[row].any():
            last_paired_row = row
        elif first_unpaired_row is None:
            first_unpaired_row = row
    harness.check(first_unpaired_row is None or first_unpaired_row > last_paired_row, "A row without any paired chain comes before a paired row", check="paired: paired rows first",
                  expected="paired rows, then the rest", got={"first row without pairs": first_unpaired_row, "last paired row": last_paired_row}, why=WHY)
    if limits:
        return
    for c, table in tables.items():
        distinct = len({(t[0], t[1]) for t in table}) == len(table) and not any(all(x == gap for x in t[0]) and not any(t[1]) for t in table)
        if not distinct or np.any(token_res[token_asym == c] >= len(table[0][0])):
            continue
        for i in range(1, len(table)):
            count = seen.get((c, i), 0)
            if table[i][2] in shared_species:
                harness.check(count >= 1, "A sequence with a shared species is missing from the paired alignment", check="paired: nothing lost", expected=">= 1 row",
                              got={"chain": c, "sequence": i, "rows": count}, why=WHY)
            else:
                harness.check(count == 1, "A sequence without a shared species is not in the paired alignment exactly once", check="paired: unpaired once", expected="1 row",
                              got={"chain": c, "sequence": i, "rows": count}, why=WHY)


TOOL_DIR = tempfile.mkdtemp(prefix="esm-msa-tool-")
TOOL = os.path.join(TOOL_DIR, "hhfilter")
with open(TOOL, "w") as _f:
    # A stand-in for the hhfilter program: it keeps the rows that the harness lists, and records what it was given.
    _f.write(f"""#!{sys.executable} -S
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
value = lambda flag: args[args.index(flag) + 1]
text = open(value("-i")).read()
keep = json.load(open(os.path.join(here, "keep.json")))
blocks = [block for block in text.split(">") if block]
json.dump({{"args": args, "input": text}}, open(os.path.join(here, "seen.json"), "w"))
open(value("-o"), "w").write("".join(">" + blocks[i] + ("" if blocks[i].endswith("\\n") else "\\n") for i in keep))
""")
os.chmod(TOOL, 0o755)


def filtering(p, msa, rows, headers, how):
    """``hhfilter`` and ``select_diverse_sequences`` keep the rows that the filter program returns."""
    depth = msa.depth
    keep = [0] + sorted({p.int(1, depth - 1) for _ in range(p.int(0, depth))}) if depth > 1 else [0]
    with open(os.path.join(TOOL_DIR, "keep.json"), "w") as f:
        json.dump(keep, f)
    options = dict(seqid=p.pick([90, 100, 50]), diff=p.pick([0, 1, 100]), cov=p.pick([0, 50]), qid=p.pick([0, 30]), qsc=p.pick([-20.0, 0.5]))
    harness.note("filter", f"the stand-in program keeps rows {keep}; options {options}")
    harness.code(f"kept = msa.hhfilter(**{options!r})  # with a filter program that keeps rows {keep}", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        got = msa.hhfilter(binary=TOOL, **options)
    if not r.ok:
        return
    with open(os.path.join(TOOL_DIR, "seen.json")) as f:
        seen = json.load(f)
    args = seen["args"]
    flag = lambda name: args[args.index(name) + 1] if name in args else None  # noqa: E731
    want_flags = {"-id": str(options["seqid"]), "-diff": str(options["diff"]), "-cov": str(options["cov"]), "-qid": str(options["qid"]),
                  "-qsc": str(options["qsc"]), "-M": "a3m"}
    harness.check({k: flag(k) for k in want_flags} == want_flags, "hhfilter does not pass its options to the filter program",
                  check="hhfilter options", expected=want_flags, got={k: flag(k) for k in want_flags}, why=WHY)
    given = [block.split("\n", 1)[1].strip() for block in seen["input"].split(">") if block]
    harness.check(given == list(msa.sequences), "hhfilter hands other sequences to the filter program than the alignment holds",
                  check="hhfilter input", expected=list(msa.sequences), got=given, why=WHY)
    harness.check(got.sequences == [msa.sequences[i] for i in keep] and got.headers == [msa.headers[i] for i in keep],
                  "MSA.hhfilter does not return the rows that the filter program kept", check="hhfilter rows",
                  expected=[msa.sequences[i] for i in keep], got=got.sequences, why=WHY)
    num = p.int(1, depth + 1)
    seed = p.int(0, 99)
    harness.code(f"np.random.seed({seed})", f"diverse = msa.select_diverse_sequences({num})")
    old_path = os.environ.get("PATH", "")
    os.environ["PATH"] = TOOL_DIR + os.pathsep + old_path
    np.random.seed(seed)
    try:
        with harness.rejects(strict=True) as r:
            diverse = msa.select_diverse_sequences(num)
    finally:
        os.environ["PATH"] = old_path
    if not r.ok:
        return
    if num >= depth:
        harness.check(diverse.sequences == msa.sequences, "select_diverse_sequences changes an alignment that is already small enough",
                      check="diverse keeps a small alignment", expected=depth, got=diverse.depth, why=WHY)
        return
    with open(os.path.join(TOOL_DIR, "seen.json")) as f:
        args = json.load(f)["args"]
    harness.check(args[args.index("-diff") + 1] == str(num), "select_diverse_sequences does not ask the filter for the wanted number of rows",
                  check="diverse asks for the number", expected=str(num), got=args[args.index("-diff") + 1], why=WHY)
    harness.check(diverse.depth == min(num, len(keep)), "select_diverse_sequences returns another number of rows than asked for",
                  check="diverse depth", expected=min(num, len(keep)), got=diverse.depth, why=WHY)
    harness.check(diverse.sequences[0] == msa.query, "select_diverse_sequences drops the query sequence", check="diverse keeps the query",
                  expected=msa.query, got=diverse.sequences[0], why="Every row is read relative to the query, so an alignment without it is meaningless.")
    pool = [(msa.headers[i], msa.sequences[i]) for i in keep]
    rows_got = list(zip(diverse.headers, diverse.sequences))
    positions = [pool.index(row) if row in pool else -1 for row in rows_got]
    harness.check(-1 not in positions and (len(set(pool)) < len(pool) or positions == sorted(set(positions))),
                  "select_diverse_sequences returns a row that the filter dropped, a row twice, or rows out of order", check="diverse subset",
                  expected=pool, got=rows_got, why=WHY)


FUNCTIONS = [deletions, round_trip, stockholm, selection, joining, identity, greedy, fast, pairing, filtering]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    depth = p.int(1, 6)
    columns = p.int(1, 12)
    rows, headers = alignment(p, depth, columns, insertions=p.bool())
    msa, how = build(p, rows, headers)
    fn(p, msa, rows, headers, how)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=20)
