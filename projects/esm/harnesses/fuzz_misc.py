#!/usr/bin/env python3
"""Fuzz the utilities the models are built from: slicing, packing, gathering, neighbours.

These helpers carry the data between the user's objects and the model's tensors. A pad
value in the wrong cell, a packed batch that unpacks into the wrong rows or a neighbour
list that keeps the wrong residues changes the model's input without any error. Each
input draws tensors or sequences and checks one helper against a plain reference:

1. ``slice_python_object_as_numpy`` and ``slice_any_object`` select the same elements
   NumPy does, for strings, lists and tuples.
2. ``stack_variable_length_tensors`` keeps every row and fills only the padding.
3. ``binpack`` and ``unbinpack`` are inverses, and packing changes no value.
4. ``batched_gather`` and ``node_gather`` return the elements a plain index returns.
5. ``knn_graph`` returns the nearest neighbours that are allowed, and no neighbour from
   another packed sequence.
6. ``rbf`` is the Gaussian its definition describes.
7. ``merge_ranges`` and ``merge_annotations`` cover exactly the positions they were
   given, sorted and without overlaps.
8. ``join_lists``, ``concat_objects`` and the chain break boundaries agree with a plain
   Python join.
"""

import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import esm.sdk.api  # noqa: F401  (esm.utils.misc pulls in the SDK through the type imports)
    from esm.utils.misc import (
        batched_gather,
        binpack,
        concat_objects,
        get_chainbreak_boundaries_from_sequence,
        join_lists,
        knn_graph,
        merge_annotations,
        merge_ranges,
        node_gather,
        rbf,
        slice_any_object,
        slice_python_object_as_numpy,
        stack_variable_length_tensors,
        unbinpack,
    )
    from esm.utils.types import FunctionAnnotation

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = ["import numpy as np", "import torch", "from esm.utils import misc"]

WHY = (
    "These helpers move the user's data into the model's tensors, so a value that lands "
    "in the wrong place changes the prediction with nothing to show for it."
)


def tensors(p, count: int, max_len: int, dims: int = 1):
    """A list of tensors of different lengths, as a batch of sequences would be."""
    out = []
    for _ in range(count):
        shape = [p.int(0, max_len)] + [p.int(1, 3) for _ in range(dims - 1)]
        size = 1
        for s in shape:
            size *= s
        out.append(torch.tensor(p.floats(size, -5.0, 5.0), dtype=torch.float32).reshape(shape))
    harness.note("tensors", [tuple(t.shape) for t in out])
    return out


def slicing(p):
    """Slicing a Python object the NumPy way selects the same elements NumPy does."""
    length = p.int(0, 12)
    kind = p.pick(["str", "list", "tuple"])
    harness.feature("object", kind)
    if kind == "str":
        obj = "".join(esmgen.AMINO_ACIDS[p.int(0, len(esmgen.AMINO_ACIDS) - 1)] for _ in range(length))
    elif kind == "list":
        obj = [p.int(0, 99) for _ in range(length)]
    else:
        obj = tuple(p.int(0, 99) for _ in range(length))
    index_kind = p.pick(["int", "list", "slice", "mask"])
    harness.feature("index", index_kind)
    if index_kind == "int":
        if not length:
            return  # there is no element to select from an empty object
        idx = p.int(0, length - 1)
    elif index_kind == "list":
        idx = [p.int(0, length - 1) for _ in range(p.int(0, length))] if length else []
    elif index_kind == "slice":
        idx = slice(p.int(0, length), p.int(0, length), p.pick([None, 1, 2]))
    else:
        idx = np.array([p.bool() for _ in range(length)], dtype=bool)
    harness.code(f"obj = {obj!r}", f"got = misc.slice_python_object_as_numpy(obj, {idx!r})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        got = slice_python_object_as_numpy(obj, idx)
        also = slice_any_object(obj, idx)
    if not r.ok:
        return
    reference = np.array(list(obj), dtype=object)
    want_items = list(reference[idx] if index_kind != "int" else reference[[idx]])
    want = "".join(want_items) if kind == "str" else type(obj)(want_items)
    harness.check(got == want, "slicing a Python object selects the wrong elements",
                  check="slice_python_object_as_numpy", expected=want, got=got, why=WHY)
    harness.check(also == want, "slice_any_object differs from slice_python_object_as_numpy",
                  check="slice_any_object", expected=want, got=also,
                  why="The two helpers are described as the same selection, so they must agree.")


def stacking(p):
    """Stacking tensors of different lengths keeps every value and pads the rest."""
    dims = p.int(1, 2)
    seqs = tensors(p, p.int(1, 4), p.int(0, 6), dims=dims)
    fill = harness.setting("constant_value", p.pick([0, -1, 7]), 0)
    harness.code(f"seqs = [torch.tensor({[t.tolist() for t in seqs]!r})]",
                 f"got = misc.stack_variable_length_tensors(seqs, constant_value={fill!r})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        got = stack_variable_length_tensors(seqs, constant_value=fill)
    if not r.ok:
        return
    shape = [len(seqs)] + np.max([list(s.shape) for s in seqs], 0).tolist()
    harness.check(list(got.shape) == shape, "the stacked batch has the wrong shape",
                  check="stack shape", expected=shape, got=list(got.shape), why=WHY)
    for i, seq in enumerate(seqs):
        window = got[i][tuple(slice(d) for d in seq.shape)]
        harness.check(torch.equal(window, seq), "stacking changes the values of a row",
                      check="stack keeps values", expected=seq.tolist(), got=window.tolist(), why=WHY)
        outside = got[i].clone()
        outside[tuple(slice(d) for d in seq.shape)] = fill
        harness.check(bool((outside == fill).all()), "stacking fills the padding with the wrong value",
                      check="stack padding", expected=fill, got=outside.tolist(),
                      why="The padding value is what tells the model a position is not there.")


def packing(p):
    """Packing several sequences into one row and unpacking returns the same values."""
    batch = p.int(1, 3)
    length = p.int(1, 8)
    counts = []
    ids = []
    for _ in range(batch):
        row, current, left = [], 0, length
        while left > 0:
            take = min(p.int(1, length), left)
            row += [current] * take
            left -= take
            current += 1
        counts.append(current)
        ids.append(row)
    sequence_id = torch.tensor(ids, dtype=torch.int64)
    total = sum(counts)
    data = torch.tensor(p.floats(total * length, -5.0, 5.0), dtype=torch.float32).reshape(total, length)
    harness.note("packing", f"{batch} rows of {length}, {counts} sequences per row")
    harness.code(f"sequence_id = torch.tensor({ids!r})",
                 f"data = torch.tensor({np.round(data.numpy(), 3).tolist()!r})",
                 "packed = misc.binpack(data, sequence_id, pad_value=0)",
                 "back = misc.unbinpack(packed, sequence_id, pad_value=0)", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        packed = binpack(data, sequence_id, pad_value=0.0)
        back = unbinpack(packed, sequence_id, pad_value=0.0)
    if not r.ok:
        return
    harness.check(list(packed.shape[:2]) == [batch, length], "packing gives the wrong shape",
                  check="binpack shape", expected=[batch, length], got=list(packed.shape[:2]), why=WHY)
    harness.check(back.shape[0] == total, "unpacking gives the wrong number of sequences",
                  check="unbinpack count", expected=total, got=back.shape[0], why=WHY)
    index = 0
    for row, count in zip(ids, counts):
        for seqid in range(count):
            size = row.count(seqid)
            want = data[index, :size]
            harness.check(torch.allclose(back[index, :size], want),
                          "a sequence changes when it is packed and unpacked",
                          check="packing round trip", expected=want.tolist(),
                          got=back[index, :size].tolist(), why=WHY)
            index += 1


def gathering(p):
    """Gathering along a dimension returns the elements a plain index returns."""
    which = p.pick(["batched", "node"])
    harness.feature("gather", which)
    if which == "batched":
        rows, cols = p.int(1, 4), p.int(1, 5)
        data = torch.tensor(p.floats(rows * cols, -5.0, 5.0), dtype=torch.float32).reshape(rows, cols)
        count = p.int(1, 4)
        inds = torch.tensor([[p.int(0, cols - 1) for _ in range(count)] for _ in range(rows)],
                            dtype=torch.int64)
        harness.code(f"data = torch.tensor({np.round(data.numpy(), 3).tolist()!r})",
                     f"inds = torch.tensor({inds.tolist()!r})",
                     "got = misc.batched_gather(data, inds, dim=-1, no_batch_dims=1)", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            got = batched_gather(data, inds, dim=-1, no_batch_dims=1)
        if not r.ok:
            return
        want = torch.stack([data[i][inds[i]] for i in range(rows)])
        harness.check(torch.equal(got, want), "batched_gather returns the wrong elements",
                      check="batched_gather", expected=want.tolist(), got=got.tolist(), why=WHY)
    else:
        nodes, width = p.int(1, 5), p.int(1, 3)
        s = torch.tensor(p.floats(nodes * width, -5.0, 5.0), dtype=torch.float32).reshape(nodes, width)
        degree = p.int(1, 3)
        edges = torch.tensor([[p.int(0, nodes - 1) for _ in range(degree)] for _ in range(nodes)],
                             dtype=torch.int64)
        harness.code(f"s = torch.tensor({np.round(s.numpy(), 3).tolist()!r})",
                     f"edges = torch.tensor({edges.tolist()!r})",
                     "got = misc.node_gather(s, edges)", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            got = node_gather(s, edges)
        if not r.ok:
            return
        want = s[edges]
        harness.check(got.shape == want.shape and torch.equal(got, want),
                      "node_gather returns the wrong neighbour features", check="node_gather",
                      expected=want.tolist(), got=got.tolist(),
                      why="Each node reads its neighbours through this gather, so wrong rows mean the model "
                          "reads the wrong part of the protein.")


def neighbours(p):
    """The neighbour graph keeps the nearest allowed residues and no others."""
    length = p.int(1, 8)
    coords = torch.tensor(p.floats(length * 3, -30.0, 30.0), dtype=torch.float32).reshape(1, length, 3)
    coord_mask = torch.tensor([[p.int(0, 3) > 0 for _ in range(length)]])
    padding_mask = torch.tensor([[p.int(0, 7) == 7 for _ in range(length)]])
    sequence_id = torch.tensor([[p.int(0, 1) for _ in range(length)]], dtype=torch.int64)
    no_knn = harness.setting("no_knn", p.pick([4, 1, 16]), 4)
    harness.code(f"coords = torch.tensor({np.round(coords.numpy(), 3).tolist()!r})",
                 f"coord_mask = torch.tensor({coord_mask.tolist()!r})",
                 f"padding_mask = torch.tensor({padding_mask.tolist()!r})",
                 f"sequence_id = torch.tensor({sequence_id.tolist()!r})",
                 f"edges, mask = misc.knn_graph(coords, coord_mask, padding_mask, sequence_id, "
                 f"no_knn={no_knn})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        edges, mask = knn_graph(coords, coord_mask, padding_mask, sequence_id, no_knn=no_knn)
    if not r.ok:
        return
    want_width = min(no_knn, length)
    harness.check(list(edges.shape) == [1, length, want_width],
                  "the neighbour graph has the wrong number of neighbours", check="knn shape",
                  expected=[1, length, want_width], got=list(edges.shape), why=WHY)
    harness.check(bool(((edges >= 0) & (edges < length)).all()),
                  "the neighbour graph names a residue that does not exist", check="knn edge range",
                  expected=f"0 to {length - 1}", got=edges.tolist(), why=WHY)
    for i in range(length):
        for j, keep in zip(edges[0, i].tolist(), mask[0, i].tolist()):
            if not keep:
                continue
            harness.check(not bool(padding_mask[0, i]) and not bool(padding_mask[0, j]),
                          "the neighbour graph keeps an edge to a padded position",
                          check="knn ignores padding", expected="no padded neighbour",
                          got=f"residue {i} keeps {j}",
                          why="A padded position is not part of the protein, so an edge to it feeds the "
                              "model data that is not there.")
            harness.check(int(sequence_id[0, i]) == int(sequence_id[0, j]),
                          "the neighbour graph joins residues of two different packed sequences",
                          check="knn respects sequence ids", expected="the same sequence id",
                          got=f"{int(sequence_id[0, i])} and {int(sequence_id[0, j])}",
                          why="Packing puts unrelated proteins in one row, so an edge across them mixes two "
                              "proteins together.")
        if bool(coord_mask[0, i]) and not bool(padding_mask[0, i]):
            same = [j for j in range(length) if bool(coord_mask[0, j]) and not bool(padding_mask[0, j])
                    and int(sequence_id[0, j]) == int(sequence_id[0, i])]
            if len(same) <= want_width:
                harness.check(set(edges[0, i].tolist()[: len(same)]) == set(same)
                              or not all(mask[0, i].tolist()[: len(same)]),
                              "the neighbour graph leaves out a residue that is close enough to keep",
                              check="knn keeps every candidate", expected=sorted(same),
                              got=sorted(edges[0, i].tolist()), why=WHY)


def radial(p):
    """The radial basis encoding is the Gaussian its definition describes."""
    count = p.int(1, 8)
    values = torch.tensor(p.floats(count, -50.0, 50.0), dtype=torch.float32)
    v_min = harness.setting("v_min", p.pick([0.0, -10.0, 2.0]), 0.0)
    v_max = harness.setting("v_max", p.pick([20.0, 1.0, 1e3]), 20.0)
    n_bins = harness.setting("n_bins", p.pick([16, 1, 4]), 16)
    harness.code(f"values = torch.tensor({np.round(values.numpy(), 3).tolist()!r})",
                 f"got = misc.rbf(values, {v_min!r}, {v_max!r}, n_bins={n_bins})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        got = rbf(values, v_min, v_max, n_bins=n_bins).numpy()
    if not r.ok:
        return
    centers = np.linspace(v_min, v_max, n_bins, dtype=np.float32)
    std = (v_max - v_min) / n_bins
    want = np.exp(-(((values.numpy()[:, None] - centers) / std) ** 2))
    harness.check(list(got.shape) == [count, n_bins], "the radial basis encoding has the wrong shape",
                  check="rbf shape", expected=[count, n_bins], got=list(got.shape), why=WHY)
    harness.check(esmgen.close(want, got, rtol=1e-4, atol=1e-6),
                  "the radial basis encoding differs from its definition", check="rbf vs formula",
                  expected=want, got=got, why=WHY)
    harness.check(bool(np.all(got >= 0.0) and np.all(got <= 1.0)),
                  "a radial basis value is outside the range 0 to 1", check="rbf range",
                  expected="between 0 and 1", got=got, why=WHY)


def ranges(p):
    """Merging ranges keeps every position and returns sorted, non-overlapping ranges."""
    count = p.int(0, 6)
    spans = []
    for _ in range(count):
        start = p.int(0, 30)
        spans.append((start, start + p.int(0, 8)))
    gap = harness.setting("merge_gap_max", p.pick([None, 0, 1, 5]), None)
    as_annotations = p.bool()
    harness.note("ranges", spans)
    if as_annotations:
        labels = [f"label{p.int(0, 2)}" for _ in spans]
        annotations = [FunctionAnnotation(label=l, start=s, end=e) for l, (s, e) in zip(labels, spans)]
        harness.code(f"annotations = {[(a.label, a.start, a.end) for a in annotations]!r}",
                     f"got = misc.merge_annotations(annotations, merge_gap_max={gap!r})", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            merged = merge_annotations(annotations, merge_gap_max=gap)
        if not r.ok:
            return
        for label in set(labels):
            covered = set()
            for l, (s, e) in zip(labels, spans):
                if l == label:
                    covered |= set(range(s, e + 1))
            out = set()
            for a in merged:
                if a.label == label:
                    out |= set(range(a.start, a.end + 1))
            harness.check(covered <= out, "merging annotations drops positions that were annotated",
                          check="merge_annotations covers the input", expected=sorted(covered),
                          got=sorted(out),
                          why="An annotation names the part of the protein that does something, so a lost "
                              "position drops a function from the record.")
            if gap in (None, 0):
                harness.check(out == covered, "merging annotations adds positions that were not annotated",
                              check="merge_annotations adds nothing", expected=sorted(covered),
                              got=sorted(out), why=WHY)
        for a, b in zip(merged, merged[1:]):
            if a.label == b.label:
                harness.check(a.end < b.start, "merged annotations still overlap",
                              check="merge_annotations no overlap", expected=f"{a.end} before {b.start}",
                              got=(a.start, a.end, b.start, b.end), why=WHY)
    else:
        given = [range(s, e) for s, e in spans]
        harness.code(f"ranges = {given!r}", f"got = misc.merge_ranges(ranges, merge_gap_max={gap!r})",
                     imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            merged = merge_ranges(given, merge_gap_max=gap)
        if not r.ok:
            return
        covered = set()
        for rng in given:
            covered |= set(rng)
        out = set()
        for rng in merged:
            out |= set(rng)
        harness.check(covered <= out, "merging ranges drops positions", check="merge_ranges covers the input",
                      expected=sorted(covered), got=sorted(out), why=WHY)
        if gap in (None, 0):
            harness.check(out == covered, "merging ranges adds positions that were not given",
                          check="merge_ranges adds nothing", expected=sorted(covered), got=sorted(out),
                          why=WHY)
        harness.check(all(a.start <= b.start for a, b in zip(merged, merged[1:])),
                      "the merged ranges are not sorted", check="merge_ranges sorted",
                      expected="sorted by start", got=[(r.start, r.stop) for r in merged], why=WHY)
        if gap in (None, 0):
            harness.check(all(a.stop <= b.start for a, b in zip(merged, merged[1:])),
                          "the merged ranges still overlap", check="merge_ranges no overlap",
                          expected="no overlap", got=[(r.start, r.stop) for r in merged], why=WHY)


def joining(p):
    """Joining lists and objects gives what a plain Python join gives."""
    which = p.pick(["lists", "objects", "chainbreaks"])
    harness.feature("joining", which)
    if which == "chainbreaks":
        parts = [esmgen.sequence(p, p.int(1, 6)) for _ in range(p.int(1, 3))]
        text = "|".join(parts)
        harness.code(f"got = misc.get_chainbreak_boundaries_from_sequence({text!r})", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            got = get_chainbreak_boundaries_from_sequence(text)
        if not r.ok:
            return
        want = []
        start = 0
        for part in parts:
            want.append([start, start + len(part)])
            start += len(part) + 1
        harness.check(np.array_equal(np.asarray(got), np.asarray(want)),
                      "the chain break boundaries do not match the chains in the sequence",
                      check="chainbreak boundaries", expected=want, got=np.asarray(got).tolist(),
                      why="These boundaries are where one chain ends and the next begins, so wrong ones "
                          "join two chains into one.")
    elif which == "lists":
        lists = [[p.int(0, 9) for _ in range(p.int(0, 4))] for _ in range(p.int(0, 4))]
        separator = p.pick([None, [0], [-1, -2]])
        harness.code(f"got = misc.join_lists({lists!r}, separator={separator!r})", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            got = join_lists(lists, separator=separator)
        if not r.ok:
            return
        want = []
        for i, part in enumerate(lists):
            if i and separator:
                want.extend(separator)
            want.extend(part)
        harness.check(got == want, "joining lists gives the wrong result", check="join_lists",
                      expected=want, got=got, why=WHY)
    else:
        kind = p.pick(["str", "list", "tensor"])
        if kind == "str":
            parts = [esmgen.sequence(p, p.int(0, 5)) for _ in range(p.int(1, 3))]
            separator = p.pick(["|", "", "--"])
            want = separator.join(parts)
        elif kind == "list":
            parts = [[p.int(0, 9) for _ in range(p.int(0, 4))] for _ in range(p.int(1, 3))]
            separator = p.pick([None, 0, -1])  # a single element, which concat_objects wraps in a list
            want = []
            for i, part in enumerate(parts):
                if i and separator is not None:
                    want.append(separator)
                want.extend(part)
        else:
            parts = [torch.tensor([p.int(0, 9) for _ in range(p.int(0, 4))], dtype=torch.int64)
                     for _ in range(p.int(1, 3))]
            separator = p.pick([None, 0, -1])  # a single element, which concat_objects wraps in a tensor
            pieces = []
            for i, part in enumerate(parts):
                if i and separator is not None:
                    pieces.append(torch.tensor([separator], dtype=torch.int64))
                pieces.append(part)
            want = torch.cat(pieces)
        harness.code(f"got = misc.concat_objects({parts!r}, {separator!r})", imports=IMPORTS)
        with harness.rejects(strict=True) as r:
            got = concat_objects(parts, separator)
        if not r.ok:
            return
        same = torch.equal(got, want) if kind == "tensor" else got == want
        harness.check(same, f"concatenating {kind} objects gives the wrong result",
                      check=f"concat_objects {kind}",
                      expected=want.tolist() if kind == "tensor" else want,
                      got=got.tolist() if kind == "tensor" else got, why=WHY)


FUNCTIONS = [slicing, stacking, packing, gathering, neighbours, radial, ranges, joining]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    fn(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=20)
