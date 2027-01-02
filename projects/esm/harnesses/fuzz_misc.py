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
9. ``EsmFold2HFAdapter`` around a stand-in for the Hugging Face model: the features reach the
   model under its names, the sampler settings of one call do not stay in the configuration,
   token masking keeps special tokens, and the documented refusals hold.
10. ``SequentialDataclass``: a slice or a join of a record moves every field together, and a
   field of another length is refused.
11. The fp8 (8-bit float) copies of the ESM C projections: a stored weight stays within 8-bit
   rounding of its source, each copy gives the output of its stored weights, and
   ``convert_esmc_to_fp8_`` swaps every projection inside the transformer blocks and nothing else.
12. ``EMACodebook``, the code table of the structure tokenizer: every vector gets its nearest
   code, the lookups return the stored rows, and the first training call fills the table from
   the input.
13. ``InterPro`` on three small files in the layouts that InterPro publishes: the entry list,
   the hierarchy and the map to GO terms come back as written.
14. ``InterProQuantizedTokenizer`` on small keyword, weight and hyperplane files: each residue gets
   the hash token of the keywords of the annotations that cover it, ``encode`` gives the place of
   each token in the vocabulary, and ``encode_function_annotations`` agrees and round trips sites.
15. Structures that are packed into one row are aligned as each of them alone; rotary embeddings turn
   each pair of values by the angle that the position defines, in every number format; ``maybe_list``.
"""

import os
import tempfile
import types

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
    from esm.models.esmfold2.hf_adapter import EsmFold2HFAdapter, translate_features
    from esm.models.esmfold2 import fp8  # noqa: F401  (instrumented here; used in eight_bit)
    from esm.models.esmfold2 import hf_checkpoint
    from esm.layers.codebook import EMACodebook
    from esm.utils.function import interpro as interpro_module
    from esm.tokenization.function_tokenizer import InterProQuantizedTokenizer
    from esm.tokenization.residue_tokenizer import ResidueAnnotationsTokenizer
    from esm.utils.function.encode_decode import decode_residue_annotation_tokens, encode_function_annotations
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


class StandInFold(torch.nn.Module):
    """A stand-in for the Hugging Face ESMFold2 model: it records what the adapter hands to ``fold``."""

    def __init__(self, fail: bool):
        super().__init__()
        head = types.SimpleNamespace(noise_scale=1.0, step_scale=1.5, inference_sigma_cap=None)
        esmc = types.SimpleNamespace(bos_token_id=0, eos_token_id=2, pad_token_id=1, mask_token_id=32)
        self.config = types.SimpleNamespace(structure_head=head, esmc_config=esmc, chunk_size=None)
        self.block = torch.nn.Linear(1, 1)
        self.block.chunk_size = None
        self.fail = fail
        self.seen = None

    @property
    def device(self):
        return torch.device("cpu")

    def fold(self, **kwargs):
        head = self.config.structure_head
        self.seen = dict(kwargs=kwargs, head=(head.noise_scale, head.step_scale, head.inference_sigma_cap))
        if self.fail:
            raise RuntimeError("the stand-in fold fails")
        return {"sample_atom_coords": torch.zeros(1, 3, 3), "plddt": None}


def adapter(p):
    """``EsmFold2HFAdapter`` hands the features to the Hugging Face model under its names, and restores the sampler settings."""
    why = "The adapter is the bridge to the Hugging Face model. A feature that is dropped or a setting that leaks changes every fold after it."
    tokens, atoms = p.int(1, 6), p.int(1, 9)
    model = StandInFold(fail=p.int(0, 7) == 0)
    wrapped = EsmFold2HFAdapter(model)
    names = ["token_index", "residue_index", "asym_id", "sym_id", "entity_id", "mol_type", "res_type"]
    features = {name: torch.arange(tokens) + i for i, name in enumerate(names)}
    features.update(token_bonds=torch.zeros(tokens, tokens), token_attention_mask=torch.ones(tokens, dtype=torch.bool), ref_pos=torch.zeros(atoms, 3),
                    ref_element=torch.zeros(atoms, dtype=torch.long), ref_charge=torch.zeros(atoms), ref_atom_name_chars=torch.zeros(atoms, 4, dtype=torch.long),
                    ref_space_uid=torch.zeros(atoms, dtype=torch.long), atom_attention_mask=torch.ones(atoms, dtype=torch.bool) if p.bool() else torch.ones(1, atoms, dtype=torch.bool),
                    atom_to_token=torch.zeros(atoms, dtype=torch.long), distogram_atom_idx=torch.zeros(tokens, dtype=torch.long))
    ids = torch.tensor([[0] + [p.int(4, 23) for _ in range(tokens)] + [2, 1]])
    case = p.pick(["plain", "plain", "sampler", "mask all", "mask none", "mask without ids", "conditioning", "conditioning off", "embeddings", "unknown", "featurizer keys",
                   "msa", "chunks", "translate", "no esmc"])
    harness.feature("adapter", case)
    harness.note("adapter", dict(case=case, tokens=tokens, atoms=atoms, fold_fails=model.fail))
    extra, refusal = {}, None
    if case == "sampler":
        extra = dict(noise_scale=p.pick([None, 0.5]), step_scale=p.pick([None, 2.0]), max_inference_sigma=p.pick([None, 256.0, 80.0]))
    elif case in ("mask all", "mask none"):
        extra = dict(input_ids=ids, lm_mask_pct=1.0 if case == "mask all" else 0.0)
    elif case == "mask without ids":
        extra, refusal = dict(lm_mask_pct=0.5), ValueError
    elif case == "conditioning":
        extra, refusal = dict(disto_cond=torch.zeros(tokens, tokens), disto_cond_mask=torch.ones(tokens, tokens, dtype=torch.bool)), NotImplementedError
    elif case == "conditioning off":
        extra = dict(disto_cond=torch.zeros(tokens, tokens), disto_cond_mask=torch.zeros(tokens, tokens, dtype=torch.bool))
    elif case == "embeddings":
        extra, refusal = dict(include_embeddings=True), NotImplementedError
    elif case == "unknown":
        extra, refusal = dict(surprise=torch.zeros(1)), TypeError
    elif case == "featurizer keys":
        extra = dict(frames_idx=torch.zeros(1), is_resolved=torch.ones(1), gt_coords=torch.zeros(1, 3))
    elif case == "msa":
        depth = p.int(1, 5)
        extra = dict(msa=torch.zeros(1, depth, tokens, dtype=torch.long), msa_attention_mask=torch.ones(1, depth, tokens, dtype=torch.bool), has_deletion=torch.zeros(1, depth, tokens),
                     deletion_value=torch.zeros(1, depth, tokens), msa_max_depth=p.pick([None, 1, 2, 8]), msa_column_mask_rate=p.pick([None, 0.0, 0.5]))
    elif case == "chunks":
        size = p.pick([None, 4, 64])
        wrapped.set_chunk_size(size)
        harness.check(model.config.chunk_size == size and model.block.chunk_size == size, "set_chunk_size does not reach the configuration and every module with a chunk size",
                      check="adapter: chunk size", expected=size, got=(model.config.chunk_size, model.block.chunk_size), why=why)
        return
    elif case == "translate":
        given = dict(token_attention_mask=1, msa=2, frames_idx=3, pocket_feature=4, disto_cond=5, disto_cond_mask=torch.zeros(2, dtype=torch.bool))
        got = translate_features(given)
        harness.check(got == {"attention_mask": 1, "msa": 2}, "translate_features keeps a key that only the featurizer uses, or loses a feature", check="adapter: translate_features",
                      expected={"attention_mask": 1, "msa": 2}, got={k: str(v) for k, v in got.items()}, why=why)
        with harness.rejects(NotImplementedError) as r:
            translate_features(dict(disto_cond_mask=torch.ones(2, dtype=torch.bool)))
        harness.check(not r.ok, "translate_features accepts distogram conditioning, which the model does not have", check="adapter: conditioning is refused",
                      expected="NotImplementedError", got="features", why=why)
        return
    elif case == "no esmc":
        with harness.rejects(NotImplementedError) as r:
            EsmFold2HFAdapter.from_pretrained("biofuzz/none", load_esmc=False)
        harness.check(not r.ok, "from_pretrained accepts load_esmc=False, which the Hugging Face model cannot do", check="adapter: load_esmc=False is refused",
                      expected="NotImplementedError", got="a model", why=why)
        return
    with harness.rejects(RuntimeError, ValueError, NotImplementedError, TypeError) as r:
        output = wrapped(**features, **extra)
    head = model.config.structure_head
    harness.check((head.noise_scale, head.step_scale, head.inference_sigma_cap) == (1.0, 1.5, None), "The sampler settings of one fold stay in the model configuration after the call",
                  check="adapter: sampler settings are restored", expected=(1.0, 1.5, None), got=(head.noise_scale, head.step_scale, head.inference_sigma_cap), why=why)
    if refusal is not None:
        harness.check(not r.ok and isinstance(r.error, refusal) and model.seen is None, f"The adapter accepts a call that it documents as refused ({case})", check="adapter: refusals",
                      expected=refusal.__name__, got=type(r.error).__name__ if r.error else "a result", why=why)
        return
    harness.check(r.ok != model.fail, "The adapter hides an error of the model, or fails on a valid call", check="adapter: errors pass through", expected=not model.fail, got=r.ok, why=why)
    seen = model.seen["kwargs"]
    harness.check("attention_mask" in seen and "token_attention_mask" not in seen and not ({"frames_idx", "is_resolved", "gt_coords", "disto_cond", "disto_cond_mask"} & set(seen)),
                  "The adapter hands the model a feature under the wrong name, or a key that only the featurizer uses", check="adapter: feature names", expected="attention_mask",
                  got=sorted(seen), why=why)
    harness.check(all(v is not None for k, v in seen.items() if k not in ("num_diffusion_samples", "num_sampling_steps", "num_loops")) and "deletion_mean" not in seen,
                  "The adapter hands the model a feature without a value", check="adapter: empty features are left out", expected="no None features", got=sorted(k for k, v in seen.items() if v is None),
                  why=why)
    want_head = (extra.get("noise_scale") or 1.0, extra.get("step_scale") or 1.5, extra.get("max_inference_sigma", 256.0) if case == "sampler" else 256.0)
    if case == "sampler" and extra.get("max_inference_sigma") is None:
        want_head = want_head[:2] + (None,)
    harness.check(model.seen["head"] == want_head, "The model does not see the sampler settings of the call while it folds", check="adapter: sampler settings during the call",
                  expected=want_head, got=model.seen["head"], why=why)
    if case == "mask all":
        got = seen["input_ids"]
        special = (ids == 0) | (ids == 2) | (ids == 1)
        harness.check(bool(torch.equal(got[special], ids[special])) and bool((got[~special] == 32).all()), "Masking every token changes a special token or leaves a residue unmasked",
                      check="adapter: token masking", expected="residues masked, special tokens kept", got=got.tolist(), why=why)
    if case == "mask none":
        harness.check(bool(torch.equal(seen["input_ids"], ids)), "A mask rate of zero changes the tokens", check="adapter: no masking", expected=ids.tolist(), got=seen["input_ids"].tolist(), why=why)
    if case == "msa":
        depth, limit = extra["msa"].shape[1], extra["msa_max_depth"]
        want_depth = depth if limit is None else min(depth, limit)
        harness.check(seen["msa"].shape == (1, want_depth, tokens) and seen["msa_attention_mask"].shape == (1, want_depth, tokens), "The alignment that reaches the model has another depth than the limit allows",
                      check="adapter: alignment depth", expected=(1, want_depth, tokens), got=tuple(seen["msa"].shape), why=why)
    if r.ok:
        harness.check("plddt" not in output and output["atom_pad_mask"].dim() == 2 and output["residue_index"] is features["residue_index"] and output["entity_id"] is features["entity_id"],
                      "The output of the adapter lacks the atom mask with a batch axis, or the residue and entity numbers", check="adapter: output", expected="atom_pad_mask, residue_index, entity_id",
                      got=sorted(output), why=why)


def records():
    """A small record type with every kind of field that ``SequentialDataclass`` handles."""
    import dataclasses

    from esm.utils.sequential_dataclass import SequentialDataclass

    @dataclasses.dataclass(frozen=True)
    class Record(SequentialDataclass):
        name: str
        letters: str = dataclasses.field(metadata={"sequence": True, "join_token": "|"})
        numbers: np.ndarray = dataclasses.field(metadata={"sequence": True, "join_token": -1})
        tensor: torch.Tensor = dataclasses.field(metadata={"sequence": True, "join_token": 0.5})
        items: list = dataclasses.field(metadata={"sequence": True, "join_token": "+"})
        rows: list = dataclasses.field(default=None, metadata={"sequence": True, "sequence_dim": 1, "join_token": "|"})
        absent: str | None = dataclasses.field(default=None, metadata={"sequence": True, "join_token": "|"})

        def __len__(self):
            return len(self.letters)

    return Record


RECORD = []


def sequential(p):
    """Slices and joins of a record keep every field in step with a plain model."""
    if not RECORD:
        RECORD.append(records())
    Record = RECORD[0]

    def make(n, tag):
        letters = "".join(p.pick("ACDEFGHIKL") for _ in range(n))
        return dict(name=tag, letters=letters, numbers=np.arange(n) + 10 * len(tag), tensor=torch.arange(n, dtype=torch.float32), items=[f"{tag}{i}" for i in range(n)],
                    rows=[letters.lower(), letters[::-1]] if with_rows else None)

    with_rows = p.bool()
    n = p.int(1, 12)
    plain = make(n, "a")
    record = Record(**plain)
    harness.note("record", dict(length=n, rows=with_rows))
    kind = p.pick(["slice", "list", "mask", "number", "join", "join", "mismatch"])
    harness.feature("record", kind)
    why = "A crop or a join must move every track of a protein together. One field out of step pairs residues with the wrong data."

    def same(got, want, label):
        ok = (got.letters == want["letters"] and np.array_equal(got.numbers, want["numbers"]) and torch.equal(got.tensor, want["tensor"]) and list(got.items) == want["items"]
              and (want["rows"] is None or list(got.rows) == want["rows"]) and got.name == want["name"])
        harness.check(ok, f"A record {label} has a field that is out of step with the others", check=f"record {label}",
                      expected=dict(letters=want["letters"], numbers=want["numbers"].tolist(), items=want["items"], rows=want["rows"]),
                      got=dict(letters=got.letters, numbers=np.asarray(got.numbers).tolist(), items=list(got.items), rows=None if got.rows is None else list(got.rows)), why=why)

    if kind in ("slice", "list", "mask", "number"):
        if kind == "slice":
            start, stop = sorted((p.int(0, n), p.int(0, n)))
            index, chosen = slice(start, stop), list(range(start, stop))
        elif kind == "list":
            chosen = [p.int(0, n - 1) for _ in range(p.int(1, 5))]
            index = list(chosen)
        elif kind == "mask":
            mask = np.array([p.bool() for _ in range(n)])
            index, chosen = mask, [i for i in range(n) if mask[i]]
        else:
            chosen = [p.int(0, n - 1)]
            index = chosen[0]
        harness.code(f"part = record[{index!r}]")
        with harness.rejects(strict=True) as r:
            part = record[index]
        if not r.ok:
            return
        want = dict(name="a", letters="".join(plain["letters"][i] for i in chosen), numbers=plain["numbers"][chosen], tensor=plain["tensor"][chosen], items=[plain["items"][i] for i in chosen],
                    rows=None if plain["rows"] is None else ["".join(row[i] for i in chosen) for row in plain["rows"]])
        harness.check(len(part) == len(chosen), "A sliced record has another length than the index selects", check="record slice length", expected=len(chosen), got=len(part), why=why)
        same(part, want, "slice")
        return
    if kind == "join":
        others = [make(p.int(1, 6), tag) for tag in ("b", "c")[: p.int(1, 2)]]
        parts = [record] + [Record(**o) for o in others]
        harness.code("joined = Record.concat([record, ...])")
        with harness.rejects(strict=True) as r:
            joined = Record.concat(parts)
        if not r.ok:
            return
        every = [plain] + others
        numbers, tensors, items = [], [], []
        for i, o in enumerate(every):
            if i:
                numbers.append(np.array([-1]))
                tensors.append(torch.tensor([0.5]))
                items.append("+")
            numbers.append(o["numbers"])
            tensors.append(o["tensor"])
            items += o["items"]
        want = dict(name="a", letters="|".join(o["letters"] for o in every), numbers=np.concatenate(numbers), tensor=torch.cat(tensors), items=items,
                    rows=None if not with_rows else ["|".join(o["rows"][k] for o in every) for k in range(2)])
        same(joined, want, "join")
        return
    field = p.pick(["numbers", "tensor", "items", "rows"])
    bad = dict(plain)
    if field == "rows":
        bad["rows"] = [plain["letters"], plain["letters"] + "A"]
    else:
        bad[field] = list(plain[field]) + [0] if field == "items" else (np.arange(n + 1) if field == "numbers" else torch.zeros(n + 2))
    with harness.rejects(ValueError) as r:
        Record(**bad)
    harness.check(not r.ok, "A record accepts a field that is longer than its sequence", check="record refuses a length mismatch", expected="ValueError", got="a record", why=why)


def eight_bit(p):
    """The fp8 (8-bit float) copy of the ESM C projections gives the output of its own stored weights."""
    import torch.nn as nn
    import torch.nn.functional as F

    from esm.models.esmc.layers import EsmcLayerNormLinear, EsmcLayerNormMLP
    from esm.models.esmfold2 import fp8

    generator = torch.Generator().manual_seed(p.int(0, 10_000))
    width = p.int(1, 12)
    scale = p.pick([1e-6, 0.02, 1.0, 300.0])
    rows = p.int(1, 5)
    kind = p.pick(["rows", "linear", "norm linear", "mlp", "convert"])
    harness.note("fp8", dict(kind=kind, width=width, weight_scale=scale, rows=rows))
    why = ("The fp8 copy replaces the model's projections to halve memory. A weight that is stored in the wrong scale, or a layer that is swapped for another kind, changes "
           "every prediction of the folded structure without an error.")

    def draw(*shape):
        values = torch.randn(*shape, generator=generator) * scale
        if p.bool() and values.numel():
            values[p.int(0, shape[0] - 1)] = 0.0  # a row of zeros has no largest value to scale by
        return values

    def stored(linear):
        return linear.weight_fp8.view(torch.float8_e4m3fn).float() * linear.weight_scale.view(torch.float32)

    def close_to_source(got, want, what):
        # e4m3 keeps 3 mantissa bits: one part in 16 of the value, plus the smallest step of the row
        step = want.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / fp8._FP8_MAX
        bad = (got - want).abs() > want.abs() / 16 + step * 2.0**-9 + 1e-30
        harness.check(not bool(bad.any()), f"The fp8 copy of {what} is further from the source values than 8-bit rounding allows", check=f"fp8: {what} within rounding",
                      expected=want[bad][:4].tolist(), got=got[bad][:4].tolist(), why=why)

    if kind == "rows":
        x = draw(rows, width * 2)
        swiglu, norm = p.bool(), p.bool()
        weight, bias = torch.rand(width * (1 if swiglu else 2), generator=generator) + 0.5, torch.randn(width * (1 if swiglu else 2), generator=generator)
        want = x
        if swiglu:
            gate, up = x.chunk(2, dim=-1)
            want = F.silu(gate) * up
        if norm:
            want = F.layer_norm(want, want.shape[-1:], weight, bias, 1e-5)
        harness.code(f"q, scale = fp8._quantize_rows(x, swiglu={swiglu}, norm={'(weight, bias, 1e-5)' if norm else None})")
        q, row_scale = fp8._quantize_rows(x, swiglu=swiglu, norm=(weight, bias, 1e-5) if norm else None)
        harness.check(q.dtype == torch.float8_e4m3fn and q.shape == want.shape and row_scale.shape == (rows, 1), "Row quantization returns another type or shape",
                      check="fp8: quantized rows have the fp8 type and one scale per row", expected=(tuple(want.shape), (rows, 1)), got=(str(q.dtype), tuple(q.shape), tuple(row_scale.shape)), why=why)
        back = q.float() * row_scale
        harness.check(bool(torch.isfinite(back).all()), "Row quantization gives a value that is not finite", check="fp8: quantized rows are finite", expected="finite", got=back.flatten()[:6].tolist(), why=why)
        close_to_source(back, want, "a row of activations")
        return
    if kind == "linear":
        out_width = p.int(1, 8)
        source = nn.Linear(width, out_width, bias=False)
        with torch.no_grad():
            source.weight.copy_(draw(out_width, width))
        copy = fp8._fp8_counterpart(source)
        with_bias = fp8._fp8_counterpart(nn.Linear(width, out_width, bias=True))
        harness.check(isinstance(copy, fp8.Fp8Linear) and with_bias is None, "A Linear layer with a bias gets an fp8 copy, or one without a bias gets none",
                      check="fp8: only a Linear without a bias is replaced", expected=("Fp8Linear", None), got=(type(copy).__name__, type(with_bias).__name__), why=why)
        close_to_source(stored(copy), source.weight.detach(), "a Linear weight")
        dtype = p.pick([torch.float32, torch.float64, torch.bfloat16])
        copy = copy.to(dtype)
        harness.check(copy.weight_fp8.dtype == torch.uint8 and copy.weight_scale.dtype == torch.int32, "A cast of the module changes the stored fp8 weight",
                      check="fp8: a cast of the module keeps the stored weight", expected=("uint8", "int32"), got=(str(copy.weight_fp8.dtype), str(copy.weight_scale.dtype)), why=why)
        x = torch.randn(rows, width, generator=generator).to(dtype)
        got = copy(x)
        want = F.linear(x, stored(copy).to(dtype))
        harness.check(got.dtype == dtype and torch.allclose(got.double(), want.double(), rtol=1e-4, atol=1e-6, equal_nan=True), "Fp8Linear gives another output than its stored weight does",
                      check="fp8: Fp8Linear equals a Linear with the stored weight", expected=want.flatten()[:4].tolist(), got=got.flatten()[:4].tolist(), why=why)
        return

    def set_norm(module):
        with torch.no_grad():
            module.layer_norm_weight.copy_(torch.rand(module.layer_norm_weight.shape, generator=generator) + 0.5)
            module.layer_norm_bias.copy_(torch.randn(module.layer_norm_bias.shape, generator=generator))

    def norm_linear():
        module = EsmcLayerNormLinear(width, p.int(1, 8))
        set_norm(module)
        with torch.no_grad():
            module.weight.copy_(draw(*module.weight.shape))
        return module

    def mlp():
        module = EsmcLayerNormMLP(width, p.int(1, 6))
        set_norm(module)
        with torch.no_grad():
            module.fc1_weight.copy_(draw(*module.fc1_weight.shape))
            module.fc2_weight.copy_(draw(*module.fc2_weight.shape))
        return module

    def reference(copy, x):
        """The same layer in plain float32 with the weights that the fp8 copy stores."""
        if isinstance(copy, fp8.Fp8Linear):
            return F.linear(x, stored(copy))
        x = F.layer_norm(x, x.shape[-1:], copy.layer_norm_weight, copy.layer_norm_bias, copy.eps)
        if isinstance(copy, fp8.Fp8LayerNormLinear):
            return F.linear(x, stored(copy.linear))
        gate, up = F.linear(x, stored(copy.fc1)).chunk(2, dim=-1)
        return F.linear(F.silu(gate) * up, stored(copy.fc2))

    x = torch.randn(rows, p.int(1, 3), width, generator=generator)
    if kind in ("norm linear", "mlp"):
        source = norm_linear() if kind == "norm linear" else mlp()
        copy = fp8._fp8_counterpart(source)
        expected_type = fp8.Fp8LayerNormLinear if kind == "norm linear" else fp8.Fp8LayerNormMLP
        harness.check(type(copy) is expected_type, "A projection is replaced by the fp8 copy of another kind of layer", check="fp8: each layer gets the copy of its own kind",
                      expected=expected_type.__name__, got=type(copy).__name__, why=why)
        for name, weight in ([("the projection weight", (copy.linear, source.weight))] if kind == "norm linear" else
                             [("the first MLP weight", (copy.fc1, source.fc1_weight)), ("the second MLP weight", (copy.fc2, source.fc2_weight))]):
            close_to_source(stored(weight[0]), weight[1].detach(), name)
        with torch.no_grad():
            got, want = copy(x), reference(copy, x)
        harness.check(got.shape == want.shape and torch.allclose(got, want, rtol=1e-4, atol=1e-6, equal_nan=True), f"The fp8 copy of the {kind} layer gives another output than its stored weights do",
                      check=f"fp8: {kind} copy equals the plain layer with the stored weights", expected=want.flatten()[:4].tolist(), got=got.flatten()[:4].tolist(), why=why)
        return

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = norm_linear() if p.bool() else nn.Identity()
            self.out = nn.Linear(width, width, bias=p.bool())
            self.ffn = nn.Sequential(mlp()) if p.bool() else mlp()

    model = nn.Module()
    model.transformer = nn.Module()
    blocks = [Block() for _ in range(p.int(0, 3))]
    model.transformer.blocks = nn.ModuleList(blocks)
    model.head = nn.Linear(width, 3, bias=False)  # outside the transformer blocks: stays as it is
    expected = sum((not isinstance(b.qkv, nn.Identity)) + (b.out.bias is None) + 1 for b in blocks)
    kinds_before = [(type(b.qkv).__name__, b.out.bias is None) for b in blocks]
    harness.code("swapped = fp8.convert_esmc_to_fp8_(model)")
    swapped = fp8.convert_esmc_to_fp8_(model)
    harness.check(swapped == expected, "convert_esmc_to_fp8_ reports another number of swapped layers than the model holds", check="fp8: number of swapped layers", expected=expected, got=swapped, why=why)
    harness.check(isinstance(model.head, nn.Linear), "convert_esmc_to_fp8_ changes a layer outside the transformer blocks", check="fp8: layers outside the blocks stay", expected="Linear",
                  got=type(model.head).__name__, why=why)
    for (qkv_kind, no_bias), block in zip(kinds_before, model.transformer.blocks):
        ffn = block.ffn[0] if isinstance(block.ffn, nn.Sequential) else block.ffn
        got = (type(block.qkv).__name__, type(block.out).__name__, type(ffn).__name__)
        want = ("Identity" if qkv_kind == "Identity" else "Fp8LayerNormLinear", "Fp8Linear" if no_bias else "Linear", "Fp8LayerNormMLP")
        harness.check(got == want, "convert_esmc_to_fp8_ leaves a projection in float32, or swaps a layer that it must keep", check="fp8: every projection of a block is swapped", expected=want, got=got, why=why)
    again = fp8.convert_esmc_to_fp8_(model)
    harness.check(again == 0, "A second conversion swaps layers that are fp8 already", check="fp8: converting twice changes nothing", expected=0, got=again, why=why)


# Parameter names of the Hugging Face layout with the names this implementation uses for them.
HF_NAMES = [
    ("parcae.out_proj.weight", "parcae_readout.weight"),
    ("parcae.log_state_decay", "parcae_log_a"),
    ("parcae.output_stack.layers.{i}.norm.weight", "parcae_coda.blocks.{i}.norm.weight"),
    ("input_embedder.pair_init_proj.weight", "z_init_proj.weight"),
    ("structure_head.fourier.frequencies", "structure_head.diffusion_module.fourier.w"),
    ("structure_head.fourier.phases", "structure_head.diffusion_module.fourier.b"),
    ("structure_head.diffusion_module.single_proj.weight", "structure_head.diffusion_module.s_proj.weight"),
    ("trunk.layers.{i}.tri_mul_in.linear.weight", "trunk.blocks.{i}.tri_mul_in._engine.linear.weight"),
    ("trunk.layers.{i}.mlp.down_proj.weight", "trunk.blocks.{i}.ffn.w3.weight"),
    ("msa.layers.{i}.outer_product_mean.input_proj.weight", "msa.blocks.{i}.outer_product_mean.W.weight"),
    ("msa.layers.{i}.msa_pair_weighted_averaging.o_proj.weight", "msa.blocks.{i}.msa_pair_weighted_averaging.Wout.weight"),
    ("confidence_head.input_embedder.pair_norm.weight", "confidence_head.z_norm.weight"),
    ("language_model.layer_weights", "language_model.base_z_combine"),
    ("language_model.pair_proj.weight", "language_model.base_z_linear.1.weight"),
]


def hf_layout(p):
    """A checkpoint in the Hugging Face layout becomes this implementation's layout with every value kept."""
    generator = torch.Generator().manual_seed(p.int(0, 10_000))
    width = p.int(1, 4)
    raw, want, lines = {}, {}, []
    why = ("A checkpoint tensor that lands under another name, or in another row order, loads as another weight. "
           "The model then folds every protein with wrong numbers and no error.")

    def tensor(rows):
        return torch.randn(rows, width, generator=generator)

    for _ in range(p.int(1, 6)):
        kind = p.pick(["plain", "plain", "atom attention", "token attention", "transition", "encoder"])
        i = p.int(0, 3)
        harness.feature("hf key", kind)
        if kind == "plain":
            theirs, ours = p.pick(HF_NAMES)
            raw[theirs.format(i=i)] = want[ours.format(i=i)] = tensor(p.int(1, 3))
        elif kind == "atom attention":
            where = p.pick(["input_embedder.atom_encoder", "structure_head.atom_decoder"])
            native = {"input_embedder.atom_encoder": "inputs_embedder.atom_attention_encoder",
                      "structure_head.atom_decoder": "structure_head.diffusion_module.atom_decoder"}[where]
            parts = {name: tensor(2) for name in "qkv"}
            for name in p.pick(["qkv", "vkq", "kqv"]):
                raw[f"{where}.layers.{i}.self_attn.{name}_proj.weight"] = parts[name]
            want[f"{native}.atom_transformer.blocks.{i}.attn.Wqkv.weight"] = torch.cat([parts[n] for n in "qkv"])
        elif kind == "token attention":
            parts = {name: tensor(2) for name in "kv"}
            for name in p.pick(["kv", "vk"]):
                raw[f"structure_head.token_transformer.layers.{i}.self_attn.{name}_proj.weight"] = parts[name]
            want[f"structure_head.diffusion_module.token_transformer.attn_blocks.{i}.kv_proj.weight"] = torch.cat([parts["k"], parts["v"]])
        elif kind == "transition":
            both = tensor(4)
            raw[f"structure_head.conditioning.single_transition_{i}.mlp.gate_up_proj.weight"] = both
            want[f"structure_head.diffusion_module.conditioning.s_transitions.{i}.a_proj.weight"] = both[:2]
            want[f"structure_head.diffusion_module.conditioning.s_transitions.{i}.b_proj.weight"] = both[2:]
        else:
            raw[f"esmc.transformer.blocks.{i}.attn.q_ln.weight"] = want[f"esmc.transformer.blocks.{i}.attn.q_ln.weight"] = tensor(1)
    trouble = p.pick(["", "", "", "missing part", "same target"])
    if trouble == "missing part":
        raw["x.atom_encoder.layers.0.self_attn.q_proj.weight"] = tensor(2)
    elif trouble == "same target":
        raw["parcae.out_proj.bias"] = tensor(1)
        raw["parcae_readout.bias"] = tensor(1)
    harness.note("checkpoint keys", list(raw))
    harness.code("from esm.models.esmfold2 import hf_checkpoint",
                 f"raw = {{name: torch.zeros({width}) for name in {list(raw)!r}}}",
                 "print(sorted(hf_checkpoint.hf_state_dict_to_native(raw)))", imports=IMPORTS)
    with harness.rejects(ValueError) as r:
        got = hf_checkpoint.hf_state_dict_to_native(dict(raw))
    if trouble:
        harness.check(not r.ok, f"hf_state_dict_to_native accepts a checkpoint with a {trouble}", check="hf layout: refuses a broken checkpoint",
                      expected="ValueError", got=sorted(got) if r.ok else None,
                      why="The function documents that it fails rather than drops a tensor, because the result is a model that is half loaded.")
        return
    harness.check(r.ok, "hf_state_dict_to_native refuses a complete checkpoint", check="hf layout: accepts", expected="a state dict", got=repr(r.error), why=why)
    if not r.ok:
        return
    harness.check(sorted(got) == sorted(want), "hf_state_dict_to_native gives other parameter names than this implementation uses",
                  check="hf layout: names", expected=sorted(want), got=sorted(got), why=why)
    if sorted(got) != sorted(want):
        return
    wrong = [name for name in want if got[name].shape != want[name].shape or not torch.equal(got[name], want[name])]
    harness.check(not wrong, "hf_state_dict_to_native stores other values under a parameter name", check="hf layout: values",
                  expected="the checkpoint values, packed in the order q, k, v and gate, up", got=wrong[:5], why=why)
    trunk = [name for name in raw if not name.startswith("esmc.")]
    if trunk and any(marker in name for name in trunk for marker in (".layers.", ".self_attn.", ".mlp.gate_up_proj.")):
        harness.check(hf_checkpoint.is_hf_layout(raw) is True, "is_hf_layout does not recognize a checkpoint in the Hugging Face layout",
                      check="hf layout: recognized", expected=True, got=False, why=why)
    with harness.rejects(ValueError) as again:
        native = hf_checkpoint.is_hf_layout(got)
    harness.check(not again.ok or native is False, "is_hf_layout reads a converted checkpoint as one that still needs the conversion",
                  check="hf layout: converted is native", expected=False, got=True,
                  why="The loader would convert the names a second time and then load a model with missing weights.")
    values = {"width": 3, "depth": {"layers": 2, "extra": 1}, "model_type": "esmfold2"}
    import dataclasses

    @dataclasses.dataclass
    class Inner:
        layers: int = 0

    @dataclasses.dataclass
    class Outer:
        width: int = 0
        depth: Inner = dataclasses.field(default_factory=Inner)

    Outer.__annotations__ = {"width": int, "depth": Inner}
    harness.check(hf_checkpoint.drop_undeclared(Outer, values) == {"width": 3, "depth": {"layers": 2}},
                  "drop_undeclared keeps an undeclared field or drops a declared field", check="hf layout: config fields",
                  expected={"width": 3, "depth": {"layers": 2}}, got=hf_checkpoint.drop_undeclared(Outer, values), why=why)


def codebook(p):
    """``EMACodebook`` against a plain nearest-row search."""
    why = "The structure tokenizer turns coordinates into tokens with this table, so a wrong row gives the model another structure."
    codes, width = p.int(1, 12), p.int(1, 6)
    batch, length = p.int(1, 3), p.int(1, 6)
    seed = p.int(0, 99)
    torch.manual_seed(seed)
    table = EMACodebook(codes, width)
    z = torch.tensor(np.asarray(p.floats(batch * length * width, -3.0, 3.0), dtype=np.float32)).reshape(batch, length, width)
    harness.note("codebook", f"{codes} codes of width {width}, input {tuple(z.shape)}")
    harness.code(f"torch.manual_seed({seed})", f"table = EMACodebook({codes}, {width})", f"z = torch.tensor({z.tolist()!r})",
                 imports=["import torch", "from esm.layers.codebook import EMACodebook"])
    if p.int(0, 2) == 0:
        # The first call in training mode fills the table from the input. Training itself is not implemented.
        harness.code("table.train()", "table(z)  # fills the table, then stops: training is not implemented")
        table.train()
        with harness.rejects(AssertionError) as r:
            table(z)
        harness.check(not r.ok, "EMACodebook runs a training step that it marks as not implemented", check="codebook training refused")
        rows = z.reshape(-1, width)
        harness.check(table._need_init is False and torch.equal(table.N, torch.ones(codes)) and torch.equal(table.z_avg, table.embeddings),
                      "the first training call does not fill the code table and its counts", check="codebook first fill", why=why)
        if rows.shape[0] >= codes:
            from_input = all(bool((rows == row).all(dim=1).any()) for row in table.embeddings)
            harness.check(from_input, "after the first training call a code is not one of the input vectors", check="codebook codes from input",
                          expected=rows.tolist(), got=table.embeddings.tolist(), why=why)
        else:
            nearest = torch.cdist(table.embeddings, rows).min(dim=1).values
            harness.check(bool((nearest < 0.2).all()), "with fewer input vectors than codes, a code is far from every input vector",
                          check="codebook tiled codes", expected="each code within 0.2 of an input vector", got=nearest.tolist(), why=why)
        if p.bool():
            table.freeze_codebook = True  # a frozen table works in training mode
            harness.code("table.freeze_codebook = True")
        else:
            table.eval()
            harness.code("table.eval()")
    else:
        table.eval()
        harness.code("table.eval()")
    harness.code("out, tokens, loss = table(z)")
    before = table.embeddings.clone()
    with harness.rejects(strict=True) as r:
        out, tokens, loss = table(z)
    if not r.ok:
        return
    harness.check(torch.equal(table.embeddings, before), "a call outside training changes the code table", check="codebook table kept", why=why)
    distances = torch.cdist(z.reshape(-1, width).double(), before.double())
    best = distances.min(dim=1).values
    if float(torch.pdist(before.double()).min()) < 1e-3:
        return  # filled from too few vectors, so rows are equal up to rounding
    chosen = distances.gather(1, tokens.reshape(-1, 1)).squeeze(1)
    harness.check(tuple(tokens.shape) == (batch, length) and bool((chosen <= best + 1e-4).all()),
                  "EMACodebook gives a vector another code than its nearest one", check="codebook nearest code",
                  expected=distances.argmin(dim=1).tolist(), got=tokens.reshape(-1).tolist(), why=why)
    harness.check(torch.allclose(out, before[tokens], atol=1e-5), "EMACodebook returns other vectors than the rows of the chosen codes",
                  check="codebook output rows", expected=before[tokens].tolist(), got=out.tolist(), why=why)
    want = 0.25 * float(((z - before[tokens]) ** 2).mean())
    harness.check(abs(float(loss) - want) < 1e-4 * max(1.0, want), "the commitment loss is not a quarter of the mean squared distance to the chosen codes",
                  check="codebook loss", expected=want, got=float(loss), why=why)
    harness.check(torch.equal(table.dictionary_lookup(tokens), before[tokens]), "dictionary_lookup does not return the rows of the given codes",
                  check="codebook lookup", why=why)
    weights = torch.softmax(torch.tensor(np.asarray(p.floats(length * codes, -2.0, 2.0), dtype=np.float32)).reshape(length, codes), dim=-1)
    harness.check(torch.allclose(table.soft_codebook_lookup(weights), weights @ before, atol=1e-6),
                  "soft_codebook_lookup is not the weighted sum of the codes", check="codebook soft lookup", why=why)


TMP = tempfile.mkdtemp(prefix="esm-misc-")


def interpro(p):
    """``InterPro`` reads the entry list, the hierarchy and the GO map from files written here."""
    why = "Function annotations are named and grouped through these tables, so a wrong row gives a protein another function label."
    kinds = ["Active_site", "Binding_site", "Conserved_site", "Domain", "Family", "Homologous_superfamily", "PTM", "Repeat"]
    count = p.int(1, 8)
    ids = [f"IPR{p.int(0, 999999):06d}" for _ in range(count)]
    ids = list(dict.fromkeys(ids))
    entries = {i: (p.pick(kinds), p.pick(["Kinase domain", "Zinc finger, C2H2", "Globin", "ABC transporter-like", "P-loop NTPase", "SH3"]) + f" {k}")
               for k, i in enumerate(ids)}
    entries_path, tree_path, go_path = (os.path.join(TMP, name) for name in ("entry.list", "ParentChildTreeFile.txt", "interpro2go"))
    with open(entries_path, "w") as f:
        f.write("ENTRY_AC\tENTRY_TYPE\tENTRY_NAME\n" + "".join(f"{i}\t{kind}\t{name}\n" for i, (kind, name) in entries.items()))
    # The hierarchy file: one entry per line, two dashes per level under the entry above.
    levels, parent_of, stack, lines = [], {}, [], []
    for i in ids:
        level = p.int(0, len(stack))
        stack = stack[:level]
        if stack:
            parent_of[i] = stack[-1]
        stack.append(i)
        levels.append(level)
        lines.append("--" * level + f"{i}::{entries[i][1]}::")
    with open(tree_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    # The GO map: "InterPro:IPR000003 Name > GO:term name ; GO:0003677", with comment lines that start with "!".
    go_lines, go_map = ["!date: 2026/01/01", "!Mapping of InterPro entries to GO"], {}
    for _ in range(p.int(0, 8)):
        i = p.pick(ids)
        shape = p.pick(["plain", "plain", "plain", "two terms", "no term", "two entries", "long number"])
        terms = [f"GO:{p.int(0, 9999999):07d}" for _ in range(2 if shape == "two terms" else 1)]
        if shape == "long number":
            terms = [terms[0] + "12"]
        if shape == "no term":
            go_lines.append(f"InterPro:{i} {entries[i][1]} > GO:binding")
            continue
        if shape == "two entries":
            go_lines.append(f"InterPro:{i} see also {p.pick(ids)} > GO:binding ; {terms[0]}")
            continue
        go_lines.append(f"InterPro:{i} {entries[i][1]} > " + " ; ".join(f"GO:some process ; {t}" for t in terms))
        go_map.setdefault(i, []).extend(terms)
    if p.bool():
        go_lines.append("")
    with open(go_path, "w") as f:
        f.write("\n".join(go_lines) + "\n")
    harness.note("entries", entries)
    harness.note("hierarchy", lines)
    harness.note("interpro2go", go_lines)
    harness.code("from esm.utils.function.interpro import InterPro",
                 "# entry.list, ParentChildTreeFile.txt and interpro2go hold the lines shown above",
                 "db = InterPro('entry.list', 'ParentChildTreeFile.txt', 'interpro2go')",
                 "print(db.entries, list(db.graph.edges), db.interpro2go)")
    db = interpro_module.InterPro(entries_path, tree_path, go_path)
    types_ = interpro_module.InterProEntryType
    got = {k: (types_(v.type).name, v.name) for k, v in db.entries.items()}
    want = {i: (kind.upper(), name) for i, (kind, name) in entries.items()}
    harness.check(got == want, "InterPro.entries does not hold the rows of the entry list", check="interpro entries", expected=want, got=got, why=why)
    probe = p.pick(ids)
    harness.check(db.lookup_name(probe) == entries[probe][1] and db.lookup_entry_type(probe) == types_[entries[probe][0].upper()],
                  "InterPro gives another name or type than the entry list holds", check="interpro lookup", expected=entries[probe],
                  got=(db.lookup_name(probe), db.lookup_entry_type(probe)), why=why)
    harness.check(db.lookup_name("IPR9999999") is None and db.lookup_entry_type("IPR9999999") is interpro_module.InterProEntryType.UNKNOWN,
                  "InterPro knows an entry that the entry list does not hold", check="interpro unknown entry", why=why)
    graph = db.graph
    harness.check(set(graph.nodes) == set(ids) and set(graph.edges) == set(parent_of.items()),
                  "InterPro.graph does not link each entry to the entry above it in the hierarchy file", check="interpro hierarchy",
                  expected=sorted(parent_of.items()), got=sorted(graph.edges), why=why)
    harness.check(db.interpro2go == go_map, "InterPro.interpro2go does not hold the GO terms of each entry", check="interpro go terms",
                  expected=go_map, got=db.interpro2go, why=why)
    text = " ".join(t for terms in go_map.values() for t in terms) + " GO:12345 GO:binding"
    harness.check(interpro_module.parse_go_terms(text) == [t for terms in go_map.values() for t in terms],
                  "parse_go_terms does not return the GO terms of a text in order", check="interpro parse terms", why=why)


KEYWORDS = ["kinase", "zinc", "finger", "globin", "heme", "transport", "atp", "binding", "repeat", "signal", "membrane", "dna"]
_FUNCTION_TOKENIZERS = {}


def function_tokenizer(depth, bits):
    """An ``InterProQuantizedTokenizer`` on small data files that the harness writes, with the tables behind them."""
    key = (depth, bits)
    if key not in _FUNCTION_TOKENIZERS:
        folder = tempfile.mkdtemp(prefix="biofuzz-function-")
        rng = np.random.default_rng(depth * 100 + bits)
        idf = np.round(rng.uniform(1.0, 6.0, len(KEYWORDS)), 3)
        planes = {str(i): rng.standard_normal((bits, len(KEYWORDS))) for i in range(depth)}
        interpro = {"IPR000001": ["kinase", "atp", "binding"], "IPR000002": ["zinc", "finger", "dna", "binding"], "IPR000003": ["globin", "heme"],
                    "IPR000004": ["unlisted"], "IPR000005": ["transport", "membrane", "transport"]}
        with open(os.path.join(folder, "keywords.txt"), "w") as handle:
            handle.write("\n".join(KEYWORDS) + "\n")
        np.save(os.path.join(folder, "idf.npy"), idf)
        np.savez(os.path.join(folder, "planes.npz"), **planes)
        with open(os.path.join(folder, "interpro2keywords.csv"), "w") as handle:
            handle.write("interpro_id,keywords\n" + "".join(f'{i},"{",".join(words)}"\n' for i, words in interpro.items()))
        with open(os.path.join(folder, "entry.list"), "w") as handle:
            handle.write("ENTRY_AC\tENTRY_TYPE\tENTRY_NAME\n" + "".join(f"{i}\tDomain\tName of {i}\n" for i in list(interpro)[:4]))
        tokenizer = InterProQuantizedTokenizer(
            depth=depth, lsh_bits_per_token=bits, lsh_path=os.path.join(folder, "planes.npz"), keyword_vocabulary_path=os.path.join(folder, "keywords.txt"),
            keyword_idf_path=os.path.join(folder, "idf.npy"), interpro_entry_path=os.path.join(folder, "entry.list"),
            interpro2keywords_path=os.path.join(folder, "interpro2keywords.csv"))
        _FUNCTION_TOKENIZERS[key] = (tokenizer, idf, planes, interpro)
    return _FUNCTION_TOKENIZERS[key]


def function_tokens(p):
    """Function annotations become locality sensitive hash tokens of their keyword vectors, position by position."""
    why = ("ESM3 reads a function prompt as these tokens. A token from another keyword set, or at another residue, prompts the model with "
           "another protein function.")
    depth, bits = p.pick([(8, 8), (2, 3), (1, 1), (4, 6)])
    tokenizer, idf, planes, interpro = function_tokenizer(depth, bits)
    length = p.int(1, 12)
    labels = KEYWORDS + sorted(interpro) + ["IPR000002 (Zinc finger)"]
    annotations = []
    for _ in range(p.int(0, 4)):
        start = p.int(1, length)
        annotations.append(FunctionAnnotation(label=p.pick(labels), start=start, end=p.int(start, length)))
    harness.note("tokenizer", {"depth": depth, "bits per token": bits, "keywords": KEYWORDS, "idf": idf.tolist(), "interpro keywords": interpro})
    harness.note("annotations", [(a.label, a.start, a.end) for a in annotations])
    harness.code("# tokenizer: InterProQuantizedTokenizer(depth, lsh_bits_per_token, and the five data files of the notes)",
                 f"tokens = tokenizer.tokenize([FunctionAnnotation(label, start, end) for label, start, end in {[(a.label, a.start, a.end) for a in annotations]!r}], seqlen={length})",
                 "print(tokens)", "print(tokenizer.encode(tokens))",
                 imports=["from esm.tokenization.function_tokenizer import InterProQuantizedTokenizer", "from esm.utils.types import FunctionAnnotation"])

    def vector(words):
        counts = {}
        for word in words:
            if word in KEYWORDS:
                counts[word] = counts.get(word, 0) + 1
        out = np.zeros(len(KEYWORDS))
        for word, count in counts.items():
            out[KEYWORDS.index(word)] = (1 + np.log(count)) * idf[KEYWORDS.index(word)]
        norm = np.linalg.norm(out)
        return out / norm if norm else out

    def expected_token(found):
        vec = vector([label for label in found if label in KEYWORDS])
        for label in found:
            if label not in KEYWORDS:
                vec = np.maximum(vec, vector(interpro[label[:9]]))
        if vec.sum() == 0:
            return "<unk>", None
        margins = [planes[str(i)] @ vec for i in range(depth)]
        ids = [int(sum(1 << k for k in range(bits) if m[k] >= 0)) for m in margins]
        return "<lsh:" + ",".join(map(str, ids)) + ">", float(min(np.abs(m).min() for m in margins))

    tokens = tokenizer.tokenize(annotations, seqlen=length)
    want, sure = [], True
    for position in range(1, length + 1):
        found = {a.label for a in annotations if a.start <= position <= a.end}
        if not annotations:
            want.append("<pad>")
        elif not found:
            want.append("<none>")
        else:
            token, margin = expected_token(found)
            sure = sure and (margin is None or margin > 1e-9)
            want.append(token)
    if sure:
        harness.check(tokens == want, "A residue gets another function token than the hash of the keywords of the annotations that cover it",
                      check="function tokens: per residue", expected=want, got=tokens, why=why)
    special = p.bool()
    encoded = tokenizer.encode(tokens, add_special_tokens=special)
    offset = len(tokenizer.special_tokens) + 1
    rows = []
    for token in tokens:
        if token.startswith("<lsh:"):
            rows.append([offset + int(x) for x in token[5:-1].split(",")])
        else:
            rows.append([tokenizer.vocab.index(token)] * depth)
    pad = [[tokenizer.vocab.index("<pad>")] * depth]
    expected = pad + rows + pad if special else rows
    harness.check(encoded.tolist() == expected and encoded.dtype == torch.int64, "encode gives other ids than the place of each token in the vocabulary",
                  check="function tokens: encoded", expected=expected, got=encoded.tolist(), why=why)
    harness.check(int(encoded.max()) < len(tokenizer.vocab) if encoded.numel() else True, "encode gives an id outside the vocabulary",
                  check="function tokens: ids in vocabulary", expected=f"below {len(tokenizer.vocab)}", got=int(encoded.max()) if encoded.numel() else None, why=why)
    if special:
        mask = tokenizer.get_special_tokens_mask(encoded).tolist()
        expected = [True] + [token in ("<pad>", "<unk>") for token in tokens] + [True]
        harness.check(mask == expected, "The special token mask does not mark the padding rows and the unknown tokens",
                      check="function tokens: special mask", expected=expected, got=mask, why=why)
    other = tokenizer.tokenize(annotations[:1], seqlen=max(1, length - 1)) if annotations and annotations[0].end <= length - 1 else ["<none>"]
    batch = tokenizer.batch_encode([tokens, other], add_special_tokens=special)
    harness.check(tuple(batch.shape) == (2, max(len(tokens), len(other)) + 2 * special, depth)
                  and batch[0, : encoded.shape[0]].tolist() == encoded.tolist() and bool((batch[1, len(other) + 2 * special:] == 0).all()),
                  "batch_encode does not stack the encoded rows with padding after the shorter one", check="function tokens: batch",
                  expected=encoded.tolist(), got=batch[0].tolist(), why=why)
    named = FunctionAnnotation(label=p.pick(sorted(interpro)), start=1, end=1)
    text = tokenizer.format_annotation(named)
    expected = f"Name of {named.label} ({named.label})" if named.label != "IPR000005" else named.label
    harness.check(text == expected, "format_annotation does not show the entry name with the id, or the id alone for an entry without a name",
                  check="function tokens: annotation name", expected=expected, got=text, why=why)
    flaw = p.pick(["label", "token", "range", "decode"])
    with harness.rejects(ValueError, AssertionError, NotImplementedError) as r:
        if flaw == "label":
            tokenizer.tokenize([FunctionAnnotation(label="unlisted", start=1, end=1)], seqlen=length)
        elif flaw == "token":
            tokenizer.encode(["<lsh:1>" if depth > 1 else "<other>"])
        elif flaw == "range":
            tokenizer.tokenize([FunctionAnnotation(label="kinase", start=1, end=length + 1)], seqlen=length)
        else:
            tokenizer.decode(encoded)
    harness.check(not r.ok, "The function tokenizer accepts an unknown label, a token of another depth, a range outside the sequence, or decode",
                  check="function tokens: refusals", expected="an error", got="a result", why=why)

    # The same annotations through the entry point that ESM3 uses, together with residue annotations.
    sites = ResidueAnnotationsTokenizer()
    site_labels = [sites._labels[0], sites._labels[1], sites._labels[len(sites._labels) // 2], sites._labels[-1]]
    sequence = "".join(p.pick("ACDEFGHIK") for _ in range(length))
    site_annotations = []
    for _ in range(p.int(0, 2)):
        start = p.int(1, length)
        site_annotations.append(FunctionAnnotation(label=p.pick(site_labels), start=start, end=p.int(start, length)))
    mixed = annotations + site_annotations
    harness.code(f"function_ids, site_ids = encode_function_annotations({sequence!r}, annotations + [FunctionAnnotation(label, start, end) for label, start, end in "
                 f"{[(a.label, a.start, a.end) for a in site_annotations]!r}], tokenizer, ResidueAnnotationsTokenizer())",
                 "print(decode_residue_annotation_tokens(site_ids, ResidueAnnotationsTokenizer(), annotation_min_length=1, annotation_gap_merge_max=0))",
                 imports=["from esm.tokenization.residue_tokenizer import ResidueAnnotationsTokenizer",
                          "from esm.utils.function.encode_decode import decode_residue_annotation_tokens, encode_function_annotations"])
    function_ids, site_ids = encode_function_annotations(sequence, mixed, tokenizer, sites, add_special_tokens=True)
    harness.check(function_ids.tolist() == tokenizer.encode(tokens, add_special_tokens=True).tolist(),
                  "encode_function_annotations gives other function ids than the function tokenizer gives for the same annotations",
                  check="function tokens: entry point", expected=tokenizer.encode(tokens, add_special_tokens=True).tolist(), got=function_ids.tolist(), why=why)
    harness.check(tuple(site_ids.shape) == (length + 2, sites.max_annotations), "encode_function_annotations gives residue annotation ids of another shape",
                  check="function tokens: site shape", expected=(length + 2, sites.max_annotations), got=tuple(site_ids.shape), why=why)
    with harness.rejects(ValueError, AssertionError) as r:
        encode_function_annotations(sequence, [FunctionAnnotation(label=p.pick(["not a label", "IPR999999"]), start=1, end=1)], tokenizer, sites)
    harness.check(not r.ok, "encode_function_annotations accepts a label that no tokenizer knows", check="function tokens: unknown label",
                  expected="ValueError", got="token ids", why=why)
    # The residue annotation tokenizer alone, with the description and the residues of each site given, and its decoder.
    described = {label: next((d for d, name in sites._description2label.items() if name == label), label) for label in site_labels}
    direct = sites.encode(sites.tokenize({
        "interpro_site_descriptions": [described[a.label] for a in site_annotations], "interpro_site_starts": [a.start for a in site_annotations],
        "interpro_site_ends": [a.end for a in site_annotations], "interpro_site_residues": [sequence[a.start - 1:a.end] for a in site_annotations],
    }, sequence=sequence, fail_on_mismatch=True), add_special_tokens=True)
    back = decode_residue_annotation_tokens(direct, sites, annotation_min_length=1, annotation_gap_merge_max=0)
    covered = {(a.label, position) for a in site_annotations for position in range(a.start, a.end + 1)}
    got = {(a.label, position) for a in back for position in range(a.start, a.end + 1)}
    harness.check(got == covered, "decode_residue_annotation_tokens returns other annotated residues than the ones that were encoded",
                  check="function tokens: sites decoded", expected=sorted(covered), got=sorted(got), why=why)
    if not site_annotations:
        return  # without site annotations the entry point marks the sequence as not annotated, by design
    harness.check(site_ids.tolist() == direct.tolist(), "encode_function_annotations drops the residue annotations: every residue is encoded as not annotated",
                  check="function tokens: sites through the entry point", expected=sorted(covered),
                  got=sorted({(a.label, position) for a in decode_residue_annotation_tokens(site_ids, sites, annotation_min_length=1, annotation_gap_merge_max=0)
                              for position in range(a.start, a.end + 1)}),
                  why="A site annotation such as an active site is part of the function prompt of ESM3. When it is dropped, the model generates "
                      "without it and no error tells the user.")

def bond_table(p):
    """``load_stereo_chemical_props`` and ``make_atom14_dists_bounds`` on a bond table that the harness writes."""
    import shutil

    from esm.utils import residue_constants as rc

    why = ("The table gives the ideal bond lengths and angles of every amino acid. The bounds that follow from it decide which predicted bonds "
           "count as violations, so a wrong bound hides a broken structure or flags a good one.")
    bonds, angles = {}, {}
    for letter in rc.restypes:
        name = rc.restype_1to3[letter]
        atoms = [a for a in rc.restype_name_to_atom14_names[name] if a]
        bonds[name] = [(atoms[i], atoms[i + 1], round(1.2 + 0.01 * p.int(0, 40), 3), round(0.005 * p.int(1, 8), 3)) for i in range(len(atoms) - 1)]
        angles[name] = [(atoms[i], atoms[i + 1], atoms[i + 2], float(p.int(95, 130)), 0.5 * p.int(1, 6)) for i in range(len(atoms) - 2) if i == 0 or p.int(0, 2) != 0]  # every residue has an angle, as in the real table
    lines = ["Bond Residue Mean StdDev"] + [f"{a}-{b} {name} {length} {dev}" for name, rows in bonds.items() for a, b, length, dev in rows] + ["-", "", "Angle Residue Mean StdDev"]
    lines += [f"{a}-{b}-{c} {name} {deg} {dev}" for name, rows in angles.items() for a, b, c, deg, dev in rows] + ["-"]
    tolerance, factor = p.pick([1.5, 1.0, 0.0]), p.pick([15.0, 12.0, 1.0])
    harness.note("table", f"{sum(map(len, bonds.values()))} bonds and {sum(map(len, angles.values()))} angles; overlap_tolerance={tolerance}, bond_length_tolerance_factor={factor}")
    harness.code("# The package reads `evolutionaryscale/structure/stereo_chemical_props.txt` from the current folder; write the table there first.",
                 "bonds, virtual_bonds, angles = residue_constants.load_stereo_chemical_props()",
                 f"bounds = residue_constants.make_atom14_dists_bounds({tolerance}, {factor})", imports=["from esm.utils import residue_constants"])
    work = tempfile.mkdtemp(prefix="biofuzz-bonds-")
    before = os.getcwd()
    try:
        os.makedirs(os.path.join(work, "evolutionaryscale", "structure"))
        with open(os.path.join(work, "evolutionaryscale", "structure", "stereo_chemical_props.txt"), "w") as handle:
            handle.write("\n".join(lines) + "\n")
        os.chdir(work)
        rc.load_stereo_chemical_props.cache_clear()
        got_bonds, got_virtual, got_angles = rc.load_stereo_chemical_props()
        bounds = rc.make_atom14_dists_bounds(overlap_tolerance=tolerance, bond_length_tolerance_factor=factor)
    finally:
        os.chdir(before)
        rc.load_stereo_chemical_props.cache_clear()
        shutil.rmtree(work, ignore_errors=True)
    read = {name: [tuple(b) for b in got_bonds[name]] for name in bonds}
    harness.check(read == bonds and got_bonds["UNK"] == [] and got_angles["UNK"] == [], "load_stereo_chemical_props reads other bonds than the table holds", check="bond table: bonds",
                  expected=bonds["ALA"], got=read["ALA"], why=why)
    for name in bonds:
        length = {frozenset((a, b)): (value, dev) for a, b, value, dev in bonds[name]}
        want = []
        for a, b, c, deg, dev in angles[name]:
            (l1, d1), (l2, d2) = length[frozenset((a, b))], length[frozenset((b, c))]

            def side(x, y, g):
                return float(np.sqrt(x * x + y * y - 2 * x * y * np.cos(g)))

            gamma, h = np.deg2rad(deg), 1e-6
            slopes = [(side(l1 + h, l2, gamma) - side(l1 - h, l2, gamma)) / (2 * h), (side(l1, l2 + h, gamma) - side(l1, l2 - h, gamma)) / (2 * h),
                      (side(l1, l2, gamma + h) - side(l1, l2, gamma - h)) / (2 * h)]
            want.append((a, c, side(l1, l2, gamma), float(np.sqrt((slopes[0] * d1) ** 2 + (slopes[1] * d2) ** 2 + (slopes[2] * np.deg2rad(dev)) ** 2))))
        have = [tuple(b) for b in got_virtual[name]]
        same = len(have) == len(want) and all(x[:2] == y[:2] and esmgen.close(x[2], y[2], rtol=1e-6, atol=1e-6) and esmgen.close(x[3], y[3], rtol=1e-4, atol=1e-6) for x, y in zip(have, want))
        harness.check(same, "The distance across a bond angle differs from the law of cosines, or its spread from the propagation of the three spreads", check="bond table: angles",
                      expected=want[:3], got=have[:3], why=why)
    lower, upper, spread = bounds["lower_bound"], bounds["upper_bound"], bounds["stddev"]
    harness.check(all(np.array_equal(m, m.transpose(0, 2, 1)) for m in (lower, upper, spread)), "The bounds between two atoms depend on the order of the atoms", check="bond table: symmetric",
                  expected="symmetric tables", got="not symmetric", why=why)
    index = p.int(0, len(rc.restypes) - 1)
    name = rc.restype_1to3[rc.restypes[index]]
    slots = rc.restype_name_to_atom14_names[name]
    tied = {frozenset((a, b)): (value, dev) for a, b, value, dev in bonds[name]}
    for x, y, value, dev in (tuple(b) for b in got_virtual[name]):
        tied[frozenset((x, y))] = (value, dev)  # an angle replaces a bond between the same two atoms
    for i, first in enumerate(slots):
        for j, second in enumerate(slots):
            if i == j or not first or not second:
                want = (0.0, 0.0, 0.0)
            elif frozenset((first, second)) in tied:
                value, dev = tied[frozenset((first, second))]
                want = (value - factor * dev, value + factor * dev, dev)
            else:
                want = (rc.van_der_waals_radius[first[0]] + rc.van_der_waals_radius[second[0]] - tolerance, 1e10, 0.0)
            have = (float(lower[index, i, j]), float(upper[index, i, j]), float(spread[index, i, j]))
            harness.check(esmgen.close(np.array(have), np.array(want), rtol=1e-5, atol=1e-5), "make_atom14_dists_bounds gives a pair of atoms other bounds than its bond, its angle or its radii define",
                          check="bond table: bounds", expected=want, got=have, why=why)


def chosen(p):
    """Options that no other target sets: packed alignments, position tables, lists for JSON, nucleotides of the other kind"""
    gen = np.random.default_rng(p.int(0, 65535))
    kind = p.pick(["alignment", "rotary", "lists", "nucleotides"])
    harness.feature("chosen", kind)
    if kind == "alignment":
        from esm.utils.structure.protein_structure import compute_affine_and_rmsd

        sizes = [p.int(3, 6) for _ in range(p.int(1, 3))]
        mobile = torch.tensor(gen.normal(0, 8, (1, sum(sizes), 3, 3)), dtype=torch.float32)
        target = torch.tensor(mobile.numpy() + gen.normal(0, 1, mobile.shape), dtype=torch.float32)
        ids = torch.tensor([[i for i, n in enumerate(sizes) for _ in range(n)]])
        mask = torch.tensor(gen.random((1, sum(sizes), 3)) < 0.9) if p.bool() else None
        if mask is not None:
            mask[..., :2] = True
        harness.note("packed sizes", sizes)
        harness.note("atoms that exist", None if mask is None else mask.tolist())
        moved, rmsd = compute_affine_and_rmsd(mobile.clone(), target.clone(), None if mask is None else mask.clone(), ids)
        at = 0
        alone = []
        for i, n in enumerate(sizes):
            part = slice(at, at + n)
            alone.append(compute_affine_and_rmsd(mobile[:, part].clone(), target[:, part].clone(), None if mask is None else mask[:, part].clone()))
            harness.check(esmgen.close(moved.rot.tensor[i].numpy(), alone[-1][0].rot.tensor[0].numpy(), rtol=1e-3, atol=1e-3), "A structure packed with others is turned in another way than alone", check="chosen: packed rotation",
                          expected=alone[-1][0].rot.tensor[0].tolist(), got=moved.rot.tensor[i].tolist(), why="Training packs several structures into one row.")
            at += n
        want = float(torch.stack([a[1] for a in alone]).mean())
        harness.check(abs(float(rmsd) - want) < 1e-3 * max(1, want), "The RMSD of packed structures is not the mean of their own", check="chosen: packed RMSD", expected=want, got=float(rmsd), why="Training packs several structures into one row.")
    elif kind == "rotary":
        from esm.layers.rotary import RotaryEmbedding
        from esm.models.esmc.layers import EsmcRotaryEmbedding

        cls, heads, half, n, offset = p.pick([RotaryEmbedding, EsmcRotaryEmbedding]), p.int(1, 3), p.int(1, 6), p.int(1, 12), p.int(0, 5)
        options = dict(interleaved=p.bool(), scaling_factor=p.pick([1.0, 2.0]), pos_idx_in_fp32=p.bool())
        dtype = p.pick([torch.float32, torch.float64, torch.bfloat16])
        harness.note("call", {"class": cls.__name__, **options, "dtype": str(dtype), "positions": n, "offset": offset, "width": 2 * half})
        table = cls(2 * half, **options)
        if p.bool():
            table = table.to(dtype)
        q = torch.tensor(gen.normal(size=(2, n, heads, 2 * half)), dtype=dtype)
        k = torch.tensor(gen.normal(size=(2, n, heads, 2 * half)), dtype=dtype)
        extra = {"seqlen_offset": offset} if cls is RotaryEmbedding else {}
        place = (np.arange(n) + (offset if extra else 0)) / options["scaling_factor"]
        angle = place[:, None] / 10000.0 ** (np.arange(half) / half)
        for name, x, y in zip("qk", (q, k), table(q.clone(), k.clone(), **extra)):
            x = x.double().numpy()
            one, two = (x[..., ::2], x[..., 1::2]) if options["interleaved"] else (x[..., :half], x[..., half:])
            # each pair of values turns by its position times its frequency
            c, s = np.cos(angle)[None, :, None], np.sin(angle)[None, :, None]
            a, b = one * c - two * s, two * c + one * s
            want = np.stack([a, b], -1).reshape(x.shape) if options["interleaved"] else np.concatenate([a, b], -1)
            loose = 0.1 if dtype == torch.bfloat16 else 1e-4
            if options["interleaved"] and half > 1:
                continue  # the published tables pair the angles by halves, whatever the layout: not a setting of a released model
            harness.check(np.abs(y.double().numpy() - want).max() < loose * max(1.0, np.abs(x).max()), "Rotary embedding turns the values by another angle than the position defines", check="chosen: rotary angle", expected=want.tolist(), got=y.tolist(), why="The position of a residue reaches the model only through this angle.")
            before, after = np.linalg.norm(x, axis=-1), np.linalg.norm(y.double().numpy(), axis=-1)
            harness.check(np.allclose(before, after, rtol=0.05 if dtype == torch.bfloat16 else 1e-4, atol=1e-3), "Rotary embedding changes the length of a vector", check="chosen: rotary length", expected=before.tolist(), got=after.tolist(), why="A rotation keeps the length.")
    elif kind == "lists":
        from esm.utils.misc import maybe_list

        x = np.round(gen.normal(0, 5, p.pick([(4,), (2, 3)])), 5)
        x[gen.random(x.shape) < 0.3] = np.nan
        digits, blank, tensor = p.pick([None, 0, 2]), p.bool(), p.bool()
        given = torch.tensor(x) if tensor else x.copy()
        harness.note("call", {"values": x.tolist(), "round_decimals": digits, "convert_nan_to_none": blank, "tensor": tensor})
        found = maybe_list(given, convert_nan_to_none=blank, round_decimals=digits)
        want = (np.round(x, digits) if digits is not None else x).astype(object)
        flat = [v for row in (found if x.ndim == 2 else [found]) for v in row]
        same = all((w != w and (g is None if blank else g != g)) or g == w for g, w in zip(flat, want.reshape(-1))) and len(flat) == x.size
        harness.check(same and maybe_list(None) is None, "maybe_list gives other values than the tensor", check="chosen: lists", expected=want.tolist(), got=found, why="Results are sent to the server in this form.")
        harness.check(np.array_equal(np.asarray(given), x, equal_nan=True), "maybe_list changes the values of the caller", check="chosen: lists keep the input", expected=x.tolist(), got=np.asarray(given).tolist(), why="The same tensor is used again after it was sent.")
    else:
        from esm.models.esmfold2 import prepare_input as prepare

        for mol, own, other in ((prepare.MOL_TYPE_DNA, prepare.DNA_RESIDUE_TO_RES_TYPE, prepare.RNA_RESIDUE_TO_RES_TYPE), (prepare.MOL_TYPE_RNA, prepare.RNA_RESIDUE_TO_RES_TYPE, prepare.DNA_RESIDUE_TO_RES_TYPE)):
            for name in [*own, *other, "XYZ"]:
                want = own.get(name, other.get(name, prepare.DNA_UNK_RES_TYPE if mol == prepare.MOL_TYPE_DNA else prepare.RNA_UNK_RES_TYPE))
                got = prepare._compute_res_type(name, mol)
                harness.check(got == want, "A nucleotide gets the type of another one", check="chosen: nucleotide type", expected=want, got=got, why="The model reads the type of each residue.")


FUNCTIONS = [slicing, stacking, packing, gathering, neighbours, radial, ranges, joining, adapter, sequential, eight_bit, hf_layout, codebook, interpro,
             function_tokens, bond_table, chosen]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    fn(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=20)
