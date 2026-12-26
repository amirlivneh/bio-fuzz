#!/usr/bin/env python3
"""Fuzz the tools around chains and complexes: builders, selections, shape measures, scores.

The ``structure`` and ``complex`` targets check how a chain and a complex are stored. This
target checks the tools that a user calls on them next. Each input draws a few chains and
checks one group:

1. ``from_atom37`` and ``from_backbone_atom_coordinates`` accept arrays and tensors, with
   or without a batch axis of one, and build the same chain from each.
2. ``select_residue_indices`` returns the residues with the numbers asked for, and refuses
   a residue letter that does not match.
3. ``radius_of_gyration`` and ``globularity`` ignore a rigid motion, and the radius grows
   with the size of the chain.
4. ``get_chain_by_id``, ``add_prefix_to_chain_ids``, ``normalize_chain_ids_for_pdb`` and
   ``concat`` keep every chain and change only the names.
5. ``chain_adjacency_by_index`` is one row of ``chain_adjacency``.
6. ``infer_cbeta`` on a complex places the same atoms as on each chain alone.
7. ``rmsd``, ``lddt_ca``, ``gdt_ts`` and ``dockq`` between a complex and a moved copy are perfect
   when the chains are compared in the given order.
8. A chain with break tokens splits into the complex that the breaks describe.
9. ``dockq`` reads the report of a stand-in DockQ program: the total, the chain mapping, each
   interface and the order of the aligned chains are the ones that the report holds.
"""

import contextlib
import dataclasses
import io
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from biotite.structure import BadStructureError  # coordinates that a PDB file cannot hold
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import esm.sdk.api  # noqa: F401 - first, to avoid the import cycle with esm.utils.decoding
    from esm.utils.structure.protein_chain import ProteinChain
    from esm.utils.structure.protein_complex import ProteinComplex, protein_chain_to_protein_complex
    from DockQ.DockQ import dockq_formula

import esmgen  # noqa: E402
import fuzz_complex  # noqa: E402 - the chain builder

IMPORTS = esmgen.IMPORTS + [
    "from esm.utils.structure.protein_complex import ProteinComplex, protein_chain_to_protein_complex"]

WHY = (
    "These tools prepare a structure for the next step of a study. A residue that is silently "
    "dropped, a chain under the wrong name or a score that changes with the pose gives the "
    "next step a different molecule than the user chose."
)


def same_chain(a, b) -> bool:
    return (a.sequence == b.sequence and np.array_equal(a.atom37_mask, b.atom37_mask)
            and esmgen.close(a.atom37_positions, b.atom37_positions)
            and np.array_equal(a.residue_index, b.residue_index))


def builders(p, parts, pc, lines):
    chain = parts[0]
    n = len(chain)
    positions = chain.atom37_positions
    form = p.pick(["tensor", "batched tensor", "array"])
    index_form = p.pick(["tensor", "batched tensor", "array", "none"])
    harness.note("forms", f"positions as {form}, residue numbers as {index_form}")
    given = {"array": positions, "tensor": torch.tensor(positions),
             "batched tensor": torch.tensor(positions)[None]}[form]
    numbers = {"array": chain.residue_index, "tensor": torch.tensor(chain.residue_index),
               "batched tensor": torch.tensor(chain.residue_index)[None], "none": None}[index_form]
    harness.code(*lines, f"# positions passed as {form}, residue numbers as {index_form}",
                 "again = ProteinChain.from_atom37(positions, sequence=chain.sequence, "
                 "residue_index=chain.residue_index)", imports=IMPORTS)
    again = ProteinChain.from_atom37(given, sequence=chain.sequence, residue_index=numbers,
                                     confidence=torch.tensor(chain.confidence) if p.bool() else chain.confidence)
    want_index = chain.residue_index if numbers is not None else np.arange(1, n + 1)
    harness.check(again.sequence == chain.sequence and np.array_equal(again.atom37_mask, chain.atom37_mask)
                  and esmgen.close(again.atom37_positions, positions)
                  and np.array_equal(again.residue_index, want_index)
                  and esmgen.close(again.confidence, chain.confidence),
                  "the same atoms give another chain when they are passed in another form",
                  check="from_atom37 forms", expected=(chain.sequence, want_index.tolist()),
                  got=(again.sequence, np.asarray(again.residue_index).tolist()), why=WHY)
    bare = ProteinChain.from_atom37(given)
    harness.check(bare.sequence == "A" * n and bare.chain_id == "A"
                  and np.array_equal(bare.residue_index, np.arange(1, n + 1)),
                  "a chain built from atoms alone does not get the documented defaults",
                  check="from_atom37 defaults", expected=("A" * n, list(range(1, n + 1))),
                  got=(bare.sequence, np.asarray(bare.residue_index).tolist()), why=WHY)

    backbone = np.nan_to_num(positions[:, :3], nan=0.0)
    harness.code("backbone = np.nan_to_num(positions[:, :3])",
                 "thin = ProteinChain.from_backbone_atom_coordinates(backbone, sequence=chain.sequence)")
    thin = ProteinChain.from_backbone_atom_coordinates(
        {"array": backbone, "tensor": torch.tensor(backbone), "batched tensor": torch.tensor(backbone)[None]}[form],
        sequence=chain.sequence)
    harness.check(bool(thin.atom37_mask[:, :3].all()) and not thin.atom37_mask[:, 3:].any()
                  and esmgen.close(thin.atom37_positions[:, :3], backbone),
                  "a chain built from backbone atoms holds other atoms than were given",
                  check="backbone builder", expected="N, CA and C of every residue",
                  got=thin.atom37_mask.sum(axis=0).tolist(), why=WHY)
    with harness.rejects(ValueError):
        ProteinChain.from_atom37(torch.tensor(positions)[None].repeat(2, 1, 1, 1))
        harness.check(False, "a batch of two structures is accepted as one chain", check="batch refused",
                      expected="ValueError", got="no error", why=WHY)
    with harness.rejects(ValueError):
        ProteinChain.from_backbone_atom_coordinates(torch.tensor(backbone)[None].repeat(2, 1, 1, 1))
        harness.check(False, "a batch of two backbones is accepted as one chain", check="backbone batch refused",
                      expected="ValueError", got="no error", why=WHY)


def selection(p, parts, pc, lines):
    chain = parts[0]
    numbers = [int(v) for v in chain.residue_index]
    picks = sorted({p.pick(numbers) for _ in range(p.int(1, 4))})
    lettered = p.bool()
    where = {n: [i for i, v in enumerate(numbers) if v == n] for n in picks}
    asked = [f"{chain.sequence[where[n][0]]}{n}" if lettered else n for n in picks]
    harness.code(*lines, f"part = chain.select_residue_indices({asked!r})", imports=IMPORTS)
    part = chain.select_residue_indices(asked)
    want = [i for i, v in enumerate(numbers) if v in picks]
    harness.check(part.sequence == "".join(chain.sequence[i] for i in want)
                  and np.array_equal(part.residue_index, chain.residue_index[want])
                  and esmgen.close(part.atom37_positions, chain.atom37_positions[want]),
                  "selecting residues by number returns other residues", check="selected residues",
                  expected=[(numbers[i], chain.sequence[i]) for i in want],
                  got=list(zip(np.asarray(part.residue_index).tolist(), part.sequence)), why=WHY)
    if len(set(numbers)) == len(numbers):  # the letter check pairs residues with requests in order
        first = where[picks[0]][0]
        other = next(c for c in "ACDW" if c != chain.sequence[first])
        wrong = [f"{other}{picks[0]}"] + asked[1:]
        harness.code(f"chain.select_residue_indices({wrong!r})  # the first letter is wrong")
        skip = chain.sequence[first] == "X" and p.bool()
        if skip:
            got = chain.select_residue_indices(wrong, ignore_x_mismatch=True)
            harness.check(len(got) == len(want), "an unknown residue is refused although the caller allowed it",
                          check="unknown residue allowed", expected=len(want), got=len(got), why=WHY)
        else:
            with harness.rejects(RuntimeError):
                chain.select_residue_indices(wrong)
                harness.check(False, "a selection with the wrong residue letter is accepted",
                              check="wrong letter refused", expected="RuntimeError", got="no error", why=WHY)


def shape(p, parts, pc, lines):
    chain = parts[0]
    r_matrix, t = esmgen.rotation(p)
    moved = dataclasses.replace(chain, atom37_positions=esmgen.apply_rigid(
        chain.atom37_positions.astype(np.float64), r_matrix, t).astype(np.float32))
    scale = float(np.abs(np.nan_to_num(chain.atom37_positions)).max())
    if not chain.atom37_mask.any() or scale > 1e3 or scale < 1e-2:
        return
    harness.code(*lines, "print(chain.radius_of_gyration())", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        radius, radius_moved = float(chain.radius_of_gyration()), float(moved.radius_of_gyration())
    if r.ok and np.isfinite(radius):
        harness.check(radius >= 0 and abs(radius - radius_moved) <= 1e-3 * (1 + scale),
                      "the radius of gyration changes when the chain is moved", check="radius ignores pose",
                      expected=radius, got=radius_moved, why=WHY)
        spread = np.linalg.norm(np.ptp(chain.atom37_positions[chain.atom37_mask].astype(np.float64), axis=0))
        harness.check(radius <= spread + 1e-3 * (1 + scale), "the radius of gyration is larger than the chain",
                      check="radius within extent", expected=f"at most {spread}", got=radius, why=WHY)
    if len(chain.sequence) < 3 or int(chain.atom37_mask.sum()) < 8 or any(c not in esmgen.AMINO_ACIDS for c in chain.sequence):
        return
    harness.code("print(chain.globularity())")
    with harness.rejects(strict=True) as r:
        value, value_moved = float(chain.globularity()), float(moved.globularity())
    if r.ok and np.isfinite(value) and np.isfinite(value_moved):
        harness.check(value > 0, "the globularity is not positive", check="globularity sign",
                      expected="above 0", got=value, why=WHY)
        if max(value, value_moved) > 10:  # atoms that lie in a plane or on each other: no volume to compare
            return
        # The enclosing ellipsoid is found by iteration to a loose tolerance, so the pose moves the value a little.
        harness.check(abs(value - value_moved) <= 0.25 * max(abs(value), abs(value_moved)) + 1e-6,
                      "the globularity changes when the chain is moved", check="globularity ignores pose",
                      expected=value, got=value_moved, why=WHY)


def names(p, parts, pc, lines):
    harness.code(*lines, imports=IMPORTS)
    index = p.int(0, len(parts) - 1)
    got = pc.get_chain_by_id(parts[index].chain_id)
    harness.check(same_chain(got, parts[index]), "get_chain_by_id returns another chain", check="chain by id",
                  expected=parts[index].sequence, got=got.sequence, why=WHY)
    only = pc.get_chain_by_id(parts[index].chain_id, sample_chain_if_duplicate=False)
    harness.check(same_chain(only, parts[index]), "get_chain_by_id returns another chain when duplicates are refused",
                  check="chain by id, no duplicates", expected=parts[index].sequence, got=only.sequence, why=WHY)
    with harness.rejects(KeyError):
        pc.get_chain_by_id("missing")
        harness.check(False, "a chain id that is not in the complex is accepted", check="unknown chain id refused",
                      expected="KeyError", got="no error", why=WHY)
    with harness.rejects(IndexError):
        pc.get_chain_by_index(len(parts) + p.int(0, 3))
        harness.check(False, "a chain index past the end is accepted", check="chain index refused",
                      expected="IndexError", got="no error", why=WHY)

    prefix = p.pick(["x", "model", "1"])
    harness.code(f"named = complex.add_prefix_to_chain_ids({prefix!r})")
    named = pc.add_prefix_to_chain_ids(prefix)
    ids = [c.chain_id for c in named.chain_iter()]
    harness.check(ids == [f"{prefix}_{c.chain_id}" for c in parts], "the prefix is not added to every chain id",
                  check="prefixed chain ids", expected=[f"{prefix}_{c.chain_id}" for c in parts], got=ids, why=WHY)
    harness.check(all(same_chain(a, b) for a, b in zip(named.chain_iter(), parts)),
                  "adding a prefix to the chain ids changes the chains", check="prefix keeps chains",
                  expected=[c.sequence for c in parts], got=[c.sequence for c in named.chain_iter()], why=WHY)

    harness.code("plain = named.normalize_chain_ids_for_pdb()")
    plain = named.normalize_chain_ids_for_pdb()
    ids = [c.chain_id for c in plain.chain_iter()]
    harness.check(all(len(i) == 1 for i in ids) and len(set(ids)) == len(ids)
                  and all(same_chain(a, b) for a, b in zip(plain.chain_iter(), parts)),
                  "normalized chain ids are not one distinct letter per chain, or the chains change",
                  check="normalized chain ids", expected=f"{len(parts)} distinct letters", got=ids, why=WHY)

    harness.code("double = ProteinComplex.concat([complex, complex])")
    double = ProteinComplex.concat([pc, pc])
    joined = list(double.chain_iter())
    harness.check(len(joined) == 2 * len(parts) and all(same_chain(a, b) for a, b in zip(joined, parts + parts)),
                  "joining two complexes does not give the chains of both in order", check="concat chains",
                  expected=[c.sequence for c in parts + parts], got=[c.sequence for c in joined], why=WHY)
    other = ProteinComplex.from_chains([dataclasses.replace(c, id="another") for c in parts])
    with harness.rejects(RuntimeError):
        ProteinComplex.concat([pc, other])
        harness.check(False, "complexes with different ids are joined although that is documented as unsupported",
                      check="concat ids refused", expected="RuntimeError", got="no error", why=WHY)


def adjacency_row(p, parts, pc, lines):
    cutoff = harness.setting("cutoff", p.pick([8.0, 0.0, 1e4]), 8.0)
    index = p.int(0, len(parts) - 1)
    harness.code(*lines, f"row = complex.chain_adjacency_by_index({index}, cutoff={cutoff!r})",
                 f"matrix = complex.chain_adjacency(cutoff={cutoff!r})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        row = pc.chain_adjacency_by_index(index, cutoff=cutoff)
        matrix = pc.chain_adjacency(cutoff=cutoff)
    if not r.ok:
        return
    harness.check(row.shape == (len(parts),) and not row[index], "the adjacency row has the wrong shape or names "
                  "the chain itself", check="adjacency row shape", expected=(len(parts),), got=row.tolist(), why=WHY)
    harness.check(np.array_equal(row, matrix[index]),
                  "the adjacency of one chain differs from its row in the adjacency matrix",
                  check="adjacency row vs matrix", expected=matrix[index].tolist(), got=row.tolist(), why=WHY)


def cbeta(p, parts, pc, lines):
    glycine = p.bool()
    harness.code(*lines, f"with_cb = complex.infer_cbeta(infer_cbeta_for_glycine={glycine})", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        whole = pc.infer_cbeta(infer_cbeta_for_glycine=glycine)
        alone = [c.infer_cbeta(infer_cbeta_for_glycine=glycine) for c in parts]
    if not r.ok:
        return
    for i, ((low, high), chain) in enumerate(zip(pc.chain_boundaries, alone)):
        # A backbone whose N, CA and C lie on one line gives no direction for the beta carbon:
        # the placed atom is then rounding noise, so only residues with a real corner are compared.
        n, ca, c = (np.nan_to_num(parts[i].atom37_positions[:, k].astype(np.float64)) for k in range(3))
        corner = np.linalg.norm(np.cross(ca - n, c - ca), axis=-1)
        real = corner > 1e-2 * (np.linalg.norm(ca - n, axis=-1) * np.linalg.norm(c - ca, axis=-1) + 1e-12)
        harness.check(esmgen.close(whole.atom37_positions[low:high][real], chain.atom37_positions[real],
                                   rtol=1e-3, atol=2e-2)
                      and np.array_equal(whole.atom37_mask[low:high], chain.atom37_mask),
                      "a complex gets other inferred beta carbons than its chains get alone",
                      check="complex beta carbons", expected=np.round(chain.atom37_positions[:, 3], 3).tolist(),
                      got=np.round(whole.atom37_positions[low:high, 3], 3).tolist(), why=WHY)
    harness.check(whole.sequence == pc.sequence and whole.chain_boundaries == pc.chain_boundaries,
                  "inferring beta carbons changes the sequence or the chain breaks", check="beta carbons keep layout",
                  expected=pc.sequence, got=whole.sequence, why=WHY)


def dockq(pc, moved, lines):
    """The DockQ score between a complex and a moved copy of it is perfect, for every interface."""
    ids = [c.chain_id for c in pc.chain_iter()]
    harness.code(*lines, "moved = ProteinComplex.from_chains(...)  # the same complex, rotated and shifted", "print(moved.dockq(complex))", imports=IMPORTS)
    if len(ids) < 2 or min(len(c.sequence) for c in pc.chain_iter()) < 3:
        return  # DockQ scores interfaces, and it cannot align a chain of one or two residues
    usable = len(set(ids)) == len(ids) and all(len(i) == 1 for i in ids)
    # The DockQ program stops when the native complex has no interface, or when a chain is too short to align.
    with harness.rejects(ValueError, subprocess.CalledProcessError, IndexError, StopIteration, BadStructureError) as r, contextlib.redirect_stderr(io.StringIO()):
        result = moved.dockq(pc)
    if not usable:
        harness.check(not r.ok, "dockq scores a complex with repeated or long chain names, which its PDB files cannot hold", check="dockq chain names",
                      expected="ValueError", got="a score", why=WHY)
        return
    if not r.ok:
        return
    harness.feature("score ran", "dockq")
    if not all(np.isfinite(c.atom37_positions[:, :3]).all() for c in pc.chain_iter()):
        return  # DockQ superimposes the backbone: with a few atoms left, the best fit is not unique
    harness.check(abs(result.total_dockq - 1.0) < 2e-2, "the DockQ score between a complex and a moved copy of it is not perfect", check="dockq of a moved copy",
                  expected=1.0, got=result.total_dockq, why="DockQ ranks predicted complexes. A wrong score for a perfect prediction ranks every model wrongly.")
    sequences = [c.sequence for c in pc.chain_iter()]  # equal chains can take each other's place with the same score
    harness.check(len(set(sequences)) < len(sequences) or all(k == v for k, v in result.chain_mapping.items()), "dockq maps the chains of a moved copy to other chains", check="dockq chain mapping",
                  expected="every chain to itself", got=result.chain_mapping, why=WHY)
    bad = {pair: (score.DockQ, score.fnat) for pair, score in result.interfaces.items() if abs(score.DockQ - 1.0) > 2e-2 or abs(score.fnat - 1.0) > 1e-6}
    harness.check(not bad and len(result.interfaces) == result.native_interfaces, "an interface of a moved copy does not have a perfect DockQ score",
                  check="dockq interfaces", expected="DockQ 1 and fnat 1 for each interface", got=bad or len(result.interfaces), why=WHY)


def scores(p, parts, pc, lines):
    r_matrix, t = esmgen.rotation(p)
    moved = ProteinComplex.from_chains([dataclasses.replace(c, atom37_positions=esmgen.apply_rigid(
        c.atom37_positions.astype(np.float64), r_matrix, t).astype(np.float32)) for c in parts])
    which = p.pick(["rmsd", "lddt_ca", "gdt_ts", "rmsd backbone", "rmsd reflection", "dockq"])
    harness.feature("score", which)
    if which == "dockq":
        dockq(pc, moved, lines)
        return
    kwargs = {"compute_chain_assignment": False}
    if which == "rmsd backbone":
        kwargs["only_compute_backbone_rmsd"] = True
    if which == "rmsd reflection":
        kwargs["also_check_reflection"] = True
    name = which.split()[0]
    scale = float(np.abs(np.nan_to_num(pc.atom37_positions, posinf=0.0)).max())
    harness.code(*lines, "moved = ProteinComplex.from_chains(...)  # the same complex, rotated and shifted",
                 f"print(complex.{name}(moved, **{kwargs!r}))", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        got = getattr(pc, name)(moved, **kwargs)
    if not r.ok:
        return
    harness.feature("score ran", name)
    value = float(np.asarray(got).reshape(-1)[0]) if np.asarray(got).size else float("nan")
    if not np.isfinite(value) or scale > 1e3:
        return
    if name == "rmsd":
        harness.check(value < 1e-2 * (1 + scale), "the rmsd between a complex and a moved copy of it is not zero",
                      check=f"complex {which}, given chain order", expected=0.0, got=value, why=WHY)
    else:
        harness.check(value > 1.0 - 1e-2, f"the {name} between a complex and a moved copy of it is not perfect",
                      check=f"complex {which}, given chain order", expected=1.0, got=value, why=WHY)


_STAND_IN = tempfile.mkdtemp(prefix="biofuzz-dockq-")
with open(os.path.join(_STAND_IN, "DockQ"), "w") as _f:
    _f.write(f"""#!{sys.executable} -S
import os, sys
sys.stdout.write(open(os.environ["BIOFUZZ_DOCKQ_REPORT"]).read())
""")
os.chmod(os.path.join(_STAND_IN, "DockQ"), 0o755)


def report(p, parts, pc, lines):
    """``dockq`` reads the report of the DockQ program: total, chain mapping, each interface, and the chains in native order."""
    why = "DockQ ranks predicted complexes. A value read from the wrong line or the wrong chain pair ranks the wrong model first."
    first = dataclasses.replace(parts[0], chain_id="A")
    twin = dataclasses.replace(parts[0], chain_id="B", atom37_positions=parts[0].atom37_positions + np.float32(p.pick([3.0, 10.0, 25.0])))
    others = [dataclasses.replace(c, chain_id="CD"[i]) for i, c in enumerate(parts[1:3])]
    with harness.rejects(strict=True) as r:
        native = ProteinComplex.from_chains([first, twin, *others])
    if not r.ok:
        return
    ids = [c.chain_id for c in native.chain_iter()]
    swap = p.bool()
    model_of = {"A": "B", "B": "A"} if swap else {"A": "A", "B": "B"}  # native chain to model chain
    model_of.update({i: i for i in ids[2:]})
    total = round(p.float(0.0, 1.0), 3)
    pairs = [(a, b) for k, a in enumerate(ids) for b in ids[k + 1:] if p.bool()] or [("A", "B")]
    values = {}
    text = ["****************************************************************", "*                       DockQ                                  *",
            "****************************************************************", "Model  : self.pdb", "Native : native.pdb"]
    form = p.pick(["current", "current", "current", "no mapping", "no model line"])
    order = "".join(model_of[i] for i in ids) + ":" + "".join(ids)
    if form == "no mapping":
        text.append(f"Total DockQ over {len(pairs)} native interfaces: {total:.3f}")
    else:
        text.append(f"Total DockQ over {len(pairs)} native interfaces: {total:.3f} with {order} model:native mapping")
    for a, b in pairs:
        numbers = {"DockQ": round(p.float(0.0, 1.0), 3), "iRMSD": round(p.float(0.0, 20.0), 3), "LRMSD": round(p.float(0.0, 60.0), 3),
                   "fnat": round(p.float(0.0, 1.0), 3), "fnonnat": round(p.float(0.0, 1.0), 3), "F1": round(p.float(0.0, 1.0), 3), "clashes": float(p.int(0, 5))}
        values[(model_of[a], model_of[b])] = ((a, b), numbers)
        text.append(f"Native chains: {a}, {b}")
        text.append(f"\tModel chains: {model_of[a]}, {model_of[b]}")
        text.extend(f"\t{key}: {value:.3f}" if key != "clashes" else f"\t{key}: {int(value)}" for key, value in numbers.items())
    if form == "no model line":
        text = [line for line in text if not line.startswith("Model")]
    folder = tempfile.mkdtemp(prefix="biofuzz-dockq-report-")
    path = os.path.join(folder, "report.txt")
    with open(path, "w") as handle:
        handle.write("\n".join(text) + "\n")
    harness.note("report of the stand-in DockQ program", "\n".join(text))
    harness.code(*lines, "# complex: chain A, a shifted copy of it as chain B, then the other chains; a stand-in DockQ program prints the report in the notes",
                 "print(complex.dockq(complex))", imports=IMPORTS)
    old = os.environ.get("PATH", "")
    os.environ["PATH"] = _STAND_IN + os.pathsep + old
    os.environ["BIOFUZZ_DOCKQ_REPORT"] = path
    try:
        with harness.rejects(RuntimeError, StopIteration, BadStructureError, *(() if form == "current" else (KeyError,))) as r:
            result = native.dockq(native)
    finally:
        os.environ["PATH"] = old
        shutil.rmtree(folder, ignore_errors=True)
    if form == "no mapping":
        harness.check(not r.ok, "dockq accepts a total line without the chain mapping", check="dockq report: other version", expected="RuntimeError",
                      got="a result", why=why, priority=harness.LOW)
        return
    if not r.ok:
        return
    harness.feature("score ran", "dockq report")
    harness.check(result.total_dockq == total and result.native_interfaces == len(pairs), "dockq reads another total or interface count than the report holds",
                  check="dockq report: total", expected=(total, len(pairs)), got=(result.total_dockq, result.native_interfaces), why=why)
    want = {model_of[i]: i for i in ids}
    harness.check(result.chain_mapping == want, "dockq reads another chain mapping than the report holds", check="dockq report: mapping",
                  expected=want, got=result.chain_mapping, why=why)
    got = {pair: (score.native_chains, {"DockQ": score.DockQ, "iRMSD": score.interface_rms, "LRMSD": score.ligand_rms, "fnat": score.fnat,
                                        "fnonnat": score.fnonnat, "F1": score.F1, "clashes": score.clashes}) for pair, score in result.interfaces.items()}
    harness.check(got == values, "dockq reads other interface values than the report holds", check="dockq report: interfaces",
                  expected=values, got=got, why=why)
    for pair, score in result.interfaces.items():
        f1 = dockq_formula(score.F1, score.interface_rms, score.ligand_rms)
        harness.check(esmgen.close(score.DockQ_F1, f1, rtol=1e-9, atol=1e-12), "DockQ_F1 is not the DockQ formula with F1 in place of fnat",
                      check="dockq report: DockQ_F1", expected=f1, got=score.DockQ_F1, why=why)
    aligned = [c.chain_id for c in result.aligned.chain_iter()]
    harness.check(aligned == [model_of[i] for i in ids], "The aligned complex of dockq does not hold the model chains in the order of their native partners",
                  check="dockq report: aligned order", expected=[model_of[i] for i in ids], got=aligned, why=why)
    harness.check(np.isfinite(result.aligned_rmsd) and result.aligned_rmsd < 1e-2 * (1 + float(np.abs(np.nan_to_num(native.atom37_positions, posinf=0.0)).max())) or swap,
                  "The aligned complex of dockq is away from the native complex though both are the same", check="dockq report: aligned rmsd",
                  expected=0.0, got=result.aligned_rmsd, why=why)


def breaks(p, parts, pc, lines):
    harness.code(*lines, "joined = complex.as_chain(force_conversion=True)",
                 "split = protein_chain_to_protein_complex(joined)", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        joined = pc.as_chain(force_conversion=True)
        split = protein_chain_to_protein_complex(joined)
    if not r.ok:
        return
    back = list(split.chain_iter())
    harness.check([c.sequence for c in back] == [c.sequence for c in parts],
                  "a chain with break tokens does not split into the chains between the breaks",
                  check="split at breaks: sequences", expected=[c.sequence for c in parts],
                  got=[c.sequence for c in back], why=WHY)
    if len(back) == len(parts):
        harness.check(all(esmgen.close(a.atom37_positions, b.atom37_positions)
                          and np.array_equal(a.atom37_mask, b.atom37_mask) for a, b in zip(back, parts)),
                      "a chain with break tokens splits into chains with other atoms",
                      check="split at breaks: atoms", expected="the atoms of every chain", got="different atoms",
                      why=WHY)
        ids = [c.chain_id for c in back]
        harness.check(len(set(ids)) == len(ids), "the split chains share a chain id", check="split at breaks: ids",
                      expected="distinct ids", got=ids, why=WHY)


FUNCTIONS = [builders, selection, shape, names, adjacency_row, cbeta, scores, breaks, report]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    parts, lines = fuzz_complex.chains(p, p.int(1, 3))
    with harness.rejects(strict=True) as r:
        pc = ProteinComplex.from_chains(parts)
    if not r.ok:
        return
    fn(p, parts, pc, lines)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS), per_function=6),
                time_limit=25)
