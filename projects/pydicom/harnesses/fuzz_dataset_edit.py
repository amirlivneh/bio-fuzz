#!/usr/bin/env python3
"""Fuzz the editing of a data set, next to a plain dictionary with the same changes.

Each input is a data set, from scratch or from a file, and a list of changes: set, delete, update, pop, add private
elements, edit an item of a sequence, copy. Checks:

1. After each change, the data set holds the elements that the dictionary holds.
2. A change of a copy (``copy.deepcopy``, ``pickle``) does not change the original, and the other way round.
3. A part of a data set (a slice, a group) has the elements of that part.
4. The edited data set is the same after a file round trip.
"""

from dcmgen import EXPLICIT, IMPLICIT, Element, Script, build, elements, meta, note, rng, same_dataset, save

from biofuzz import harness

with harness.instrumented_imports("pydicom"):
    import pydicom  # noqa: F401

WHY = "An edit, such as the removal of a name, does not do what it says, or changes something else too."


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    gen = rng(p)
    model = {e.tag: e for e in elements(p, gen, most=6)}
    note(list(model.values()))
    s = Script("import copy, pickle")
    build(s, list(model.values()))
    if p.bool():  # the elements of a file are converted when they are used
        meta(s, EXPLICIT)
        save(s)
        s.run("ds = pydicom.dcmread(file)")
    copies = []
    done = []
    for step in range(p.int(1, 6)):
        act = p.pick(["set", "delete", "cut", "update", "pop", "copy", "item", "slice", "group", "private", "append", "setdefault"])
        extra = [e for e in elements(p, gen, most=2, depth=0) if e.vr != "SQ"]
        tags = sorted(model)
        victim = model[tags[p.int(0, len(tags) - 1)]] if tags else None
        name = f"new{step}"
        if act == "set" and extra:
            build(s, extra, new=False)
            model.update({e.tag: e for e in extra})
        elif act == "delete" and victim:
            how = p.pick([f"del ds.{victim.keyword}", f"del ds[0x{victim.tag:08X}]", f"del ds[{victim.keyword!r}]", f"del ds[pydicom.tag.Tag(0x{victim.tag:08X})]"]) if victim.keyword else f"del ds[0x{victim.tag:08X}]"
            s.run(how)
            del model[victim.tag]
        elif act == "cut" and victim:
            low, high = sorted([p.pick([0x00080000, 0x00100000, 0x00180000]), p.pick([0x00280000, 0x00400000, 0x30080000])])
            s.run(f"del ds[0x{low:08X}:0x{high:08X}]")
            model = {t: e for t, e in model.items() if not low <= t < high}
        elif act == "pop" and victim:
            s.run(f"_ = ds.pop(0x{victim.tag:08X})")
            del model[victim.tag]
        elif act == "update" and extra:
            build(s, extra, name)
            s.run(f"ds.update({name})")
            model.update({e.tag: e for e in extra})
        elif act == "setdefault" and extra and extra[0].values:
            e = extra[0]
            s.run(f"_ = ds.setdefault(0x{e.tag:08X}, pydicom.DataElement(0x{e.tag:08X}, {e.vr!r}, {e.literal!r}))")
            model.setdefault(e.tag, e)
        elif act == "copy":
            way = p.pick(["copy.deepcopy(ds)", "pickle.loads(pickle.dumps(ds))"])
            s.attempt(f"copy{step} = {way}", "A data set cannot be copied or pickled", "edit: pickle" if "pickle" in way else "edit: deepcopy", WHY)
            copies.append((f"copy{step}", duplicate([model[t] for t in sorted(model)])))
        elif act == "item" and victim and victim.vr == "SQ" and victim.values and extra:
            index = p.int(0, len(victim.values) - 1)
            s.run(f"item = ds[0x{victim.tag:08X}].value[{index}]")
            build(s, extra, "item", new=False)
            items = {e.tag: e for e in victim.values[index]}
            items.update({e.tag: e for e in extra})
            values = list(victim.values)
            values[index] = [items[t] for t in sorted(items)]
            model[victim.tag] = Element(victim.tag, victim.keyword, "SQ", values)
        elif act == "append" and victim and victim.vr == "SQ" and extra:
            build(s, extra, name)
            s.run(f"ds[0x{victim.tag:08X}].value.append({name})")
            model[victim.tag] = Element(victim.tag, victim.keyword, "SQ", [*victim.values, extra])
        elif act == "slice":
            low, high = sorted([p.pick([0x00080000, 0x00100000, 0x00180000]), p.pick([0x00280000, 0x00400000, 0x30080000])])
            s.run(f"part = ds[0x{low:08X}:0x{high:08X}]")
            same_dataset(s, "part", [model[t] for t in sorted(model) if low <= t < high], "A slice of a data set has other elements ({vr})", "edit: slice", WHY)
        elif act == "group" and victim:
            group = victim.tag >> 16
            s.run(f"part = ds.group_dataset(0x{group:04X})")
            same_dataset(s, "part", [model[t] for t in sorted(model) if t >> 16 == group], "group_dataset has other elements ({vr})", "edit: group", WHY)
        elif act == "private":
            number, vr = p.int(0, 255), p.pick(["LO", "DS", "US", "FD"])
            value = {"LO": "note", "DS": "1.5", "US": 7, "FD": 2.5}[vr]
            creator = p.pick(["BIO FUZZ 1.0", "OTHER 2.0"])
            s.run(f"block = ds.private_block(0x0099, {creator!r}, create=True)", f"block.add_new({number}, {vr!r}, {value!r})")
            blocks = {e.values[0]: t for t, e in model.items() if t >> 16 == 0x99 and t & 0xFFFF < 0x100}
            # A new creator takes the first free place, which can be that of a deleted one (PS3.5, section 7.8.1).
            place = blocks.get(creator) or next(t for t in range(0x00990010, 0x00990100) if t not in model)
            model[place] = Element(place, "", "LO", [creator])
            tag = 0x00990000 | (place & 0xFF) << 8 | number
            model[tag] = Element(tag, "", vr, [value])
        else:
            continue
        done.append(act)
        same_dataset(s, "ds", [model[t] for t in sorted(model)], "A data set has other elements ({vr}) than the edits give", f"edit: {act}", WHY)
    harness.note("edits", ", ".join(done))
    for name, old in copies:
        same_dataset(s, name, old, "A copy of a data set changes when the original is edited ({vr})", "edit: copy", WHY)
    if p.bool():
        syntax = p.pick([EXPLICIT, IMPLICIT])
        meta(s, syntax)
        save(s)
        s.run("back = pydicom.dcmread(file)")
        same_dataset(s, "back", [model[t] for t in sorted(model)], "A value ({vr}) of an edited data set differs in the file", "edit: file", WHY, implicit=syntax == IMPLICIT)


def duplicate(model):
    return [Element(e.tag, e.keyword, e.vr, [duplicate(item) for item in e.values] if e.vr == "SQ" else list(e.values)) for e in model]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(6, 8, per=2), time_limit=20)
