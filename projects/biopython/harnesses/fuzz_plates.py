#!/usr/bin/env python3
"""Fuzz Biopython's phenotype microarray objects (``Bio.phenotype``) against a plain model.

A phenotype microarray plate has wells in rows (letters) and columns (numbers). Each well holds a growth
curve: a signal per time point. The file targets only read and write plates. This harness builds plates
from drawn values and uses them as a program does. The last byte of the input picks the mode:

1. ``index``: every way to index a plate (well name, row number, slice of rows, row and column, ranges of
   both) against the same selection on a plain table; ``get_row``, ``get_column``, ``in``, ``len``.
2. ``well``: a signal at a time between two measurements is the linear interpolation, and is NaN outside
   the measured range; a slice of times; setting a value; ``len``, iteration, ``get_raw``, equality.
3. ``math``: the sum and the difference of two wells and of two plates, and ``subtract_control``, against
   arithmetic on interpolated curves; the documented refusals.
4. ``edit``: adding, replacing and removing wells keeps rows and columns right; wrong keys are refused.
5. ``files``: a plate that is written as JSON and read again equals the plate.

Some inputs also read a CSV file with several plates, as the instrument exports it: every plate keeps its
own wells, signals and sample data when a program collects the plates in a list.
"""

import io
import math

from biofuzz import harness
import numpy as np

with harness.instrumented_imports("Bio"):
    from Bio import phenotype
    from Bio.phenotype.phen_micro import PlateRecord, WellRecord

MODES = ["index", "well", "math", "edit", "files"]
WHY = "Growth curves decide which phenotypes a strain has. A wrong well or a wrong signal changes that call."


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def curve(p, points=None):
    """A growth curve: {time: signal}, with times in quarter hours."""
    count = p.int(1, 6) if points is None else points
    times = sorted({p.int(0, 40) / 4 for _ in range(count)})
    return {t: float(p.int(0, 400)) / 2 for t in times}


def table(p, full=True):
    """{well name: curve} for a small plate."""
    rows = sorted(set(p.pick("ABCDEFGH") for _ in range(p.int(1, 4))))
    columns = sorted(set(p.int(1, 12) for _ in range(p.int(1, 4))))
    wells = {}
    for row in rows:
        for column in columns:
            if full or p.int(0, 4):
                wells[f"{row}{column:02d}"] = curve(p)
    if not wells:
        wells[f"{rows[0]}{columns[0]:02d}"] = curve(p)
    return wells


def build(wells, name="PM01"):
    return PlateRecord(name, [WellRecord(key, signals=dict(signals)) for key, signals in wells.items()])


def at(signals, time):
    """The signal of a curve at a time, by linear interpolation; NaN outside the measured range."""
    times = sorted(signals)
    if time < times[0] or time > times[-1]:
        return math.nan
    for a, b in zip(times, times[1:]):
        if a <= time <= b:
            return signals[a] + (signals[b] - signals[a]) * (time - a) / (b - a)
    return signals[times[0]]


def same(a, b):
    return len(a) == len(b) and all((math.isnan(x) and math.isnan(y)) or abs(x - y) <= 1e-9 * max(1, abs(y)) for x, y in zip(a, b))


def names(plate):
    return sorted(well.id for well in plate)


def mode_index(p):
    full = p.int(0, 3) != 0
    wells = table(p, full)
    plate = build(wells)
    rows = sorted({k[0] for k in wells})
    columns = sorted({k[1:] for k in wells})
    harness.note("plate", dict(wells=sorted(wells), full=full))

    def number(size):
        return p.int(-size - 1, size)

    def part(size):
        return slice(p.pick([None, 0, 1, 2, -1]), p.pick([None, 1, 2, 3, -1]), p.pick([None, 1, 2, -1]))

    kind = p.pick(["name", "row", "rows", "cell", "row part", "column part", "block", "get_row", "get_column", "three", "basics"])
    harness.feature("index", kind)
    if kind == "name":
        key = p.pick(sorted(wells) + ["Z99", "A1"])
        harness.note("index", key)
        with harness.rejects(KeyError) as r:
            well = plate[key]
        check(r.ok == (key in wells), "A plate finds a well that it does not have, or misses one that it has", "index: by name", key in wells, r.ok)
        if r.ok:
            check(well.id == key and dict(well.get_raw()) == wells[key] if isinstance(well.get_raw(), dict) else well.id == key, "A plate returns another well than the named one",
                  "index: named well", key, well.id)
        check((key in plate) == (key in wells), "The in operator of a plate disagrees with its wells", "index: in", key in wells, key in plate)
        return
    if kind == "row":
        i = number(len(rows))
        harness.note("index", i)
        with harness.rejects(IndexError) as r:
            got = plate[i]
        valid = -len(rows) <= i < len(rows)
        check(r.ok == valid, "A plate accepts a row number that it does not have, or refuses one that it has", "index: row number range", valid, r.ok)
        if r.ok:
            want = sorted(k for k in wells if k[0] == rows[i])
            check(names(got) == want, "A row of a plate holds other wells than the row has", "index: row", want, names(got))
        return
    if kind == "rows":
        s = part(len(rows))
        harness.note("index", str(s))
        with harness.rejects(strict=True) as r:
            got = plate[s]
        if r.ok:
            want = sorted(k for k in wells if k[0] in rows[s])
            check(names(got) == want, "A slice of rows holds other wells than the rows have", "index: slice of rows", want, names(got))
        return
    if kind == "cell":
        i, j = number(len(rows)), number(len(columns))
        harness.note("index", (i, j))
        valid = -len(rows) <= i < len(rows) and -len(columns) <= j < len(columns)
        key = rows[i] + columns[j] if valid else None
        with harness.rejects(IndexError, KeyError) as r:
            got = plate[i, j]
        check(r.ok == (valid and key in wells), "A plate returns a well for a row and column that it does not have, or refuses one that it has", "index: row and column range",
              valid and key in wells, r.ok)
        if r.ok:
            check(got.id == key, "A plate returns another well than the one at the row and column", "index: row and column", key, got.id)
        return
    if kind in ("row part", "column part", "block"):
        i = number(len(rows)) if kind == "row part" else part(len(rows))
        j = number(len(columns)) if kind == "column part" else part(len(columns))
        harness.note("index", (str(i), str(j)))
        with harness.rejects(IndexError) as r:
            got = plate[i, j]
        valid = (not isinstance(i, int) or -len(rows) <= i < len(rows)) and (not isinstance(j, int) or -len(columns) <= j < len(columns))
        check(r.ok == valid, "A plate accepts a row or column number that it does not have, or refuses one that it has", "index: part range", valid, r.ok)
        if r.ok:
            keep_rows = [rows[i]] if isinstance(i, int) else rows[i]
            keep_columns = [columns[j]] if isinstance(j, int) else columns[j]
            want = sorted(k for k in wells if k[0] in keep_rows and k[1:] in keep_columns)
            check(names(got) == want, "A part of a plate holds other wells than the rows and columns have", f"index: {kind}", want, names(got))
        return
    if kind == "get_row":
        row = p.pick(rows + ["Z"])
        got = [w.id for w in plate.get_row(row)]
        want = sorted(k for k in wells if k[0] == row)
        check(got == want, "get_row returns other wells than the row has", "index: get_row", want, got)
        with harness.rejects(ValueError) as r:
            list(plate.get_row("AB"))
        check(not r.ok, "get_row accepts a row name of two letters", "index: get_row refusal", "ValueError", "wells")
        return
    if kind == "get_column":
        column = p.pick([int(c) for c in columns] + [99])
        text = p.bool()
        got = [w.id for w in plate.get_column(str(column) if text else column)]
        want = sorted(k for k in wells if int(k[1:]) == column)
        check(got == want, "get_column returns other wells than the column has", "index: get_column", want, got)
        with harness.rejects(ValueError) as r:
            list(plate.get_column("x"))
        check(not r.ok, "get_column accepts a column that is not a number", "index: get_column refusal", "ValueError", "wells")
        return
    if kind == "three":
        with harness.rejects(TypeError) as r:
            plate[0, 0, 0]
        check(not r.ok, "A plate accepts an index of three parts", "index: three parts are refused", "TypeError", "a result")
        return
    check(len(plate) == len(wells) and names(plate) == sorted(wells), "A plate reports another number of wells than it holds", "index: len and iteration", len(wells), len(plate))
    check(plate == build(wells) and not (plate == "PM01"), "Two plates with the same wells are not equal", "index: equality", True, False)
    text = str(plate)
    check(f"Well: {len(wells)}" in text and "PM01" in text, "The text of a plate lacks its name or its size", "index: text", len(wells), text[:120])


def mode_well(p):
    signals = curve(p)
    well = WellRecord("A01", signals=dict(signals))
    times = sorted(signals)
    harness.note("curve", signals)
    kind = p.pick(["point", "point", "slice", "set", "basics", "list"])
    harness.feature("well", kind)
    if kind == "point":
        time = p.pick(times + [p.int(-4, 48) / 4, p.int(0, 80) / 8])
        harness.note("time", time)
        with harness.rejects(strict=True) as r:
            got = well[time]
        if r.ok:
            want = at(signals, time)
            check(same([float(got)], [want]), "The signal of a well at a time differs from the linear interpolation of its curve", "well: signal at a time", want, float(got))
        return
    if kind == "slice":
        start, stop, step = p.pick([None, 0, 1, 2.5]), p.pick([None, 3, 6, 10.5]), p.pick([None, 1, 2, 0.5])
        harness.note("slice", (start, stop, step))
        with harness.rejects(strict=True) as r:
            got = well[start:stop:step]
        if r.ok:
            first = 0 if start is None else start
            last = max(times) if stop is None else stop
            wanted_times = []
            t = first
            while t < last:
                wanted_times.append(t)
                t += 1 if step is None else step
            want = [at(signals, t) for t in wanted_times]
            check(same([float(v) for v in got], want), "A slice of a well differs from the interpolated signals at the times of the slice", "well: slice of times", want,
                  [float(v) for v in got])
        return
    if kind == "list":
        with harness.rejects(ValueError) as r:
            well[[times[0]]]
        check(not r.ok, "A well accepts a list of times as an index", "well: a list of times is refused", "ValueError", "a result")
        return
    if kind == "set":
        time, value = p.int(0, 48) / 4, p.int(0, 300) / 2
        well[time] = value
        signals[time] = value
        check(dict(well.get_raw()) if isinstance(well.get_raw(), dict) else list(well.get_raw()) == sorted(signals.items()), "A well loses a value that was set", "well: set a value",
              sorted(signals.items()), well.get_raw())
        check(well[time] == value and len(well) == len(signals), "A well returns another value than the one that was set", "well: read a set value", value, float(well[time]))
        with harness.rejects(ValueError) as r:
            well["soon"] = 1.0
        check(not r.ok, "A well accepts a time that is not a number", "well: time must be a number", "ValueError", "accepted")
        with harness.rejects(ValueError) as r:
            well[1.0] = "high"
        check(not r.ok, "A well accepts a signal that is not a number", "well: signal must be a number", "ValueError", "accepted")
        return
    check(len(well) == len(signals) and well.get_times() == times and well.get_signals() == [signals[t] for t in times], "A well reports other times or signals than it holds",
          "well: times and signals", times, well.get_times())
    check(list(well) == [(t, signals[t]) for t in times] == list(well.get_raw()), "Iteration over a well does not give its time points in order", "well: iteration",
          [(t, signals[t]) for t in times], list(well))
    other = WellRecord("A01", signals=dict(signals))
    check(well == other and not (well == 5), "Two wells with the same curve are not equal", "well: equality", True, False)
    changed = dict(signals)
    changed[times[0]] += 1
    check(not (well == WellRecord("A01", signals=changed)), "Two wells with different curves are equal", "well: inequality", False, True)
    text = str(well)
    low, high = min(signals.values()), max(signals.values())
    low_time, high_time = min(t for t in times if signals[t] == low), min(t for t in times if signals[t] == high)
    want = [f"Minimum signal {low:.2f} at time {low_time:.2f}", f"Maximum signal {high:.2f} at time {high_time:.2f}"]
    check("A01" in text and f"Time points: {len(times)}" in text, "The text of a well lacks its name or its number of time points", "well: text", "A01", text[:120])
    check(all(line in text for line in want), "The text of a well reports another minimum or maximum signal than its curve has", "well: minimum and maximum in the text", want,
          text.splitlines()[2:], "The summary of a well is what a person reads first. A wrong extreme misleads them.")


def combined(a, b, sign):
    return {t: at(a, t) + sign * at(b, t) for t in sorted(set(a) | set(b))}


def same_curve(well, want):
    raw = list(well)
    return [t for t, _ in raw] == sorted(want) and same([v for _, v in raw], [want[t] for t in sorted(want)])


def mode_math(p):
    kind = p.pick(["wells", "plates", "control", "refusals"])
    harness.feature("math", kind)
    if kind == "wells":
        a, b = curve(p), curve(p)
        harness.note("curves", dict(a=a, b=b))
        first, second = WellRecord("A01", signals=dict(a)), WellRecord("B02", signals=dict(b))
        with harness.rejects(strict=True) as r:
            total, difference = first + second, first - second
        if r.ok:
            check(same_curve(total, combined(a, b, 1)), "The sum of two wells differs from the sum of their interpolated curves", "math: sum of wells", combined(a, b, 1), list(total))
            check(same_curve(difference, combined(a, b, -1)), "The difference of two wells differs from the difference of their interpolated curves", "math: difference of wells",
                  combined(a, b, -1), list(difference))
            check(total.id == "A01" and dict(first) == a and dict(second) == b, "Adding two wells changes one of them, or the name of the result", "math: operands stay", "A01", total.id)
        return
    wells = table(p)
    other = {k: curve(p) for k in wells}
    plate, second = build(wells), build(other, "PM02")
    harness.note("plates", dict(first=wells, second=other))
    if kind == "plates":
        with harness.rejects(strict=True) as r:
            total, difference = plate + second, plate - second
        if r.ok:
            ok = names(total) == sorted(wells) and all(same_curve(total[k], combined(wells[k], other[k], 1)) for k in wells)
            check(ok, "The sum of two plates differs from the sums of their wells", "math: sum of plates", None, None)
            ok = names(difference) == sorted(wells) and all(same_curve(difference[k], combined(wells[k], other[k], -1)) for k in wells)
            check(ok, "The difference of two plates differs from the differences of their wells", "math: difference of plates", None, None)
            check(total.id == "PM01", "The sum of two plates does not keep the name of the first plate", "math: name of the sum", "PM01", total.id)
        return
    if kind == "control":
        control = p.pick(sorted(wells))
        chosen = p.pick([None, None, sorted(wells)[:1], [k for k in sorted(wells) if p.bool()]])
        harness.note("subtract_control", dict(control=control, wells=chosen))
        with harness.rejects(strict=True) as r:
            got = plate.subtract_control(control, chosen)
        if r.ok:
            ok = names(got) == sorted(wells)
            for k in wells:
                want = combined(wells[k], wells[control], -1) if chosen is None or k in chosen else wells[k]
                ok = ok and same_curve(got[k], want)
            check(ok, "subtract_control gives other curves than the wells minus the control well", "math: subtract_control", None, None)
            check(all(dict(plate[k]) == wells[k] for k in wells), "subtract_control changes the plate itself", "math: subtract_control keeps the plate", None, None)
        return
    case = p.pick(["plate plus number", "well plus number", "other wells", "no control", "missing wells"])
    harness.note("refusal", case)
    with harness.rejects(TypeError, ValueError) as r:
        if case == "plate plus number":
            plate + 1
        elif case == "well plus number":
            plate[sorted(wells)[0]] - 1
        elif case == "other wells":
            plate + build({"H12": curve(p), "G11": curve(p)}) if p.bool() else plate - build({"H12": curve(p), "G11": curve(p)})
        elif case == "no control":
            plate.subtract_control("Z99")
        else:
            plate.subtract_control(sorted(wells)[0], ["Z99"])
    refused = not r.ok or (case == "other wells" and set(wells) == {"H12", "G11"})
    check(refused, f"A plate accepts an operation that its documentation rules out ({case})", "math: refusals", "TypeError or ValueError", "a result")


def mode_edit(p):
    wells = table(p, full=p.bool())
    plate = build(wells)
    steps = []
    for _ in range(p.int(1, 6)):
        action = p.pick(["add", "add", "replace", "remove", "wrong key", "wrong name", "not a well"])
        key = f"{p.pick('ABCDEFGH')}{p.int(1, 12):02d}"
        steps.append((action, key))
        if action == "add":
            signals = curve(p)
            plate[key] = WellRecord(key, signals=dict(signals))
            wells[key] = signals
        elif action == "replace":
            key = sorted(wells)[p.int(0, len(wells) - 1)]
            signals = curve(p)
            plate[key] = WellRecord(key, signals=dict(signals))
            wells[key] = signals
        elif action == "remove":
            if len(wells) > 1:
                key = sorted(wells)[p.int(0, len(wells) - 1)]
                del plate[key]
                del wells[key]
        elif action == "wrong key":
            with harness.rejects(ValueError) as r:
                plate[5] = WellRecord("A01")
            check(not r.ok, "A plate accepts a well under a key that is not text", "edit: key must be text", "ValueError", "accepted")
            with harness.rejects(ValueError, KeyError) as r:
                del plate[5]
            check(not r.ok, "A plate removes a well under a key that is not text", "edit: removal key must be text", "ValueError", "accepted")
        elif action == "wrong name":
            other = "A01" if key != "A01" else "A02"
            with harness.rejects(ValueError) as r:
                plate[key] = WellRecord(other)
            check(not r.ok, "A plate accepts a well under a key that differs from the name of the well", "edit: key equals the well name", "ValueError", "accepted")
        else:
            with harness.rejects(ValueError, TypeError) as r:
                plate[key] = {"1.0": 2.0}
            check(not r.ok, "A plate accepts a value that is not a well", "edit: only wells", "an error", "accepted")
    harness.note("steps", steps)
    check(names(plate) == sorted(wells) and len(plate) == len(wells), "A plate holds other wells than the ones that were added and not removed", "edit: wells after edits", sorted(wells),
          names(plate))
    rows = sorted({k[0] for k in wells})
    columns = sorted({k[1:] for k in wells})
    got_rows = [names(plate[i]) for i in range(len(rows))]
    want_rows = [sorted(k for k in wells if k[0] == row) for row in rows]
    check(got_rows == want_rows, "The rows of a plate are stale after wells were added or removed", "edit: rows after edits", want_rows, got_rows)
    got_columns = [names(plate[:, j]) for j in range(len(columns))]
    want_columns = [sorted(k for k in wells if k[1:] == column) for column in columns]
    check(got_columns == want_columns, "The columns of a plate are stale after wells were added or removed", "edit: columns after edits", want_columns, got_columns)
    with harness.rejects(IndexError) as r:
        plate[len(rows)]
    check(not r.ok, "A plate has more rows than its wells have", "edit: no extra row", "IndexError", "a row")
    check(all(dict(plate[k]) == wells[k] for k in wells), "A well of a plate holds another curve than the one that was stored", "edit: curves after edits", None, None)


def mode_files(p):
    wells = table(p, full=p.bool())
    plate = build(wells, p.pick(["PM01", "PM20", "plate 3"]))
    plate.qualifiers["csv_data"] = {"Plate Type": plate.id, "Strain Name": "strain-1"} if p.bool() else {}
    harness.note("plate", dict(name=plate.id, wells=wells))
    handle = io.StringIO()
    with harness.rejects(strict=True) as r:
        phenotype.write([plate], handle, "pm-json")
        back = list(phenotype.parse(io.StringIO(handle.getvalue()), "pm-json"))
    if not r.ok:
        return
    harness.attach("plate.json", handle.getvalue())
    check(len(back) == 1 and names(back[0]) == sorted(wells), "A plate has other wells after it is written as JSON and read again", "files: wells survive JSON", sorted(wells),
          names(back[0]) if back else None)
    longest = max(len(c) for c in wells.values())
    regular = all(sorted(c) == sorted(next(iter(wells.values()))) for c in wells.values())
    if regular:
        ok = all(same_curve(back[0][k], wells[k]) for k in wells)
        check(ok, "A plate has other signals after it is written as JSON and read again", "files: signals survive JSON", wells, {k: list(back[0][k]) for k in wells})
    harness.feature("files", f"regular={regular} points={longest}")


def csv_plates(p):
    """A CSV export with one to three plates, in the layout of the files in Biopython's own tests."""
    lines, want = [], []
    for number in range(p.int(1, 3)):
        plate = p.int(1, 20)
        times = [i / 4 for i in range(p.int(1, 5))]
        rows, columns = "ABCDEFGH"[:p.int(1, 3)], range(1, p.int(1, 4) + 1)
        wells = {f"{row}{column:02d}": {t: float(p.int(0, 400)) for t in times} for row in rows for column in columns}
        fields = {"Data File": f"run_{number + 1}.oka", "Set up Time": f"Oct {number + 1:02d} 2007 3:12 PM", "Position": f"{p.int(1, 25)}-A", "Plate Type": f"PM {plate}-",
                  "Strain Type": "NOT APPLICABLE", "Sample Number": f"sample {number + 1}", "Strain Name": f"strain {number + 1}", "Strain Number": str(p.int(1, 99)), "Other": ""}
        lines += [f"{name},{value}" for name, value in fields.items()] + [","]
        lines.append(",".join(["Hour"] + [f"  {well}" for well in wells]))
        lines += [",".join([f"{t:g}"] + [f"{signals[t]:g}" for signals in wells.values()]) for t in times] + [","]
        want.append((f"PM{plate:02d}", fields, wells))
    text = "\n".join(lines) + "\n"
    harness.attach("plates.csv", text)
    harness.note("CSV file", text)
    harness.code(f"text = {text!r}", "plates = list(phenotype.parse(io.StringIO(text), 'pm-csv'))", "samples = [plate.qualifiers['csv_data']['Strain Name'] for plate in plates]",
                 "print(samples)", imports=["import io", "from Bio import phenotype"])
    plates = list(phenotype.parse(io.StringIO(text), "pm-csv"))
    harness.feature("csv plates", len(want))
    check([plate.id for plate in plates] == [name for name, _, _ in want], "The plates of a CSV file have other names than the file gives", "csv: plate names",
          [name for name, _, _ in want], [plate.id for plate in plates])
    for plate, (name, _, wells) in zip(plates, want):
        got = {well.id: dict(well) for well in plate}
        check(got == wells, "A plate that is read from a CSV file has other signals than the file holds", "csv: signals", wells, got)
    kept = [{k: v for k, v in plate.qualifiers["csv_data"].items() if k not in ("Data File", "Set up Time")} for plate in plates]
    expected = [{k: v for k, v in fields.items() if k not in ("Data File", "Set up Time")} for _, fields, _ in want]
    strains, got = [fields["Strain Name"] for fields in expected], [fields.get("Strain Name") for fields in kept]
    check(got == strains, "Every plate of a CSV file gets the sample data of the last plate", "csv: sample of each plate", strains, got,
          why="The strain name links a growth curve to a sample. With the wrong name, the curves of one strain are read as those of another.")
    check(kept == expected, "A plate that is read from a CSV file has other sample data than the file holds", "csv: sample data", expected, kept)
    harness.code("fields = plates[-1].qualifiers['csv_data']", "missing = [name for name in ('Data File', 'Set up Time') if name not in fields]", "print(missing)")
    missing = [name for name in ("Data File", "Set up Time") if name not in plates[-1].qualifiers["csv_data"]]
    check(not missing, "A plate that is read from a CSV file loses the data file name and the set up time", "csv: lost fields", [], missing,
          why="The data file name says which measurement a plate comes from.")


RUN = {"index": mode_index, "well": mode_well, "math": mode_math, "edit": mode_edit, "files": mode_files}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    RUN[mode](p)
    if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        csv_plates(p)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes(40)] + [bytes((29 * j + 31 * k + j * k) % 256 for j in range(60 + 20 * (k % 4))) for k in range(14)]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
