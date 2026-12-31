#!/usr/bin/env python3
"""Fuzz the readers of treatment records: Elekta log files (TRF), the iCOM stream of the machine, and Monaco plan files.

Each input is a delivery written in the layout of one of these files, as in PyMedPhys's own tests. Checks:

1. Every column of a log file holds the recorded number on its scale, whatever columns the file has.
2. A delivery read from the file has the monitor units (MU), angles and openings that were written.
3. The fields of the iCOM stream are read in full, whatever the length of their text.
"""

import io
import tempfile
from pathlib import Path

import numpy as np
from pmpgen import equal, exact, rng, source

from biofuzz import harness

with harness.instrumented_imports("pymedphys"):
    import pymedphys
    import pymedphys.trf
    from pymedphys._icom import extract
    from pymedphys._trf.decode.constants import CONFIG

IMPORTS = ["import io", "import numpy as np", "import pymedphys", "import pymedphys.trf"]
WHY = "These files record what the machine did. A value that is read wrongly hides or invents an error in the treatment."
NAMES = CONFIG["item_part_names"]
CODES = {name: tuple(int(x) for x in code.split("_")) for code, name in NAMES.items()}
STATES = {int(k): v for k, v in CONFIG["linac_state_codes"].items()}
WEDGES = {int(k): v for k, v in CONFIG["wedge_codes"].items()}


def trf_file(parts, rows, version, date="20/09/24 06:29:58 Z", zone="+02:00", field="1-1/AP G0", machine="2619", units=100.0):
    """A TRF file: a header, then one row of numbers per 40 ms"""
    out = b"".join(bytes([len(text)]) + text.encode() for text in (date, zone, field, machine))
    out += np.array([units]).tobytes() + np.array([version, len(parts)], dtype=np.int32).tobytes() + np.array(parts, dtype=np.int16).tobytes()
    for k, row in enumerate(rows):
        out += np.array([k], dtype=np.int64).tobytes() if version > 1 else b""
        out += np.array(row, dtype=np.int32 if version == 4 else np.int16).tobytes()
    return out


FIRST = ["Control point/Actual Value (None)", "Linac State/Actual Value (None)", "Actual Dose Rate/Actual Value (Mu/min)", "Step Dose/Actual Value (Mu)",
         "Dose/Raw value (1/64th Mu)", "Wedge Position/Actual Value (None)"]
ANGLES = ["Step Gantry/Scaled Actual (deg)", "Step Collimator/Scaled Actual (deg)", "Table Isocentric/Scaled Actual (deg)"]
JAWS = ["X1 Diaphragm/Scaled Actual (mm)", "X2 Diaphragm/Scaled Actual (mm)"]
LEAVES = {bank: [f"{bank} Leaf {i}/Scaled Actual (mm)" for i in range(1, 81)] for bank in ("Y1", "Y2")}
ERRORS = [f"{bank} Leaf {i}/Positional Error (mm)" for bank in ("Y1", "Y2") for i in range(1, 81)]


def recorded(p, gen):
    version = p.int(1, 4)
    names = FIRST + ANGLES + JAWS + LEAVES["Y2"] + LEAVES["Y1"]
    if p.bool():
        names = names + [n for n in ERRORS if n in CODES]
    n = p.int(1, 8)
    units = np.cumsum(np.concatenate([[0], gen.integers(0, 60, n - 1)])) if n > 1 else np.array([0])
    if n > 3 and p.bool():  # a second field: the counter of the machine starts again
        k = p.int(1, n - 1)
        units[k:] -= units[k]
    values = {name: gen.integers(-300, 300, n) for name in names}
    values.update({
        FIRST[0]: np.arange(n), FIRST[1]: gen.choice(list(STATES), n), FIRST[2]: gen.integers(0, 600, n), FIRST[3]: units,
        FIRST[4]: gen.integers(0, 2**16 if version != 4 else 2**15, n), FIRST[5]: gen.choice(list(WEDGES), n),
        ANGLES[0]: gen.integers(-1800, 1800, n), ANGLES[1]: gen.integers(-1800, 1800, n), ANGLES[2]: gen.integers(0, 360, n),
    })
    if version == 4:
        names = names + ["Mlc Status/Actual Value (None)"]
        values[names[-1]] = np.ones(n, int)
    raw = np.array([values[name] for name in names]).T
    stored = np.where(raw >= 2**15, raw - 2**16, raw) if version != 4 else raw  # the raw dose is unsigned
    parts = [CODES[name] for name in names]
    machine, field = p.pick(["2619", "100", "4299"]), p.pick(["1-1/AP G0", "2-3/LAT", "QA"])
    data = trf_file(parts, stored.tolist(), version, machine=machine, field=field)
    harness.code(source(trf_file), f"data = trf_file({parts}, {stored.tolist()}, {version}, machine={machine!r}, field={field!r})", "header, table = pymedphys.trf.read(io.BytesIO(data))", "print(table.to_dict('list'))", imports=IMPORTS)
    header, table = pymedphys.trf.read(io.BytesIO(data))
    head = header.iloc[0]
    exact((head["machine"], head["field_label"], head["field_name"]), (machine, *(field.split("/") if "/" in field else ("", field))), "the header of a log file is read wrongly", "TRF: header", WHY)
    exact(len(table), n, "a log file is read with another number of rows", "TRF: rows", WHY)
    for i, name in enumerate(names):
        got = table[name].to_numpy()
        if name == FIRST[1]:
            exact(got.tolist(), [STATES[int(v)] for v in raw[:, i]], "a state of the machine is read wrongly", "TRF: codes", WHY)
        elif name == FIRST[5]:
            exact(got.tolist(), [WEDGES[int(v)] for v in raw[:, i]], "a wedge position is read wrongly", "TRF: codes", WHY)
        else:
            whole = name in (FIRST[0], FIRST[2], FIRST[4], ANGLES[2], "Mlc Status/Actual Value (None)")
            want = raw[:, i] / (1 if whole else 10) * (-1 if name in LEAVES["Y2"] else 1)
            equal(got.astype(float), want, f"the column '{name.split('/')[0].rstrip('0123456789 ')}' of a log file is read wrongly", "TRF: columns", WHY)
    harness.code("print(pymedphys.Delivery.from_trf(io.BytesIO(data)))")
    got = pymedphys.Delivery.from_trf(io.BytesIO(data))
    steps = np.diff(units, prepend=units[0])
    equal(got.monitor_units, np.cumsum(np.clip(steps, 0, None)) / 10, "the MU of a log file are read wrongly", "Delivery.from_trf", WHY)
    equal(got.gantry, values[ANGLES[0]] / 10, "the gantry angle of a log file is read wrongly", "Delivery.from_trf", WHY)
    equal(got.collimator, values[ANGLES[1]] / 10, "the collimator angle of a log file is read wrongly", "Delivery.from_trf", WHY)
    equal(np.array(got.mlc)[:, :, 0], np.array([values[x] for x in LEAVES["Y1"]]).T / 10, "the leaves of a log file are read wrongly", "Delivery.from_trf", WHY)
    equal(np.array(got.mlc)[:, :, 1], -np.array([values[x] for x in LEAVES["Y2"]]).T / 10, "the leaves of a log file are read wrongly", "Delivery.from_trf", WHY)
    equal(got.jaw, np.array([values[x] for x in JAWS]).T / 10, "the jaws of a log file are read wrongly", "Delivery.from_trf", WHY)


def icom_message(units, gantry, collimator, leaves, jaws, patient="", name="", site=""):
    """One message of the iCOM stream: a date, then fields of a key, the length of the value, and the value"""
    def field(key, value):
        value = value.encode()
        return key + len(value).to_bytes(4, "little") + value + b"\n"

    out = b"\x00" * 8 + b"2026-12-3112:00:00" + b"\n"
    if patient:
        out += field(b"0 \x00LO\x00P", patient) + field(b"0\x10\x00PN\x00P", name) + field(b"0\x01\x10LO\x00P", site)
    out += field(b"02\x00DS\x00R", str(units)) + field(b"0\x1e\x01DS\x00R", str(gantry)) + field(b"0 \x01DS\x00R", str(collimator))
    for label, values in (("MLCX", leaves), ("ASYMY", jaws)):
        out += field(b"0\xb8\x00DS\x00R", label) + b"".join(field(b"0\x1c\x01DS\x00R", str(v)) for v in values)
    return out


def stream(p, gen):
    n = p.int(2, 5)
    units = np.round(np.concatenate([[0], np.cumsum(gen.uniform(0.2, 30, n - 1))]), 2)
    gantry, collimator = np.round(gen.uniform(-180, 180, n), 1), np.round(gen.uniform(-180, 180, n), 1)
    leaves = np.round(gen.uniform(-10, 10, (n, 80, 2)), p.pick([1, 2, 3]))  # cm
    jaws = np.round(gen.uniform(-10, 10, (n, 2)), p.pick([1, 2, 3]))
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -"
    patient, name, site = ("A" + "".join(gen.choice(list(letters), p.int(1, 20))) for _ in range(3))
    with_patient = p.bool()
    messages = [(float(units[k]), float(gantry[k]), float(collimator[k]), leaves[k].ravel().tolist(), jaws[k].tolist()) for k in range(n)]
    harness.code(source(icom_message), f"messages = {messages}", f"data = b''.join(icom_message(*m{f', {patient!r}, {name!r}, {site!r}' if with_patient else ''}) for m in messages)", imports=IMPORTS)
    data = b"".join(icom_message(*m, *((patient, name, site) if with_patient else ())) for m in messages)
    if with_patient:
        harness.code("from pymedphys._icom import extract", "print([extract.extract(data, label)[1] for label in ('Patient ID', 'Patient Name', 'Rx Site')])")
        exact([extract.extract(data, label)[1] for label in ("Patient ID", "Patient Name", "Rx Site")], [patient, name, site], "a field of the iCOM stream is read wrongly", "iCOM: fields", WHY)
    harness.code("print(pymedphys.Delivery.from_icom(data))")
    got = pymedphys.Delivery.from_icom(data)
    equal(got.monitor_units, units, "the MU of the iCOM stream are read wrongly", "Delivery.from_icom", WHY, atol=1e-6)
    equal(got.gantry, gantry, "the gantry angle of the iCOM stream is read wrongly", "Delivery.from_icom", WHY)
    equal(got.collimator, collimator, "the collimator angle of the iCOM stream is read wrongly", "Delivery.from_icom", WHY)
    # Centimetres to millimetres, the leaf pairs from the other side, and the second bank first (upstream's convention).
    want = np.stack([leaves[:, ::-1, 1] * 10, -leaves[:, ::-1, 0] * 10], axis=2)
    equal(got.mlc, want, "the leaves of the iCOM stream are read wrongly", "Delivery.from_icom", WHY, atol=1e-6)
    equal(got.jaw, jaws[:, ::-1] * 10, "the jaws of the iCOM stream are read wrongly", "Delivery.from_icom", WHY, atol=1e-6)


def tel_record(leaves, kind, gantry, collimator, units, gap, centre):
    """One control point of a Monaco tel.1 file"""
    rows = "\n".join(",".join(f"{v:.2f}" for v in leaves[i:i + 10]) for i in range(0, 160, 10))
    return "\n".join([rows, "\n".join([",".join(["2"] * 6)] * 13), kind, f"0.0,{gantry:.1f}", f"{collimator:.1f}", "0.0,0.0,0.0,0.0",
                      f"{units},0.0,0.0,0.0", f"0.0,{gap:.2f},0.0,{centre:.2f}"])


def monaco(p, gen):
    records, want, total = [], [], 0.0
    for _ in range(p.int(1, 3)):
        static = p.bool()
        gantry, collimator = float(gen.integers(0, 36) * 10), float(gen.choice([0, 10, 90, 180, 350]))
        for k in range(1 if static else p.int(2, 4)):
            units = 0.0 if not static and k == 0 else float(np.round(gen.uniform(1, 50), 2))
            leaves = np.round(gen.uniform(-100, 100, 160), 2)
            gap, centre = np.round(gen.uniform(10, 200), 1), np.round(gen.uniform(-50, 50), 1)
            records.append((leaves.tolist(), "2,2" if static else "1,1", gantry, collimator, units, float(gap), float(centre)))
            pairs = leaves.reshape(80, 2)[::-1]
            opening = np.stack([pairs[:, 1], -pairs[:, 0]], axis=1), np.array([centre + gap / 2, -(centre - gap / 2)])
            for mu in ([total, total + units] if static else [total + units]):
                want.append((mu, gantry, collimator, *opening))
            total += units
    harness.code(source(tel_record), "from pathlib import Path", f"records = {records}", "Path('tel.1').write_text('\\n'.join(tel_record(*r) for r in records))", "print(pymedphys.Delivery.from_monaco('tel.1'))", imports=IMPORTS)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "tel.1"
        path.write_text("\n".join(tel_record(*r) for r in records))
        got = pymedphys.Delivery.from_monaco(path)
    equal(got.monitor_units, [w[0] for w in want], "the MU of a Monaco file are read wrongly", "Delivery.from_monaco", WHY, atol=1e-6)
    equal(np.array(got.gantry) % 360, [w[1] for w in want], "the gantry angle of a Monaco file is read wrongly", "Delivery.from_monaco", WHY)
    equal(np.array(got.collimator) % 360, [w[2] for w in want], "the collimator angle of a Monaco file is read wrongly", "Delivery.from_monaco", WHY)
    equal(got.mlc, [w[3] for w in want], "the leaves of a Monaco file are read wrongly", "Delivery.from_monaco", WHY)
    equal(got.jaw, [w[4] for w in want], "the jaws of a Monaco file are read wrongly", "Delivery.from_monaco", WHY)


MODES = [recorded, stream, monaco]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    p.pick(MODES)(p, rng(p))


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=24))
