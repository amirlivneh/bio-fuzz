#!/usr/bin/env python3
"""Fuzz Biotite's interfaces to MolViewSpec, OpenMM and PyMOL: the other side must get the same molecule.

An interface hands a structure to another program. The checks read the result with the other
program's own functions, not with Biotite's way back, wherever one exists:

1. ``molview``: a MolViewSpec view is valid for the ``molviewspec`` package and for the JSON schema
   of Mol*; the embedded file holds the structure; each representation, label, tooltip and focus
   refers to exactly the atoms of its mask; each atom has the last color that was given for it;
   the compressed form holds the same content.
2. ``openmm``: the topology has the chains, residues, atoms and bonds of the structure, the system
   has the masses and the box, the way back gives the structure again, and positions of a
   simulation state come back in angstrom.
3. ``pymol``: an object in PyMOL holds the atoms, coordinates, bonds and models of the structure
   and comes back unchanged; an index, a slice or a mask selects exactly those atoms in PyMOL;
   commands on a selection change those atoms only; an object that was deleted or changed in PyMOL
   is reported.
4. ``shapes``: compiled graphics objects hold the given positions and colors, and wrong sizes are
   refused.
"""

import base64
import gc
import io
import json
import warnings

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.interface.molviewspec as mvs
    import biotite.interface.openmm as bopenmm
    import biotite.interface.pymol as bpymol
    import biotite.structure as struc
    import biotite.structure.info as info
    import biotite.structure.io.pdbx as pdbx

import jsonschema
import molviewspec.nodes as mvs_nodes
import openmm
import openmm.app
import openmm.unit as unit

btgen.use_ccd()
warnings.filterwarnings("ignore")
IMPORTS = btgen.IMPORTS + ["import biotite.structure.info as info", "import biotite.interface.molviewspec as mvs", "import biotite.interface.openmm as bopenmm",
                           "import biotite.interface.pymol as bpymol"]
WHY = ("The interfaces carry a structure into a viewer or a simulation. If an atom, a bond or a selection changes on the way, the picture or the "
       "simulation is of another molecule than the one that the user prepared, and nothing reports it.")
_schema = harness.upstream("tests", "interface", "data", "molviewspec.schema.json")
SCHEMA = jsonschema.Draft202012Validator(json.loads(_schema.read_text())) if _schema is not None else None


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    mode(p)


def random_mask(p, n: int):
    """(mask or None, source text)."""
    kind = p.pick(["none", "some", "some", "first", "empty", "all", "one"])
    if kind == "none":
        return None, "None"
    if kind == "some":
        mask = np.array([p.bool() for _ in range(n)])
    elif kind == "first":
        mask = np.arange(n) < max(1, n // 2)
    elif kind == "one":
        mask = np.arange(n) == p.int(0, n - 1)
    else:
        mask = np.full(n, kind == "all")
    return mask, f"np.array({mask.astype(int).tolist()!r}, dtype=bool)"


# --------------------------------------------------------------------------- MolViewSpec

COLORS = [("red", "red"), ("#A0b1C2", "#A0b1C2"), ("#abc", "#abc"), ((1.0, 0.5, 0.0), "#ff8000"), ((0, 0, 0), "#000000"), ("lightgray", "lightgray"), ("#11223344", None), ("Red 1", None),
          ((0.5, 2.0, 0.0), None), ("#12345", None), ("#102030ff", "#102030")]


def nodes_of(node, kind):
    found = [node] if node["kind"] == kind else []
    for child in node.get("children", []):
        found += nodes_of(child, kind)
    return found


def embedded(root):
    (download,) = nodes_of(root, "download")
    prefix = "data:application/octet-stream;base64,"
    assert download["params"]["url"].startswith(prefix)
    return pdbx.BinaryCIFFile.read(io.BytesIO(base64.b64decode(download["params"]["url"][len(prefix):])))


def selected(file, node, n: int) -> np.ndarray:
    """The atoms that a component node selects, as a mask."""
    mask = np.zeros(n, dtype=bool)
    if node["kind"] == "component":
        check(node["params"] == {"selector": "all"}, "A component without a mask does not select all atoms", "molview: selector", {"selector": "all"}, node["params"])
        mask[:] = True
    else:
        mask[file.block[node["params"]["category_name"]]["atom_index"].as_array(int)] = True
    return mask


def mode_molview(p):
    atoms, source = btgen.residues(p, lo=1, hi=3) if p.bool() else btgen.atoms(p, 1, 8, with_bonds=True)
    n = atoms.array_length()
    snapshots, code, plans = [], list(source), []
    count = p.pick([1, 1, 1, 2, 3])
    for s in range(count):
        title, description, duration = p.pick([None, "Title"]), p.pick([None, "Some\n*text*"]), p.pick([None, 0, 0.5])
        name = p.pick(["structure", "1L2Y", "TC5b (Å)"])
        snapshot = mvs.Snapshot(atoms, name, title, description, duration)
        code.append(f"s{s} = mvs.Snapshot(atoms, {name!r}, {title!r}, {description!r}, {duration!r})")
        plan = {"reps": [], "labels": [], "tooltips": [], "primitives": [], "focus": None, "title": title, "description": description, "duration": duration, "name": name}
        for _ in range(p.int(0, 3)):
            mask, mask_text = random_mask(p, n)
            cls = p.pick([mvs.Cartoon, mvs.Backbone, mvs.BallAndStick, mvs.Line, mvs.Spacefill, mvs.Surface, mvs.Putty, mvs.Carbohydrate])
            opacity, size = p.pick([1.0, 1.0, 0.5, 0, 1.5]), p.pick([1.0, 1.0, 2.5, 0])
            extra = {}
            if cls in (mvs.BallAndStick, mvs.Line, mvs.Spacefill, mvs.Surface) and p.bool():
                extra["ignore_hydrogens"] = True
            if cls is mvs.Cartoon and p.bool():
                extra["tubular_helices"] = True
            if cls is mvs.Surface and p.bool():
                extra["surface_type"] = "gaussian"
            if cls is mvs.Putty and p.bool():
                extra["size_theme"] = "uncertainty"
            colors, color_code, final, base, valid = [], [], [None] * n, None, 0 <= opacity <= 1 and size > 0
            for _ in range(p.int(0, 3)):
                value, normal = p.pick(COLORS[:6]) if p.int(0, 7) else p.pick(COLORS)
                cmask, cmask_text = random_mask(p, n)
                if mask is not None and cmask is not None and p.int(0, 3):
                    cmask = cmask & mask  # mostly inside of the representation
                    cmask_text = f"np.array({cmask.astype(int).tolist()!r}, dtype=bool)"
                color_code.append(f"mvs.Color({value!r}, {cmask_text})")
                if normal is None:
                    valid = False
                    harness.code(*code, f"mvs.Color({value!r})", imports=IMPORTS)
                    try:
                        mvs.Color(value, cmask)
                    except ValueError:
                        return
                    check(False, "mvs.Color accepts a color that is no name, no hexadecimal code and no RGB value from 0 to 1", "molview: color accepted", priority=harness.LOW)
                    return
                colors.append(mvs.Color(value, cmask))
                if cmask is None:
                    base, final = normal, [None] * n
                else:
                    final = [normal if c else f for c, f in zip(cmask, final)]
                    if mask is not None and (cmask & ~mask).any():
                        valid = False
            text = f"mvs.{cls.__name__}({mask_text}, [{', '.join(color_code)}], {opacity}, {size}{''.join(f', {k}={v!r}' for k, v in extra.items())})"
            code.append(f"s{s}.add_representation({text})")
            harness.code(*code, imports=IMPORTS)
            try:
                representation = cls(mask, colors, opacity, size, **extra)
                snapshot.add_representation(representation)
            except ValueError as e:
                check(not valid and harness.is_refusal(e), "A valid representation is refused", "molview: representation refused", "a representation", repr(e), harness.MID)
                return
            check(valid, "A representation is accepted with an opacity outside of 0 to 1, a size factor that is not positive, or a color for atoms outside of its mask",
                  "molview: representation accepted", priority=harness.LOW)
            plan["reps"].append((mask, cls, opacity, size, extra, base, final))
        for _ in range(p.int(0, 2)):
            mask, mask_text = random_mask(p, n)
            kind = p.pick(["label", "tooltip", "atoms"])
            text = p.pick(["text", '"Å" \\ <b>\n\u03b1', ""])
            if kind == "atoms":
                texts = [f"{text}{i}" for i in range(n if mask is None else int(mask.sum()))]
                wrong = p.int(0, 7) == 0
                if wrong:
                    texts = texts + ["one more"]
                code.append(f"s{s}.add_label(mvs.AtomLabels({texts!r}, {mask_text}))")
                harness.code(*code, imports=IMPORTS)
                try:
                    snapshot.add_label(mvs.AtomLabels(texts, mask))
                except ValueError as e:
                    check(wrong and harness.is_refusal(e), "Atom labels with one text per atom are refused", "molview: atom labels refused", "labels", repr(e), harness.MID)
                    return
                check(not wrong, "Atom labels are accepted with more texts than atoms", "molview: atom labels accepted", priority=harness.LOW)
                plan["labels"].append(("atoms", mask, texts))
            elif kind == "label":
                snapshot.add_label(mvs.Label(text, mask))
                code.append(f"s{s}.add_label(mvs.Label({text!r}, {mask_text}))")
                plan["labels"].append(("label", mask, text))
            else:
                snapshot.add_tooltip(mvs.Tooltip(text, mask))
                code.append(f"s{s}.add_tooltip(mvs.Tooltip({text!r}, {mask_text}))")
                plan["tooltips"].append((mask, text))
        for _ in range(p.int(0, 2)):
            primitive, text, params = random_primitive(p)
            if primitive is None:
                return
            snapshot.add_primitive(primitive)
            code.append(f"s{s}.add_primitive({text})")
            plan["primitives"].append(params)
        camera = p.pick([None, None, "camera", "focus", "focus mask"])
        if camera == "camera":
            snapshot.camera = mvs.Camera(target=[0, 0, 0], position=np.array([0, 0, 10]), up=(1, 0, 0))
            code.append(f"s{s}.camera = mvs.Camera(target=[0, 0, 0], position=np.array([0, 0, 10]), up=(1, 0, 0))")
            plan["camera"] = {"target": [0.0, 0.0, 0.0], "position": [0.0, 0.0, 10.0], "up": [1.0, 0.0, 0.0]}
        elif camera is not None:
            mask, mask_text = random_mask(p, n) if camera == "focus mask" else (None, "None")
            factor, extent = p.pick([1.0, 0.5, np.float32(2)]), p.pick([0.0, 3, np.int64(5)])
            snapshot.camera = mvs.Focus(mask, direction=[1, 0, 0], up=[0, 0, 1], radius_factor=factor, radius_extent=extent)
            code.append(f"s{s}.camera = mvs.Focus({mask_text}, direction=[1, 0, 0], up=[0, 0, 1], radius_factor={factor!r}, radius_extent={extent!r})")
            plan["focus"] = (mask, {"direction": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "radius_factor": float(factor), "radius_extent": float(extent)})
        canvas = p.pick([None, None, "black", (0.1, 0.2, 0.4)])
        if canvas is not None:
            snapshot.canvas = mvs.Canvas(canvas)
            code.append(f"s{s}.canvas = mvs.Canvas({canvas!r})")
        plan["canvas"] = None if canvas is None else "black" if canvas == "black" else "#1a3366"
        snapshots.append(snapshot)
        plans.append(plan)
    view_title, view_description = p.pick([None, "View"]), p.pick([None, "About"])
    compress = p.bool()
    code.append(f"view = mvs.MolView([{', '.join(f's{s}' for s in range(count))}], {view_title!r}, {view_description!r})")
    code.append(f"state = view.serialize(compress={compress})")
    harness.code(*code, imports=IMPORTS)
    harness.feature("molview", count, compress, sum(len(pl["reps"]) for pl in plans))
    view = mvs.MolView(snapshots if count > 1 or p.bool() else snapshots[0], view_title, view_description)
    state = view.serialize(compress=compress)
    other = view.serialize(compress=not compress)
    text = json.dumps(state)
    state = json.loads(text)
    try:
        if count == 1:
            mvs_nodes.validate_state_tree(text)
        else:  # the package still asks for the older name of the duration, which Mol* marks as deprecated
            older = json.loads(text)
            for entry in older["snapshots"]:
                entry["metadata"].setdefault("linger_duration_ms", entry["metadata"].pop("duration_ms", 1000))
            mvs_nodes.States.model_validate(older)
    except Exception as e:  # noqa: BLE001 - whatever the validator of the other package raises
        check(False, "The molviewspec package does not accept the serialized view", "molview: molviewspec package", "a valid state", repr(e)[:600])
    if SCHEMA is not None:
        errors = [e.message[:300] for e in SCHEMA.iter_errors(state)][:3]
        check(not errors, "The serialized view does not follow the JSON schema of MolViewSpec", "molview: schema", [], errors)
    check(state["kind"] == ("single" if count == 1 else "multiple"), "A view is not 'single' for one snapshot and 'multiple' for several", "molview: kind", priority=harness.MID)
    meta = state["metadata"]
    if count == 1:
        want_meta = (view_title if view_title is not None else plans[0]["title"], view_description if view_description is not None else plans[0]["description"])
        roots, other_roots = [state["root"]], [json.loads(json.dumps(other))["root"]]
    else:
        want_meta = (view_title, view_description)
        roots, other_roots = [s["root"] for s in state["snapshots"]], [s["root"] for s in json.loads(json.dumps(other))["snapshots"]]
        for i, (entry, plan) in enumerate(zip(state["snapshots"], plans)):
            m = entry["metadata"]
            want = (plan["title"], plan["description"], None if plan["duration"] is None else plan["duration"] * 1000, f"snapshot_{i + 1}")
            got = (m.get("title"), m.get("description"), m.get("duration_ms"), m.get("key"))
            check(got == want, "A snapshot of a view does not carry its own title, description, duration and key", "molview: snapshot metadata", want, got, harness.MID)
    check((meta.get("title"), meta.get("description")) == want_meta, "A view does not carry its title and description (those of its only snapshot if it has none)", "molview: metadata",
          want_meta, (meta.get("title"), meta.get("description")), harness.MID)
    for root, other_root, plan in zip(roots, other_roots, plans):
        file = embedded(root)
        back = pdbx.get_structure(file, model=1, data_block=plan["name"])
        diff = btgen.differences(atoms, back, atol=1e-3, skip=("res_id",) if (atoms.res_id == -1).any() else ())  # -1 is reported by the struct_files target
        check(not diff, "The structure that is embedded in a MolViewSpec view is not the given structure", "molview: embedded structure", [], diff)
        (structure,) = nodes_of(root, "structure")
        children = list(structure["children"])
        for mask, cls, opacity, size, extra, base, final in plan["reps"]:
            if mask is not None and not mask.any():
                continue
            component = children.pop(0)
            got_mask = selected(file, component, n)
            want_mask = np.ones(n, dtype=bool) if mask is None else mask
            check((got_mask == want_mask).all(), "A representation does not select the atoms of its mask", "molview: representation atoms", np.where(want_mask)[0].tolist(),
                  np.where(got_mask)[0].tolist())
            (node,) = component["children"]
            want_params = {"type": node["params"].get("type"), "size_factor": size, **extra}
            got_params = {k: v for k, v in node["params"].items() if k == "type" or v != DEFAULTS.get(k, object())}
            check(node["kind"] == "representation" and got_params == want_params and isinstance(node["params"]["type"], str), "A representation does not carry its type and options",
                  "molview: representation options", want_params, node["params"], harness.MID)
            got_base = [c["params"]["color"] for c in node["children"] if c["kind"] == "color"]
            table = [c["params"]["category_name"] for c in node["children"] if c["kind"] == "color_from_source"]
            got_final = [None] * n
            for name in table:
                for i, color in zip(file.block[name]["atom_index"].as_array(int), file.block[name]["color"].as_array(str)):
                    got_final[i] = color
            effective = lambda b, f: [(f[i] or b) if want_mask[i] else None for i in range(n)]  # noqa: E731
            check(len(got_base) <= 1 and len(table) <= 1 and effective(got_base[0] if got_base else None, got_final) == effective(base, final),
                  "An atom of a representation does not get the last color that was given for it", "molview: colors", effective(base, final),
                  effective(got_base[0] if got_base else None, got_final))
            got_opacity = [c["params"]["opacity"] for c in node["children"] if c["kind"] == "opacity"]
            check(got_opacity == ([] if opacity == 1 else [opacity]), "A representation does not carry its opacity", "molview: opacity", opacity, got_opacity, harness.MID)
        for kind, mask, value in plan["labels"]:
            if mask is not None and not mask.any():
                continue
            node = children.pop(0)
            if kind == "atoms":
                category = file.block[node["params"]["category_name"]]
                got = dict(zip(category["atom_index"].as_array(int).tolist(), category["label"].as_array(str).tolist()))
                want = dict(zip(np.where(np.ones(n, dtype=bool) if mask is None else mask)[0].tolist(), value))
                check(node["kind"] == "label_from_source" and got == want, "Atom labels do not put each text at its atom", "molview: atom labels", want, got)
            else:
                got_mask = selected(file, node, n)
                check((got_mask == (np.ones(n, dtype=bool) if mask is None else mask)).all() and [(c["kind"], c["params"]) for c in node["children"]] == [("label", {"text": value})],
                      "A label does not carry its text for the atoms of its mask", "molview: label", value, node)
        for mask, value in plan["tooltips"]:
            if mask is not None and not mask.any():
                continue
            node = children.pop(0)
            got_mask = selected(file, node, n)
            check((got_mask == (np.ones(n, dtype=bool) if mask is None else mask)).all() and [(c["kind"], c["params"]) for c in node["children"]] == [("tooltip", {"text": value})],
                  "A tooltip does not carry its text for the atoms of its mask", "molview: tooltip", value, node)
        focus = nodes_of(root, "focus")
        if plan["focus"] is not None:
            mask, params = plan["focus"]
            if mask is not None and not mask.any():
                check(not focus, "A focus on no atom is written", "molview: empty focus", priority=harness.LOW)
            else:
                check(len(focus) == 1 and focus[0]["params"] == params, "A focus does not carry its direction and radius", "molview: focus", params, focus, harness.MID)
                if mask is not None:
                    node = children.pop(0)
                    check((selected(file, node, n) == mask).all(), "A focus does not select the atoms of its mask", "molview: focus atoms", np.where(mask)[0].tolist(), node["params"])
        check(not children, "The view holds more components than were added", "molview: extra components", [], [c["kind"] for c in children], harness.MID)
        if "camera" in plan:
            cameras = nodes_of(root, "camera")
            check(len(cameras) == 1 and cameras[0]["params"] == plan["camera"], "A camera does not carry its vectors", "molview: camera", plan["camera"], cameras, harness.MID)
        canvases = [c["params"]["background_color"] for c in nodes_of(root, "canvas")]
        check(canvases == ([] if plan["canvas"] is None else [plan["canvas"]]), "The canvas does not carry its background color", "molview: canvas", plan["canvas"], canvases, harness.MID)
        got_primitives = [(g["params"]["opacity"], prim["params"]) for g in nodes_of(root, "primitives") for prim in g["children"]]
        want_primitives = [(q["opacity"], {k: v for k, v in q.items() if k != "opacity"}) for q in plan["primitives"]]
        key = lambda item: json.dumps(item, sort_keys=True)  # noqa: E731
        check(sorted(map(key, got_primitives)) == sorted(map(key, json.loads(json.dumps(want_primitives)))), "A primitive does not carry its values, or has the opacity of another one",
              "molview: primitives", want_primitives, got_primitives)
        # The compressed and the plain form hold the same content.
        strip = lambda node: {"kind": node["kind"], "params": {k: v for k, v in node["params"].items() if k != "url"}, "children": [strip(c) for c in node.get("children", [])]}  # noqa: E731
        check(strip(root) == strip(other_root), "The compressed and the plain form of a view differ in more than the embedded file", "molview: compress tree", priority=harness.MID)
        other_file = embedded(other_root)
        for name in file.block.keys():
            for column in file.block[name].keys():
                a, b = file.block[name][column].as_array(), other_file.block[name][column].as_array()
                same = np.allclose(a, b, atol=1e-3) if a.dtype.kind == "f" else (a == b).all()
                check(len(a) == len(b) and same, "The compressed and the plain form of a view hold different data", "molview: compress data", f"{name}.{column}", (a[:8].tolist(), b[:8].tolist()))


DEFAULTS = {"size_factor": None, "ignore_hydrogens": False, "tubular_helices": False, "surface_type": "molecular", "size_theme": "uniform"}


def random_primitive(p):
    """(primitive, source text, expected parameters with the opacity); (None, ...) after a refused one."""
    kind = p.pick(["text", "tube", "arrow", "distance", "angle", "ellipsoid", "ellipse", "box", "lines", "mesh"])
    opacity = p.pick([1.0, 1.0, 0.5, np.float32(0.25)])
    color, normal = p.pick([(None, None), ("red", "red"), ((0.0, 0.5, 1.0), "#0080ff")])
    a, b, c = [float(p.int(-3, 3)) for _ in range(3)], [float(p.int(-3, 3)) for _ in range(3)], [1.0, 0.0, 2.0]
    if kind == "angle":
        color = None  # an angle has colors for its parts only
    common = {"opacity": opacity} | ({} if color is None else {"color": color})
    want = {"opacity": float(opacity)} | ({} if color is None else {"label_color" if kind == "text" else "face_color" if kind == "box" else "color": normal})
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    if kind == "text":
        args, extra = {"position": a, "text": "note"} , {"kind": "label"}
        cls = mvs.Text
    elif kind == "tube":
        args, extra = {"start": a, "end": np.array(b)} | ({"radius": 0.2, "dash_length": 0.5, "tooltip": "tube"} if p.bool() else {}), {"kind": "tube"}
        cls = mvs.Tube
    elif kind == "arrow":
        args, extra = {"start": a, "end": b} | ({"tube_radius": 0.2, "show_start_cap": True, "show_end_cap": False} if p.bool() else {"show_end_cap": True}), {"kind": "arrow"}
        cls = mvs.Arrow
    elif kind == "distance":
        args, extra = {"start": a, "end": b} | ({"label_template": "{{distance}} Å", "label_color": "blue"} if p.bool() else {}), {"kind": "distance_measurement"}
        cls = mvs.Distance
    elif kind == "angle":
        args, extra = {"a": a, "b": b, "c": c} | ({"show_vector": True, "vector_color": (1.0, 0.0, 0.0)} if p.bool() else {}), {"kind": "angle_measurement"}
        cls = mvs.Angle
    elif kind == "ellipsoid":
        args, extra = {"center": a} | ({"radius": p.pick([2.0, [1.0, 2.0, 3.0]])} if p.bool() else {}), {"kind": "ellipsoid"}
        cls = mvs.Ellipsoid
    elif kind == "ellipse":
        args, extra = {"center": a} | ({"major_axis": b, "minor_axis": c, "radius_major": 2.0, "as_circle": False} if p.bool() else {}), {"kind": "ellipse"}
        cls = mvs.Ellipse
    elif kind == "box":
        args, extra = {"center": a} | ({"extent": [1.0, 2.0, 3.0], "show_edges": True, "edge_color": "black"} if p.bool() else {}), {"kind": "box"}
        cls = mvs.Box
    else:
        wrong = p.int(0, 7) == 0
        width = 2 if kind == "lines" else 3
        indices = [[0, 1, 2][:width], [1, 2, 3][:width]] if not wrong else [[0, 1, 2, 3]]
        args, extra = {"vertices": np.array(vertices, dtype=float) if p.bool() else vertices, "indices": indices}, {"kind": kind}
        cls = mvs.Lines if kind == "lines" else mvs.Mesh
        if wrong:
            harness.code(f"mvs.{cls.__name__}(vertices={vertices!r}, indices={indices!r})", imports=IMPORTS)
            try:
                cls(**args, **common)
            except (ValueError, IndexError) as e:
                if harness.is_refusal(e):
                    return None, "", None
                raise
            check(False, "A line or mesh primitive accepts indices with the wrong number of columns", "molview: primitive indices accepted", priority=harness.LOW)
            return None, "", None
    text = f"mvs.{cls.__name__}({', '.join(f'{k}={np.asarray(v).tolist() if isinstance(v, np.ndarray) else v!r}' for k, v in (args | common).items())})"
    primitive = cls(**args, **common)
    for k, v in args.items():
        if k.endswith("color") and v is not None:
            v = v if isinstance(v, str) else "#" + "".join(f"{round(x * 255):02x}" for x in v)
        if k in ("vertices", "indices"):
            v = np.asarray(v).reshape(-1).tolist()
        elif isinstance(v, (list, np.ndarray)):
            v = [float(x) for x in np.asarray(v).tolist()]
        want[k] = v
    return primitive, text, want | extra


# --------------------------------------------------------------------------- OpenMM

ORDERS = {struc.BondType.SINGLE: 1, struc.BondType.DOUBLE: 2, struc.BondType.TRIPLE: 3, struc.BondType.QUADRUPLE: 4, struc.BondType.AROMATIC_SINGLE: 1, struc.BondType.AROMATIC_DOUBLE: 2,
          struc.BondType.AROMATIC_TRIPLE: 3}


def mode_openmm(p):
    atoms, source = btgen.residues(p, lo=1, hi=3)
    n = atoms.array_length()
    box_kind = p.pick([None, None, "cube", "triclinic", "upper"])
    if box_kind is not None:
        box = np.diag([30.0, 40.0, 50.0])
        if box_kind == "triclinic":
            box[1, 0], box[2, 0], box[2, 1] = 5.0, -3.0, 4.0
        elif box_kind == "upper":
            box[0, 1] = 2.0
        atoms.box = box
        source = source + [f"atoms.box = np.array({box.tolist()!r})"]
    with_ids = p.bool()
    if with_ids:
        atoms.set_annotation("atom_id", np.arange(n) * 2 + 5)
        source = source + ["atoms.set_annotation('atom_id', np.arange(atoms.array_length()) * 2 + 5)"]
    stack = p.int(0, 4) == 0
    given = struc.stack([atoms, atoms]) if stack else atoms
    harness.code(*source, "topology = bopenmm.to_topology(atoms)", "system = bopenmm.to_system(atoms)", "back = bopenmm.from_topology(topology)", imports=IMPORTS)
    harness.feature("openmm", box_kind, with_ids, stack)
    try:
        topology = bopenmm.to_topology(given)
        system = bopenmm.to_system(given)
    except struc.BadStructureError as e:
        check(box_kind == "upper", "A structure with a box that OpenMM supports is refused", "openmm: refused", "a topology", repr(e), harness.MID)
        return
    check(box_kind != "upper", "A box whose first vector is not along x is accepted, which OpenMM does not support", "openmm: box accepted", priority=harness.LOW)
    got = [(a.residue.chain.id, a.residue.id, a.residue.insertionCode, a.residue.name, a.name, a.element.symbol.upper(), a.id) for a in topology.atoms()]
    ids = atoms.atom_id if with_ids else np.arange(n) + 1
    want = [(atoms.chain_id[i], str(atoms.res_id[i]), atoms.ins_code[i], atoms.res_name[i], atoms.atom_name[i], atoms.element[i].upper(), str(ids[i])) for i in range(n)]
    check(got == want, "The OpenMM topology does not hold each atom with its chain, residue, name and element", "openmm: atoms", want[:12], got[:12])
    index = {a: i for i, a in enumerate(topology.atoms())}
    got_bonds = sorted((min(index[b.atom1], index[b.atom2]), max(index[b.atom1], index[b.atom2]), b.order) for b in topology.bonds())
    want_bonds = sorted((int(min(i, j)), int(max(i, j)), ORDERS.get(struc.BondType(t))) for i, j, t in atoms.bonds.as_array())
    check(got_bonds == want_bonds, "The OpenMM topology does not hold each bond with its order", "openmm: bonds", want_bonds[:12], got_bonds[:12])
    chains = [(c.id, len(list(c.residues()))) for c in topology.chains()]
    want_chains = []
    for start in struc.get_chain_starts(atoms).tolist():
        want_chains.append(atoms.chain_id[start])
    check([c[0] for c in chains] == want_chains and topology.getNumResidues() == struc.get_residue_count(atoms), "The OpenMM topology does not have the chains and residues of the structure",
          "openmm: chains", (want_chains, struc.get_residue_count(atoms)), (chains, topology.getNumResidues()))
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())]
    want_masses = [info.mass(e) for e in atoms.element]
    check(len(masses) == n and np.allclose(masses, want_masses, atol=1e-3), "The OpenMM system does not give each atom the mass of its element", "openmm: masses", want_masses[:8], masses[:8])
    if box_kind is not None:
        vectors = np.array(topology.getPeriodicBoxVectors().value_in_unit(unit.angstrom))
        system_vectors = np.array([v.value_in_unit(unit.angstrom) for v in system.getDefaultPeriodicBoxVectors()])
        check(np.allclose(vectors, atoms.box, atol=1e-4) and np.allclose(system_vectors, atoms.box, atol=1e-4), "The OpenMM topology or system does not have the box of the structure, in angstrom",
              "openmm: box", atoms.box.tolist(), (vectors.tolist(), system_vectors.tolist()))
    else:
        check(topology.getPeriodicBoxVectors() is None, "The OpenMM topology has a box although the structure has none", "openmm: no box", priority=harness.MID)
    back = bopenmm.from_topology(topology)
    back.coord = atoms.coord
    diff = btgen.differences(atoms, back, with_bonds=False, skip=("hetero",))
    check(not diff, "A structure does not come back from its OpenMM topology", "openmm: round trip", [], diff)
    check(back.atom_id.tolist() == [int(i) for i in ids], "The atom numbers do not come back from the OpenMM topology", "openmm: atom numbers", [int(i) for i in ids][:8],
          back.atom_id.tolist()[:8], harness.MID)
    got_back = sorted((int(min(i, j)), int(max(i, j)), int(t)) for i, j, t in back.bonds.as_array())
    want_back = sorted((i, j, struc.BondType.ANY if o is None else o) for i, j, o in want_bonds)
    check(got_back == [(i, j, int(o)) for i, j, o in want_back], "The bonds do not come back from the OpenMM topology with their order", "openmm: bonds back", want_back[:10], got_back[:10])
    check((back.box is None) == (box_kind is None) and (box_kind is None or np.allclose(back.box, atoms.box, atol=1e-4)), "The box does not come back from the OpenMM topology",
          "openmm: box back", None if box_kind is None else atoms.box.tolist(), None if back.box is None else back.box.tolist())
    # Positions of a simulation state.
    integrator = openmm.VerletIntegrator(0.001)
    context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("Reference"))
    shift = p.pick([0.0, 1.5])
    context.setPositions((atoms.coord + shift) * unit.angstrom)
    from_context = bopenmm.from_context(atoms, context)
    state = context.getState(getPositions=True)
    from_states = bopenmm.from_states(atoms, [state, state])
    check(np.allclose(from_context.coord, atoms.coord + shift, atol=1e-3) and from_states.stack_depth() == 2 and np.allclose(from_states.coord[1], atoms.coord + shift, atol=1e-3),
          "The positions of an OpenMM state do not come back in angstrom", "openmm: positions", (atoms.coord + shift)[:3].tolist(), from_context.coord[:3].tolist())
    if box_kind is not None:
        check(np.allclose(from_context.box, atoms.box, atol=1e-3) and np.allclose(from_states.box[0], atoms.box, atol=1e-3), "The box of an OpenMM state does not come back in angstrom",
              "openmm: state box", atoms.box.tolist(), from_context.box.tolist())
    check(from_context.atom_name.tolist() == atoms.atom_name.tolist(), "from_context does not keep the annotations of the template", "openmm: template", priority=harness.MID)
    del context, integrator


# --------------------------------------------------------------------------- PyMOL


def in_pymol(selection: str, expression: str = "index") -> list:
    out: list = []
    bpymol.cmd.iterate(selection, f"out.append({expression})", space={"out": out})
    return out


def mode_pymol(p):
    atoms, source = btgen.residues(p, lo=1, hi=3) if p.bool() else btgen.atoms(p, 1, 8, with_bonds=True)
    n = atoms.array_length()
    extras = p.bool()
    if extras:
        atoms.set_annotation("b_factor", np.arange(n, dtype=float))
        atoms.set_annotation("occupancy", np.full(n, 0.5))
        atoms.set_annotation("charge", np.array([p.int(-1, 1) for _ in range(n)]))
        source = source + ["atoms.set_annotation('b_factor', np.arange(atoms.array_length(), dtype=float))", "atoms.set_annotation('occupancy', np.full(atoms.array_length(), 0.5))"]
    depth = p.pick([0, 0, 1, 3])
    given = atoms if depth == 0 else struc.stack([atoms] * depth)
    if depth > 1:
        given.coord[1:] += np.arange(1, depth, dtype=np.float32)[:, None, None]
    delocalize = p.bool()
    bpymol.cmd.delete("all")
    harness.code(*source, f"obj = bpymol.PyMOLObject.from_structure({'atoms' if depth == 0 else f'struc.stack([atoms] * {depth})'}, delocalize_bonds={delocalize})", imports=IMPORTS)
    what = p.pick(["round trip", "round trip", "select", "select", "commands", "lifetime", "model"])
    with_bonds = atoms.bonds.get_bond_count() > 0 or p.int(0, 7) == 7  # reading bonds back fails without any bond, which is reported once
    harness.feature("pymol", what, depth, extras, delocalize)
    if what == "model":
        model = bpymol.to_model(atoms, delocalize)
        back = bpymol.from_model(model, include_bonds=with_bonds)
        diff = btgen.differences(atoms, back, atol=1e-4)
        check(not diff and [a.index for a in model.atom] == list(range(1, n + 1)), "A structure does not come back from its PyMOL model", "pymol: model round trip", [], diff)
        bad = atoms.copy()
        bad.coord[0, 0] = np.nan
        try:
            bpymol.to_model(bad)
            check(False, "to_model accepts a coordinate that is not a number", "pymol: nan accepted", priority=harness.LOW)
        except ValueError:
            pass
        return
    obj = bpymol.PyMOLObject.from_structure(given, delocalize_bonds=delocalize)
    name = obj.name
    check(obj.exists() and obj.object_type == bpymol.PyMOLObject.Type.MOLECULE and bpymol.cmd.count_atoms(f"%{name}") == n and bpymol.cmd.count_states(name) == max(depth, 1),
          "The PyMOL object does not have the atoms and models of the structure", "pymol: object", (n, max(depth, 1)), (bpymol.cmd.count_atoms(f"%{name}"), bpymol.cmd.count_states(name)))
    if what == "round trip":
        seen = in_pymol(f"%{name}", "(chain, resi, resn, name, elem)")
        want = [(atoms.chain_id[i], str(atoms.res_id[i]) + atoms.ins_code[i], atoms.res_name[i], atoms.atom_name[i], atoms.element[i]) for i in range(n)]
        check([tuple(str(v).upper() for v in s) for s in seen] == [tuple(str(v).upper() for v in w) for w in want], "PyMOL does not hold each atom with its chain, residue, name and element, "
              "in the order of the structure", "pymol: atoms", want[:10], seen[:10])
        coords = np.array(bpymol.cmd.get_coordset(name, state=1))
        check(np.allclose(coords, np.asarray(given.coord).reshape(-1, n, 3)[0], atol=1e-3), "PyMOL does not hold the coordinates of the structure", "pymol: coordinates",
              atoms.coord[:3].tolist(), coords[:3].tolist())
        state = p.pick([None, 1, max(depth, 1)])
        altloc = p.pick(["first", "occupancy", "all", "nope"])
        harness.code(*source, f"obj = bpymol.PyMOLObject.from_structure({'atoms' if depth == 0 else f'struc.stack([atoms] * {depth})'}, delocalize_bonds={delocalize})",
                     f"back = obj.to_structure(state={state}, altloc={altloc!r}, include_bonds={with_bonds})", imports=IMPORTS)
        try:
            back = obj.to_structure(state=state, altloc=altloc, include_bonds=with_bonds)
        except ValueError as e:
            if altloc == "nope" and harness.is_refusal(e):
                return
            raise
        check(altloc != "nope", "to_structure accepts an unknown altloc option", "pymol: altloc accepted", priority=harness.LOW)
        check(isinstance(back, struc.AtomArrayStack) == (state is None) and (state is not None or back.stack_depth() == max(depth, 1)),
              "to_structure does not return all models without a state, and one model with a state", "pymol: models", max(depth, 1), type(back).__name__)
        models = np.asarray(given.coord).reshape(-1, n, 3)
        want_coord = models if state is None else models[state - 1]
        check(back.coord.shape == want_coord.shape and np.allclose(back.coord, want_coord, atol=1e-3), "The coordinates do not come back from PyMOL, model by model", "pymol: coordinates back",
              want_coord.reshape(-1, 3)[:3].tolist(), back.coord.reshape(-1, 3)[:3].tolist())
        one = back[0] if state is None else back
        skip = ("element",) if any(len(e) == 0 for e in atoms.element) else ()
        diff = [d for d in btgen.differences(atoms, one, atol=1e-3, skip=skip) if "coord" not in d]
        check(not diff, "The annotations do not come back from PyMOL", "pymol: annotations back", [], diff)
        if extras:
            check(np.allclose(one.b_factor, atoms.b_factor) and np.allclose(one.occupancy, atoms.occupancy) and one.charge.tolist() == atoms.charge.tolist(),
                  "B-factor, occupancy and charge do not come back from PyMOL", "pymol: extra annotations", atoms.charge.tolist(), one.charge.tolist())
        if not with_bonds:
            return
        plain = {struc.BondType.SINGLE: 1, struc.BondType.DOUBLE: 2, struc.BondType.TRIPLE: 3, struc.BondType.AROMATIC_SINGLE: 4 if delocalize else 1,
                 struc.BondType.AROMATIC_DOUBLE: 4 if delocalize else 2, struc.BondType.AROMATIC: 4 if delocalize else 1}
        want_bonds = sorted((int(min(i, j)), int(max(i, j)), plain.get(struc.BondType(t), 1)) for i, j, t in atoms.bonds.as_array())
        code_of = {struc.BondType.SINGLE: 1, struc.BondType.DOUBLE: 2, struc.BondType.TRIPLE: 3, struc.BondType.AROMATIC: 4}
        got_bonds = sorted((int(min(i, j)), int(max(i, j)), code_of[struc.BondType(t)]) for i, j, t in one.bonds.as_array())
        check([b[:2] for b in got_bonds] == [b[:2] for b in want_bonds], "The bonds do not come back from PyMOL between the same atoms", "pymol: bonds back", want_bonds[:10], got_bonds[:10])
        check(got_bonds == want_bonds or (depth >= 1 and delocalize), "The bond orders do not come back from PyMOL (aromatic bonds as aromatic when delocalize_bonds is set)", "pymol: bond orders",
              want_bonds[:10], got_bonds[:10], harness.MID)
        check(got_bonds == want_bonds, "delocalize_bonds is ignored when the structure is given as a stack of models", "pymol: delocalize in a stack", want_bonds[:10],
              got_bonds[:10], harness.LOW)
        return
    if what == "select":
        kind = p.pick(["int", "int", "slice", "mask", "indices", "none", "numpy int", "wrong mask"])
        if kind in ("int", "numpy int"):
            i = p.int(0, n - 1)
            index, want, text = (i if kind == "int" else np.int64(i)), [i], repr(i)
        elif kind == "slice":
            a, b, step = p.int(0, n), p.int(0, n), p.pick([None, 1, 2])
            index, want, text = slice(a, b, step), list(range(n))[a:b:step], f"slice({a}, {b}, {step})"
        elif kind == "indices":
            want = sorted({p.int(0, n - 1) for _ in range(p.int(1, 4))})
            index, text = (want if p.bool() else np.array(want)), repr(want)
        elif kind == "wrong mask":
            index, want, text = np.ones(n + 1, dtype=bool), None, f"np.ones({n + 1}, dtype=bool)"
        else:
            mask = np.array([kind == "mask" and p.bool() for _ in range(n)])
            index, want, text = mask, np.where(mask)[0].tolist(), f"np.array({mask.astype(int).tolist()!r}, dtype=bool)"
        harness.code(*source, "obj = bpymol.PyMOLObject.from_structure(atoms)", f"selection = obj.where({text})", "out = []",
                     "bpymol.cmd.iterate(selection, 'out.append(index - 1)', space={'out': out})  # PyMOL counts from 1", "print(out)", imports=IMPORTS)
        try:
            selection = obj.where(index)
        except IndexError as e:
            if want is None and harness.is_refusal(e):
                return
            raise
        check(want is not None, "where() accepts a mask of the wrong length", "pymol: mask accepted", priority=harness.LOW)
        got = [i - 1 for i in in_pymol(selection)]
        check(got == want, "The selection that where() gives for an index does not select that atom in PyMOL: PyMOL counts atoms from 1, Biotite from 0", "pymol: where", want, (selection, got))
        return
    if what == "commands":
        mask = np.array([p.bool() for _ in range(n)])
        want = np.where(mask)[0].tolist()
        command = p.pick(["color", "color rgb", "alter", "label", "hide", "show_as", "set", "select", "zoom", "orient", "distance", "smooth", "dss", "misc"])
        harness.code(*source, "obj = bpymol.PyMOLObject.from_structure(atoms)", f"mask = np.array({mask.astype(int).tolist()!r}, dtype=bool)", f"# command: {command}", imports=IMPORTS)
        harness.feature("pymol command", command, bool(want))
        try:
            if command in ("color", "color rgb"):
                bpymol.cmd.color("white", f"%{name}")
                obj.color("red" if command == "color" else (1.0, 0.0, 0.0), mask)
                red = [i - 1 for i, c in zip(in_pymol(f"%{name}"), in_pymol(f"%{name}", "color")) if bpymol.cmd.get_color_tuple(c) == (1.0, 0.0, 0.0)]
                check(red == want, "color() does not color exactly the selected atoms", "pymol: color", want, red)
            elif command == "alter":
                obj.alter(mask, "b=-77.5")  # not a value that btgen gives
                got = [i - 1 for i, b in zip(in_pymol(f"%{name}"), in_pymol(f"%{name}", "b")) if b == -77.5]
                check(got == want, "alter() does not change exactly the selected atoms", "pymol: alter", want, got)
            elif command == "label":
                obj.label(mask, "here")
                got = [i - 1 for i, t in zip(in_pymol(f"%{name}"), in_pymol(f"%{name}", "label")) if t == "here"]
                check(got == want, "label() does not label exactly the selected atoms", "pymol: label", want, got)
            elif command in ("hide", "show_as"):
                bpymol.cmd.show("spheres", f"%{name}")
                if command == "hide":
                    obj.hide("spheres", mask)
                    want_shown = [i for i in range(n) if not mask[i]]
                else:
                    obj.show_as("sticks", mask)
                    want_shown = [i for i in range(n) if not mask[i]]
                got = [i - 1 for i in in_pymol(f"%{name} and rep spheres")]
                check(got == want_shown, f"{command}() does not change the representation of exactly the selected atoms", f"pymol: {command}", want_shown, got)
            elif command == "set":
                obj.set("sphere_transparency", 0.5, mask)
                got = [i for i, v in enumerate(in_pymol(f"%{name}", "s.sphere_transparency")) if v == 0.5]
                check(got == want, "set() does not change the setting of exactly the selected atoms", "pymol: set", want, got)
                obj.unset("sphere_transparency", mask)
                got = [i for i, v in enumerate(in_pymol(f"%{name}", "s.sphere_transparency")) if v == 0.5]
                check(not got, "unset() does not take back the setting of the selected atoms", "pymol: unset", [], got)
                obj.set_bond("stick_radius", 0.3, mask)
                obj.unset_bond("stick_radius", mask)
            elif command == "select":
                obj.select("picked", mask)
                got = [i - 1 for i in in_pymol("picked")] if want else []
                check(got == want, "select() does not create a selection of exactly the selected atoms", "pymol: select", want, got)
            elif command == "distance":
                other = ~mask
                obj.distance("dist", mask, other, cutoff=4.0, mode=0, show_label=p.bool(), width=1.0)
                check(not want or not other.any() or "dist" in bpymol.cmd.get_names("all"), "distance() does not create the measurement object", "pymol: distance", priority=harness.MID)
            elif command == "smooth":
                before = bpymol.cmd.get_coords(f"%{name}")
                obj.smooth(mask, passes=1, window=3)
                check(np.array_equal(before[~mask], bpymol.cmd.get_coords(f"%{name}")[~mask], equal_nan=True), "smooth() moves atoms that are not selected", "pymol: smooth")
            elif command == "dss":
                obj.dss(mask)
                obj.cartoon("loop", mask)
            elif command in ("zoom", "orient"):
                view = bpymol.cmd.get_view()
                (obj.zoom if command == "zoom" else obj.orient)(mask)
                # every command of this branch covers all models of a stack
                middle = np.asarray(given.coord, dtype=np.float64).reshape(-1, n, 3)[:, mask].mean(axis=(0, 1)) if want else np.array([np.nan])
                obj.center(mask)
                bpymol.cmd.origin(position=[1.0, 2.0, 3.0])
                obj.origin(mask)
                got = np.array(bpymol.cmd.get_view()[12:15])
                check(not np.isfinite(middle).all() or np.allclose(got, middle, rtol=1e-3, atol=1e-2), "origin() does not put the center of rotation in the middle of the selected atoms",
                      "pymol: origin", middle.tolist(), got.tolist(), harness.MID)
                check(len(bpymol.cmd.get_view()) == len(view), "The view of PyMOL is broken after zoom()", "pymol: view", priority=harness.LOW)
            else:
                obj.disable()
                hidden = name not in bpymol.cmd.get_names("objects", enabled_only=1)
                obj.enable()
                check(hidden and name in bpymol.cmd.get_names("objects", enabled_only=1), "disable() does not hide the object, or enable() does not show it again", "pymol: enable")
                obj.indicate(mask)
                got = [i - 1 for i in in_pymol("indicate")] if want else []
                check(got == want, "indicate() does not mark exactly the selected atoms", "pymol: indicate", want, got)
                obj.clip("near", 1.0, mask)
                obj.surface_color("blue", mask)
                blue = bpymol.cmd.get_color_index("blue")
                got = [i for i, c in enumerate(in_pymol(f"%{name}", "s.surface_color")) if c == blue]
                check(got == want, "surface_color() does not color exactly the selected atoms", "pymol: surface color", want, got)
                obj.show("lines", mask)
        except ValueError as e:
            check(not want and harness.is_refusal(e), "A command with a selection of atoms is refused", "pymol: command refused", "the command", repr(e), harness.MID)
        check(bpymol.cmd.count_atoms(f"%{name}") == n, "A display command changes the number of atoms of the object", "pymol: atoms after a command", n, bpymol.cmd.count_atoms(f"%{name}"))
        return
    # lifetime
    event = p.pick(["deleted in PyMOL", "atom removed", "collected", "kept"])
    harness.note("event", event)
    if event == "deleted in PyMOL":
        bpymol.cmd.delete(name)
        check(not obj.exists(), "exists() is true for an object that PyMOL deleted", "pymol: exists", priority=harness.MID)
        for call in (lambda: obj.where(0), lambda: obj.zoom(), lambda: obj.color("red")):
            try:
                call()
                check(False, "A method works on an object that PyMOL deleted", "pymol: deleted object", "NonexistentObjectError", priority=harness.MID)
            except bpymol.NonexistentObjectError:
                pass
    elif event == "atom removed" and n > 1:
        bpymol.cmd.remove(f"%{name} and index 1")
        try:
            obj.where(0)
            check(False, "where() works although the number of atoms changed in PyMOL, so indices no longer fit", "pymol: changed object", "ModifiedObjectError", priority=harness.MID)
        except bpymol.ModifiedObjectError:
            pass
    elif event == "collected":
        del obj
        gc.collect()
        check(name not in bpymol.cmd.get_names("all"), "An object is still in PyMOL after its PyMOLObject is gone", "pymol: object removed", priority=harness.LOW)
    else:
        kept = bpymol.PyMOLObject.from_structure(atoms, name="keep_me", delete=False)
        del kept
        gc.collect()
        check("keep_me" in bpymol.cmd.get_names("all"), "An object with delete=False is removed from PyMOL with its PyMOLObject", "pymol: object kept", priority=harness.MID)
        again = bpymol.PyMOLObject("keep_me")
        check(again.exists() and bpymol.cmd.count_atoms("%keep_me") == n, "An existing PyMOL object cannot be wrapped by its name", "pymol: wrap by name", priority=harness.MID)


def mode_shapes(p):
    bpymol.cmd.delete("all")
    kind = p.pick(["sphere", "cylinder", "cone", "point", "line", "multiline", "arrows", "box", "bad"])
    harness.feature("shape", kind)
    v = lambda: [float(p.int(-5, 5)) for _ in range(3)]  # noqa: E731
    color = lambda: [p.int(0, 4) / 4 for _ in range(3)]  # noqa: E731
    k = p.int(1, 3)
    if kind == "sphere":
        pos, radius, c = v(), p.int(1, 5) / 2, color()
        harness.code(f"cgo = bpymol.get_sphere_cgo({pos}, {radius}, {c})", "bpymol.draw_cgo([cgo])", imports=IMPORTS)
        cgo = bpymol.get_sphere_cgo(pos, radius, c)
        want = [6.0, *c, 7.0, *pos, radius]
    elif kind == "cylinder":
        a, b, radius, c1, c2 = v(), v(), p.int(1, 5) / 2, color(), color()
        harness.code(f"cgo = bpymol.get_cylinder_cgo({a}, {b}, {radius}, {c1}, {c2})", imports=IMPORTS)
        cgo = bpymol.get_cylinder_cgo(a, b, radius, c1, c2)
        want = [9.0, *a, *b, radius, *c1, *c2]
    elif kind == "cone":
        a, b, r1, r2, c1, c2, cap1, cap2 = v(), v(), p.int(0, 4) / 2, p.int(0, 4) / 2, color(), color(), p.bool(), p.bool()
        harness.code(f"cgo = bpymol.get_cone_cgo({a}, {b}, {r1}, {r2}, {c1}, {c2}, {cap1}, {cap2})", imports=IMPORTS)
        cgo = bpymol.get_cone_cgo(a, b, r1, r2, c1, c2, cap1, cap2)
        want = [27.0, *a, *b, r1, r2, *c1, *c2, float(cap1), float(cap2)]
    elif kind in ("point", "line"):
        positions = [v() for _ in range(k)]
        colors = color() if p.bool() else [color() for _ in range(k)]
        harness.code(f"cgo = bpymol.get_{kind}_cgo({positions}, {colors})", imports=IMPORTS)
        cgo = bpymol.get_point_cgo(positions, colors) if kind == "point" else bpymol.get_line_cgo(positions, colors, 2.0)
        per = colors if isinstance(colors[0], list) else [colors] * k
        body = [x for pos, c in zip(positions, per) for x in (6.0, *c, 4.0, *pos)]
        want = ([10.0, 2.0] if kind == "line" else []) + [2.0, 0.0 if kind == "point" else 3.0] + body + [3.0]
    elif kind == "multiline":
        starts, ends, c = [v() for _ in range(k)], [v() for _ in range(k)], color()
        harness.code(f"cgo = bpymol.get_multiline_cgo({starts}, {ends}, {c}, 2.0)", imports=IMPORTS)
        cgo = bpymol.get_multiline_cgo(starts, ends, c, 2.0)
        want = [10.0, 2.0, 2.0, 1.0] + [x for a, b in zip(starts, ends) for x in (6.0, *c, 4.0, *a, 4.0, *b)] + [3.0]
    elif kind in ("arrows", "box"):
        if kind == "arrows":
            starts = [v() for _ in range(k)]
            ends = [[a + 1 + j for a in s] for j, s in enumerate(starts)]
            harness.code(f"obj = bpymol.draw_arrows({starts}, {ends})", imports=IMPORTS)
            obj = bpymol.draw_arrows(starts, ends, color=color(), head_length=0.3)
        else:
            box = np.diag([float(p.int(1, 9)) for _ in range(3)])
            harness.code(f"obj = bpymol.draw_box(np.array({box.tolist()}), origin={p.pick([None, [1.0, 2.0, 3.0]])})", imports=IMPORTS)
            obj = bpymol.draw_box(box, origin=p.pick([None, np.array([1.0, 2.0, 3.0])]))
        check(obj.exists() and obj.object_type == bpymol.PyMOLObject.Type.CGO, "A drawn shape is not a graphics object in PyMOL", "shapes: object", "object:cgo", obj.object_type)
        try:
            obj.where(0)
            check(False, "where() gives an atom selection for a graphics object", "shapes: where accepted", priority=harness.LOW)
        except TypeError:
            pass
        return
    else:
        bad = p.pick(["position", "color", "color range", "count"])
        harness.code(f"# a shape with a wrong {bad}", imports=IMPORTS)
        try:
            if bad == "position":
                bpymol.get_sphere_cgo([0.0, 1.0], 1.0, [1, 0, 0])
            elif bad == "color":
                bpymol.get_sphere_cgo([0.0, 1.0, 2.0], 1.0, [1, 0])
            elif bad == "color range":
                bpymol.get_cylinder_cgo([0.0, 1.0, 2.0], [1.0, 1.0, 1.0], 1.0, [2, 0, 0], [0, 0, 0])
            else:
                bpymol.get_multiline_cgo([[0.0, 0, 0]], [[1.0, 1, 1], [2.0, 2, 2]], [0, 0, 0])
        except (IndexError, ValueError) as e:
            if harness.is_refusal(e):
                return
            raise
        check(bad != "color range", "A graphics object accepts a color outside of 0 to 1: the check of the range can never fail", "shapes: color range accepted", priority=harness.LOW)
        check(False, f"A graphics object accepts a wrong {bad}", "shapes: accepted", priority=harness.LOW)
        return
    got = [float(x) for x in cgo.values]
    check(len(got) == len(want) and np.allclose(got, want, atol=1e-5), "A compiled graphics object does not hold the given positions, sizes and colors in the layout of PyMOL", "shapes: values", want,
          got)
    check(cgo == bpymol.CGO(want) and len(cgo) == len(want), "Two graphics objects with equal values do not compare as equal", "shapes: equality", priority=harness.LOW)
    obj = bpymol.draw_cgo([cgo, cgo])
    check(obj.exists() and obj.object_type == bpymol.PyMOLObject.Type.CGO, "A drawn shape is not a graphics object in PyMOL", "shapes: object", "object:cgo", obj.object_type)


MODES = [mode_molview, mode_openmm, mode_pymol, mode_shapes]

if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(len(MODES)))
