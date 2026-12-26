#!/usr/bin/env python3
"""Fuzz the notebook widgets of ESM (``esm.widgets``) without a notebook.

The widgets are ipywidgets objects, so a test can set their values and click their buttons the way a
user does. Each input drives one part and compares what the widgets hold with a plain model of the
same steps. The last byte of the input picks the mode:

* ``manager``: ``PromptManager`` and ``PromptManagerCollection``: prompts are added (ranges, tags, target
  positions) and deleted through the Delete buttons. Checks: the compiled sequence, secondary structure,
  SASA and coordinates hold exactly the chosen parts at their target positions; a target that overlaps an
  earlier prompt, or that does not fit, changes nothing; function annotations are kept by label and range.
* ``sequence``: the sequence prompt selector: slider or manual ranges, then "Add To Prompt". Checks: the
  prompt holds the letters of the range; the preview marks exactly the chosen residues.
* ``tracks``: the secondary structure and SASA prompt selectors on arrays and on a protein chain: the prompt
  holds the values of the chosen range.
* ``preview``: the prompt preview: text helpers round trip, and an edit of the right length is saved to the
  protein, while an edit of another length changes nothing.
* ``results``: the results pages for every track: page count and navigation, and "Copy to Prompt" hands over
  the item next to the button.
* ``helpers``: range parsing, colors, index conversion between array and PDB numbering, the JSON and PDB
  download buttons, and the drawing helpers.
* ``importer``: ``ProteinImporter``: an uploaded PDB file lands in the workspace and is added as a chain;
  Remove deletes that entry only; the maximum number of proteins is kept.
* ``generation``: the whole generation view with a stand-in client: upload a protein, set the prompt length,
  add a sequence motif, compile, generate. Checks: the preview shows the motif at its target position; the
  client gets the compiled prompt once per sample with the chosen settings; "Copy to Prompt" puts the
  chosen sample into the prompt.
* ``views``: the prediction and inverse folding views with a stand-in client: the client gets the protein
  that the view shows, and the login view reports a missing API key.
"""

import base64
import contextlib
import datetime
import io
import json
import os
import re
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from biofuzz import harness  # noqa: E402

with harness.instrumented_imports("esm"):
    from ipywidgets import widgets

    from esm.sdk import ESM3ForgeInferenceClient
    from esm.sdk.api import ESM3InferenceClient, ESMProtein, FunctionAnnotation
    from esm.utils import encoding
    from esm.utils.structure.protein_chain import ProteinChain
    from esm.widgets.components import results_visualizer
    from esm.widgets.components.function_annotator import create_function_annotator
    from esm.widgets.components.sasa_prompt_selector import create_sasa_prompt_selector, get_sasa
    from esm.widgets.components.secondary_structure_prompt_selector import (
        create_secondary_structure_prompt_selector,
        get_secondary_structure,
        get_ss3_categories,
        ss3_plot_index_to_letter,
    )
    from esm.widgets.components.sequence_prompt_selector import create_sequence_prompt_selector
    from esm.widgets.components.structure_prompt_selector import create_structure_prompt_selector
    from esm.widgets.utils import indexing
    from esm.widgets.utils.drawing.colors import hex_to_rgba_tuple, rgba_tuple_to_hex, rgba_tuple_to_rgba_html_string
    from esm.widgets.utils.drawing.draw_category_array import draw_data_array
    from esm.widgets.utils.drawing.draw_function_annotations import draw_function_annotations
    from esm.widgets.utils.drawing.draw_protein_structure import draw_protein_structure
    from esm.widgets.utils.parsing import convert_range_string_to_list_of_ranges
    from esm.widgets.utils.printing import wrapped_print
    from esm.widgets.utils.prompting import PromptManager, PromptManagerCollection
    from esm.widgets.utils.protein_import import ProteinImporter
    from esm.widgets.utils.serialization import (
        create_download_button_from_buffer,
        create_download_results_button,
        protein_to_pdb_buffer,
        serialize_protein,
    )
    from esm.widgets.utils.types import ClientInitContainer
    from esm.widgets.views.esm3_prompt_preview import (
        coordinates_to_text,
        create_esm3_prompt_preview,
        function_annotations_to_text,
        sasa_to_text,
        text_to_sasa,
    )
    from esm.widgets.views.esm3_generation_launcher import create_esm3_generation_launcher
    from esm.widgets.views.generation import create_generation_ui
    from esm.widgets.views.inverse_folding import create_inverse_folding_ui
    from esm.widgets.views.login import create_login_ui
    from esm.widgets.views.prediction import create_prediction_ui

import esmgen  # noqa: E402

warnings.filterwarnings("ignore")


def _call_handlers(self, *args, **kwargs):
    """Run click handlers without the catch-all of ipywidgets, which only logs an error of a handler."""
    value = None
    for callback in list(self.callbacks):
        result = callback(*args, **kwargs)
        value = result if result is not None else value
    return value


widgets.CallbackDispatcher.__call__ = _call_handlers

MODES = ["manager", "sequence", "tracks", "preview", "results", "helpers", "importer", "views", "generation"]
WHY = "The widgets build the prompt that is sent to the model. A prompt that differs from what the user selected gives a design for another question."
LETTERS = "ACDEFGHIKLMNPQRSTVWY"
STAMP = datetime.datetime(2020, 1, 9, tzinfo=datetime.timezone.utc)
PRINTED = io.StringIO()


def said() -> str:
    """What the widgets printed for this input. Without a notebook, an Output widget prints to stdout."""
    return PRINTED.getvalue()


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def walk(widget):
    """Every widget under ``widget``, in display order."""
    yield widget
    for child in getattr(widget, "children", ()) or ():
        yield from walk(child)


def find(widget, kind, description=None):
    return [w for w in walk(widget) if isinstance(w, kind) and (description is None or getattr(w, "description", None) == description)]


def check_track(figure, data, categories, named, legend, ranges):
    """One box per residue, in the color that the legend gives for its value, and one frame per highlighted range."""
    axes = figure.axes[0]
    boxes, frames = axes.patches[: len(data)], axes.patches[len(data):]
    check([box.get_x() for box in boxes] == list(range(len(data))), "The track does not have one box per residue", "helpers: track boxes", len(data), len(axes.patches))
    check([(f.get_x(), f.get_x() + f.get_width() - 1) for f in frames] == [(a, b) for a, b, _ in ranges], "The frames of the track are not at the highlighted ranges",
          "helpers: track frames", ranges, [(f.get_x(), f.get_width()) for f in frames])
    colors = [tuple(round(float(c), 6) for c in box.get_facecolor()[:3]) for box in boxes]
    if categories:
        check("a" not in named or all(c == (1.0, 1.0, 1.0) for c, v in zip(colors, data) if v == 0), "A category is not drawn in the color that was given for it",
              "helpers: track category color", "white", colors)
        if legend:
            shown = axes.get_legend()
            key = {t.get_text(): tuple(round(float(c), 6) for c in h.get_facecolor()[:3]) for t, h in zip(shown.get_texts(), shown.get_patches())}
            want = [key.get(categories[v]) for v in data]
            check(colors == want, "A residue is drawn in another color than the legend gives for its category", "helpers: track legend", want, colors)
    elif legend and min(data) < max(data):  # last, so that it does not hide the checks above
        scale = matplotlib.colors.Normalize(min(data), max(data))
        want = [tuple(round(float(c), 6) for c in plt.get_cmap("tab20")(scale(v))[:3]) for v in data]
        check(colors == want, "A residue is drawn in another color than the color bar gives for its value", "helpers: track color bar", want, colors,
              why="A reader looks up the value of a residue, such as its solvent accessibility, in the color bar.")


def done():
    plt.close("all")


def letters(p, n):
    return "".join(p.pick(LETTERS) for _ in range(n))


def mode_manager(p):
    length = p.int(2, 24)
    single_tag = p.bool() and p.bool()
    collection = PromptManagerCollection(length)
    track = p.pick(["sequence", "secondary_structure", "sasa", "structure"])
    manager = {"sequence": collection.sequence_prompt_manager, "secondary_structure": collection.secondary_structure_prompt_manager,
               "sasa": collection.sasa_prompt_manager, "structure": collection.structure_prompt_manager}[track]
    if single_tag and track != "structure":
        manager.allow_multiple_tags = False
    harness.feature("track", track)
    sources = {}
    for tag in ("p1", "p2"):
        n = p.int(1, 20)
        if track == "sequence":
            sources[tag] = letters(p, n)
        elif track == "secondary_structure":
            sources[tag] = "".join(p.pick("HEC") for _ in range(n))
        elif track == "sasa":
            sources[tag] = [round(p.int(0, 2000) / 10, 1) for _ in range(n)]
        else:
            sources[tag] = torch.arange(n * 37 * 3, dtype=torch.float32).reshape(n, 37, 3) + (0 if tag == "p1" else 10000)
    model = {}  # target position -> value
    owners = {}  # prompt string -> target positions
    steps = []
    for _ in range(p.int(1, 6)):
        action = p.pick(["add", "add", "add", "delete"])
        if action == "delete":
            buttons = find(manager.entries_box, widgets.Button, "Delete")
            if not buttons:
                continue
            i = p.int(0, len(buttons) - 1)
            label = find(manager.entries_box.children[i], widgets.HTML)[0].value
            name = label.split("</div>")[-1]
            with harness.rejects(strict=True) as r:
                buttons[i].click()
            if not r.ok:
                return
            steps.append(f"delete {name!r}")
            for pos in owners.pop(name, []):
                model.pop(pos, None)
            check(name not in manager.get_prompts(), "A deleted prompt is still in the prompt manager", "manager: delete removes the prompt", None, name)
            continue
        tag = p.pick(["p1", "p1", "p2"])
        src = sources[tag]
        n = len(src)
        a = p.int(0, n - 1)
        ranges = [(a, min(n - 1, a + p.int(0, 5)))]
        if p.bool() and ranges[0][1] + 1 < n:
            # a second range after the first one
            a = p.int(ranges[0][1] + 1, n - 1)
            ranges.append((a, min(n - 1, a + p.int(0, 5))))
            if p.int(0, 7) == 0:
                ranges.reverse()
                harness.feature("ranges", "given from right to left")
        target = p.int(0, length - 1)
        steps.append(f"add tag={tag} ranges={ranges} target={target}")
        before = dict(manager.get_prompts())
        with harness.rejects(strict=True) as r:
            manager.target_position_slider.value = target
            manager.add_entry(ranges, tag, get_value_from_range_callback=lambda rng, src=src: src[rng[0]: rng[1] + 1])
        if not r.ok:
            return
        ordered = sorted(ranges, key=lambda x: x[0])
        targets = [(a - ordered[0][0] + target, b - ordered[0][0] + target) for a, b in ordered]
        positions = [pos for a, b in targets for pos in range(a, b + 1)]
        other_tag = not manager.allow_multiple_tags and any(t != tag and v for t, v in manager.tag_to_prompts.items())
        fits = max(positions) < length and len(set(positions)) == len(positions) and not set(positions) & set(model) and not other_tag
        after = dict(manager.get_prompts())
        if not fits:
            check(set(after) == set(before), "A prompt that overlaps, does not fit or breaks the one-protein rule is added anyway",
                  "manager: refused prompt changes nothing", sorted(before), sorted(after))
            continue
        new = set(after) - set(before)
        if len(new) != 1:
            # The same source ranges at another target: the manager keeps the values of the first prompt.
            check(len(new) <= 1, "One Add click creates several prompts", "manager: one prompt per add", 1, len(new))
            if not new:
                continue
        name = next(iter(new))
        for (a, b), (ta, tb) in zip(ordered, targets):
            for k in range(b - a + 1):
                model[ta + k] = src[a + k]
        owners[name] = positions
    harness.note("settings", dict(prompt_length=length, track=track, one_tag_only=single_tag, steps=steps))
    reversed_ranges = any("[(" in step and int(step.split("[(")[1].split(",")[0]) > int(step.split(", (")[1].split(",")[0]) for step in steps if ", (" in step)
    try:
        with harness.rejects(strict=True) as r:
            protein = collection.compile()
    except AssertionError:
        if not reversed_ranges:
            raise
        check(False, "Ranges that are given from right to left put their values at the wrong target positions", "manager: ranges given from right to left",
              "a structure prompt", "AssertionError in _compile_structure_prompts")
    if not r.ok:
        return
    if reversed_ranges:
        got = {"sequence": protein.sequence, "secondary_structure": protein.secondary_structure, "sasa": protein.sasa, "structure": None}[track]
        want = None
        if track == "sequence":
            want = "".join(model.get(i, "_") for i in range(length))
        elif track == "sasa":
            want, got = [model.get(i) for i in range(length)], None if got is None else list(got)
        if want is not None:
            check(got == want, "Ranges that are given from right to left put their values at the wrong target positions", "manager: ranges given from right to left",
                  want, got)
        return
    if track == "sequence":
        want = "".join(model.get(i, "_") for i in range(length))
        check(protein.sequence == want, "The compiled sequence prompt differs from the selected parts at their target positions", "manager: compiled sequence",
              want, protein.sequence)
    elif track == "secondary_structure":
        default = encoding.get_default_secondary_structure(length)
        want = "".join(model.get(i, default[i]) for i in range(length)) if owners else None
        check(protein.secondary_structure == want, "The compiled secondary structure prompt differs from the selected parts", "manager: compiled secondary structure",
              want, protein.secondary_structure)
    elif track == "sasa":
        want = [model.get(i) for i in range(length)] if owners else None
        check(protein.sasa is None if want is None else list(protein.sasa) == want, "The compiled SASA prompt differs from the selected parts",
              "manager: compiled SASA", want, None if protein.sasa is None else list(protein.sasa))
    else:
        if not owners:
            check(protein.coordinates is None, "Coordinates appear in a prompt without a structure prompt", "manager: no structure prompt", None, "coordinates")
        else:
            got = protein.coordinates
            ok = got is not None and tuple(got.shape) == (length, 37, 3)
            for i in range(length):
                if not ok:
                    break
                ok = bool(torch.equal(got[i], model[i])) if i in model else bool(torch.isnan(got[i]).all())
            check(ok, "The compiled structure prompt differs from the selected residues at their target positions", "manager: compiled structure",
                  sorted(model), None if got is None else [i for i in range(length) if not torch.isnan(got[i]).all()])
    # function annotations
    notes = {}
    for _ in range(p.int(0, 3)):
        a = p.int(1, length)
        ann = FunctionAnnotation(label=p.pick(["kinase", "binding", "IPR000001"]), start=a, end=min(length, a + p.int(0, 4)))
        if p.int(0, 3) == 0 and notes:
            ann = next(iter(notes.values()))
            collection.delete_function_annotation(ann)
            notes.pop((ann.label, ann.start, ann.end), None)
        else:
            collection.add_function_annotation(ann)
            notes[(ann.label, ann.start, ann.end)] = ann
    got = [(a.label, a.start, a.end) for a in collection.compile().function_annotations or []]
    check(sorted(got) == sorted(notes), "The compiled prompt holds other function annotations than were added", "manager: function annotations", sorted(notes), sorted(got))
    collection.reset_all_handlers()


def mode_sequence(p):
    seq = letters(p, p.int(1, 40))
    n = len(seq)
    length = p.int(n, n + 10)
    manager = PromptManager(length)
    line = p.pick([120, 7, 3])
    with harness.rejects(strict=True) as r:
        ui = create_sequence_prompt_selector(manager, "prot", seq, line_length=line, with_title=p.bool())
    if not r.ok:
        return
    slider = find(ui, widgets.IntRangeSlider)[0]
    preview = [w for w in find(ui, widgets.HTML) if "Selected" in w.value][0]
    a = p.int(0, n - 1)
    b = min(n - 1, a + p.int(0, 12))
    manual = p.bool()
    target = p.int(0, length - 1)
    manual_text = p.pick([f"{a}-{b}", f"{a}", f"{a}-{b},{min(n - 1, b + 2)}-{min(n - 1, b + 3)}"])
    harness.note("settings", dict(sequence=seq, prompt_length=length, line_length=line, range=[a, b], manual=manual_text if manual else None, target=target))
    with harness.rejects(strict=True) as r:
        manager.target_position_slider.value = target
        if manual:
            manager.manual_selection_checkbox.value = True
            manager.manual_input.value = manual_text
        else:
            slider.value = (a, b)
        manager.add_button.click()
    if not r.ok:
        return
    ranges = convert_range_string_to_list_of_ranges(manual_text) if manual else [(a, b)]
    span = max(e for _, e in ranges) - min(s for s, _ in ranges)
    overlap = len(ranges) > 1 and sorted(ranges)[0][1] >= sorted(ranges)[1][0]
    prompts = manager.get_prompts(tag="prot")
    if target + span >= length or overlap:
        check(len(prompts) == 0 or overlap, "A selection that does not fit in the prompt is added", "sequence: selection that does not fit", 0, len(prompts))
        done()
        return
    check(len(prompts) == 1, "Add To Prompt does not add exactly one sequence prompt", "sequence: one prompt per click", 1, len(prompts))
    for _, (_, kept_ranges, values) in prompts.items():
        want = [seq[s: e + 1] for s, e in ranges]
        check(list(values) == want, "The sequence prompt holds other letters than the selected range", "sequence: prompt letters", want, list(values))
    marked = len(re.findall(r"<span style=\"background-color", preview.value.split("Current Selection")[0]))
    chosen = len({i for s, e in ranges for i in range(s, e + 1)})
    check(marked == chosen, "The preview marks another number of residues than were added to the prompt", "sequence: preview marks the selection", chosen, marked)
    done()


def mode_tracks(p):
    kind = p.pick(["ss_array", "sasa_array", "ss_chain", "sasa_chain", "structure"])
    harness.feature("tracks", kind)
    if kind.endswith("array"):
        n = p.int(1, 30)
        data = [p.int(0, 2) for _ in range(n)] if kind == "ss_array" else [round(p.int(0, 3000) / 10, 1) for _ in range(n)]
        chain = None
    else:
        # pydssp, which the secondary structure selector calls, fails on chains of fewer than 7 residues
        chain, _ = esmgen.chain(p, min_len=7 if kind == "ss_chain" else 3, max_len=14)
        n = len(chain)
        data = None
    length = p.int(n, n + 6)
    manager = PromptManager(length, allow_multiple_tags=kind != "structure")
    a = p.int(0, n - 1)
    b = min(n - 1, a + p.int(0, 8))
    target = p.int(0, length - 1)
    harness.note("settings", dict(kind=kind, length=n, values=data, prompt_length=length, range=[a, b], target=target))
    with harness.rejects(strict=True) as r:
        if kind.startswith("ss"):
            ui = create_secondary_structure_prompt_selector(manager, "prot", input_array=data, protein_chain=chain, with_title=p.bool())
        elif kind.startswith("sasa"):
            ui = create_sasa_prompt_selector(manager, "prot", input_array=data, protein_chain=chain, with_title=p.bool())
        else:
            ui = create_structure_prompt_selector(manager, chain, "prot", with_title=p.bool())
    if not r.ok:
        done()
        return
    with harness.rejects(strict=True) as r:
        if data is None and kind.startswith("ss"):
            data = list(get_secondary_structure(chain))
        elif data is None and kind.startswith("sasa"):
            data = list(get_sasa(chain))
    if not r.ok:
        done()
        return
    sliders = find(ui, widgets.IntRangeSlider)
    pdb_numbers = False
    if kind == "structure":
        # the contact map: unlink the two sliders, switch to PDB numbers, or type the ranges
        off_diagonal, pdb_numbers, manual = p.bool(), p.int(0, 3) == 0, p.int(0, 3) == 0
        harness.note("structure options", dict(off_diagonal=off_diagonal, pdb_numbers=pdb_numbers, manual=manual))
        with harness.rejects(strict=True) as r:
            if off_diagonal:
                find(ui, widgets.Checkbox, "Diagonal")[0].value = False
            if manual:
                manager.manual_selection_checkbox.value = True
                manager.manual_input.value = f"{a}-{b}"
            if pdb_numbers:
                find(ui, widgets.RadioButtons)[0].value = indexing.PDB_INDEX
                sliders = []
        if not r.ok:
            done()
            return
    with harness.rejects(strict=True) as r:
        manager.target_position_slider.value = target
        for s in sliders[:1] if kind != "structure" else sliders:
            if s.min <= a and b <= s.max:
                s.value = (a, b)
        manager.add_button.click()
    if not r.ok:
        done()
        return
    prompts = manager.get_prompts(tag="prot")
    if kind == "structure":
        check(len(prompts) <= 1, "One Add click creates several structure prompts", "tracks: one structure prompt per click", 1, len(prompts))
        for _, (_, ranges, values) in prompts.items():
            for (s, e), value in zip(ranges, values):
                if pdb_numbers:
                    continue
                want = torch.as_tensor(chain.atom37_positions[s: e + 1])
                got = torch.as_tensor(np.asarray(value))
                check(got.shape == want.shape and bool(torch.allclose(torch.nan_to_num(got), torch.nan_to_num(want), atol=1e-4)),
                      "The structure prompt holds other coordinates than the selected residues", "tracks: structure prompt coordinates", [s, e], list(got.shape))
        done()
        return
    if target + (b - a) >= length:
        check(len(prompts) == 0, "A selection that does not fit in the prompt is added", "tracks: selection that does not fit", 0, len(prompts))
        done()
        return
    check(len(prompts) == 1, "Add To Prompt does not add exactly one prompt", "tracks: one prompt per click", 1, len(prompts))
    for _, (_, ranges, values) in prompts.items():
        got = list(values[0])
        if kind.startswith("ss"):
            want = [ss3_plot_index_to_letter(int(v)) for v in data[a: b + 1]]
        else:
            want = [float(v) for v in data[a: b + 1]]
            got = [float(v) for v in got]
        check(list(ranges) == [(a, b)] and got == want, "The prompt holds other values than the selected range of the track", f"tracks: {kind.split('_')[0]} prompt values",
              want, got)
    done()


def mode_preview(p):
    n = p.int(1, 16)
    seq = letters(p, n)
    ss = "".join(p.pick("HEC_") for _ in range(n)) if p.bool() else None
    sasa = [p.pick([None, 1.5, 20.25, 0.0, 7]) for _ in range(n)] if p.bool() else None
    coords = None
    if p.bool():
        coords = torch.full((n, 37, 3), float("nan"))
        present = [p.bool() for _ in range(n)]
        for i, on in enumerate(present):
            if on:
                coords[i, :3] = float(i)
    notes = [FunctionAnnotation(label="kinase", start=1, end=min(n, 3))] if p.bool() else None
    protein = ESMProtein(sequence=seq, secondary_structure=ss, sasa=sasa, coordinates=coords, function_annotations=notes)
    harness.note("settings", dict(sequence=seq, secondary_structure=ss, sasa=sasa, coordinates=None if coords is None else present))
    with harness.rejects(strict=True) as r:
        text = sasa_to_text(sasa)
        back = text_to_sasa(text)
        ctext = coordinates_to_text(coords)
        ftext = function_annotations_to_text(notes or [])
    if not r.ok:
        return
    if sasa is not None:
        want = [None if v is None else float(v) for v in sasa]
        check(back == want, "SASA values change when they are written as text and read back", "preview: SASA text round trip", want, back)
    if coords is not None:
        check(len(ctext) == n and [c == "✓" for c in ctext] == present, "The structure line marks other residues than those with coordinates",
              "preview: structure text", present, ctext)
    check(ftext.count("\n") + 1 == len(notes or [""]) or not notes, "The function text has another number of lines than annotations", "preview: function text")
    with harness.rejects(strict=True) as r:
        ui = create_esm3_prompt_preview(protein)
    if not r.ok:
        return
    areas = find(ui, widgets.Textarea)
    save = find(ui, widgets.Button, "Save Changes")[0]
    field = p.pick(["sequence", "secondary_structure", "sasa"])
    right_length = p.bool() or p.bool()
    m = n if right_length else n + p.pick([1, -1 if n > 1 else 1])
    new_value = {"sequence": letters(p, m), "secondary_structure": "".join(p.pick("HEC") for _ in range(m)),
                 "sasa": ",".join(p.pick(["1.00", "2.50", "_"]) for _ in range(m))}[field]
    harness.note("edit", dict(field=field, value=new_value, right_length=right_length))
    mark = len(said())
    with harness.rejects(strict=True) as r:
        areas[{"sequence": 0, "secondary_structure": 2, "sasa": 3}[field]].value = new_value
        save.click()
    if not r.ok:
        return
    got = {"sequence": protein.sequence, "secondary_structure": protein.secondary_structure, "sasa": protein.sasa}[field]
    why = "The user edits the prompt in this box. An edit that is dropped, or saved with the wrong length, changes what the model is asked."
    if right_length:
        want = text_to_sasa(new_value) if field == "sasa" else new_value
        if sasa is not None or field == "sasa":
            check(got == want, "No edit of the prompt preview is saved while the SASA box holds values", "preview: edit is saved while the SASA box holds values",
                  want, got, why)
        else:
            check(got == want, f"An edit of the {field} box with the right length is not saved to the prompt", f"preview: valid {field} edit is saved", want, got, why)
    else:
        old = {"sequence": seq, "secondary_structure": ss, "sasa": sasa}[field]
        check(got == old and "Invalid length" in said()[mark:], f"An edit of the {field} box with the wrong length is saved or not reported",
              f"preview: {field} edit of the wrong length is refused", old, got, why)


def mode_results(p):
    modality = p.pick(["sequence", "sasa", "secondary_structure", "structure", "function"])
    harness.feature("results", modality)
    count = p.int(1, 7)
    per_page = p.int(1, 4)
    n = p.int(2, 10)
    samples = []
    for i in range(count):
        coords = torch.zeros((n, 37, 3)) + torch.arange(n).reshape(n, 1, 1) * 3.8 + i
        samples.append(ESMProtein(sequence=letters(p, n), secondary_structure="".join(p.pick("HEC") for _ in range(n)),
                                  sasa=[float(p.int(0, 200)) for _ in range(n)], coordinates=coords,
                                  function_annotations=[FunctionAnnotation(label=p.pick(["kinase", "binding", "IPR000719"]), start=1, end=min(n, 2 + i % 3))],
                                  plddt=torch.full((n,), 0.5 + 0.05 * i), ptm=torch.tensor(0.1 * (i + 1))))
    copied = []
    use_callback = p.bool() or p.bool()
    harness.note("settings", dict(modality=modality, samples=count, items_per_page=per_page, residues=n, sequences=[s.sequence for s in samples]))
    with harness.rejects(strict=True) as r:
        ui = results_visualizer.create_results_visualizer(modality, samples, items_per_page=per_page,
                                                          copy_to_prompt_callback=(lambda track, value: copied.append((track, value))) if use_callback else None,
                                                          include_title=p.bool())
    if not r.ok:
        done()
        return
    pages = (count + per_page - 1) // per_page
    labels = [w for w in find(ui, widgets.Label) if w.value.startswith("Page ")]
    why = "The user picks a generated protein from these pages. A page or button that belongs to another protein hands over the wrong design."
    if pages > 1:
        check(labels and labels[0].value == f"Page 1 of {pages}", "The results view shows another page count than the samples need", "results: page count",
              f"Page 1 of {pages}", labels[0].value if labels else None, why)
        nxt, prev = find(ui, widgets.Button, "Next")[0], find(ui, widgets.Button, "Previous")[0]
        page = 1
        for _ in range(p.int(0, 5)):
            forward = p.bool() or p.bool()
            with harness.rejects(strict=True) as r:
                (nxt if forward else prev).click()
            if not r.ok:
                done()
                return
            page = min(pages, page + 1) if forward else max(1, page - 1)
        check(labels[0].value == f"Page {page} of {pages}" and prev.disabled == (page == 1) and nxt.disabled == (page == pages),
              "Next and Previous leave the results view on another page than the clicks lead to", "results: navigation", f"Page {page} of {pages}", labels[0].value, why)
    else:
        page = 1
    shown = samples if modality != "structure" else sorted(samples, key=lambda s: s.ptm.item(), reverse=True)
    items = shown[(page - 1) * per_page: page * per_page]
    buttons = find(ui, widgets.Button, "Copy to Prompt")
    if use_callback and buttons and len(buttons) == len(items):
        i = p.int(0, len(buttons) - 1)
        with harness.rejects(strict=True) as r:
            buttons[i].click()
        if r.ok and copied:
            track, value = copied[-1]
            want = {"sequence": items[i].sequence, "sasa": items[i].sasa, "secondary_structure": items[i].secondary_structure,
                    "structure": items[i].coordinates, "function": items[i].function_annotations}[modality]
            same = bool(torch.equal(value, want)) if isinstance(want, torch.Tensor) and isinstance(value, torch.Tensor) else value == want
            # One check name for every track and page: they share the button's code.
            check(same, "Copy to Prompt hands over another protein than the one next to the button", "results: copy to prompt (secondary_structure)",
                  f"item {i} of the page", "another item" if not isinstance(value, str) else value, why)
    done()


def mode_helpers(p):
    kind = p.pick(["ranges", "colors", "index", "download", "draw", "annotator"])
    harness.feature("helpers", kind)
    if kind == "ranges":
        parts = [(p.int(0, 50), p.int(0, 50), p.bool()) for _ in range(p.int(1, 4))]
        text = ",".join(f"{a}-{b}" if rng else f"{a}" for a, b, rng in parts)
        if p.int(0, 5) == 0:
            text = p.pick(["", "a-b", "1-", "1-2-3", " 4 - 6 ", "-3"])
            with harness.rejects() as r:
                convert_range_string_to_list_of_ranges(text)
            return
        with harness.rejects(strict=True) as r:
            got = convert_range_string_to_list_of_ranges(text)
        if r.ok:
            want = [(a, b) if rng else (a, a) for a, b, rng in parts]
            check(got == want, "A range string is read as other ranges", "helpers: range string", want, got)
    elif kind == "colors":
        rgb = tuple(p.int(0, 255) for _ in range(3))
        alpha = p.pick([1.0, 0.5, 0.0])
        with harness.rejects(strict=True) as r:
            text = rgba_tuple_to_hex(rgb)
            back = hex_to_rgba_tuple(text, alpha)
            from_float = rgba_tuple_to_hex(tuple(c / 255 for c in rgb))
            html = rgba_tuple_to_rgba_html_string(back)
        if r.ok:
            check(back == (*rgb, alpha), "A color changes when it is written as hex text and read back", "helpers: color round trip", (*rgb, alpha), back,
                  why="Prompt segments are told apart by color.")
            check(html == f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha})", "The HTML color text differs from the color", "helpers: color HTML", None, html)
            near = hex_to_rgba_tuple(from_float)
            check(all(abs(a - b) <= 1 for a, b in zip(near[:3], rgb)), "A color given as fractions becomes another hex color", "helpers: color from fractions", rgb, near[:3])
    elif kind == "index":
        chain, _ = esmgen.chain(p, min_len=1, max_len=12)
        i = p.int(0, len(chain) - 1)
        j = p.int(i, len(chain) - 1)
        harness.note("settings", dict(residue_index=chain.residue_index.tolist(), zero_range=[i, j]))
        with harness.rejects(strict=True) as r:
            lo, hi = indexing.get_pdb_index_min_max(chain)
            pdb = indexing.zero_range_to_pdb_range((i, j), chain)
            back = indexing.pdb_range_to_zero_range(pdb, chain)
        if r.ok:
            numbers = chain.residue_index
            check((lo, hi) == (numbers.min(), numbers.max()), "The PDB number range of a chain is wrong", "helpers: PDB number range",
                  [int(numbers.min()), int(numbers.max())], [int(lo), int(hi)])
            first = (int(np.argmax(numbers == numbers[i])), int(np.argmax(numbers == numbers[j])))
            check(tuple(int(v) for v in back) == first, "A residue range changes when it is converted to PDB numbers and back", "helpers: index round trip",
                  first, [int(v) for v in back])
        with harness.rejects() as r:
            indexing.pdb_index_to_zero_index(int(chain.residue_index.max()) + 5, chain)
        check(not r.ok, "A PDB number that is not in the chain is converted to a position", "helpers: unknown PDB number is refused", "an error", "a position")
    elif kind == "download":
        n = p.int(1, 8)
        proteins = []
        for i in range(p.int(1, 3)):
            full = p.bool()
            proteins.append(ESMProtein(sequence=letters(p, n), secondary_structure="H" * n if full else None, sasa=[1.0] * n if full else None,
                                       coordinates=torch.rand(n, 37, 3) if full else None, plddt=torch.rand(n) if full else None,
                                       ptm=torch.tensor(0.5) if full else None,
                                       function_annotations=[FunctionAnnotation(label="kinase", start=1, end=n)] if full else None))
        name = p.pick(["results.json", "a b.json", "x"])
        with harness.rejects(strict=True) as r:
            button = create_download_results_button(proteins, name)
            one = json.loads(serialize_protein(proteins[0]))
            raw = create_download_button_from_buffer(b"\x00\x01binary", "f.bin", description="Get")
        if not r.ok:
            return
        payload = re.search(r'href="data:text/json;base64,([^"]*)"', button.value)
        check(payload is not None and f'download="{name}"' in button.value, "The download button has no JSON payload or another file name", "helpers: download link",
              name, button.value[:200])
        if payload:
            decoded = [json.loads(s) for s in json.loads(base64.b64decode(payload.group(1)))]
            check([d["sequence"] for d in decoded] == [q.sequence for q in proteins], "The downloaded JSON holds other sequences than the results",
                  "helpers: downloaded sequences", [q.sequence for q in proteins], [d["sequence"] for d in decoded])
        check(one["sequence"] == proteins[0].sequence and (one["coordinates"] is None) == (proteins[0].coordinates is None), "serialize_protein drops a field",
              "helpers: serialized protein")
        check(base64.b64encode(b"\x00\x01binary").decode() in raw.value and "application/octet-stream" in raw.value, "The binary download button holds other bytes",
              "helpers: binary download")
        if proteins[0].coordinates is not None:
            with harness.rejects(strict=True) as r:
                pdb = protein_to_pdb_buffer(proteins[0])
            if r.ok:
                check(pdb.count(b" CA ") == n, "The PDB download has another number of residues than the protein", "helpers: PDB download", n, pdb.count(b" CA "))
    elif kind == "draw":
        n = p.int(1, 30)
        categories = ["a", "b", "c"][: p.int(1, 3)]
        data = [p.int(0, len(categories) - 1) for _ in range(n)] if p.bool() else [p.int(0, 100) / 10 for _ in range(n)]
        ranges = [(min(n - 1, p.int(0, n - 1)), n - 1, p.pick(["red", "#00ff00"]))] if p.bool() else []
        out = widgets.Output()
        harness.note("settings", dict(data=data, categories=categories, highlighted_ranges=ranges))
        with harness.rejects(strict=True) as r:
            named = {"a": "white"} if p.bool() else {}
            legend = p.bool()
            draw_data_array(out, data_array=data, categories=categories if isinstance(data[0], int) else [], category_color_mapping=named,
                            use_legend=legend, highlighted_ranges=ranges, randomize_cmap=p.bool(), normalize_cmap=p.bool())
            drawing = plt.gcf()
            text, width, printed = "x" * p.int(0, 200), p.pick([70, 10]), io.StringIO()
            with contextlib.redirect_stdout(printed):
                wrapped_print(text, width=width)
            lines = printed.getvalue().splitlines()
            check("".join(lines) == text and all(len(line) <= width for line in lines), "wrapped_print drops characters or prints lines that are too long",
                  "helpers: wrapped print", (text, width), lines)
        drawn = r.ok
        if p.bool():
            notes = [FunctionAnnotation(label=p.pick(["IPR000719", "kinase", "IPR001245"]), start=1 + i, end=min(n, 2 + 2 * i)) for i in range(p.int(0, 3)) if 1 + i <= n]
            with harness.rejects(strict=True) as r:
                image = draw_function_annotations(notes, n)
            if r.ok:
                check(bytes(image.value[:4]) == b"\x89PNG", "The function annotation drawing is not a PNG image", "helpers: function drawing")
        if p.bool():
            chain, _ = esmgen.chain(p, min_len=2, max_len=8)
            with harness.rejects(strict=True) as r:
                draw_protein_structure(widgets.Output(), chain, highlighted_ranges=[(0, len(chain) - 1, "red")] if p.bool() else [])
        if drawn:  # last, because the color bar is often wrong
            check_track(drawing, data, categories if isinstance(data[0], int) else [], named, legend, ranges)
        done()
    else:
        length = p.int(1, 30)
        added, deleted = [], []
        with harness.rejects(strict=True) as r:
            ui = create_function_annotator(length, added.append, deleted.append)
        if not r.ok:
            done()
            return
        texts = find(ui, widgets.Text) + find(ui, widgets.Combobox)
        sliders = find(ui, widgets.IntRangeSlider)
        buttons = find(ui, widgets.Button)
        word = p.pick(["kinase", "zinc", "IPR000719", "not a keyword", ""])
        harness.note("settings", dict(protein_length=length, keyword=word))
        with harness.rejects(strict=True) as r:
            for t in texts[:1]:
                t.value = word
            if sliders:
                a = p.int(sliders[0].min, sliders[0].max)
                sliders[0].value = (a, min(sliders[0].max, a + p.int(0, 5)))
            for b in buttons[:1]:
                b.click()
        if r.ok:
            for ann in added:
                check(1 <= ann.start <= ann.end <= length, "The function annotator adds an annotation outside the protein", "helpers: annotation range",
                      f"1..{length}", [ann.start, ann.end])
            for b in find(ui, widgets.Button, "Delete")[:1]:
                with harness.rejects(strict=True):
                    b.click()
        done()


PDB_ATOMS = [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]


def pdb_text(seq, chain_id="A", start=1):
    from esm.utils import residue_constants as rc

    lines, serial = [], 1
    for i, aa in enumerate(seq):
        for k, (name, element) in enumerate(PDB_ATOMS):
            x, y, z = 3.8 * i + 0.5 * k, 1.0 * k, 0.3 * i
            lines.append(f"ATOM  {serial:5d}  {name:<3s} {rc.restype_1to3[aa]} {chain_id}{start + i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00          {element:>2s}")
            serial += 1
    return "\n".join(lines + ["END", ""])


def mode_importer(p):
    why = "The reference proteins of a prompt come from this list."
    limit = p.pick([None, None, 1, 2])
    autoload = p.bool()
    importer = ProteinImporter(max_proteins=limit, autoload=autoload)
    workspace, model, steps = {}, [], []

    def add(name):
        if limit and len(model) >= limit:
            return
        if workspace.get(name):
            model.append((name, workspace[name]))

    for step in range(p.int(1, 5)):
        action = p.pick(["upload", "upload", "add", "add", "remove", "bad", "missing"])
        if action in ("upload", "bad"):
            seq = letters(p, p.int(2, 8))
            name = f"file{step}.pdb"
            content = pdb_text(seq, p.pick(["A", "B"])) if action == "upload" else p.pick(["", "not a pdb file", "ATOM broken"])
            steps.append(f"upload {name} ({seq if action == 'upload' else repr(content)})")
            with harness.rejects(strict=True) as r:
                importer.pdb_uploader.value = ({"name": name, "type": "", "size": len(content), "content": content.encode(), "last_modified": STAMP},)
            if not r.ok:
                return
            if not (limit and len(model) >= limit):
                workspace[name] = seq if action == "upload" else ""
                if autoload:
                    add(name)
        elif action in ("add", "missing"):
            name = "missing.pdb" if action == "missing" or not workspace else p.pick(sorted(workspace))
            steps.append(f"add {name}")
            mark = len(said())
            before = len(model)
            with harness.rejects(strict=True) as r:
                importer.pdb_id_input.value = name
                importer.pdb_chain_input.value = "detect"
                importer.pdb_id_add_button.click()
            if not r.ok:
                return
            add(name)
            if len(model) == before:
                check("Error" in said()[mark:], "Adding a protein that cannot be added shows no error", "importer: failed add is reported", "an error", said()[mark:])
        else:
            buttons = find(importer.entries_box, widgets.Button, "Remove")
            if not buttons:
                continue
            i = p.int(0, len(buttons) - 1)
            name = find(importer.entries_box.children[i], widgets.Label)[0].value.split(" Chain:")[0]
            steps.append(f"remove row {i} ({name})")
            with harness.rejects(strict=True) as r:
                buttons[i].click()
            if not r.ok:
                return
            # the importer removes every protein with this name
            model[:] = [m for m in model if m[0] != name]
    harness.note("settings", dict(max_proteins=limit, autoload=autoload, steps=steps))
    got = [(name.split(" Chain:")[0], chain.sequence) for name, chain in importer.protein_list]
    check(got == model, "The importer lists other proteins than the uploads, additions and removals leave", "importer: protein list", model, got, why)
    check(limit is None or len(got) <= limit, "The importer holds more proteins than its maximum", "importer: maximum", limit, len(got), why)
    rows = len(find(importer.entries_box, widgets.Button, "Remove"))
    check(rows == len(got), "The importer shows another number of rows than it has proteins", "importer: rows match the protein list", len(got), rows,
          "The user sees a reference protein in the list that the prompt selector no longer offers.")
    with harness.rejects(strict=True):
        importer.toggle_no_protein({"new": True})
        importer.toggle_no_protein({"new": False})


class StandIn(ESM3InferenceClient):
    """A client that records its calls and returns a fixed protein."""

    def __init__(self):
        self.calls = []

    def generate(self, input, config):
        self.calls.append((input, config))
        n = len(input)
        return ESMProtein(sequence="A" * n, coordinates=torch.zeros(n, 37, 3) + torch.arange(n).reshape(n, 1, 1) * 3.8, secondary_structure="C" * n,
                          sasa=[1.0] * n, function_annotations=[], plddt=torch.full((n,), 0.9), ptm=torch.tensor(0.8))

    def batch_generate(self, inputs, configs):
        return [self.generate(i, c) for i, c in zip(inputs, configs)]

    def encode(self, input):
        raise NotImplementedError

    def decode(self, input):
        raise NotImplementedError

    def logits(self, input, config=None):
        raise NotImplementedError

    def forward_and_sample(self, input, sampling_configuration):
        raise NotImplementedError

    @property
    def raw_model(self):
        raise NotImplementedError


def mode_views(p):
    kind = p.pick(["prediction", "inverse", "login"])
    harness.feature("views", kind)
    client = StandIn()
    if kind == "login":
        container = ClientInitContainer()
        saved = os.environ.pop("ESM_API_KEY", None)
        try:
            with harness.rejects(strict=True) as r:
                ui = create_login_ui(container)
                for w in find(ui, widgets.Dropdown) + find(ui, widgets.RadioButtons) + find(ui, widgets.ToggleButtons):
                    options = list(w.options)
                    w.value = options[p.int(0, len(options) - 1)] if not isinstance(options[0], tuple) else options[p.int(0, len(options) - 1)][1]
                for b in find(ui, widgets.Button)[: p.int(0, 3)]:
                    b.click()
            if r.ok and container.client_init_callback is None:
                with harness.rejects(ValueError) as r2:
                    container()
                check(not r2.ok, "A client container without a client returns something", "views: no client before login", "ValueError", "a value")
        finally:
            if saved is not None:
                os.environ["ESM_API_KEY"] = saved
        done()
        return
    seq = letters(p, p.int(2, 10))
    with harness.rejects(strict=True) as r:
        ui = create_prediction_ui(client) if kind == "prediction" else create_inverse_folding_ui(client)
    if not r.ok:
        done()
        return
    harness.note("settings", dict(view=kind, sequence=seq))
    with harness.rejects(strict=True) as r:
        if kind == "prediction":
            for t in find(ui, widgets.Textarea) + find(ui, widgets.Text):
                if not t.disabled and "PDB" not in (t.description or "") and "Chain" not in (t.description or ""):
                    t.value = seq
                    break
        uploads = find(ui, widgets.FileUpload)
        if uploads and (kind == "inverse" or p.bool()):
            content = pdb_text(seq)
            uploads[0].value = ({"name": "up.pdb", "type": "", "size": len(content), "content": content.encode(), "last_modified": STAMP},)
        for w in find(ui, widgets.Checkbox):
            if p.bool():
                w.value = not w.value
        for b in find(ui, widgets.Button):
            if not b.disabled and b.description not in ("Remove", "Add"):
                b.click()
    if r.ok:
        for protein, config in client.calls:
            check(isinstance(protein, ESMProtein) and len(protein) == len(seq), "The view sends a protein of another length than the one that it shows",
                  f"views: {kind} request", len(seq), len(protein) if isinstance(protein, ESMProtein) else type(protein).__name__)
            if kind == "inverse":
                check(protein.sequence is None and protein.coordinates is not None, "Inverse folding sends the sequence, or no structure, to the model",
                      "views: inverse folding hides the sequence", "coordinates only", dict(sequence=protein.sequence, coordinates=protein.coordinates is not None))
    done()


class ForgeStandIn(ESM3ForgeInferenceClient):
    """A Forge client that never connects: it records its calls and returns proteins that differ per sample."""

    def __init__(self, model="esm3-open"):
        self.model = model
        self.calls = []

    def batch_generate(self, inputs, configs):
        self.calls.append((list(inputs), list(configs)))
        out = []
        for k, protein in enumerate(inputs):
            n = len(protein)
            out.append(ESMProtein(sequence=LETTERS[k % 20] * n, coordinates=torch.zeros(n, 37, 3) + torch.arange(n).reshape(n, 1, 1) * 3.8 + k,
                                  secondary_structure="HEC"[k % 3] * n, sasa=[float(k)] * n,
                                  function_annotations=[FunctionAnnotation(label="kinase", start=1, end=1 + k % n)],
                                  plddt=torch.full((n,), 0.9), ptm=torch.tensor(0.9 - 0.05 * k)))
        return out


def mode_generation(p):
    why = "This view builds the prompt, sends it to the model and takes a result back into the prompt. An error in one step changes the design that the user gets."
    client = ForgeStandIn()
    if p.int(0, 7) == 0:
        # the launcher on its own, with a client that it does not support
        n = p.int(1, 6)
        harness.feature("generation", "unsupported client")
        with harness.rejects(strict=True) as r:
            ui = create_esm3_generation_launcher(ESMProtein(sequence="_" * n), client=StandIn())
            find(ui, widgets.Button, "Generate")[0].click()
        if r.ok:
            check("Invalid client type" in said(), "The launcher does not report a client that it does not support", "generation: unsupported client is reported")
        done()
        return
    seq = letters(p, p.int(7, 12))
    length = p.int(len(seq), 20)
    a = p.int(0, len(seq) - 1)
    b = min(len(seq) - 1, a + p.int(0, 5))
    target = p.int(0, length - 1 - (b - a))
    track = p.pick(["sequence", "structure", "secondary_structure", "sasa", "function"])
    samples = p.int(1, 4)
    temperature = p.pick([1.0, 0.0, 0.7])
    pick = p.int(0, samples - 1)
    with_motif = p.bool() or p.bool()
    harness.note("settings", dict(reference=seq, prompt_length=length, motif=[a, b] if with_motif else None, target=target, track=track, samples=samples,
                                  temperature=temperature, copied_sample=pick))
    with harness.rejects(strict=True) as r:
        ui = create_generation_ui(client)
        if with_motif:
            content = pdb_text(seq)
            find(ui, widgets.FileUpload)[0].value = ({"name": "ref.pdb", "type": "", "size": len(content), "content": content.encode(), "last_modified": STAMP},)
            find(ui, widgets.Text, "PDB ID:")[0].value = "ref.pdb"
            find(ui, widgets.Text, "Chain:")[0].value = "A"
            find(ui, widgets.Button, "Add")[0].click()
        find(ui, widgets.IntText)[0].value = length
        find(ui, widgets.Button, "Confirm")[0].click()
    if not r.ok:
        done()
        return
    want = ["_"] * length
    if with_motif:
        accordions = find(ui, widgets.Accordion)
        if not accordions:
            check(False, "No motif selector appears after a reference protein is uploaded", "generation: selector appears", why=why)
        panel = accordions[0].children[0]
        with harness.rejects(strict=True) as r:
            find(panel, widgets.IntRangeSlider)[0].value = (a, b)
            find(panel, widgets.IntSlider, "Target Start Position in Prompt:")[0].value = target
            find(panel, widgets.Button, "Add To Prompt")[0].click()
        if not r.ok:
            done()
            return
        want[target: target + b - a + 1] = seq[a: b + 1]
    want = "".join(want)
    with harness.rejects(strict=True) as r:
        find(ui, widgets.Button, "Compile Prompt")[0].click()
    if not r.ok:
        done()
        return
    areas = find(ui, widgets.Textarea)
    check(areas and areas[0].value == want, "The prompt preview shows another sequence than the motif at its target position", "generation: compiled prompt in the preview",
          want, areas[0].value if areas else None, why)
    with harness.rejects(strict=True) as r:
        find(ui, widgets.Dropdown, "Track:")[0].value = track
        find(ui, widgets.IntSlider, "Num Samples:")[0].value = samples
        find(ui, widgets.FloatSlider, "Temperature:")[0].value = temperature
        steps_slider = find(ui, widgets.IntSlider, "Num Steps:")[0]
        steps = p.int(1, steps_slider.max)
        steps_slider.value = steps
        find(ui, widgets.Button, "Generate")[0].click()
    if not r.ok:
        done()
        return
    check(len(client.calls) == 1, "One click on Generate does not call the model once", "generation: one call per click", 1, len(client.calls), why)
    inputs, configs = client.calls[0]
    check(len(inputs) == samples and all(q.sequence == want for q in inputs), "The model gets another prompt, or another number of samples, than the view shows",
          "generation: request", dict(samples=samples, sequence=want), dict(samples=len(inputs), sequence=inputs[0].sequence if inputs else None), why)
    cfg = configs[0]
    check((cfg.track, cfg.num_steps, cfg.temperature) == (track, steps, temperature), "The model gets other generation settings than the sliders show",
          "generation: settings", [track, steps, temperature], [cfg.track, cfg.num_steps, cfg.temperature], why)
    if track == "function":
        check(steps == 1, "The function track allows more than one step", "generation: function track takes one step", 1, steps, why)
    buttons = find(ui, widgets.Button, "Copy to Prompt")
    if track == "sequence" and len(buttons) == samples:
        with harness.rejects(strict=True) as r:
            buttons[pick].click()
        if r.ok:
            areas = find(ui, widgets.Textarea)
            got = areas[0].value if areas else None
            check(got == LETTERS[pick % 20] * length, "Copy to Prompt puts another sample into the prompt than the one next to the button",
                  "results: copy to prompt (secondary_structure)", LETTERS[pick % 20] * length, got, why)
    done()


RUN = {"manager": mode_manager, "sequence": mode_sequence, "tracks": mode_tracks, "preview": mode_preview, "results": mode_results, "helpers": mode_helpers,
       "importer": mode_importer, "views": mode_views, "generation": mode_generation}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    PRINTED.seek(0)
    PRINTED.truncate()
    with contextlib.redirect_stdout(PRINTED):
        RUN[mode](p)


def seeds():
    """Per mode, inputs of several lengths: the last byte picks the mode."""
    fills = [bytes(40)] + [bytes((19 * j + 41 * k + j * k) % 256 for j in range(60 + 20 * (k % 5))) for k in range(14)]
    return [fill + bytes([m]) for m in range(len(MODES)) for fill in fills]


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=seeds)
