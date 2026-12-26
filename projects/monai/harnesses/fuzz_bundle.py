#!/usr/bin/env python3
"""Fuzz MONAI bundles: a configuration must resolve to what it says, and bundle commands must do what they report.

A bundle describes a whole model (network, data, training) in JSON or YAML files with references
(``@id``), macros (``%id``), expressions (``$...``) and components (``_target_``). A reference that
resolves to the wrong item builds a different model with no error. The configurations here are
built from a fixed list of harmless components and expressions (never from raw fuzzer bytes, since
the parser evaluates expressions), together with the value each item must have.

1. ``resolve``: a random nested configuration. Every item of the parsed content is compared with the
   value the harness computed while it wrote the configuration: absolute and relative references,
   macros, expressions, components, disabled components, both id separators, dotted access, edits
   before parsing, and a JSON or YAML round trip.
2. ``files``: several configuration files merged in order, ``+`` merge keys, macros that read another
   file, ``split_path_id``, ``update_kwargs`` and ``load_bundle_config`` on a folder and on a zip file.
3. ``refused``: a circular reference, a missing reference, a relative id above the root and a duplicate
   key must be refused with an error, not resolved to something.
4. ``workflow``: ``ConfigWorkflow``, ``create_workflow`` and ``run`` evaluate the ``initialize``, ``run``
   and ``finalize`` sections in order, once per call, with overrides applied; ``check_properties``
   lists exactly the missing required properties.
5. ``bundle``: ``init_bundle`` writes a loadable bundle, ``verify_net_in_out`` accepts a network exactly
   when its channels match the metadata, ``verify_metadata`` accepts metadata exactly when it fits the
   schema, ``ckpt_export`` writes a TorchScript model and ``onnx_export`` an ONNX model that compute what the network computes, and
   ``load`` returns the saved weights.
8. ``pythonic``: a ``PythonicWorkflow`` subclass reads a property from a set value, then the cached
   value, then the metadata, then its ``get_<name>`` method, which runs once until the next
   ``initialize``; ``check_properties`` lists the missing required properties.
7. ``hub``: the bundle listings (``get_all_bundles_list``, ``get_bundle_versions``, ``get_bundle_info``) against a
   model list served by the harness: the latest version is the highest version number. ``download`` from
   a local zip file gives the files of the bundle.
9. ``tracking``: ``ConfigWorkflow.patch_bundle_tracking`` adds the tracking handler to each engine that the
   configuration has, fills only the settings that are missing, and saves the executed configuration at the
   place that ``save_execute_config`` names.
6. ``helpers``: ``_get_fake_spatial_shape``, ``resolve_relative_ids``, ``match_refs_pattern``,
   ``_list_latest_versions``, ``_examine_monai_version`` and the component locator.
10. ``dots``: dot access and bracket access to a configuration (``parser.a.b[0].c``): reads, writes, deletes,
    container methods, copies and access through a reference, against a plain model of the same steps.
"""

import contextlib
import copy
import datetime
import fractions
import functools
import io
import json
import logging
import math
import os
import shutil
import tempfile
import warnings
import zipfile

from biofuzz import harness
import numpy as np
import yaml

with harness.instrumented_imports("monai"):
    import torch

    import monai
    from monai.bundle import ConfigParser, ConfigWorkflow, ReferenceResolver, create_workflow, load_bundle_config
    from monai.bundle import scripts
    from monai.bundle.config_item import ComponentLocator, ConfigComponent, ConfigExpression, ConfigItem
    from monai.bundle.properties import InferProperties, MetaProperties, TrainProperties
    from monai.transforms import ScaleIntensity

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)

MODES = ["resolve", "files", "refused", "workflow", "bundle", "helpers", "hub"]
WORK = tempfile.mkdtemp(prefix="fuzz_bundle_")
WHY = ("A bundle configuration defines the network, the data and the training of a model. An item that resolves to a different "
       "value than the file says builds a different model, with no error.")
KEYS = ["a", "ab", "b", "lr", "net", "data", "k1", "dims", "A", "opt", "x_y", "a1"]
STRINGS = ["", "adam", "user@host", "a@b", "50%", "x::y", "tr ue", "None", "@ a", "100$"]


def check(cond, summary, name, expected=None, got=None, why=WHY):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=why)


def same(got, want):
    """Deep equality that also compares types of numbers, and the settings of components."""
    if isinstance(want, ScaleIntensity):
        return isinstance(got, ScaleIntensity) and (got.minv, got.maxv) == (want.minv, want.maxv)
    if isinstance(want, functools.partial):
        return isinstance(got, functools.partial) and got.func is want.func and got.keywords == want.keywords
    if isinstance(want, dict):
        return isinstance(got, dict) and set(got) == set(want) and all(same(got[k], v) for k, v in want.items())
    if isinstance(want, (list, tuple)):
        return type(got) is type(want) and len(got) == len(want) and all(same(g, w) for g, w in zip(got, want))
    if isinstance(want, float) and isinstance(got, float) and math.isnan(want):
        return math.isnan(got)
    if isinstance(want, type(math)) or callable(want):
        return got is want
    return type(got) is type(want) and got == want


def show(value):
    return repr(value)[:600]


DROP = object()  # a disabled component inside a list or a dictionary is left out of its parent


class Model:
    """Writes a configuration and, next to it, the value that each id must resolve to."""

    def __init__(self, p, extra_file=None):
        self.p = p
        self.values = {}  # id -> expected value (DROP for a disabled component)
        self.raws = {}  # id -> the configuration at that id, as the parser holds it after macros
        self.has_math = False
        self.extra_file = extra_file  # (path, content) of a second file for file macros
        self.features = set()

    def ids(self, test):
        return [i for i, v in self.values.items() if v is not DROP and test(v)]

    def ref_text(self, target, here, symbol="@"):
        """A reference to ``target`` written at id ``here``: absolute or relative, with either separator."""
        sep = self.p.pick(["::", "#"])
        t, h = target.split("::"), here.split("::")
        common = 0
        while common < min(len(t), len(h) - 1) and t[common] == h[common]:
            common += 1
        if common and self.p.bool():  # relative: go up from the current item to the shared parent
            self.features.add("relative")
            return symbol + sep * (len(h) - common) + sep.join(t[common:])
        return symbol + sep.join(t)

    def number_ref(self, here):
        ids = self.ids(lambda v: type(v) in (int, float) and math.isfinite(v))
        if not ids:
            return None
        return self.p.pick(ids)

    def literal(self):
        p = self.p
        kind = p.int(0, 6)
        if kind == 0:
            return p.int(-5, 40)
        if kind == 1:
            return p.pick([0.0, 0.5, 1e-4, -2.25, 3.0])
        if kind == 2:
            return p.pick(STRINGS)
        if kind == 3:
            return p.bool()
        if kind == 4:
            return None
        if kind == 5:
            return [p.int(0, 9) for _ in range(p.int(0, 4))]
        return p.int(1, 6)

    def expression(self, here):
        """An expression from a fixed list, and its value computed directly."""
        p = self.p
        a, b = self.number_ref(here), self.number_ref(here)
        lists = self.ids(lambda v: type(v) is list and all(type(x) is int for x in v))
        kind = p.int(0, 13)
        self.features.add(("expr", kind))
        if a is None or kind == 0:
            x, y = p.int(0, 9), p.int(0, 9)
            return f"${x} + {y} * 2", x + y * 2
        ra, rb = self.ref_text(a, here), self.ref_text(b, here)
        va, vb = self.values[a], self.values[b]
        if kind == 1:
            return f"${ra} + {rb}", va + vb
        if kind == 2:
            return f"${ra} * 3 - 1", va * 3 - 1
        if kind == 3:
            return f"$max({ra}, {rb})", max(va, vb)
        if kind == 4:
            return f"$[{ra}, {rb}]", [va, vb]
        if kind == 5:
            return "${'k': " + ra + "}", {"k": va}
        if kind == 6:
            return f"${ra} > {rb}", va > vb
        if kind == 7:
            return f"$'p_' + str({ra})", "p_" + str(va)
        if kind == 8:
            return f"$np.float64({ra}).item() * 2", float(va) * 2
        if kind == 9:
            return f"$torch.tensor([{ra}, {rb}]).shape[0] + monai.utils.ensure_tuple({ra})[0]", 2 + va
        if kind == 10 and self.has_math:
            return f"$math.floor({ra}) + math.floor({rb})", math.floor(va) + math.floor(vb)
        if lists:
            lst = p.pick(lists)
            rl, vl = self.ref_text(lst, here), self.values[lst]
            if kind == 11:
                return f"$len({rl}) + sum({rl})", len(vl) + sum(vl)
            if kind == 12:
                return f"$[x * 2 for x in {rl}]", [x * 2 for x in vl]
            return f"${rl}[::-1] + [{ra}]", vl[::-1] + [va]
        return f"${ra} - {rb}", va - vb

    def component(self, here):
        """A component from a fixed list, and the object it must build."""
        p = self.p
        a, b = self.number_ref(here), self.number_ref(here)

        def arg(ref, fallback):
            if ref is not None and type(self.values[ref]) is int and p.bool():
                return self.ref_text(ref, here + "::arg"), self.values[ref]
            return fallback, fallback

        kind = p.int(0, 5)
        self.features.add(("component", kind))
        (r1, v1), (r2, v2) = arg(a, p.int(1, 9)), arg(b, p.int(1, 9))
        if kind == 0:
            raw, value = {"_target_": "fractions.Fraction", "numerator": r1, "denominator": 7}, fractions.Fraction(v1, 7)
        elif kind == 1:
            raw, value = {"_target_": "datetime.timedelta", "days": r1, "seconds": r2}, datetime.timedelta(days=v1, seconds=v2)
        elif kind == 2:
            raw, value = {"_target_": "builtins.dict", "first": r1, "second": r2}, {"first": v1, "second": v2}
        elif kind == 3:
            target = p.pick(["ScaleIntensity", "monai.transforms.ScaleIntensity"])
            raw, value = {"_target_": target, "minv": r1, "maxv": r2}, ScaleIntensity(minv=v1, maxv=v2)
        elif kind == 4:
            raw = {"_target_": "builtins.complex", "real": r1, "imag": r2, "_mode_": "callable"}
            value = functools.partial(complex, real=v1, imag=v2)
        else:
            raw, value = {"_target_": "math.gcd", "_mode_": "callable"}, math.gcd
        if p.int(0, 5) == 0:
            raw["_desc_"] = "a note that must be ignored"
        if a is not None and p.int(0, 5) == 0:
            raw["_requires_"] = self.ref_text(a, here + "::_requires_")
        if p.int(0, 4) == 0:
            raw["_disabled_"] = p.pick([True, "true", " TRUE ", "$1 > 0"])
            if raw["_disabled_"] == "$1 > 0":  # an expression: it is resolved before the component is built
                self.values[here + "::_disabled_"] = True
            self.features.add("disabled")
            return raw, DROP
        if p.int(0, 6) == 0:
            raw["_disabled_"] = p.pick([False, "false", "no"])
        return raw, value

    def node(self, here, depth):
        """Write the item at id ``here``; record and return its configuration and its value."""
        p = self.p
        kind = p.int(0, 11)
        raw = value = None
        done = self.ids(lambda v: True)
        if kind in (0, 1) and depth < 3:
            raw, value = {}, {}
            keys = []
            for _ in range(p.int(0, 4)):
                k = p.pick(KEYS)
                if k not in keys:
                    keys.append(k)
            for k in keys:
                r, v = self.node(f"{here}::{k}", depth + 1)
                raw[k] = r
                if v is not DROP:
                    value[k] = v
        elif kind == 2 and depth < 3:
            raw, value = [], []
            for i in range(p.int(0, 4)):
                r, v = self.node(f"{here}::{i}", depth + 1)
                raw.append(r)
                if v is not DROP:
                    value.append(v)
        elif kind in (3, 4) and done:
            target = p.pick(done)
            raw, value = self.ref_text(target, here), self.values[target]
            self.features.add("reference")
        elif kind == 5 and (done or self.raws):
            target = p.pick(list(self.raws))
            raw = self.ref_text(target, here, "%")
            self.features.add("macro")
            # the parser copies the target's configuration here, so every id below it exists here too
            for i in [i for i in self.raws if i == target or i.startswith(target + "::")]:
                self.raws[here + i[len(target):]] = copy.deepcopy(self.raws[i])
            for i in [i for i in self.values if i == target or i.startswith(target + "::")]:
                self.values[here + i[len(target):]] = self.values[i]
            return raw, self.values.get(here, DROP)
        elif kind == 6 and self.extra_file:
            path, content = self.extra_file
            key = p.pick(list(content))
            raw, value = f"%{path}{p.pick(['::', '#'])}{key}", copy.deepcopy(content[key])
            self.raws[here] = copy.deepcopy(content[key])
            self.values[here] = value
            self.features.add("file macro")
            return raw, value
        elif kind in (7, 8):
            raw, value = self.expression(here)
        elif kind == 9:
            raw, value = self.component(here)
        else:
            raw = value = self.literal()
        self.raws[here] = raw
        self.values[here] = value
        return raw, value

    def build(self):
        p = self.p
        config, value = {}, {}
        if p.bool():
            self.has_math = True
            config["imp"] = "$import math"
            self.values["imp"], self.raws["imp"] = math, config["imp"]
            value["imp"] = math
        names = [k for k in KEYS if k != "imp"]
        for k in names[: p.int(1, 7)]:
            r, v = self.node(k, 1)
            config[k] = r
            if v is not DROP:
                value[k] = v
        return config, value


def parsed(parser, i, **kw):
    return parser.get_parsed_content(i, **kw)


def compare_all(parser, model, value, tag):
    got = parsed(parser, "")
    got.pop("_meta_", None)
    check(same(got, value), f"The parsed configuration differs from the configuration that was written ({tag})", f"{tag}: whole configuration",
          show(value), show(got))
    for i, want in model.values.items():
        if i.endswith("::_disabled_"):
            continue
        g = parsed(parser, i.replace("::", "#") if len(i) % 2 else i)
        want = None if want is DROP else want
        check(same(g, want), f"A configuration item resolves to a different value than its definition gives ({tag})", f"{tag}: one item",
              f"{i} = {show(want)}", f"{i} = {show(g)}")


def mode_resolve(p, work):
    extra = None
    if p.bool():
        content = {"lit": p.int(0, 99), "seq": [1, 2, p.int(0, 9)], "text": p.pick(STRINGS[:5]), "sub": {"deep": 4.5}}
        path = os.path.join(work, p.pick(["other.json", "other.yaml", "o.YML"]))
        ConfigParser.export_config_file(content, path, fmt="json" if path.endswith("json") else "yaml")
        extra = (path, content)
    model = Model(p, extra)
    config, value = model.build()
    harness.note("config", json.dumps(config, default=str), limit=1500)
    harness.attach("config.json", json.dumps(config, indent=1, default=str))
    harness.code("parser = ConfigParser(json.load(open('config.json')))", "print(parser.get_parsed_content(''))",
                 imports=["import json", "from monai.bundle import ConfigParser"])
    for f in model.features:
        harness.feature("config", f)
    pristine = copy.deepcopy(config)
    parser = ConfigParser(copy.deepcopy(config))
    for i, raw in list(model.raws.items())[:6]:  # before parsing, an id gives the configuration as written
        holder = pristine
        try:
            for part in i.split("::"):
                holder = holder[int(part) if isinstance(holder, list) else part]
        except (KeyError, TypeError, IndexError, ValueError):
            continue  # an id that exists only after a macro is copied in
        if not isinstance(holder, str) or holder[:1] not in "%@$":
            check(same(parser[i], holder) and i in parser, "ConfigParser[id] does not return the configuration stored at that id", "resolve: raw item",
                  show(holder), show(parser[i]))
    parser.parse()
    compare_all(parser, model, value, "resolve")
    again = parsed(parser, "")
    again.pop("_meta_", None)
    check(same(again, value), "Reading the parsed configuration a second time gives a different result", "resolve: second read", show(value), show(again))
    step = p.int(0, 5)
    harness.feature("resolve step", step)
    top = [k for k in config if k != "imp"]
    if step == 1:  # dotted access gives the same values as ids
        for k in top:
            want = value.get(k)
            got = getattr(parser, k)
            got = got._raw if isinstance(want, (dict, list)) and hasattr(got, "_raw") else got
            check(same(got, want), "Dotted access to a configuration item gives a different value than its id", "resolve: dotted access", show(want), show(got))
    elif step == 2:  # written to a file and read again
        fmt = p.pick(["json", "yaml", "yml"])
        path = os.path.join(work, "round." + fmt)
        ConfigParser.export_config_file(config, path, fmt=fmt)
        back = ConfigParser()
        back.read_config(path)
        try:
            back.parse()
            parsed(back, "")
        except Exception as e:  # noqa: BLE001 - the same configuration was resolved before: one bug, whatever error it leads to
            check(False, "The parsed configuration differs from the configuration that was written (file round trip)", "file round trip: whole configuration",
                  show(value), f"{type(e).__name__}: {str(e)[:300]}")
        compare_all(back, model, value, "file round trip")
    elif step == 3:  # an unknown id: the default is returned, and without one it is an error
        with harness.rejects(KeyError, ValueError) as r:
            parsed(parser, "no_such_item")
        check(not r.ok, "get_parsed_content returns a value for an id that is not in the configuration", "resolve: unknown id", "an error", "a value")
        marker = ConfigItem(config=p.int(0, 9), id="fallback")
        got = parsed(parser, "no_such_item", default=marker)
        check(got == marker.get_config(), "get_parsed_content does not return the default for an unknown id", "resolve: default", marker.get_config(), got)
    elif step == 4:  # unresolved content: components and expressions come back as items
        for i, raw in model.raws.items():
            if isinstance(raw, dict) and "_target_" in raw:
                parser.parse()
                item = parsed(parser, i, instantiate=False)
                check(isinstance(item, ConfigComponent), "get_parsed_content(instantiate=False) built the component", "resolve: instantiate=False",
                      "a ConfigComponent", show(item))
                break
        for i, raw in model.raws.items():
            if isinstance(raw, str) and raw.startswith("$") and not raw.startswith("$import"):
                parser.parse()
                item = parsed(parser, i, eval_expr=False)
                check(isinstance(item, ConfigExpression), "get_parsed_content(eval_expr=False) evaluated the expression", "resolve: eval_expr=False",
                      "a ConfigExpression", show(item))
                break
    elif step == 5:  # an edit before parsing replaces one value everywhere it is used
        k = top[0]
        new = p.int(100, 200)
        users = sum(1 for i, raw in model.raws.items() if isinstance(raw, str) and i != k)
        edited = ConfigParser({"base": config[k], "copy": "@base", "twice": "$@base * 2" if isinstance(value.get(k), int) else "@base",
                               "inner": {"same": "@##base", "list": ["@base", "%base"]}})
        how = p.int(0, 2)
        if how == 0:
            edited["base"] = new
        elif how == 1:
            edited.update({"base": new})
        else:
            edited.set(new, "base")
        edited.parse()
        got = parsed(edited, "")
        got.pop("_meta_", None)
        want = {"base": new, "copy": new, "twice": new * 2 if isinstance(value.get(k), int) else new, "inner": {"same": new, "list": [new, new]}}
        check(same(got, want), "An item edited before parsing keeps its old value where it is referenced", "resolve: edit before parsing", show(want), show(got))
        harness.note("users", users)


def mode_files(p, work):
    step = p.int(0, 4)
    harness.feature("files step", step)
    harness.note("step", step)
    if step == 0:  # files merged in order: the later file wins, and "+key" merges into the earlier value
        n = p.int(1, 4)
        want, paths, written = {}, [], []
        for f in range(n):
            content = {}
            for _ in range(p.int(1, 4)):
                k = p.pick(["a", "b", "c", "d"])
                shape = p.int(0, 2)
                v = {"x": p.int(0, 9), p.pick(["y", "z"]): p.int(0, 9)} if shape == 0 else [p.int(0, 9) for _ in range(p.int(1, 3))] if shape == 1 else p.int(0, 99)
                plus = f > 0 and p.bool()
                if k in content or "+" + k in content:
                    continue
                if plus and k in want and (type(want[k]) is not type(v) or not isinstance(v, (dict, list))):
                    continue  # merging a list into a dictionary is refused; the refusals are another mode
                if plus and k in want:
                    want[k] = {**want[k], **v} if isinstance(v, dict) else want[k] + v
                else:
                    want[k] = copy.deepcopy(v)
                content[("+" + k) if plus else k] = v
            ext = p.pick(["json", "yaml", "yml"])
            path = os.path.join(work, f"part{f}.{ext}")
            ConfigParser.export_config_file(content, path, fmt=ext)
            paths.append(path)
            written.append(content)
        harness.note("files", written)
        how = p.int(0, 2)
        files = paths if how == 0 else ",".join(paths) if how == 1 and n > 1 else tuple(paths)
        got = ConfigParser.load_config_files(files)
        check(same(got, want), "Configuration files merged in order do not give the later file's values", "files: merge order", show(want), show(got))
        parser = ConfigParser()
        parser.read_config(files)
        got = parser.get()
        got.pop("_meta_", None)
        check(same(got, want), "read_config of several files differs from load_config_files", "files: read_config", show(want), show(got))
        given = {"a": p.int(0, 9)}
        check(ConfigParser.load_config_files(given) is given, "load_config_files changed a dictionary it was given", "files: dictionary input", given, None)
    elif step == 1:  # split_path_id
        folder = p.pick(["", "/data/", "../cfg/", "/a.b/", "C:/x/"])
        name = p.pick(["config", "my.net", "c-1", "JSON", "yaml_file"])
        ext = p.pick(["json", "yaml", "yml", "JSON", "Yml", ""])
        ids = p.pick(["", "net", "net::channels::0", "a#b", "0"])
        sep = p.pick(["::", "#"])
        path = folder + name + ("." + ext if ext else "")
        src = path + (sep + ids if ids else "") if ext else ids
        want = (path if ext else "", ids.replace("#", "::"))
        got = ConfigParser.split_path_id(src)
        harness.note("source", src)
        check(tuple(got) == want, "split_path_id does not split a file path from the id after it", "files: split_path_id", want, tuple(got))
    elif step == 2:  # update_kwargs: file defaults, overridden by arguments, None ignored
        base = {"lr": p.int(0, 9), "net": {"channels": p.int(1, 8), "act": "relu"}, "keep": p.int(0, 9)}
        path = os.path.join(work, "args." + p.pick(["json", "yaml"]))
        ConfigParser.export_config_file(base, path, fmt=path.rsplit(".", 1)[1])
        over = {}
        want = copy.deepcopy(base)
        if p.bool():
            over["lr"] = want["lr"] = p.int(10, 20)
        if p.bool():
            over["net"] = {"channels": p.int(9, 12)}
            want["net"]["channels"] = over["net"]["channels"]
        if p.bool():
            over["new"] = want["new"] = "added"
        ignore = p.bool()
        over["keep"] = None
        if not ignore:
            want["keep"] = None
        got = scripts.update_kwargs(path if p.bool() else copy.deepcopy(base), ignore_none=ignore, **over)
        harness.note("override", over)
        check(same(got, want), "update_kwargs does not overlay the arguments on the defaults", "files: update_kwargs", show(want), show(got))
    else:  # load_bundle_config from a folder and from a zip file of the same folder
        name = p.pick(["bundle", "my_model"])
        root = os.path.join(work, name)
        os.makedirs(os.path.join(root, "configs"))
        meta = {"version": f"0.{p.int(0, 9)}.1", "name": name}
        conf = {"lr": p.int(1, 9), "twice": "$@lr * 2", "ver": "@_meta_::version"}
        cname = p.pick(["train.json", "inference.yaml"])
        with open(os.path.join(root, "configs", "metadata.json"), "w") as fh:
            json.dump(meta, fh)
        ConfigParser.export_config_file(conf, os.path.join(root, "configs", cname), fmt=cname.rsplit(".", 1)[1])
        source = root
        if step == 4:
            source = os.path.join(work, name + ".zip")
            with zipfile.ZipFile(source, "w") as z:
                for f in ("metadata.json", cname):
                    z.write(os.path.join(root, "configs", f), f"{name}/configs/{f}")
        parser = load_bundle_config(source, cname)
        parser.parse()
        got = (parsed(parser, "twice"), parsed(parser, "ver"), parsed(parser, "_meta_::name"))
        want = (conf["lr"] * 2, meta["version"], name)
        check(got == want, "load_bundle_config does not give the values of the bundle's files", "files: load_bundle_config", want, got)
        with harness.rejects(ValueError) as r:
            load_bundle_config(source, "absent.json")
        check(not r.ok, "load_bundle_config accepts a configuration file that the bundle does not have", "files: missing config", "an error", "a parser")


def mode_refused(p, work):
    kind = p.pick(["circular", "self", "missing", "missing in expression", "above root", "merge types",
                   "unknown target", "unknown file type"])
    harness.note("kind", kind)
    harness.feature("refused", kind)
    n = p.int(2, 5)
    with harness.rejects() as r:
        if kind == "circular":
            config = {f"k{i}": p.pick([f"@k{(i + 1) % n}", f"$@k{(i + 1) % n} + 1", {"v": f"@k{(i + 1) % n}"}, [f"@k{(i + 1) % n}"]]) for i in range(n)}
            parsed(ConfigParser(config), "k0")
        elif kind == "self":
            parsed(ConfigParser({"a": p.pick(["@a", "$@a + 1", {"b": "@a"}, {"b": "@#b"}])}), "a")
        elif kind == "missing":
            parsed(ConfigParser({"a": 1, "b": p.pick(["@c", "@a::x", "@b::0", ["@zz"]])}), "b")
        elif kind == "missing in expression":
            parsed(ConfigParser({"a": 1, "b": "$@c + @a"}), "b")
        elif kind == "above root":
            ConfigParser({"a": 1, "b": {"c": p.pick(["@###a", "%####a", "$@### + 1"])}}).parse()
        elif kind == "merge types":
            a, b = os.path.join(work, "a.json"), os.path.join(work, "b.json")
            json.dump({"k": [1, 2]}, open(a, "w"))
            json.dump({"+k": p.pick([{"x": 1}, 3, "text"])}, open(b, "w"))
            ConfigParser.load_config_files([a, b])
        elif kind == "unknown target":
            parsed(ConfigParser({"a": {"_target_": p.pick(["NoSuchClassAnywhere", "monai.nowhere.Thing", "math.no_function"])}}), "a")
        else:
            path = os.path.join(work, "config." + p.pick(["txt", "jsonx", "toml"]))
            open(path, "w").write("{}")
            ConfigParser.load_config_file(path)
    check(not r.ok, f"A configuration that must be refused was accepted ({kind})", f"refused: {kind}", "an error", "no error")
    check(not isinstance(r.error, RecursionError), f"A {kind} configuration ends in endless recursion instead of a clear error", "refused: recursion",
          "a ValueError", type(r.error).__name__)


def mode_workflow(p, work):
    """The sections run in order, once per call; overrides reach the expressions; missing properties are listed."""
    conf_dir = os.path.join(work, "configs")
    os.makedirs(conf_dir)
    late = []
    base = p.int(1, 50)
    steps = {s: p.int(0, 3) for s in ("initialize", "run", "finalize")}
    as_list = {s: p.bool() or steps[s] != 1 for s in steps}
    ids = {"initialize": p.pick(["initialize", "setup"]), "run": p.pick(["run", "evaluate"]), "finalize": p.pick(["finalize", "cleanup"])}
    steps["run"] = max(steps["run"], 1)
    config = {"base": base, "log": "$[]", "scaled": "$@base * 10"}
    for s, n in steps.items():
        exprs = [f"$@log.append(('{s}', {i}, @scaled))" for i in range(n)]
        if n:
            config[ids[s]] = exprs if as_list[s] else exprs[0]
    workflow_type = p.pick(["train", "infer", None])
    how = p.pick(["class", "create_workflow", "run", "run_workflow"])
    if workflow_type is None and how != "class":
        workflow_type = "train"  # the functions drop a None argument, and the workflow's default is "train"
    props = {**({"train": TrainProperties, "infer": InferProperties}.get(workflow_type) or {}), **MetaProperties}
    meta_content = {"version": "0.0.1"}
    required = [(name, spec["id"]) for name, spec in props.items() if spec.get("required")]
    present = set()
    for name, prop_id in required:
        if prop_id.startswith("_meta_::"):
            if p.int(0, 3):
                meta_content[prop_id.split("::", 1)[1]] = p.pick(["1.0.0", "2.1", "any text"])
        elif p.int(0, 2) and prop_id.split("::")[0] not in ids.values() and prop_id.split("::")[0] not in ("base", "log", "scaled"):
            holder = config
            parts = prop_id.split("::")
            ok = True
            for part in parts[:-1]:
                if not isinstance(holder.setdefault(part, {}), dict):
                    ok = False
                    break
                holder = holder[part]
            if ok and not isinstance(holder.get(parts[-1]), dict):
                holder.setdefault(parts[-1], p.pick(["cpu", 3, "/tmp/x"]))
            if ok:
                present.add(name)
    for name, prop_id in required:  # a parent that was filled in for another property also defines this one
        holder = {**config, "_meta_": meta_content}
        for part in prop_id.split("::"):
            holder = holder.get(part) if isinstance(holder, dict) else None
        if holder is not None:
            present.add(name)
    fmt = p.pick(["json", "yaml"])
    path = os.path.join(conf_dir, "workflow." + fmt)
    ConfigParser.export_config_file(config, path, fmt=fmt)
    meta = os.path.join(conf_dir, "metadata.json")
    json.dump(meta_content, open(meta, "w"))
    override = {}
    if p.bool():
        base = override["base"] = p.int(51, 99)
    harness.note("workflow", dict(metadata=meta_content, config=config, ids=ids, override=override, how=how, workflow_type=workflow_type), limit=1500)
    harness.feature("workflow", how, workflow_type)
    kwargs = dict(config_file=path, meta_file=meta, logging_file=False, init_id=ids["initialize"], run_id=ids["run"], final_id=ids["finalize"], **override)
    want_once = [(s, i, base * 10) for s in ("initialize", "run", "finalize") for i in range(steps[s])]
    if how in ("run", "run_workflow"):
        out = os.path.join(work, "out.json")
        # the functions return nothing, so the last finalize step writes the log to a file
        final = f"$json.dump(@log, open('{out}', 'w'))"
        config["imp"] = "$import json"
        config[ids["finalize"]] = ([config[ids["finalize"]]] if isinstance(config.get(ids["finalize"]), str) else config.get(ids["finalize"], [])) + [final]
        ConfigParser.export_config_file(config, path, fmt=fmt)
        if how == "run":
            kwargs.pop("run_id")
            scripts.run(run_id=ids["run"], workflow_type=workflow_type, **kwargs)
        else:
            scripts.run_workflow(workflow_name=p.pick(["ConfigWorkflow", ConfigWorkflow, None]), workflow_type=workflow_type, **kwargs)
        got = [tuple(x) for x in json.load(open(out))]
        check(got == want_once, "bundle run does not evaluate the initialize, run and finalize sections once and in order", "workflow: run order", want_once, got)
        return
    if how == "class":
        workflow = ConfigWorkflow(workflow_type=workflow_type, **kwargs)
        workflow.initialize()
    else:
        workflow = create_workflow(workflow_type=workflow_type, **kwargs)
    want_missing = sorted(name for name, _ in required if name not in present)
    try:
        missing = workflow.check_properties()
    except KeyError as e:  # a known problem; the order checks below still run
        late.append((False, "check_properties raises an error for a missing required property instead of listing it", "workflow: check_properties error",
                     want_missing, f"KeyError: {e}"))
        missing = None
    if missing is not None:
        check(sorted(n for n in missing if props[n].get("required")) == want_missing, "check_properties does not list exactly the missing required properties",
              "workflow: missing properties", want_missing, sorted(missing))
        for name in present:
            spec = props[name]
            holder = {**config, "_meta_": meta_content}
            for part in spec["id"].split("::"):
                holder = holder[part]
            if not isinstance(holder, (dict, list)):
                check(getattr(workflow, name) == holder, "A workflow property does not return the value of its configuration item", "workflow: property value",
                      holder, getattr(workflow, name))
    runs = p.int(1, 3)
    for _ in range(runs):
        workflow.run()
    workflow.finalize()
    got = [tuple(x) for x in workflow.parser.get_parsed_content("log")]
    want = [x for x in want_once if x[0] == "initialize"] + [x for x in want_once if x[0] == "run"] * runs + [x for x in want_once if x[0] == "finalize"]
    check(got == want, "The workflow does not evaluate each section once per call and in order", "workflow: section order", want, got)
    workflow.initialize()  # starting again resets everything that was resolved
    got = workflow.parser.get_parsed_content("log")
    want = [x for x in want_once if x[0] == "initialize"]
    check([tuple(x) for x in got] == want, "initialize does not reset the resolved items of the workflow", "workflow: reset", want, got)
    for cond, summary, name, expected, got in late:
        check(cond, summary, name, expected, got, why="An application calls check_properties to learn which required parts a bundle lacks. "
              "It gets an error for the first missing part instead of the list.")


NETS = {
    "conv": ("monai.networks.blocks.Convolution", lambda i, o, d: dict(spatial_dims=d, in_channels=i, out_channels=o, kernel_size=1)),
    "torch conv": ("torch.nn.Conv2d", lambda i, o, d: dict(in_channels=i, out_channels=o, kernel_size=1)),
    "unet": ("UNet", lambda i, o, d: dict(spatial_dims=d, in_channels=i, out_channels=o, channels=[2, 4], strides=[2])),
}
SCHEMA = {
    "type": "object",
    "properties": {"version": {"type": "string", "pattern": "^[0-9]+\\.[0-9]+\\.[0-9]+$"}, "monai_version": {"type": "string"},
                   "network_data_format": {"type": "object"}, "changelog": {"type": "object"}},
    "required": ["version", "monai_version", "network_data_format"],
}


def mode_bundle(p, work):
    kind = p.pick(list(NETS))
    dims = 2 if kind == "torch conv" else p.int(2, 3)
    cin, cout = p.int(1, 3), p.int(1, 3)
    target, make = NETS[kind]
    args = make(cin, cout, dims)
    size = p.pick([4, 8])
    shape_text = [p.pick([size, str(size), f"{size} * n", f"{size // 2} * 2 ** p", "*"]) for _ in range(dims)]
    claimed_out = cout if p.int(0, 3) else cout + 1
    claimed_in = cin if p.int(0, 5) else cin + 1
    meta = {
        "version": p.pick(["0.1.0", "1.0.0", "1.0", "v2"]),
        "monai_version": monai.__version__,
        "network_data_format": {"inputs": {"image": {"num_channels": claimed_in, "spatial_shape": shape_text, "dtype": "float32"}},
                                "outputs": {"pred": {"num_channels": claimed_out, "dtype": p.pick(["float32", "float32", "float64"])}}},
    }
    schema_path = os.path.join(work, "schema.json")
    json.dump(SCHEMA, open(schema_path, "w"))
    meta["schema"] = "file://" + schema_path
    if p.int(0, 4) == 0:
        del meta[p.pick(["version", "monai_version", "network_data_format"])]
    inference = {"network_def": {"_target_": target, **args}, "bundle_root": "."}
    harness.note("bundle", dict(network=inference["network_def"], metadata=meta), limit=1200)
    net = ConfigParser(copy.deepcopy(inference)).get_parsed_content("network_def")
    torch.manual_seed(p.int(0, 5))
    for w in net.parameters():
        torch.nn.init.uniform_(w, -1, 1)
    root = os.path.join(work, "bundle")
    step = p.int(0, 4)
    harness.feature("bundle step", step, kind)
    ckpt = None
    if p.bool():
        ckpt = os.path.join(work, "weights.pt")
        torch.save(net.state_dict(), ckpt)
    scripts.init_bundle(root, ckpt_file=ckpt, network=None if ckpt else net, dataset_license=p.bool(), metadata_str=meta if p.bool() else json.dumps(meta),
                        inference_str=inference if p.bool() else json.dumps(inference))
    meta_file, conf_file = os.path.join(root, "configs", "metadata.json"), os.path.join(root, "configs", "inference.json")
    for f in ("configs/metadata.json", "configs/inference.json", "models/model.pt", "docs/README.md", "LICENSE"):
        check(os.path.isfile(os.path.join(root, f)), "init_bundle does not write every file of a bundle", "bundle: files", f, sorted(os.listdir(root)))
    check(json.load(open(meta_file)) == meta and json.load(open(conf_file)) == inference, "init_bundle writes other metadata or configuration than it was given",
          "bundle: written configuration", meta, json.load(open(meta_file)))
    with harness.rejects(ValueError) as r:
        scripts.init_bundle(root)
    check(not r.ok, "init_bundle overwrites an existing bundle folder", "bundle: existing folder", "an error", "no error")
    complete = all(k in meta for k in ("version", "monai_version", "network_data_format"))
    x = torch.rand(1, cin, *([size] * dims))
    net.eval()
    with torch.no_grad():
        want_out = net(x)
    if step == 0:
        valid = complete and meta["version"] in ("0.1.0", "1.0.0")
        with harness.rejects(ValueError) as r:
            scripts.verify_metadata(meta_file=meta_file, filepath=os.path.join(work, "fetched", "schema.json"))
        check(r.ok == valid, "verify_metadata " + ("refuses metadata that fits the schema" if valid else "accepts metadata that breaks the schema"),
              "bundle: verify_metadata", "accepted" if valid else "refused", "accepted" if r.ok else f"refused: {str(r.error)[:200]}")
    elif step == 1 and complete:
        fits = claimed_in == cin and claimed_out == cout and meta["network_data_format"]["outputs"]["pred"]["dtype"] == "float32"
        pn = dict(p=p.int(1, 2), n=p.int(1, 2), any=p.pick([size, 2 * size]))
        with harness.rejects(strict=True) as r:
            scripts.verify_net_in_out(net_id="network_def", meta_file=meta_file, config_file=conf_file, device="cpu", **pn)
        harness.note("shape factors", pn)
        if fits or r.ok:
            check(r.ok == fits, "verify_net_in_out " + ("refuses a network whose channels match the metadata" if fits else "accepts a network whose "
                  "channels differ from the metadata"), "bundle: verify_net_in_out", "accepted" if fits else "refused",
                  "accepted" if r.ok else f"refused: {str(r.error)[:200]}")
    elif step == 2:
        out = os.path.join(work, "exported", "models", "model.ts")
        os.makedirs(os.path.dirname(out))
        trace = p.bool()
        with harness.rejects(strict=True) as r:
            scripts.ckpt_export(net_id="network_def", filepath=out, ckpt_file=os.path.join(root, "models", "model.pt"), meta_file=meta_file,
                                config_file=conf_file, use_trace=trace, input_shape=list(x.shape) if trace else None, bundle_root=root)
        if not r.ok:
            return
        module, got_meta, extra = scripts.load(name="exported", bundle_dir=work, load_ts_module=True, device="cpu", config_files=["inference.json"])
        with torch.no_grad():
            got = module(x)
        check(torch.allclose(got, want_out, atol=1e-5), "The TorchScript model written by ckpt_export computes a different output than the network",
              "bundle: ckpt_export output", want_out, got)
        check({k: got_meta.get(k) for k in meta} == meta, "The exported model does not carry the bundle's metadata", "bundle: exported metadata", meta, got_meta)
        check(json.loads(extra["inference.json"]) == inference, "The exported model does not carry the bundle's configuration", "bundle: exported configuration",
              inference, extra.get("inference.json"))
    elif step == 4:
        import onnx
        import onnxruntime

        out = os.path.join(work, "exported", "model.onnx")
        os.makedirs(os.path.dirname(out))
        trace = p.bool()
        harness.code(f"onnx_export(net_id='network_def', filepath='model.onnx', ckpt_file='models/model.pt', meta_file=..., config_file=..., use_trace={trace}, input_shape={list(x.shape)})")
        with harness.rejects(strict=True) as r:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):  # the exporter prints its progress
                scripts.onnx_export(net_id="network_def", filepath=out, ckpt_file=os.path.join(root, "models", "model.pt"), meta_file=meta_file, config_file=conf_file,
                                    use_trace=trace, input_shape=list(x.shape), bundle_root=root)
        if not r.ok:
            return
        check(os.path.isfile(out), "onnx_export does not write the model file", "bundle: onnx_export file", out, sorted(os.listdir(os.path.dirname(out))))
        model = onnx.load(out)
        onnx.checker.check_model(model)
        session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        got = torch.as_tensor(session.run(None, {session.get_inputs()[0].name: x.numpy()})[0])
        check(got.shape == want_out.shape and torch.allclose(got, want_out, atol=1e-4), "The ONNX model written by onnx_export computes a different output than the network",
              "bundle: onnx_export output", want_out, got)
    else:
        how = p.int(0, 2)
        if how == 0:  # the network is built from the bundle's own inference configuration
            got = scripts.load(name="bundle", bundle_dir=work, device="cpu", workflow_type="inference")
        elif how == 1:  # into a network of the caller
            fresh = ConfigParser(copy.deepcopy(inference)).get_parsed_content("network_def")
            got = scripts.load(name="bundle", bundle_dir=work, device="cpu", model=fresh)
            check(got is fresh, "load does not return the model it was given", "bundle: load into model", "the same object", type(got).__name__)
        else:  # no configuration for this workflow type: the weights come back
            got = scripts.load(name="bundle", bundle_dir=work, device="cpu", workflow_type="train")
            state = net.state_dict()
            check(isinstance(got, dict) and set(got) == set(state) and all(torch.equal(got[k], state[k]) for k in state),
                  "load does not return the saved weights", "bundle: load weights", sorted(state), sorted(got) if isinstance(got, dict) else type(got).__name__)
            return
        got.eval()
        with torch.no_grad():
            out = got(x)
        check(torch.allclose(out, want_out, atol=1e-6), "A network loaded from a bundle computes a different output than the network that was saved",
              "bundle: load output", want_out, out)


def mode_helpers(p, work):
    step = p.int(0, 6)
    harness.feature("helpers step", step)
    harness.note("step", step)
    if step == 0:  # the shape patterns of the metadata
        pv, nv, anyv = p.int(1, 4), p.int(1, 4), p.int(1, 64)
        shape, want = [], []
        for _ in range(p.int(1, 4)):
            base = p.pick([1, 2, 16, 32, 96])
            text, value = p.pick([(base, base), (str(base), base), (f"{base} * n", base * nv), (f"{base}*n", base * nv), (f"2 ** p * {base}", 2**pv * base),
                                  (f"{base} ** p", base**pv), (f"{base} ** p * n", base**pv * nv), ("*", anyv), (f"n * {base} + p", nv * base + pv)])
            if value < 2**31:
                shape.append(text)
                want.append(value)
        got = scripts._get_fake_spatial_shape(shape, p=pv, n=nv, any=anyv)
        harness.note("shape", dict(shape=shape, p=pv, n=nv, any=anyv))
        check(tuple(got) == tuple(want), "The test input shape differs from the shape pattern in the metadata", "helpers: fake spatial shape", tuple(want), tuple(got),
              why="verify_net_in_out and the exporters test a network with this shape. A wrong shape tests another input size than the bundle declares.")
        with harness.rejects(ValueError, strict=True) as r:
            scripts._get_fake_spatial_shape([p.pick(["32 * q", "x", "os.getcwd()", "__import__('os')"])])
        check(not r.ok, "A shape pattern with another name than p and n is accepted", "helpers: shape pattern names", "an error", "a shape")
    elif step == 1:  # relative ids
        parts = [p.pick(KEYS + ["0", "3"]) for _ in range(p.int(1, 4))]
        here = "::".join(parts)
        ups = p.int(1, len(parts))
        name = p.pick(["x", "x::y", "0", ""])
        symbol = p.pick(["@", "%"])
        sep = p.pick(["::", "#"])
        prefix = p.pick(["", "$1 + ", "$"]) if symbol == "@" else ""
        value = prefix + symbol + sep * ups + name.replace("::", sep)
        parent = "::".join(parts[:-ups])
        want = prefix + symbol + (parent + "::" if parent else "") + name
        got = ConfigParser.resolve_relative_ids(here, value)
        harness.note("relative id", dict(id=here, value=value))
        check(got == want, "A relative id resolves to another item than the one that many levels up", "helpers: relative id", want, got)
    elif step == 2:  # which references a string holds
        names = [p.pick(["a", "ab", "net::0", "x#y", "A1", "lr"]) for _ in range(p.int(1, 3))]
        style = p.pick(["whole", "expression", "text"])
        if style == "whole":
            value, want = "@" + names[0], {names[0].replace("#", "::"): 1}
        elif style == "expression":
            value = "$" + " + ".join("@" + n for n in names)
            want = {}
            for n in names:
                want[n.replace("#", "::")] = want.get(n.replace("#", "::"), 0) + 1
        else:
            value, want = "see @" + names[0] + " for more", {}
        got = ReferenceResolver.match_refs_pattern(value)
        harness.note("value", value)
        check(got == want, "match_refs_pattern does not find exactly the references of a string", "helpers: references of a string", want, got)
        refs = {k: i + 10 for i, k in enumerate(want)}
        got = ReferenceResolver.update_refs_pattern(value, refs)
        if style == "whole":
            check(got == 10, "A whole-string reference is not replaced by the object it names", "helpers: replace whole reference", 10, got)
        elif style == "text":
            check(got == value.replace("#", "::"), "A string that only mentions an id was changed", "helpers: plain text kept", value, got)
        else:
            total = eval(got[1:], {"__local_refs": refs})  # noqa: S307 - the text is built from the fixed names above
            check(total == sum(refs[n.replace("#", "::")] for n in names), "An expression with references evaluates to another value after substitution",
                  "helpers: replace references in expression", sum(refs[n.replace("#", "::")] for n in names), total)
    elif step == 3:  # the newest versions of a model
        n = p.int(1, 6)
        days = [p.int(1, 28) for _ in range(n)]
        data = {"modelVersions": [{"createdDate": f"2024-0{p.int(1, 9)}-{d:02d}T00:00:00.000Z", "versionId": f"{i}.{d}.0"} for i, d in enumerate(days)]}
        k = p.int(1, 4)
        got = scripts._list_latest_versions(copy.deepcopy(data), max_versions=k)
        order = sorted(data["modelVersions"], key=lambda v: v["createdDate"], reverse=True)
        dates = [v["createdDate"] for v in order[:k]]
        by_id = {v["versionId"]: v["createdDate"] for v in data["modelVersions"]}
        harness.note("versions", data)
        check(len(got) == min(k, n) and [by_id[g] for g in got] == dates, "The latest versions are not the ones with the newest creation dates",
              "helpers: latest versions", [v["versionId"] for v in order[:k]], got)
        with harness.rejects(ValueError) as r:
            scripts._list_latest_versions(p.pick([{}, {"modelVersions": []}, [], {"modelVersions": [{"versionId": "1"}]}]))
        check(not r.ok, "Version data without versions is accepted", "helpers: no versions", "an error", "a list")
    elif step == 4:  # where a component name lives
        name, module = p.pick([("ScaleIntensity", "monai.transforms.intensity.array"), ("UNet", "monai.networks.nets.unet"), ("DiceLoss", "monai.losses.dice"),
                               ("CacheDataset", "monai.data.dataset"), ("SupervisedTrainer", "monai.engines.trainer"), ("no_such_name_here", None)])
        got = ComponentLocator().get_component_module_name(name)
        found = got if isinstance(got, list) or got is None else [got]
        harness.note("name", name)
        check((found is None) == (module is None) and (module is None or module in found), "The component locator does not find the module that defines a name",
              "helpers: component locator", module, got)
        excluded = ComponentLocator(excludes=["transforms"]).get_component_module_name("ScaleIntensity")
        check(not excluded or "monai.transforms.intensity.array" not in (excluded if isinstance(excluded, list) else [excluded]),
              "The component locator returns a module that was excluded", "helpers: locator excludes", None, excluded)
    elif step == 5:  # version comparison and the names in an expression
        ok, msg = scripts._examine_monai_version(p.pick(["0+unknown", "0.0.1", "99.0.0", "1.3.0rc1", monai.__version__]))
        check(isinstance(ok, bool) and isinstance(msg, str) and (ok or msg), "The version check gives no reason for a refusal", "helpers: version check", "a reason", (ok, msg))
        names = [p.pick(["p", "n", "x", "torch", "abc"]) for _ in range(p.int(1, 3))]
        expr = " + ".join(names) + " * 2"
        got = scripts._get_var_names(expr)
        check(sorted(got) == sorted(names), "The variable names of an expression are not found", "helpers: variable names", sorted(names), sorted(got))
    else:  # what counts as an expression, an import, a component
        text = p.pick(["$1 + 1", "$import os", "$from math import pi", "$from os import path as p", "import os", "$ import os", "$'import'", "@a", "", "$"])
        want_expr = text.startswith("$")
        want_import = text in ("$import os", "$from math import pi", "$from os import path as p", "$ import os")
        check(ConfigExpression.is_expression(text) == want_expr, "is_expression is wrong about a string", "helpers: is_expression", want_expr, not want_expr)
        with harness.rejects(SyntaxError) as r:
            got = ConfigExpression.is_import_statement(text)
        if r.ok:
            harness.note("text", text)
            check(bool(got) == want_import, "is_import_statement is wrong about a string", "helpers: is_import_statement", want_import, bool(got))
        value = p.pick([{"_target_": "x"}, {"target": "x"}, [], "_target_", {"_target_": None, "a": 1}])
        check(ConfigComponent.is_instantiable(value) == (isinstance(value, dict) and "_target_" in value), "is_instantiable is wrong about a value",
              "helpers: is_instantiable", isinstance(value, dict) and "_target_" in value, ConfigComponent.is_instantiable(value))
        check(ReferenceResolver.split_id("a#b::c#0") == ["a", "b", "c", "0"] and ReferenceResolver.split_id("a::b::c", last=True) == ["a::b", "c"],
              "split_id does not split an id at its separators", "helpers: split_id", ["a", "b", "c", "0"], ReferenceResolver.split_id("a#b::c#0"))


class FakeRequests:
    """Stands in for the ``requests`` module: every request gets the prepared model list."""

    def __init__(self, payload):
        self.payload, self.urls = payload, []

    def get(self, url, **kwargs):
        self.urls.append(url)
        return self

    @property
    def text(self):
        return json.dumps(self.payload)

    def raise_for_status(self):
        return None


def version_key(text):
    return tuple(int(x) for x in text.split("."))


def mode_hub(p, work):
    why = "A user who asks for the latest version of a model gets an older one, with older weights."
    step = p.int(0, 2)
    harness.feature("hub step", step)
    if step < 2:
        names = ["spleen_ct_segmentation", "brats_mri_segmentation", "lung_nodule_ct_detection", "pathology_tumor_detection"][: p.int(1, 4)]
        bundles = {}
        for name in names:
            versions = []
            for _ in range(p.int(1, 5)):
                v = f"{p.int(0, 2)}.{p.pick([0, 1, 2, 9, 10, 11])}.{p.pick([0, 1, 9, 10, 12])}"
                if v not in versions:
                    versions.append(v)
            bundles[name] = versions
        tag = p.pick(["dev", "hosting_storage_v1"])
        if tag == "dev":
            payload = {f"{n}_v{v}": {"source": f"https://example.org/{n}_v{v}.zip"} for n, vs in bundles.items() for v in vs}
        else:
            payload = [{"tag_name": "other", "assets": []},
                       {"tag_name": tag, "assets": [{"name": f"{n}_v{v}.zip", "browser_download_url": f"https://example.org/{n}_v{v}.zip"}
                                                    for n, vs in bundles.items() for v in vs]}]
        harness.note("model list", dict(tag=tag, bundles=bundles))
        fake, real = FakeRequests(payload), scripts.requests
        scripts.requests, had = fake, scripts.has_requests
        scripts.has_requests = True
        try:
            name = p.pick(names)
            listing = dict(scripts.get_all_bundles_list(tag=tag))
            versions = scripts.get_bundle_versions(name, tag=tag)
            pick = p.pick(bundles[name])
            info = scripts.get_bundle_info(name, version=pick, tag=tag)
            with harness.rejects(ValueError) as r:
                scripts.get_bundle_info(name, version="7.7.7", tag=tag)
            with harness.rejects(ValueError) as r2:
                scripts.get_bundle_versions("no_such_bundle", tag=tag)
        finally:
            scripts.requests, scripts.has_requests = real, had
        check(set(listing) == set(names), "The bundle listing does not hold exactly the bundles of the model list", "hub: bundle names", sorted(names), sorted(listing))
        check(sorted(versions["all_versions"]) == sorted(bundles[name]), "get_bundle_versions does not return every version of the bundle", "hub: all versions",
              sorted(bundles[name]), versions["all_versions"])
        check(info["browser_download_url"] == f"https://example.org/{name}_v{pick}.zip", "get_bundle_info returns the download address of another version",
              "hub: bundle info", f"https://example.org/{name}_v{pick}.zip", info.get("browser_download_url"))
        check(not r.ok and not r2.ok, "A version or a bundle that is not in the model list is accepted", "hub: unknown version", "an error", "a result")
        newest = max(bundles[name], key=version_key)
        check(versions["latest_version"] == newest, "get_bundle_versions names an older version as the latest one", "hub: latest version", newest,
              versions["latest_version"], why=why)
        for n in names:
            newest = max(bundles[n], key=version_key)
            check(listing[n] == newest, "get_all_bundles_list names an older version as the latest one", "hub: latest version in list", f"{n} {newest}",
                  f"{n} {listing[n]}", why=why)
    else:  # a bundle zip file fetched from a local address
        name = p.pick(["tiny_bundle", "b"])
        src = os.path.join(work, "src", name)
        os.makedirs(os.path.join(src, "configs"))
        meta = {"version": "0.1.0", "monai_version": p.pick([monai.__version__, "99.0.0", "0+unknown"]), "value": p.int(0, 99)}
        json.dump(meta, open(os.path.join(src, "configs", "metadata.json"), "w"))
        zip_path = os.path.join(work, "src", name + ".zip")
        with zipfile.ZipFile(zip_path, "w") as z:
            z.write(os.path.join(src, "configs", "metadata.json"), f"{name}/configs/metadata.json")
        dest = os.path.join(work, "downloads")
        named = p.bool()
        scripts.download(name=name if named else None, bundle_dir=dest, url="file://" + zip_path, progress=False)
        got_path = os.path.join(dest, name, "configs", "metadata.json")
        check(os.path.isfile(got_path) and json.load(open(got_path)) == meta, "download does not unpack the files of the bundle", "hub: download",
              meta, sorted(os.listdir(dest)) if os.path.isdir(dest) else None, why="The downloaded bundle is not the bundle that was published.")
        parser = load_bundle_config(os.path.join(dest, name))
        check(parser["_meta_::value"] == meta["value"], "A downloaded bundle loads with other metadata", "hub: downloaded metadata", meta["value"], parser["_meta_::value"])


def mode_pythonic(p, work):
    """A workflow written as a Python class: property lookup order, caching, and the required-property report."""
    from monai.bundle.workflows import PythonicWorkflow

    why = ("Applications such as federated learning read a bundle only through these properties. A stale or wrong property hands the application another "
           "network, data set or device than the bundle author set.")
    kind = p.pick(["infer", "train", "inference", "training", "eval", "evaluation", None, "TRAIN", "other"])
    meta = {key: p.pick(["1.0", "0.4.2", "text"]) for key in ["version", "monai_version", "pytorch_version", "numpy_version", "description"] if p.bool()}
    meta_state = p.pick(["file", "file", "missing", "default", "default without file"])
    os.chdir(work)
    meta_path = os.path.join(work, "metadata.json" if meta_state.startswith("default") else "meta.json")
    if meta_state in ("file", "default"):
        with open(meta_path, "w") as handle:
            json.dump(meta, handle)
    else:
        meta = {}
    calls: dict = {}

    def getter(name):
        def get(self):
            calls[name] = calls.get(name, 0) + 1
            return f"{name}#{calls[name]}"
        return get

    class Flow(PythonicWorkflow):
        def run(self):
            return "ran"

        def finalize(self):
            return "done"

    base = {"train": {**TrainProperties, **MetaProperties}, "infer": {**InferProperties, **MetaProperties}, None: dict(MetaProperties)}
    expected_type = None if kind is None else {"t": "train", "i": "infer", "e": "infer"}.get(kind.lower()[0]) if kind != "other" else "other"
    names = sorted(base.get(expected_type, MetaProperties))
    with_getter = [name for name in names if p.bool()]
    for name in with_getter:
        setattr(Flow, "get_" + name, getter(name))
    override = {"lr": 3} if p.bool() else {}
    harness.note("pythonic workflow", dict(workflow_type=kind, meta=meta, meta_file=meta_state, getters=with_getter, override=override))
    harness.code("class Flow(PythonicWorkflow):", "    def run(self): return 'ran'", "    def finalize(self): return 'done'",
                 *[f"    def get_{name}(self): return {name!r}" for name in with_getter],
                 f"# metadata file ({meta_state}): {meta!r}",
                 f"flow = Flow(workflow_type={kind!r}, meta_file={'None' if meta_state.startswith('default') else repr(os.path.basename(meta_path))}, **{override!r})",
                 imports=["from monai.bundle.workflows import PythonicWorkflow"])
    with harness.rejects(ValueError, strict=True) as r:
        flow = Flow(workflow_type=kind, meta_file=None if meta_state.startswith("default") else meta_path, **override)
    check(r.ok == (kind != "other"), "PythonicWorkflow accepts an unknown workflow type, or refuses a documented one", "pythonic: workflow type is checked", kind != "other", r.ok, why)
    if not r.ok:
        return
    has_meta = meta_state in ("file", "default")
    check(flow.get_workflow_type() == expected_type, "PythonicWorkflow maps a workflow type name to another type", "pythonic: workflow type", expected_type, flow.get_workflow_type(), why)
    got_meta = flow.get_meta_file()
    check((got_meta is not None and os.path.samefile(got_meta, meta_path)) if has_meta else got_meta is None, "PythonicWorkflow keeps a metadata file that does not exist, or drops one that does",
          "pythonic: metadata file", meta_path if has_meta else None, got_meta, why)
    check(sorted(flow.properties) == names, "PythonicWorkflow has other properties than the documented ones for its type", "pythonic: default properties", names, sorted(flow.properties), why)
    if override:
        check(flow.parser["lr"] == 3, "An override given to PythonicWorkflow does not reach its configuration", "pythonic: override reaches the configuration", 3, flow.parser.get("lr"), why)
    required = {name: bool(info.get("required")) for name, info in base[expected_type].items()}
    order = list(base[expected_type])
    ready, set_values, cache = False, {}, {}

    def model_get(name):
        """What reading the property must give: ('value', v), or the name of the error."""
        if not ready:
            return "RuntimeError"
        if name in set_values:
            return ("value", set_values[name])
        if name in cache:
            return ("value", cache[name])
        if name in meta and name in MetaProperties:
            return ("value", meta[name])
        if name in with_getter:
            calls_expected[name] = calls_expected.get(name, 0) + 1
            cache[name] = f"{name}#{calls_expected[name]}"
            return ("value", cache[name])
        if required[name]:
            return "ValueError"
        cache[name] = None
        return ("value", None)

    calls_expected: dict = {}
    for step in range(p.int(1, 9)):
        op = p.pick(["get", "get", "set", "initialize", "check", "add", "run"])
        if op == "initialize":
            harness.code("flow.initialize()")
            flow.initialize()
            ready, cache = True, {}
        elif op == "run":
            check(flow.run() == "ran" and flow.finalize() == "done", "run or finalize of the subclass is not called", "pythonic: run and finalize", ("ran", "done"), None, why)
        elif op == "set":
            name, value = p.pick(order), p.pick(["set value", 7, None])
            harness.code(f"flow.{name} = {value!r}")
            setattr(flow, name, value)
            set_values[name] = value
            ready = False
        elif op == "add":
            name, needed = p.pick(["extra", "site", "bundle_root"]), p.bool()
            harness.code(f"flow.add_property({name!r}, required={needed}, desc='added')")
            flow.add_property(name, required=needed, desc="added")
            if name not in required:
                order.append(name)
            required[name] = needed
        elif op == "get":
            name = p.pick(order)
            harness.code(f"print(flow.{name})")
            want = model_get(name)
            try:
                got = ("value", getattr(flow, name))
            except (RuntimeError, ValueError) as error:
                got = type(error).__name__
            check(got == want, "A property of a PythonicWorkflow has another value than the lookup order gives: a set value, then the cached value, then the metadata, then get_<name>",
                  f"pythonic: property read ({want if isinstance(want, str) else 'value'})", want, got, why)
        else:
            harness.code("print(flow.check_properties())")
            if not ready:
                with harness.rejects(RuntimeError, strict=True):
                    flow.check_properties()
                continue
            missing = []
            for name in order:
                if required[name] and model_get(name) == "ValueError":
                    missing.append(name)
            try:
                got = flow.check_properties()
            except ValueError as error:
                got = f"ValueError: {error}"
            check(got == missing, "check_properties does not return the list of required properties that the workflow lacks", "pythonic: check_properties lists the missing required properties",
                  missing, got, "The documentation says that check_properties returns the required properties that are missing. An application calls it to decide whether it can use a bundle. "
                  "An error instead of the list stops the application, and it cannot tell the user which properties the bundle lacks.")
    check(calls == calls_expected, "A get_<name> method runs more or fewer times than once per initialize and read", "pythonic: getters run once until the next initialize", calls_expected, calls, why)


def mode_tracking(p, work):
    """``ConfigWorkflow.patch_bundle_tracking``: the tracking handlers join the engines that the configuration has, the top-level settings fill only the gaps, and the
    executed configuration is saved where ``save_execute_config`` says."""
    from monai.bundle.utils import DEFAULT_MLFLOW_SETTINGS

    why = "Experiment tracking is added to a bundle at run time. A handler on the wrong engine, or a setting of the user that is overwritten, logs the wrong run."
    root = os.path.join(work, "bundle")
    os.makedirs(root)
    config = {"bundle_root": root}
    has = {"trainer": p.bool(), "validator": p.bool(), "evaluator": p.bool()}
    lists = {k: p.bool() for k in has}  # the engine already has a list of handlers
    if has["trainer"]:
        config["train"] = {"trainer": {"max_epochs": 1}}
        if lists["trainer"]:
            config["train"]["handlers"] = [{"name": "old"}]
    if has["validator"]:
        config["validate"] = {"evaluator": {"mode": "eval"}}
        if lists["validator"]:
            config["validate"]["handlers"] = [{"name": "old"}]
    if has["evaluator"]:
        config["evaluator"] = {"mode": "eval"}
        if lists["evaluator"]:
            config["handlers"] = [{"name": "old"}]
    own_name = p.bool()
    if own_name:
        config["experiment_name"] = "mine"
    save = p.pick(["default", "default", "off", "path", "own output_dir"])
    if save == "off":
        config["save_execute_config"] = False
    elif save == "path":
        config["save_execute_config"] = os.path.join(work, "kept", "run.json")
    elif save == "own output_dir":
        config["output_dir"] = os.path.join(work, "results")
    custom = p.bool()
    if custom:
        settings = {"handlers_id": {"trainer": {"id": "train#trainer", "handlers": "train#handlers"}, "validator": {"id": "validate#evaluator", "handlers": "validate#handlers"},
                                    "evaluator": {"id": "evaluator", "handlers": "handlers"}},
                    "configs": {"experiment_name": "theirs", "extra": 5, "trainer": {"name": "T"}, "validator": {"name": "V"}, "evaluator": {"name": "E"}}}
    else:
        settings = copy.deepcopy(DEFAULT_MLFLOW_SETTINGS)
    harness.note("case", dict(engines=has, existing_handler_lists=lists, own_experiment_name=own_name, save_execute_config=save, settings="custom" if custom else "mlflow defaults"))
    harness.code(f"parser = ConfigParser({config!r})", f"ConfigWorkflow.patch_bundle_tracking(parser, {'settings' if custom else 'DEFAULT_MLFLOW_SETTINGS'})")
    parser = ConfigParser(copy.deepcopy(config))
    before = copy.deepcopy(settings)
    with harness.rejects(strict=True) as r:
        ConfigWorkflow.patch_bundle_tracking(parser=parser, settings=settings)
    if not r.ok:
        return
    got = parser.get()
    places = {"trainer": ("train", "trainer", "handlers", "train_handlers"), "validator": ("validate", "evaluator", "handlers", "val_handlers"), "evaluator": (None, "evaluator", "handlers", "val_handlers")}
    for kind, (section, engine_key, list_key, fallback) in places.items():
        scope = got.get(section, {}) if section else got
        want = before["configs"][kind]
        if not has[kind]:
            check(section not in got if section else ("evaluator" not in got and "handlers" not in got), f"patch_bundle_tracking adds a {kind} that the configuration does not have",
                  "tracking: no engine, no handler", got=sorted(got))
            continue
        if lists[kind]:
            handlers = scope[list_key]
            check(handlers == [{"name": "old"}, want] and fallback not in scope[engine_key], f"patch_bundle_tracking does not append the {kind} handler to the existing handlers",
                  "tracking: handler appended", [{"name": "old"}, want], handlers, why)
        else:
            check(scope[engine_key].get(fallback) == [want], f"patch_bundle_tracking does not give a {kind} without handlers a list with the tracking handler",
                  "tracking: handler list created", [want], scope[engine_key].get(fallback), why)
    check(got.get("experiment_name") == ("mine" if own_name else before["configs"]["experiment_name"]), "patch_bundle_tracking overwrites a setting that the configuration already has, or leaves a gap",
          "tracking: settings fill gaps only", "mine" if own_name else before["configs"]["experiment_name"], got.get("experiment_name"), why)
    saved = [os.path.join(d, f) for d, _, files in os.walk(work) for f in files if f.endswith(".json")]
    if save == "off":
        check(not saved and got["save_execute_config"] is None, "patch_bundle_tracking saves the configuration although save_execute_config is False", "tracking: no save", [], saved)
        return
    folder = {"path": os.path.join(work, "kept"), "own output_dir": os.path.join(work, "results")}.get(save, os.path.join(root, "eval"))
    check(len(saved) == 1 and os.path.dirname(saved[0]) == folder and (save != "path" or saved[0].endswith("run.json")), "patch_bundle_tracking saves the executed configuration in another place than asked",
          "tracking: save location", folder, saved, why)
    if len(saved) == 1:
        with open(saved[0]) as f:
            written = json.load(f)
        check(written == json.loads(json.dumps(got)), "The saved configuration differs from the patched configuration", "tracking: saved content", sorted(got), sorted(written), why)
        if save != "path":
            check(parser.get_parsed_content("save_execute_config") == saved[0],
                  "After patch_bundle_tracking, save_execute_config does not name the file that was written" + (" when output_dir is a plain path" if save == "own output_dir" else ""),
                  "tracking: saved path in the configuration", saved[0], parser.get_parsed_content("save_execute_config"),
                  "The tracking handler logs the file that save_execute_config names as an artifact of the run. A wrong name logs nothing or fails.")


DOT_KEYS = ["a", "b", "net", "lr", "keys", "items", "x_y", "k1"]


def _dot_value(p, depth):
    kind = p.pick(["int", "float", "text", "bool", "none", "dict", "list", "dict", "list"] if depth < 3 else ["int", "float", "text", "bool", "none"])
    if kind == "int":
        return p.int(-9, 99)
    if kind == "float":
        return p.int(0, 40) / 8
    if kind == "text":
        return p.pick(["adam", "", "tr ue", "a b", "None", "x.y"])
    if kind == "bool":
        return p.bool()
    if kind == "none":
        return None
    if kind == "dict":
        return {key: _dot_value(p, depth + 1) for key in dict.fromkeys(p.pick(DOT_KEYS) for _ in range(p.int(0, 3)))}
    return [_dot_value(p, depth + 1) for _ in range(p.int(0, 3))]


def _dot_walk(p, model, top):
    """A random path of keys and indexes from a top-level key down the model."""
    path, cur = [top], model[top]
    while isinstance(cur, (dict, list)) and cur and p.int(0, 3):
        key = p.pick(list(cur)) if isinstance(cur, dict) else p.int(0, len(cur) - 1)
        path.append(key)
        cur = cur[key]
    return path, cur


def _dot_get(p, parser, path, steps):
    """Follow the path with a drawn mix of dot access and bracket access, and record the expression."""
    cur = getattr(parser, path[0])
    steps.append(f"parser.{path[0]}")
    for key in path[1:]:
        if isinstance(key, int):
            use = p.pick([key, str(key)])
            cur = cur[use]
            steps.append(f"[{use!r}]")
        elif p.bool():
            cur = getattr(cur, key)
            steps.append(f".{key}")
        else:
            cur = cur[key]
            steps.append(f"[{key!r}]")
    return cur


def mode_dots(p, work):
    """Dot access and bracket access to a configuration (``parser.a.b[0].c``) against a plain model of the same data."""
    import copy
    import pickle

    from monai.bundle.config_parser import _ConfigProxy

    why = ("Dot access is the short way to read and change a bundle configuration from Python. A read that gives another value, or a write that does not reach the "
           "configuration, changes the model or the training without an error.")
    model = {}
    for name in ["A", "B", "C"][: p.int(1, 3)]:
        value = _dot_value(p, 1)
        model[name] = value if isinstance(value, (dict, list)) else {"v": value, "sub": _dot_value(p, 2)}
    link = p.pick(["none", "item", "expression", "two hops"])
    source = copy.deepcopy(model)
    if link == "item":
        source["R"] = "@A"
    elif link != "none":
        source["R"] = "$@A"
        if link == "two hops":
            source["R2"] = "$@R"
    via = {"none": None, "item": "R", "expression": "R", "two hops": "R2"}[link]
    parser = ConfigParser(copy.deepcopy(source))
    lines = [f"parser = ConfigParser({source!r})"]
    harness.note("config", source)

    def same_everywhere(label):
        harness.code(*lines, imports=["from monai.bundle import ConfigParser"])
        for name in model:
            got_source, got_parsed = parser[name], parser.get_parsed_content(name)
            check(got_source == model[name], f"After {label}, the configuration source differs from a plain model of the same steps", f"dots: source after {label}", model[name], got_source, why)
            check(got_parsed == model[name], f"After {label}, the parsed content differs from a plain model of the same steps", f"dots: parsed after {label}", model[name], got_parsed, why)
        if via:
            got = parser.get_parsed_content(via)
            check(got == model["A"], f"After {label}, an item that refers to the changed part gives an older value", f"dots: reference after {label}", model["A"], got, why)

    for _ in range(p.int(1, 6)):
        step = p.pick(["read", "read", "container", "write", "write", "delete", "missing", "method", "through a reference", "nested through a reference"])
        harness.feature("dots step", step)
        top = p.pick(list(model))
        path, want = _dot_walk(p, model, top)
        steps = []
        if step == "read":
            got = _dot_get(p, parser, path, steps)
            lines.append("".join(steps))
            harness.code(*lines, imports=["from monai.bundle import ConfigParser"])
            check(got == want and (isinstance(got, _ConfigProxy) or type(got) is type(want)), "A value read by dot or bracket access differs from the configuration", "dots: read", want,
                  got, why)
            check(isinstance(got, _ConfigProxy) == isinstance(want, (dict, list)), "Dot access wraps a plain value, or returns a container that cannot chain further", "dots: wrapped kind",
                  type(want).__name__, type(got).__name__, why)
        elif step == "container":
            while not isinstance(want, (dict, list)):
                path, want = path[:-1], _dot_walk(p, model, top)[1] if len(path) == 1 else None
                if want is None:
                    want = model
                    for key in path:
                        want = want[key]
            got = _dot_get(p, parser, path, steps)
            lines.append(f"box = {''.join(steps)}")
            harness.code(*lines, "len(box), list(box), bool(box), repr(box), copy.copy(box), copy.deepcopy(box), pickle.loads(pickle.dumps(box)), box._raw",
                         imports=["from monai.bundle import ConfigParser", "import copy", "import pickle"])
            probe = p.pick(DOT_KEYS + [0, 1, "adam"])
            facts = [len(got), list(got), bool(got), repr(got), probe in got, got == want, got == copy.deepcopy(want), got != want]
            expect = [len(want), list(want), bool(want), repr(want), probe in want, True, True, False]
            check(facts == expect, "A container reached by dot access answers len, iteration, truth, repr, membership or equality unlike the plain container", "dots: container protocol",
                  expect, facts, why)
            copies = [copy.copy(got), copy.deepcopy(got), pickle.loads(pickle.dumps(got))]
            check(all(type(c) is type(want) and c == want for c in copies), "A copy or a pickle of a container reached by dot access is not the plain container", "dots: copies are plain",
                  type(want).__name__, [type(c).__name__ for c in copies], why)
            check(got._raw is parser.get_parsed_content("::".join(str(k) for k in path)), "_raw is not the parsed container", "dots: raw view", "the parsed container", type(got._raw).__name__, why)
            try:
                got._raw = 1
                refused = False
            except AttributeError:
                refused = True
            check(refused and not hasattr(got, "__wrapped__"), "_raw can be assigned, or the proxy claims a dunder attribute that it does not have", "dots: raw is read-only", True, refused, why)
        elif step in ("write", "delete"):
            while not isinstance(want, (dict, list)):
                path = path[:-1]
                want = model
                for key in path:
                    want = want[key]
            box = _dot_get(p, parser, path, steps)
            if isinstance(want, dict):
                key = p.pick(DOT_KEYS)
            else:
                key = p.int(0, len(want) + 1)
            exists = key in want if isinstance(want, dict) else key < len(want)
            value = _dot_value(p, 2)
            attr = isinstance(key, str) and p.bool()
            text = "".join(steps) + (f".{key}" if attr else f"[{key!r}]")
            lines.append(f"{text} = {value!r}" if step == "write" else f"del {text}")
            harness.code(*lines, imports=["from monai.bundle import ConfigParser"])
            try:
                if step == "write":
                    setattr(box, key, value) if attr else box.__setitem__(key, value)
                else:
                    delattr(box, key) if attr else box.__delitem__(key)
                error = None
            except (KeyError, IndexError) as e:
                error = type(e).__name__
            should = None if exists or (step == "write" and isinstance(want, dict)) else ("KeyError" if isinstance(want, dict) else "IndexError")
            check(error == should, "A write or a delete by dot access raises unlike the plain container, or passes where the plain container raises", f"dots: {step} outcome", should, error,
                  why)
            if error is None:
                if step == "write":
                    want[key] = copy.deepcopy(value)
                else:
                    del want[key]
            same_everywhere(step)
        elif step == "missing":
            while not isinstance(want, (dict, list)):
                path = path[:-1]
                want = model
                for key in path:
                    want = want[key]
            box = _dot_get(p, parser, path, steps)
            how = p.pick(["attribute", "key", "index", "top"])
            lines.append("".join(steps) + {"attribute": ".absent", "key": "['absent']", "index": "[99]", "top": ""}[how] + ("  # then parser.absent" if how == "top" else ""))
            harness.code(*lines, imports=["from monai.bundle import ConfigParser"])
            try:
                if how == "attribute":
                    box.absent
                elif how == "key":
                    box["absent"]
                elif how == "index":
                    box[99]
                else:
                    parser.absent
                error = None
            except (AttributeError, KeyError, IndexError, TypeError) as e:
                error = type(e).__name__
            if how == "attribute":
                should = ["AttributeError"]
            elif how == "top":
                should = ["KeyError"]
            elif isinstance(want, dict):
                should = ["KeyError"]
            else:
                should = ["IndexError"] if how == "index" else ["TypeError"]
            check(error in should, "A missing name does not raise the error that the plain container raises", f"dots: missing {how}", should, error, why)
        elif step == "method":
            while not isinstance(want, (dict, list)):
                path = path[:-1]
                want = model
                for key in path:
                    want = want[key]
            box = _dot_get(p, parser, path, steps)
            if isinstance(want, dict):
                name = p.pick(["keys", "items", "values"])
                lines.append("".join(steps) + f".{name}")
                harness.code(*lines, imports=["from monai.bundle import ConfigParser"])
                got = getattr(box, name)
                if name in want:  # a configuration key wins over the method of the same name
                    check(got == want[name], "A configuration key named like a dict method does not win on dot access", "dots: key shadows a method", want[name], got, why)
                else:
                    check(list(got()) == list(getattr(want, name)()), "A dict method reached through dot access gives another answer than the plain dict", "dots: dict method",
                          list(getattr(want, name)()), list(got()), why)
            else:
                probe = want[0] if want and p.bool() else 12345
                lines.append("".join(steps) + f".count({probe!r}); " + "".join(steps) + "[-1]")
                harness.code(*lines, imports=["from monai.bundle import ConfigParser"])
                check(box.count(probe) == want.count(probe), "A list method reached through dot access gives another answer than the plain list", "dots: list method", want.count(probe),
                      box.count(probe), why)
                if want:
                    check(box[-1] == want[-1], "A negative index gives another item than the plain list", "dots: negative index", want[-1], box[-1], why)
        elif via is None or not isinstance(model["A"], dict):
            continue
        elif step == "through a reference":
            box = getattr(parser, via)
            key, value, attr = p.pick(DOT_KEYS), _dot_value(p, 3), p.bool()
            lines.append(f"parser.{via}" + (f".{key}" if attr else f"[{key!r}]") + f" = {value!r}")
            harness.code(*lines, imports=["from monai.bundle import ConfigParser"])
            check(box == model["A"] and len(box) == len(model["A"]), "An item that refers to another part reads as another value by dot access", "dots: read through a reference", model["A"],
                  box, why)
            setattr(box, key, value) if attr else box.__setitem__(key, value)
            model["A"][key] = copy.deepcopy(value)
            check(parser[via] == source[via], "A write through a reference replaces the reference text", "dots: reference text stays", source[via], parser[via], why)
            same_everywhere("a write through a reference")
            read = getattr(getattr(parser, via), key) if p.bool() else getattr(parser, via)[key]
            check(read == value, "A value written through a reference reads back as another value", "dots: read back through a reference", value, read, why)
        else:
            inner = [k for k, v in model["A"].items() if isinstance(v, dict)]
            if not inner:
                continue
            name, key, value = p.pick(inner), p.pick(DOT_KEYS), p.int(100, 999)
            lines.append(f"parser.{via}.{name}[{key!r}] = {value}")
            harness.code(*lines, f"parser.get_parsed_content('A::{name}::{key}')", imports=["from monai.bundle import ConfigParser"])
            child = getattr(getattr(parser, via), name)
            child[key] = value
            got = parser["A"][name].get(key, "absent")
            check(got == value, "A write two levels below a reference is lost without an error: the configuration source keeps the old value (the same write one level below the "
                  "reference, or without the reference, reaches the source)", "dots: nested write through a reference", value, got, why)
            model["A"][name][key] = value


MODES.append("pythonic")
MODES.append("tracking")
MODES.append("dots")
RUN = {name: globals()["mode_" + name] for name in MODES}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.note("mode", mode)
    harness.feature("mode", mode)
    work = tempfile.mkdtemp(dir=WORK)
    cwd, path = os.getcwd(), list(os.sys.path)
    try:
        RUN[mode](p, work)
    finally:
        os.chdir(cwd)
        os.sys.path[:] = path  # ConfigWorkflow.run adds the bundle folder on every call
        shutil.rmtree(work, ignore_errors=True)


def seeds():
    out = []
    for i in range(len(MODES)):
        out.append(bytes(64) + bytes([i]))  # values are read from the end, so the last byte picks the mode
        for k in range(12):
            out.append(bytes([(7 * i + 13 * j + 31 * k + j * k) % 256 for j in range(160)]) + bytes([i]))
    return out


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
