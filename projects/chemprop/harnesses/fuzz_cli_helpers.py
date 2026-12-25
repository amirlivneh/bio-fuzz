#!/usr/bin/env python3
"""Fuzz the small helpers that turn chemprop's command line text and SMILES into Python objects.

These helpers run before any model code, so a wrong value here silently changes what is trained.

* ``indices``: the index lists of a splits file (``"0,1,2-4"``) parse to the listed rows.
* ``activation``: ``--activation-args`` values (``0.2``, ``negative_slope=0.2``, ``inplace=true``)
  become the right Python values, and ``parse_activation`` builds the activation with them.
* ``bounded``: the range check used for numeric options accepts exactly the values in range.
* ``search``: the hyperparameter search helpers (``chemprop hpopt``) expand keywords to the
  documented parameters, drop the ones the model type cannot use, and turn a sampled configuration
  into training arguments (the learning rate ratios times the maximum learning rate).
* ``datapoints``: ``from_smi`` builds the same molecule or reaction as ``make_mol`` with the same
  options, agents of a reaction join the reactants, and the lazy datapoints (which parse their
  SMILES on first use) give the same molecules and the same graphs as the eager ones.
"""

import argparse
import copy
import logging
import os
import shutil
import tempfile
import warnings
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("chemprop"):
    import numpy as np
    from rdkit import Chem
    from torch import nn

    from chemprop.cli import hpopt
    from chemprop.cli.utils import activation_function_argument, parse_activation, parse_indices
    from chemprop.cli.utils.args import bounded, lowercase, uppercase
    from chemprop.data import (
        LazyMoleculeDatapoint,
        LazyReactionDatapoint,
        MoleculeDatapoint,
        MoleculeDataset,
        ReactionDatapoint,
    )
    from chemprop.utils import make_mol

harness.quiet_rdkit()
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

WHY = ("These helpers read what the user typed. A wrong value is used for training without any error, so the model "
       "that is trained is not the model that was asked for.")
WORK = Path(tempfile.mkdtemp(prefix="fuzz_cli_helpers_"))


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def mode_indices(p):
    parts, want = [], []
    for _ in range(p.int(1, 6)):
        start = p.int(0, 40)
        pad = p.pick(["", "", " "])
        if p.bool():
            end = start + p.int(0, 6)
            parts.append(f"{pad}{start}-{end}{pad}")
            want += list(range(start, end + 1))
        else:
            parts.append(f"{pad}{start}{pad}")
            want.append(start)
    text = ",".join(parts)
    harness.note("text", text)
    harness.code(f"print(parse_indices({text!r}))", imports=["from chemprop.cli.utils import parse_indices"])
    got = parse_indices(text)
    check(got == want, "parse_indices does not return the rows that the text lists", "index list", want, got)
    as_list = parse_indices(list(want))
    check(as_list == want, "parse_indices changes a list of indices", "index list passthrough", want, as_list)


# text -> the value the option documents for it
ARGUMENT_TEXTS = [("0.2", 0.2), ("1", 1), ("-3", -3), ("1e-2", 0.01), ("true", True), ("False", False), ("TRUE", True),
                  (" 7 ", 7), ("abc", "abc"), ("0", 0), ("inf", float("inf")), ("1.0", 1.0), ("tanh", "tanh")]
# activation class -> (positional parameter names, values that are valid for them)
ACTIVATIONS = {
    nn.LeakyReLU: (["negative_slope"], {"negative_slope": ["0.2", "0.01", "1"], "inplace": ["true", "False"]}),
    nn.ELU: (["alpha"], {"alpha": ["0.5", "2", "1.0"], "inplace": ["true", "false"]}),
    nn.Hardtanh: (["min_val", "max_val"], {"min_val": ["-2", "-0.5"], "max_val": ["0.5", "3"]}),
    nn.Softplus: (["beta", "threshold"], {"beta": ["2", "0.5"], "threshold": ["10", "20.0"]}),
    nn.CELU: (["alpha"], {"alpha": ["0.5", "2.0"]}),
}


def mode_activation(p):
    text, want = p.pick(ARGUMENT_TEXTS)
    key = p.pick([None, None, "alpha", "negative_slope", "x"])
    arg = text if key is None else f"{key}={text}"
    harness.note("argument", arg)
    harness.code(f"print(activation_function_argument({arg!r}))",
                 imports=["from chemprop.cli.utils import activation_function_argument, parse_activation",
                          "from torch import nn"])
    got = activation_function_argument(arg)
    want_value = want if key is None else {key: want}
    check(got == want_value and type(got) is type(want_value)
          and (key is not None or type(got) is type(want))
          and (key is None or type(got[key]) is type(want)),
          "activation_function_argument does not turn the text into the documented value", "activation argument",
          want_value, got)

    cls = p.pick(list(ACTIVATIONS))
    positional, choices = ACTIVATIONS[cls]
    texts, expected = [], {}
    for name in positional[:p.int(0, len(positional))]:
        value = p.pick(choices[name])
        texts.append(value)
        expected[name] = activation_function_argument(value)
    for name in choices:
        if name not in expected and p.bool():
            value = p.pick(choices[name])
            texts.append(f"{name}={value}")
            expected[name] = activation_function_argument(value)
    harness.note("activation", f"{cls.__name__} {' '.join(texts)}")
    harness.code(f"act = parse_activation(nn.{cls.__name__}, [activation_function_argument(a) for a in {texts!r}])",
                 "print(act)")
    arguments = [activation_function_argument(t) for t in texts] if texts or p.bool() else None
    act = parse_activation(cls, arguments)
    got_values = {name: getattr(act, name) for name in expected}
    check(isinstance(act, cls) and got_values == expected,
          "parse_activation builds an activation whose parameters differ from the --activation-args values",
          "activation parameters", expected, got_values)
    check(uppercase("ReLu") == "RELU" and lowercase("ReLu") == "relu", "The case helpers change letters",
          "case helpers", ("RELU", "relu"), (uppercase("ReLu"), lowercase("ReLu")), priority=harness.LOW)


def mode_bounded(p):
    lo = p.pick([None, 0, 1, -5, 0.5])
    hi = p.pick([None, 1, 100, 10, 0.5])
    x = p.pick([p.int(-10, 110), p.int(-10, 110) / 2, 0, 1, 0.5, lo if lo is not None else 0,
                hi if hi is not None else 0])
    harness.note("bounds", (lo, hi))
    harness.note("value", x)
    harness.code(f"print(bounded({lo}, {hi})(float)({str(x)!r}))", imports=["from chemprop.cli.utils.args import bounded"])
    if lo is None and hi is None:
        with harness.rejects(ValueError):
            bounded(lo, hi)
            check(False, "bounded() with no bounds does not raise", "bounded without bounds", "ValueError", None,
                  priority=harness.LOW)
        return
    parse = bounded(lo, hi)(float)
    check(parse.__name__ == "float", "bounded() hides the name of the wrapped parser, which argparse shows in its "
          "error messages", "bounded keeps the parser name", "float", parse.__name__, priority=harness.LOW)
    inside = (lo is None or x >= lo) and (hi is None or x <= hi)
    try:
        got = parse(str(x))
    except ValueError:
        check(not inside, "A numeric option refuses a value inside its documented range", "bounded accepts values in range",
              f"{x} accepted for [{lo}, {hi}]", "ValueError")
        return
    check(inside, "A numeric option accepts a value outside its documented range", "bounded refuses values out of range",
          f"ValueError for {x} outside [{lo}, {hi}]", got)
    check(got == float(x), "A bounded numeric option returns a different number than the text", "bounded value",
          float(x), got)


MPNN_ONLY = ["activation", "dropout", "depth", "aggregation", "aggregation_norm", "message_hidden_dim"]
ATOM_BOND = ["atom_ffn_hidden_dim", "atom_ffn_num_layers", "bond_ffn_hidden_dim", "bond_ffn_num_layers"]
CONSTRAINER = ["atom_constrainer_ffn_hidden_dim", "atom_constrainer_ffn_num_layers",
               "bond_constrainer_ffn_hidden_dim", "bond_constrainer_ffn_num_layers"]
BASIC = ["depth", "ffn_num_layers", "dropout", "ffn_hidden_dim", "message_hidden_dim", *ATOM_BOND, *CONSTRAINER]
LEARNING_RATE = ["max_lr", "init_lr_ratio", "final_lr_ratio", "warmup_epochs"]
ALL = [*MPNN_ONLY, "ffn_hidden_dim", "ffn_num_layers", *ATOM_BOND, *CONSTRAINER, "batch_size", *LEARNING_RATE]
KEYWORDS = {"basic": BASIC, "learning_rate": LEARNING_RATE, "all": ALL, "init_lr": ["init_lr_ratio"],
            "final_lr": ["final_lr_ratio"]}
LIST_VALUED = ["message_hidden_dim", "depth", "ffn_hidden_dim", "atom_ffn_hidden_dim", "bond_ffn_hidden_dim",
               "atom_constrainer_ffn_hidden_dim", "bond_constrainer_ffn_hidden_dim"]


def mode_search(p):
    keywords = [p.pick([*KEYWORDS, *ALL]) for _ in range(p.int(1, 4))]
    if p.int(0, 15) == 15:
        keywords.append("learning-rate")  # not a keyword
    atom_bond = harness.setting("atom and bond targets", p.bool(), False)
    foundation = harness.setting("foundation model", p.bool(), False)
    constraints = harness.setting("constraints", p.bool(), False)
    samples = p.pick([10, 1, 7])
    initial = p.pick([None, 0, 3])
    save_dir = WORK / "hpopt"
    args = argparse.Namespace(
        hpopt_save_dir=save_dir if p.bool() else None, data_path=[WORK / "data.csv"],
        search_parameter_keywords=list(keywords),
        mol_target_columns=["a"] if atom_bond and p.bool() else None,
        atom_target_columns=["b"] if atom_bond else None, bond_target_columns=None,
        from_foundation="CHEMELEON" if foundation else None,
        constraints_path=WORK / "constraints.csv" if constraints else None,
        hyperopt_n_initial_points=initial, raytune_num_samples=samples,
        max_lr=p.pick([1e-3, 1e-2]), init_lr=1e-4, final_lr=1e-4, batch_size=64, dropout=0.0, activation="RELU",
        aggregation="norm", aggregation_norm=100, message_hidden_dim=[300], depth=[3], ffn_hidden_dim=[300],
        ffn_num_layers=1, atom_ffn_hidden_dim=[300], atom_ffn_num_layers=1, bond_ffn_hidden_dim=[300],
        bond_ffn_num_layers=1, atom_constrainer_ffn_hidden_dim=[300], atom_constrainer_ffn_num_layers=1,
        bond_constrainer_ffn_hidden_dim=[300], bond_constrainer_ffn_num_layers=1, warmup_epochs=2, epochs=50)
    harness.note("search parameter keywords", keywords)
    harness.code(
        "# args is the namespace that `chemprop hpopt` parses; only the fields below matter here.",
        f"args.search_parameter_keywords = {keywords!r}",
        f"args.atom_target_columns = {args.atom_target_columns!r}; args.from_foundation = {args.from_foundation!r}",
        f"args.constraints_path = {str(args.constraints_path) if constraints else None!r}",
        "print(sorted(hpopt.process_hpopt_args(args).search_parameter_keywords))",
        imports=["from chemprop.cli import hpopt"])
    cwd_default = args.hpopt_save_dir is None
    here = os.getcwd()
    os.chdir(WORK)
    try:
        if "learning-rate" in keywords:
            with harness.rejects(ValueError):
                hpopt.process_hpopt_args(args)
                check(False, "chemprop hpopt accepts a search parameter keyword that does not exist",
                      "unknown search keyword refused", "ValueError", keywords, priority=harness.MID)
            return
        out = hpopt.process_hpopt_args(args)
    finally:
        os.chdir(here)
    want = set()
    for k in keywords:
        want.update(KEYWORDS.get(k, [k]))
    if not atom_bond:
        want -= set(ATOM_BOND)
    if foundation:
        want -= set(MPNN_ONLY)
    if not constraints:
        want -= set(CONSTRAINER)
    got = out.search_parameter_keywords
    check(sorted(got) == sorted(want) and len(set(got)) == len(got),
          "chemprop hpopt searches a different set of hyperparameters than its keywords document for this model",
          "search parameters", sorted(want), sorted(got))
    want_dir = WORK / "chemprop_hpopt" / "data" if cwd_default else save_dir
    check((WORK / out.hpopt_save_dir) == want_dir and want_dir.is_dir(),
          "chemprop hpopt does not create its save folder", "hpopt save folder", str(want_dir), str(out.hpopt_save_dir),
          priority=harness.LOW)
    want_initial = initial if initial else samples // 2
    check(out.hyperopt_n_initial_points == want_initial, "chemprop hpopt does not default the number of initial "
          "points to half the number of samples", "hpopt initial points", want_initial, out.hyperopt_n_initial_points,
          priority=harness.MID)

    searched = [k for k in got if k != "warmup_epochs"]
    space = hpopt.build_search_space(searched, 50)
    check(list(space) == searched, "build_search_space returns other parameters than the ones asked for",
          "search space keys", searched, list(space))

    samples_for = {"activation": ["TANH", "ELU"], "dropout": [0.0, 0.2], "aggregation": ["mean", "sum"],
                   "aggregation_norm": [1, 150], "batch_size": [16, 128], "max_lr": [1e-4, 5e-3],
                   "init_lr_ratio": [0.01, 0.5], "final_lr_ratio": [0.05, 1.0], "warmup_epochs": [1, 20]}
    config = {k: p.pick(samples_for.get(k, [300, 1200] if k.endswith("hidden_dim") else [1, 2, 5])) for k in got}
    harness.note("sampled configuration", config)
    before = copy.deepcopy(out)
    new = hpopt.update_args_with_config(out, config)
    check(vars(before) == vars(out), "update_args_with_config changes the arguments it was given instead of a copy",
          "configuration leaves the base arguments unchanged", vars(before), vars(out), priority=harness.MID)
    max_lr = config.get("max_lr", out.max_lr)
    for key, value in config.items():
        if key == "init_lr_ratio":
            check(np.isclose(new.init_lr, value * max_lr), "The sampled initial learning rate ratio does not give "
                  "initial rate = ratio x maximum rate", "initial learning rate", value * max_lr, new.init_lr)
        elif key == "final_lr_ratio":
            check(np.isclose(new.final_lr, value * max_lr), "The sampled final learning rate ratio does not give "
                  "final rate = ratio x maximum rate", "final learning rate", value * max_lr, new.final_lr)
        else:
            want_value = [value] if key in LIST_VALUED else value
            check(getattr(new, key) == want_value, f"A sampled hyperparameter does not reach the training arguments",
                  "sampled value in the arguments", (key, want_value), (key, getattr(new, key)))
    shutil.rmtree(WORK / "chemprop_hpopt", ignore_errors=True)


MOLECULES = ["CCO", "c1ccccc1O", "[H]C([H])([H])O", "C/C=C/C", "N[C@@H](C)C(=O)O", "[CH3:2][OH:1]", "C", "[NH4+].[Cl-]",
             "[F:3][C:1]([H:4])=[O:2]", "OC(=O)c1ccccc1", "[2H]O[2H]", "C[C@H](F)Cl"]
REACTIONS = [("[CH3:1][OH:2]", "", "[CH2:1]=[O:2]"), ("[CH3:1][Cl:2]", "O", "[CH3:1][OH:3].[Cl-:2]"),
             ("CC(=O)O.OCC", "[H+]", "CC(=O)OCC.O"), ("[H][C:1]([H])=[O:2]", "", "[H][C:1]([H])[OH:2]"),
             ("C/C=C/C", "[Pt]", "CCCC")]


def smiles(mol):
    return Chem.MolToSmiles(mol), mol.GetNumAtoms(), [a.GetAtomMapNum() for a in mol.GetAtoms()]


def mode_datapoints(p):
    flags = {"keep_h": p.bool(), "add_h": p.bool(), "ignore_stereo": p.bool()}
    harness.note("options", flags)
    if p.bool():
        smi = p.pick(MOLECULES)
        flags["reorder_atoms"] = p.bool()
        name = p.pick([None, None, "sample 7"])
        y = np.array([float(p.int(-3, 3))])
        harness.note("SMILES", smi)
        harness.code(
            f"eager = MoleculeDatapoint.from_smi({smi!r}, **{flags!r})",
            f"lazy = LazyMoleculeDatapoint({smi!r}, **{ {'_' + k: v for k, v in flags.items()}!r})",
            "print(Chem.MolToSmiles(eager.mol), Chem.MolToSmiles(lazy.mol), eager.name)",
            imports=["from rdkit import Chem", "from chemprop.data import LazyMoleculeDatapoint, MoleculeDatapoint"])
        kwargs = {} if name is None else {"name": name}
        eager = MoleculeDatapoint.from_smi(smi, y, **flags, **kwargs)
        want = make_mol(smi, **flags)
        check(smiles(eager.mol) == smiles(want), "MoleculeDatapoint.from_smi builds a different molecule than make_mol "
              "with the same options", "from_smi molecule", smiles(want), smiles(eager.mol))
        check(eager.name == (name or smi) and np.array_equal(eager.y, y) and len(eager) == 1 and eager.t == 1,
              "MoleculeDatapoint.from_smi does not keep the name or the target", "from_smi name and target",
              (name or smi, y.tolist()), (eager.name, eager.y))
        extra = np.array([[1.0, np.nan]] * want.GetNumAtoms())
        lazy = LazyMoleculeDatapoint(smi, y=y, V_f=extra.copy(), **{"_" + k: v for k, v in flags.items()})
        check(not np.isnan(lazy.V_f).any() and (lazy.V_f[:, 1] == 0).all(), "LazyMoleculeDatapoint keeps NaN in the "
              "extra atom features instead of the zero that MoleculeDatapoint stores", "lazy datapoint NaN features",
              0.0, lazy.V_f)
        check(lazy._mol_cache is None, "LazyMoleculeDatapoint parses its SMILES before the molecule is used",
              "lazy datapoint is lazy", None, lazy._mol_cache, priority=harness.LOW)
        check(smiles(lazy.mol) == smiles(want) and lazy.mol is lazy.mol and len(lazy) == 1,
              "LazyMoleculeDatapoint gives a different molecule than MoleculeDatapoint for the same SMILES and "
              "options", "lazy molecule", smiles(want), smiles(lazy.mol))
        a = MoleculeDataset([MoleculeDatapoint.from_smi(smi, y, **flags)])[0].mg
        b = MoleculeDataset([LazyMoleculeDatapoint(smi, y=y, **{"_" + k: v for k, v in flags.items()})])[0].mg
        check(np.array_equal(a.V, b.V) and np.array_equal(a.E, b.E) and np.array_equal(a.edge_index, b.edge_index),
              "A dataset of lazy datapoints builds a different molecular graph than a dataset of eager datapoints",
              "lazy dataset graph", (a.V.shape, a.E.shape), (b.V.shape, b.E.shape))
        return

    rct, agent, pdt = p.pick(REACTIONS)
    form = harness.setting("reaction given as", p.pick(["text", "pair", "list"]), "text")
    text = f"{rct}>{agent}>{pdt}"
    harness.note("reaction", text)
    harness.code(
        f"eager = ReactionDatapoint.from_smi({text!r}, **{flags!r})",
        f"lazy = LazyReactionDatapoint.from_smi({text!r}, **{flags!r})",
        "print(Chem.MolToSmiles(eager.rct), Chem.MolToSmiles(eager.pdt), eager.name)",
        "print(Chem.MolToSmiles(lazy.rct), Chem.MolToSmiles(lazy.pdt), lazy.name)",
        imports=["from rdkit import Chem", "from chemprop.data import LazyReactionDatapoint, ReactionDatapoint"])
    if form == "list":
        for cls in (ReactionDatapoint, LazyReactionDatapoint):
            with harness.rejects(TypeError):
                cls.from_smi([rct, pdt], **flags)
                check(False, f"{cls.__name__}.from_smi accepts a list although it documents text or a pair",
                      "reaction input type refused", "TypeError", "accepted", priority=harness.LOW)
        return
    given = text if form == "text" else (rct, pdt)
    want_rct = make_mol(f"{rct}.{agent}" if agent and form == "text" else rct, **flags)
    want_pdt = make_mol(pdt, **flags)
    want_name = text if form == "text" else f"{rct}>>{pdt}"
    eager = ReactionDatapoint.from_smi(given, **flags)
    check(smiles(eager.rct) == smiles(want_rct) and smiles(eager.pdt) == smiles(want_pdt),
          "ReactionDatapoint.from_smi builds different reactants or products than make_mol on the two sides of the "
          "reaction (agents join the reactants)", "reaction from_smi molecules",
          (smiles(want_rct), smiles(want_pdt)), (smiles(eager.rct), smiles(eager.pdt)))
    check(eager.name == want_name and len(eager) == 2, "ReactionDatapoint.from_smi does not name the datapoint after "
          "its reaction", "reaction from_smi name", want_name, eager.name, priority=harness.MID)
    reorder = p.bool()
    lazy = LazyReactionDatapoint.from_smi(given, **flags, reorder_atoms=reorder)
    check(lazy._rct_cache is None and lazy._pdt_cache is None, "LazyReactionDatapoint parses its SMILES before the "
          "molecules are used", "lazy reaction is lazy", None, (lazy._rct_cache, lazy._pdt_cache), priority=harness.LOW)
    lazy_rct = make_mol(f"{rct}.{agent}" if agent and form == "text" else rct, **flags, reorder_atoms=reorder)
    lazy_pdt = make_mol(pdt, **flags, reorder_atoms=reorder)
    check(smiles(lazy.rct) == smiles(lazy_rct) and smiles(lazy.pdt) == smiles(lazy_pdt) and lazy.rct is lazy.rct,
          "LazyReactionDatapoint gives different reactants or products than make_mol with the same options",
          "lazy reaction molecules", (smiles(lazy_rct), smiles(lazy_pdt)), (smiles(lazy.rct), smiles(lazy.pdt)))
    check(lazy.name == want_name and len(lazy) == 2, "LazyReactionDatapoint.from_smi does not name the datapoint after "
          "its reaction", "lazy reaction name", want_name, lazy.name, priority=harness.MID)


MODES = {"indices": mode_indices, "activation": mode_activation, "bounded": mode_bounded, "search": mode_search,
         "datapoints": mode_datapoints}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(list(MODES))
    harness.note("mode", mode)
    MODES[mode](p)


if __name__ == "__main__":
    harness.run(test_one_input, seeds=lambda: harness.mode_seeds(len(MODES)))
