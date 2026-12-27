#!/usr/bin/env python3
"""Fuzz ``Bio.Phylo.PAML.codeml`` with the output of the site models M7 and M8 of PAML.

These models are the usual test for positive selection. The harness writes the output of codeml 4.9 for a tree of three
to eight species and compares the numbers that ``codeml.read`` gives with the file: the likelihood, the list of fitted
parameters and the classes of sites.
"""

import os
import tempfile
import warnings

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from Bio.Phylo.PAML import codeml

warnings.filterwarnings("ignore")
WHY = (
    "The reader takes every line with as many numbers as there are parameters for the list of parameters. codeml prints ten site classes or a grid of ten values for these models, "
    "and 8 numbers for each branch, so with 5 species (M7) or 3 or 4 species (M8) such a line replaces the list. The omega values of M7 are then lost. There is no warning."
)
NOTE = "Note: Branch length is defined as number of nucleotide substitutions per codon (not per neucleotide site)."


def numbers(values, width=9, digits=5):
    """Print numbers as codeml does."""
    return "".join(f"{value:{width}.{digits}f}" for value in values)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    model = p.pick([7, 8])
    species = p.int(3, 8)
    names = [f"sp{k + 1}" for k in range(species)]
    lengths = [p.int(1, 999999) / 10**6 for _ in range(2 * species - 3)]
    kappa, shape_p, shape_q = (p.int(5000, 9999999) / 10**6 for _ in range(3))
    share, selected = p.int(500000, 999999) / 10**6, p.int(1000001, 9999999) / 10**6
    fitted = lengths + [kappa] + ([share, shape_p, shape_q, selected] if model == 8 else [shape_p, shape_q])
    omegas = sorted(p.int(0, 100000) / 10**5 for _ in range(10)) + ([selected] if model == 8 else [])
    shares = [share / 10] * 10 + [1 - share] if model == 8 else [0.1] * 10
    # a tree without a root: the first three branches meet, and each further species splits the last one
    tree, count, labels = [f"{name}: {lengths[k]:.6f}" for k, name in enumerate(names[:3])], 3, [f"{species + 1}..{k + 1}" for k in range(3)]
    for k in range(3, species):
        tree[2] = f"({tree[2]}, {names[k]}: {lengths[count]:.6f}): {lengths[count + 1]:.6f}"
        count += 2
        labels += [f"{species + k - 1}..{k + 1}", f"{species + k - 2}..{species + k - 1}"]
    newick = f"({', '.join(tree)});"
    plain = newick
    for k, name in enumerate(names):
        plain = plain.replace(f"{name}:", f"{k + 1}:")
    likelihood = -p.int(100000000, 9999999999) / 10**6
    total = sum(lengths)
    text = f"CODONML (in paml version 4.9j, October 2019)  genes.phy\nModel: One dN/dS ratio, \nCodon frequency model: F3x4\nSite-class models: \nns = {species:3d}  ls = 300\n\n"
    text += f"Model {model}: {'beta (10 categories)' if model == 7 else 'beta&w>1 (11 categories)'}\n\n\n"
    text += f"TREE #  1:  tree;   MP score: 146\nlnL(ntime:{len(lengths):3d}  np:{len(fitted):3d}): {likelihood:13.6f}      +0.000000\n"
    text += "".join(f"{label:>9}" for label in labels) + f"\n{''.join(f' {value:.6f}' for value in fitted)}\n\n{NOTE}\n\ntree length = {total:9.6f}\n\n{plain}\n\n{newick}\n\nDetailed output identifying parameters\n\nkappa (ts/tv) = {kappa:8.5f}\n\n"
    text += f"Parameters in M7 (beta):\n p = {shape_p:9.5f}  q = {shape_q:9.5f}\n\n\n" if model == 7 else f"Parameters in M8 (beta&w>1):\n  p0 = {share:9.5f}  p = {shape_p:9.5f} q = {shape_q:9.5f}\n (p1 = {1 - share:9.5f}) w = {selected:9.5f}\n\n\n"
    text += f"MLEs of dN/dS (w) for site classes (K={len(omegas)})\n\np: {numbers(shares)}\nw: {numbers(omegas)}\n\n"
    mean = sum(a * b for a, b in zip(shares, omegas))
    text += "dN & dS for each branch\n\n branch          t       N       S   dN/dS      dN      dS  N*dN  S*dS\n\n"
    text += "".join(f"{label:>7}   {t:9.3f}{676.0:9.1f}{224.0:9.1f}{mean:9.4f}{t / 3 * mean:9.4f}{t / 3:9.4f}{225 * t * mean:7.1f}{75 * t:7.1f}\n" for label, t in zip(labels, lengths)) + "\n\n"
    if model == 8:
        grid = [p.int(0, 999) / 1000 for _ in range(10)]
        text += "The grid \n\n" + "".join(f"{name}: {numbers([(k + 0.5) / step for k in range(10)], 7, 3)}\n" for name, step in (("p0", 10), ("p ", 5), ("q ", 5), ("ws", 1)))
        text += "\n\nPosterior on the grid\n\n" + "".join(f"{name}: {numbers(grid, 7, 3)}\n" for name in ("p0", "p ", "q ", "ws")) + "\n"
    text += "Time used:  0:12\n"
    lines = [
        f"text = {text!r}",
        "with open('codeml.txt', 'w') as file:",
        "    file.write(text)",
        f"result = codeml.read('codeml.txt')['NSsites'][{model}]",
        "parameters = result['parameters']",
        "found = [parameters['parameter list'], [float(site['omega']) for site in parameters.get('site classes', {}).values()]]",
        f"expected = {[' '.join(f'{value:.6f}' for value in fitted), [float(f'{value:.5f}') for value in omegas]]!r}",
    ]
    harness.feature("paml", model, species)
    harness.note("tree", f"{species} species, model M{model}, {len(fitted)} parameters")
    harness.attach("codeml.txt", text)
    harness.code(*lines, imports=["from Bio.Phylo.PAML import codeml"])
    space = {"codeml": codeml}
    before = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
        finally:
            os.chdir(before)
    result, parameters = space["result"], space["parameters"]
    near = [
        ("likelihood", result.get("lnL"), likelihood), ("tree length", result.get("tree length"), total), ("kappa", parameters.get("kappa"), kappa),
        ("p", parameters.get("p"), shape_p), ("q", parameters.get("q"), shape_q),
    ]
    wrong = [(name, got, want) for name, got, want in near if got is None or abs(got - want) > 1e-5]
    harness.check(not wrong, "codeml.read gives other numbers than the file has", check="paml models: numbers", expected=[(name, want) for name, _, want in wrong], got=[(name, got) for name, got, _ in wrong], priority=harness.HIGH)
    found, expected = space["found"], space["expected"]
    clash = len(fitted) in (8, 10)  # the lines of the branch table have 8 numbers, the classes and the grid have 10
    harness.check(found == expected, "codeml.read gives a wrong list of parameters for the site models M7 and M8" if clash else "codeml.read gives other parameters or site classes than the file has",
                  check="paml models: parameter list" if clash else "paml models: site classes", expected=expected, got=found, why=WHY if clash else None, priority=harness.MID if clash else harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(2, per=30))
