#!/usr/bin/env python3
"""Fuzz Biotite's plots: what a figure shows must be the data that it was given.

A plot cannot be compared by eye here, so each check reads the drawn objects back from the
Matplotlib figure (texts, boxes, lines, tick labels and their positions and colors) and compares
them with the data. Every figure is also rendered once without a window, which runs the drawing
code of Biotite's own figure elements.

Each input picks one kind of plot:

1. ``alignment``: every cell shows the symbol of its sequence and column at the position that the
   line length and the block spacing give; colors follow the color scheme, the similarity of the
   column or the given values; labels and position numbers belong to the right sequence and line.
2. ``logo``: each position holds the symbols that occur there, stacked from rare to frequent, and
   the height of the stack is the information content of the position.
3. ``dendrogram``: each node is drawn at its distance from the root, each leaf has its own row and
   its own label, in all four orientations.
4. ``features``: each feature of an annotation is drawn once per line that it touches, at its
   position in that line, and nothing outside of the requested range is drawn.
5. ``plasmid``: ticks carry their positions, features that overlap are in different rings, and a
   feature that spans the origin is one arrow.
6. ``atoms``: each bond is a line between the positions of its two atoms.
7. ``text``: scaled text fills the requested box in the requested mode; color schemes cover the
   alphabet that they are asked for.
"""

import json
import math
import warnings
from pathlib import Path

import btgen
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

from biofuzz import harness  # noqa: E402

with harness.instrumented_imports("biotite"):
    import biotite.sequence as seq
    import biotite.sequence.align as align
    import biotite.sequence.graphics as graphics
    import biotite.sequence.phylo as phylo
    import biotite.structure as struc
    import biotite.structure.graphics as sgraphics
    import biotite.visualize as visualize

btgen.use_ccd()
warnings.filterwarnings("ignore")
IMPORTS = ["import numpy as np", "import matplotlib.pyplot as plt", "import biotite.sequence as seq", "import biotite.sequence.align as align", "import biotite.sequence.graphics as graphics"]
WHY = ("Figures of alignments, trees and feature maps go into papers and talks. A symbol in the wrong cell, a label on the wrong row or a feature at "
       "the wrong position is a figure that states something that the data does not hold, and nobody checks a figure against the data by hand.")
FIGURE = plt.figure(figsize=(4, 3), dpi=40)
PROTEIN = seq.ProteinSequence("A").get_alphabet()
SCHEMES = [json.loads(path.read_text()) for path in sorted(Path(graphics.__file__).parent.glob("color_schemes/*.json"))]


def check(cond, summary, name, expected=None, got=None, priority=harness.HIGH):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def axes(**kwargs):
    FIGURE.clf()
    return FIGURE.add_subplot(111, **kwargs)


def render():
    FIGURE.canvas.draw()


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode.__name__)
    mode(p)


def close(a, b, tol=1e-6) -> bool:
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol, rtol=0)


# --------------------------------------------------------------------------- alignments


def random_alignment(p, lo=2, hi=4, columns_hi=14, protein=None):
    protein = p.bool() if protein is None else protein
    letters = btgen.PROT if protein else btgen.NUC
    n, columns = p.int(lo, hi), p.int(1, columns_hi)
    texts, trace = [""] * n, np.full((columns, n), -1, dtype=np.int64)
    for c in range(columns):
        keep = p.int(0, n - 1)  # no column of gaps only
        for j in range(n):
            if c == 0 or j == keep or p.int(0, 4):
                trace[c, j] = len(texts[j])
                texts[j] += p.pick(letters)
    cls = seq.ProteinSequence if protein else seq.NucleotideSequence
    alignment = align.Alignment([cls(t) for t in texts], trace, 0)
    code = (f"alignment = align.Alignment([seq.{cls.__name__}(t) for t in {texts!r}], np.array({trace.tolist()!r}), 0)")
    return alignment, texts, trace, code, protein


def scheme_colors(name: str, alphabet) -> list | None:
    """The colors of a scheme for an alphabet, read from the scheme files: an exact match of the alphabet first."""
    symbols = list(alphabet.get_symbols())
    fitting = [s for s in SCHEMES if s["name"] == name and s["alphabet"] == symbols] + [s for s in SCHEMES if s["name"] == name and s["alphabet"][:len(symbols)] == symbols]
    if not fitting:
        return None
    return [fitting[0]["colors"].get(symbol, "#FFFFFF") for symbol in symbols]


def mode_alignment(p):
    kind = p.pick(["type", "similarity", "array", "plain"])
    alignment, texts, trace, code, protein = random_alignment(p, hi=2 if kind == "array" else 4, lo=2)
    columns, n = trace.shape
    per_line = p.pick([50, 1, 3, 4, 6, 10])
    block = p.pick([None, None, 1, 2, 3, 5])
    spacing = p.pick([1, 0, 0.5, 2])
    show_numbers = p.bool()
    labels = [f"seq{j}" for j in range(n)] if p.bool() else None
    offsets = [p.pick([None, 0, 10, -3]) for _ in range(n)] if show_numbers and p.bool() else None
    color_symbols = p.bool()
    options = dict(symbols_per_line=per_line, show_numbers=show_numbers, labels=labels, spacing=spacing, symbol_spacing=block, show_line_position=p.bool())
    if offsets is not None:
        options["number_functions"] = [None if o is None else (lambda x, o=o: x + o) for o in offsets]
    shown = {k: (v if k != "number_functions" else f"<add {offsets}>") for k, v in options.items()}
    ax = axes()
    alphabet = alignment.sequences[0].get_alphabet()
    expected_color = None
    harness.feature("alignment", kind, per_line, block, show_numbers, color_symbols)
    valid_block = block is None or per_line % block == 0
    try:
        if kind == "type":
            scheme = p.pick([None, "flower", "rainbow", "clustalx", "blossom", "buried", "nope"])
            colors = scheme_colors(scheme or "flower", alphabet)
            harness.code(code, "fig, ax = plt.subplots()", f"graphics.plot_alignment_type_based(ax, alignment, color_scheme={scheme!r}, color_symbols={color_symbols}, **{shown!r})", imports=IMPORTS)
            try:
                graphics.plot_alignment_type_based(ax, alignment, color_scheme=scheme, color_symbols=color_symbols, **options)
            except ValueError as e:
                if colors is None and "scheme" in str(e):
                    check(scheme is not None, "plot_alignment_type_based fails with its default color scheme for nucleotide sequences: the default 'flower' exists for proteins only",
                          "alignment: default scheme", "a plot", repr(e), harness.LOW)
                    return
                raise
            check(colors is not None, "plot_alignment_type_based accepts a color scheme that does not exist for the alphabet", "alignment: unknown scheme", priority=harness.LOW)
            expected_color = lambda c, j: to_rgba("white" if trace[c, j] == -1 else colors[alignment.sequences[j].code[trace[c, j]]])  # noqa: E731
        elif kind == "similarity":
            matrix = p.pick([None, None, "std"])
            cmap_kind = p.pick(["object", "default", "color", "name"])
            cmap = {"object": plt.colormaps["viridis"], "default": None, "color": None, "name": "viridis"}[cmap_kind]
            color = "tab:red" if cmap_kind == "color" else None
            sub = None if matrix is None else (align.SubstitutionMatrix.std_protein_matrix() if protein else align.SubstitutionMatrix.std_nucleotide_matrix())
            harness.code(code, "fig, ax = plt.subplots()", f"graphics.plot_alignment_similarity_based(ax, alignment, matrix={'None' if sub is None else 'the standard matrix'}, "
                         f"cmap={'plt.colormaps[' + repr('viridis') + ']' if cmap_kind == 'object' else cmap!r}, color={color!r}, color_symbols={color_symbols}, **{shown!r})", imports=IMPORTS)
            harness.feature("similarity", cmap_kind, matrix)
            graphics.plot_alignment_similarity_based(ax, alignment, matrix=sub, cmap=cmap, color=color, color_symbols=color_symbols, **options)
            scores = None if sub is None else sub.score_matrix()

            def similarity(c, j):
                if trace[c, j] == -1:
                    return 0.0
                a = int(alignment.sequences[j].code[trace[c, j]])
                values = []
                for k in range(n):
                    if k == j:
                        continue
                    if trace[c, k] == -1:
                        values.append(0.0)
                        continue
                    b = int(alignment.sequences[k].code[trace[c, k]])
                    values.append(float(a == b) if scores is None else (scores[a, b] - scores[a].min()) / (scores[a].max() - scores[a].min()))
                return float(np.mean(values))

            if cmap_kind == "object":
                expected_color = lambda c, j: cmap(similarity(c, j))  # noqa: E731
        elif kind == "array":
            scores = np.round(np.random.default_rng(p.int(0, 99)).uniform(0, 1, trace.shape), 2)
            color_symbols = False
            harness.code(code, "fig, ax = plt.subplots()", f"graphics.plot_alignment_array(ax, alignment, np.array({scores.tolist()!r}), **{shown!r})", imports=IMPORTS)
            graphics.plot_alignment_array(ax, alignment, scores, **options)
        else:
            scheme = "flower" if protein else "rainbow"
            colors = scheme_colors(scheme, alphabet)
            harness.code(code, "fig, ax = plt.subplots()", f"graphics.plot_alignment(ax, alignment, graphics.LetterTypePlotter(ax, alignment.sequences[0].get_alphabet(), {scheme!r}, "
                         f"color_symbols={color_symbols}), **{shown!r})", imports=IMPORTS)
            graphics.plot_alignment(ax, alignment, graphics.LetterTypePlotter(ax, alphabet, scheme, color_symbols=color_symbols), **options)
            expected_color = lambda c, j: to_rgba("white" if trace[c, j] == -1 else colors[alignment.sequences[j].code[trace[c, j]]])  # noqa: E731
    except ValueError as e:
        if not valid_block and "multiple" in str(e):
            return
        raise
    check(valid_block, "plot_alignment accepts a block length that does not divide the line length", "alignment: block length accepted", priority=harness.LOW)
    render()

    def symbol(c, j):
        if trace[c, j] == -1:
            return "-"
        own = texts[j][trace[c, j]]
        if kind == "array" and j == 1 and trace[c, 0] != -1 and texts[0][trace[c, 0]] == own:
            return "*"  # documented: the second row shows a star where both rows agree
        return own

    want, got = [], []
    for c in range(columns):
        line, pos = divmod(c, per_line)
        x = pos + (pos // block if block else 0)
        for j in range(n):
            want.append((symbol(c, j), x + 0.5, line * (n + spacing) + j + 0.5))
    for text in ax.texts:
        got.append((text.get_text(), *text.get_position()))
    if kind == "array" and len(got) == len(want):
        wrong = [c for c in range(columns) if trace[c, 0] == -1 and got[c * n + 1][0] == "*"]
        check(not wrong, "plot_alignment_array marks a symbol of the second sequence with a star (equal to the first sequence) in a column where the first sequence has a gap: "
              "it compares with the last symbol of the first sequence", "alignment: star at a gap", f"no star in columns {wrong}", [g[0] for g in got], harness.MID)
    check(len(got) == len(want) and all(g[0] == w[0] and close(g[1:], w[1:]) for g, w in zip(got, want)),
          "An alignment plot does not show each symbol in the cell of its column and sequence (lines are filled to the line length, blocks are separated by one empty cell)",
          "alignment: symbols", want, got)
    boxes = [patch for patch in ax.patches]
    check(len(boxes) == len(want) and all(close(b.get_xy(), (w[1] - 0.5, w[2] - 0.5)) for b, w in zip(boxes, want)), "An alignment plot does not draw one box per cell at the cell",
          "alignment: boxes", [(w[1] - 0.5, w[2] - 0.5) for w in want], [tuple(b.get_xy()) for b in boxes])
    if expected_color is not None:
        cells = [(c, j) for c in range(columns) for j in range(n)]
        drawn = [to_rgba(t.get_color()) for t in ax.texts] if color_symbols else [b.get_facecolor() for b in boxes]
        wanted = [to_rgba(expected_color(c, j)) for c, j in cells]
        bad = [(cell, w, d) for cell, w, d in zip(cells, wanted, drawn) if not close(w, d, 1e-3) and not (color_symbols and trace[cell] == -1)]
        check(not bad, "An alignment plot does not color each cell by the symbol (color scheme) or by the similarity of the column", "alignment: colors",
              [b[:2] for b in bad[:5]], [b[2] for b in bad[:5]])
    lines = math.ceil(columns / per_line)
    ticks = [(round(float(y), 6), label.get_text()) for y, label in zip(ax.get_yticks(), ax.get_yticklabels())]
    want_ticks = [] if labels is None else [(round(i * (n + spacing) + j + 0.5, 6), labels[j]) for i in range(lines) for j in range(n)]
    check(ticks == want_ticks, "An alignment plot does not put the label of each sequence at its row in every line", "alignment: labels", want_ticks, ticks)
    twin = [a for a in FIGURE.axes if a is not ax][0]
    numbers = [(round(float(y), 6), label.get_text()) for y, label in zip(twin.get_yticks(), twin.get_yticklabels())]
    want_numbers = []
    if show_numbers:
        for i in range(lines):
            last_column = min((i + 1) * per_line, columns) - 1
            for j in range(n):
                seen = trace[:last_column + 1, j]
                seen = seen[seen != -1]
                if len(seen):
                    offset = 1 if offsets is None or offsets[j] is None else offsets[j]
                    want_numbers.append((round(i * (n + spacing) + j + 0.5, 6), str(int(seen[-1]) + offset)))
    check(numbers == want_numbers, "An alignment plot does not number each line with the position of the last symbol of each sequence in that line", "alignment: numbers", want_numbers, numbers)
    limit = n * lines + spacing * (lines - 1)
    check(close(ax.get_ylim(), (limit, 0)), "The alignment plot does not span all lines", "alignment: height", (limit, 0), ax.get_ylim(), harness.MID)
    if kind == "array":
        name = "viridis"
        first = next(i for i in range(columns * n) if trace[i // n, i % n] != -1)
        harness.code(code, "fig, ax = plt.subplots()", f"signal = np.ones({trace.shape})  # the strongest signal everywhere",
                     f"graphics.plot_alignment_array(ax, alignment, signal, symbols_per_line={columns}, cmap={name!r})",
                     f"expected = plt.colormaps[{name!r}](1.0)", f"got = ax.patches[{first}].get_facecolor()", "print(expected, got)", imports=IMPORTS)
        ax = axes()
        graphics.plot_alignment_array(ax, alignment, np.ones(trace.shape), symbols_per_line=columns, cmap=name)
        got = ax.patches[first].get_facecolor()
        harness.check(close(got, plt.colormaps[name](1.0), 1e-3), "plot_alignment_array ignores the color and the colormap that the caller selects", check="alignment: array colors",
                      expected=plt.colormaps[name](1.0), got=got, priority=harness.MID,
                      why="The documentation describes color and cmap, but the function does not pass them on. The boxes are always orange.")


# --------------------------------------------------------------------------- sequence logo


def mode_logo(p):
    protein = p.bool()
    alphabet = PROTEIN if protein else seq.NucleotideSequence.alphabet_unambiguous
    letters = btgen.PROT if protein else btgen.NUC
    positions = p.int(1, 6)
    counts = np.zeros((positions, len(alphabet)), dtype=int)
    for i in range(positions):
        for _ in range(p.int(1, 4)):
            counts[i, alphabet.encode(p.pick(letters))] += p.int(1, 9)
    gaps = np.array([p.int(0, 3) for _ in range(positions)])
    profile = seq.SequenceProfile(counts, gaps, alphabet)
    scheme = p.pick([None, "flower" if protein else "rainbow", "rainbow"])
    ax = axes()
    harness.code(f"profile = seq.SequenceProfile(np.array({counts.tolist()!r}), np.array({gaps.tolist()!r}), seq.{'ProteinSequence().get_alphabet()' if protein else 'NucleotideSequence.alphabet_unambiguous'})",
                 "fig, ax = plt.subplots()", f"graphics.plot_sequence_logo(ax, profile, {scheme!r})", imports=IMPORTS)
    try:
        graphics.plot_sequence_logo(ax, profile, scheme)
    except ValueError as e:
        if scheme is None and not protein and "scheme" in str(e):
            check(False, "plot_sequence_logo fails with its default color scheme for nucleotide sequences: the default 'flower' exists for proteins only", "logo: default scheme",
                  "a plot", repr(e), harness.LOW)
        raise
    render()
    top = math.log2(len(alphabet))
    colors = scheme_colors(scheme or "flower", alphabet)
    want = []
    for i in range(positions):
        freq = counts[i] / counts[i].sum()
        entropy = -sum(f * math.log2(f) for f in freq if f > 0)
        bottom = 0.0
        for k in sorted(range(len(alphabet)), key=lambda k: (freq[k], k)):
            if freq[k] > 0 and (top - entropy) * freq[k] > 0:
                height = (top - entropy) * freq[k]
                want.append((i, alphabet.decode(k), round(bottom, 6), round(height, 6), to_rgba(colors[k])))
                bottom += height
    got = []
    for patch in ax.patches:
        box = patch.get_path().get_extents()
        got.append((int(round(box.x0 - 0.5)), None, round(box.y0, 6), round(box.height, 6), patch.get_facecolor()))
    same = len(got) == len(want)
    for i in range(positions):  # symbols of equal frequency may be stacked in any order
        mine = sorted((g for g in got if g[0] == i), key=lambda g: g[2])
        theirs = [w for w in want if w[0] == i]
        tiles = lambda items: sorted((round(x[3], 3), tuple(round(float(c), 3) for c in x[4])) for x in items)  # noqa: E731
        bottoms = np.cumsum([0.0] + [g[3] for g in mine])[:-1]
        same = same and tiles(mine) == tiles(theirs) and close([g[2] for g in mine], bottoms, 1e-3) and all(a[3] <= b[3] + 1e-6 for a, b in zip(mine, mine[1:]))
    check(same, "A sequence logo does not stack the symbols of each position from rare to frequent, with the information content of the position as the height of the stack, in the "
          "colors of the scheme", "logo: stacks", [w[:4] for w in want], [g[:4] for g in got])
    check(close(ax.get_ylim(), (0, top)) and close(ax.get_xlim(), (0.5, positions + 0.5)), "The axes of a sequence logo do not span all positions and the largest information content",
          "logo: limits", ((0.5, positions + 0.5), (0, top)), (ax.get_xlim(), ax.get_ylim()), harness.MID)


# --------------------------------------------------------------------------- dendrogram


def random_tree(p):
    """A rooted tree as Biotite stores it: leaves are 0..n-1, inner nodes follow, edges carry a distance."""
    n = p.int(2, 7)
    tree = nx.DiGraph()
    roots = list(range(n))
    tree.add_nodes_from(roots)
    nxt = n
    while len(roots) > 1:
        take = min(len(roots), p.pick([2, 2, 2, 3]))
        children = [roots.pop(p.int(0, len(roots) - 1)) for _ in range(take)]
        for child in children:
            tree.add_edge(nxt, child, distance=p.int(0, 40) / 10)
        roots.append(nxt)
        nxt += 1
    return tree, n


def mode_dendrogram(p):
    source = p.pick(["built", "built", "upgma", "nj", "newick"])
    if source == "built":
        tree, n = random_tree(p)
        code = f"tree = nx.DiGraph(); tree.add_weighted_edges_from({[(a, b, d['distance']) for a, b, d in tree.edges(data=True)]!r}, weight='distance')"
    elif source == "newick":
        text = p.pick(["((0:1,1:2):1,2:3,3:1);", "((0:0.5,1:0.5):2,(2:1,(3:0.1,4:0.2):0.3):1);", "(0:1,1:1);", "((0:1,1:1):0,(2:1,3:1):0.5):0;"])
        tree, n = phylo.from_newick(text), text.count(":") if False else len([c for c in text.replace("(", ",").replace(")", ",").split(",") if c and c[0].isdigit()])
        n = len([v for v in tree.nodes if tree.out_degree(v) == 0])
        code = f"tree = phylo.from_newick({text!r})"
    else:
        n = p.int(2, 6)
        d = np.zeros((n, n))
        for i in range(n):
            for j in range(i):
                d[i, j] = d[j, i] = p.int(1, 30) / 10
        if n < 3:
            source = "upgma"
        tree = phylo.upgma(d) if source == "upgma" else phylo.neighbor_joining(d)
        code = f"tree = phylo.{'upgma' if source == 'upgma' else 'neighbor_joining'}(np.array({d.tolist()!r}))"
    orientation = p.pick(["left", "right", "bottom", "top", "diagonal"])
    use_distances = p.int(0, 3) != 0
    leaves_all = sorted(v for v in tree.nodes if tree.out_degree(v) == 0)
    labels = [f"L{k}" for k in range(len(leaves_all))] if p.bool() and leaves_all == list(range(len(leaves_all))) else None
    ax = axes()
    harness.code("import networkx as nx", "import biotite.sequence.phylo as phylo", code, "fig, ax = plt.subplots()",
                 f"graphics.plot_dendrogram(ax, tree, orientation={orientation!r}, use_distances={use_distances}, labels={labels!r})", imports=IMPORTS)
    harness.feature("dendrogram", source, orientation, use_distances, labels is None)
    try:
        graphics.plot_dendrogram(ax, tree, orientation=orientation, use_distances=use_distances, labels=labels)
    except ValueError as e:
        if orientation == "diagonal" and harness.is_refusal(e):
            return
        raise
    check(orientation != "diagonal", "plot_dendrogram accepts an unknown orientation", "dendrogram: orientation accepted", priority=harness.LOW)
    render()
    root = [v for v in tree.nodes if tree.in_degree(v) == 0][0]
    depth, order = {root: 0.0}, []

    def walk(node):
        children = list(tree.successors(node))
        if not children:
            order.append(node)
        for child in children:
            depth[child] = depth[node] + (tree.edges[node, child]["distance"] if use_distances else 1)
            walk(child)

    walk(root)
    row = {leaf: i for i, leaf in enumerate(order)}

    def place(node):
        children = list(tree.successors(node))
        if children:
            row[node] = sum(place(c) for c in children) / len(children)
        return row[node]

    place(root)
    want = []
    for node in tree.nodes:
        children = list(tree.successors(node))
        if not children:
            continue
        want.append(((depth[node], row[children[0]]), (depth[node], row[children[-1]])))
        want += [((depth[node], row[c]), (depth[c], row[c])) for c in children]
    flip = orientation in ("bottom", "top")
    got = []
    for line in ax.lines:
        xs, ys = (line.get_ydata(), line.get_xdata()) if flip else (line.get_xdata(), line.get_ydata())
        got.append(((float(xs[0]), float(ys[0])), (float(xs[1]), float(ys[1]))))
    key = lambda s: tuple(round(v, 6) for point in s for v in point)  # noqa: E731
    check(sorted(map(key, got)) == sorted(map(key, want)), "A dendrogram does not draw each node at its distance from the root, with one row per leaf and each inner node at the "
          "center of its children", "dendrogram: lines", sorted(map(key, want)), sorted(map(key, got)))
    names = [t.get_text() for t in (ax.get_xticklabels() if flip else ax.get_yticklabels())]
    want_names = [labels[leaf] if labels is not None else str(leaf) for leaf in order]
    check(names == want_names, "A dendrogram does not label each row with its leaf", "dendrogram: labels", want_names, names)
    far = max(depth.values())
    limits = ax.get_ylim() if flip else ax.get_xlim()
    want_limits = (-0.01 * far, far) if orientation in ("left", "bottom") else (far, -0.01 * far)
    check(close(limits, want_limits), "The distance axis of a dendrogram does not span the tree, or points the wrong way for the orientation", "dendrogram: limits", want_limits, limits, harness.MID)


# --------------------------------------------------------------------------- feature map and plasmid map

Strand = seq.Location.Strand


def random_features(p, size: int, origin: bool = False):
    features, code = [], []
    for _ in range(p.int(0, 6)):
        first = p.int(1, size)
        last = min(size, first + p.int(0, max(1, size // 3)))
        strand = Strand.FORWARD if p.bool() else Strand.REVERSE
        key, qual = p.pick([("misc_feature", {}), ("misc_feature", {"note": "site"}), ("CDS", {"product": "kinase"}), ("CDS", {"product": "hypothetical protein"}), ("gene", {"gene": "lacZ"}),
                            ("gene", {}), ("regulatory", {"regulatory_class": "promoter", "note": "P1"}), ("regulatory", {"regulatory_class": "terminator"}),
                            ("regulatory", {"regulatory_class": "ribosome_binding_site"}), ("regulatory", {"regulatory_class": "enhancer"}), ("source", {"organism": "E. coli"}),
                            ("rep_origin", {"standard_name": "ori"}), ("primer_bind", {"note": "fw"}), ("protein_bind", {"note": "lacO"})])
        locs = [(first, last)]
        if origin and p.int(0, 4) == 0 and last < size and first > 1:
            locs = [(last + 1 if last + 1 <= size else size, size), (1, first)]  # spans the origin
            if locs[0][0] <= locs[1][1]:
                locs = [(first, last)]
        elif not origin and p.int(0, 5) == 0 and last + 2 <= size:
            locs.append((last + 2, min(size, last + 2 + p.int(0, 5))))
        if any(f[:3] == (key, locs, strand) for f in features):
            continue  # an annotation holds equal features once
        features.append((key, locs, strand, qual))
        code.append(f"seq.Feature({key!r}, [{', '.join(f'seq.Location({a}, {b}, seq.Location.Strand.{strand.name})' for a, b in locs)}], {qual!r})")
    annotation = seq.Annotation([seq.Feature(key, [seq.Location(a, b, strand) for a, b in locs], qual) for key, locs, strand, qual in features])
    return annotation, features, "annotation = seq.Annotation([" + ", ".join(code) + "])"


def mode_features(p):
    size = p.pick([60, 100, 30])
    annotation, features, code = random_features(p, size)
    if not features:
        return
    per_line = p.pick([1000, 20, 25, 7, 40])
    multi_line = p.int(0, 4) != 0
    whole = p.int(0, 2) == 0
    lo = 1 if whole else p.int(1, size // 2)
    hi = size + 1 if whole else p.int(lo + 1, size + 1)
    loc_range = None if whole and p.bool() else (lo, hi)
    show_numbers = p.bool()
    spacing = p.pick([0.25, 0, 1])
    ax = axes()
    harness.code(code, "fig, ax = plt.subplots()", f"graphics.plot_feature_map(ax, annotation, loc_range={loc_range}, multi_line={multi_line}, symbols_per_line={per_line}, "
                 f"show_numbers={show_numbers}, spacing={spacing})", imports=IMPORTS)
    harness.feature("feature map", multi_line, per_line, loc_range is None, len(features))
    graphics.plot_feature_map(ax, annotation, loc_range=loc_range, multi_line=multi_line, symbols_per_line=per_line, show_numbers=show_numbers, spacing=spacing)
    render()
    if loc_range is None:
        lo, hi = min(a for _, locs, _, _ in features for a, _ in locs), max(b for _, locs, _, _ in features for _, b in locs) + 1
    length = hi - lo
    width = per_line if multi_line else length
    lines = math.ceil(length / width)
    orange, gray = to_rgba(visualize.colors["dimorange"]), to_rgba("gray")
    rectangles = [patch for patch in ax.patches if type(patch).__name__ == "Rectangle"]
    bars = sorted((round(r.get_y() + r.get_height() / 2, 6), round(r.get_width(), 6)) for r in rectangles if close(r.get_facecolor(), gray, 1e-3))
    want_bars = sorted((round(0.5 + i * (spacing + 1), 6), float(min(width, length - i * width))) for i in range(lines))
    check(bars == want_bars, "A feature map does not draw one base line per line, as long as the part of the range in that line", "feature map: lines", want_bars, bars, harness.MID)
    # Features that the generic plotter draws as a box: one box per line that a location touches.
    plain = [(key, locs) for key, locs, _, qual in features if key not in ("CDS", "gene") and not (key == "regulatory" and qual.get("regulatory_class") in ("promoter", "TATA_box", "terminator", "ribosome_binding_site"))]
    want_boxes, uncut = [], []
    for i in range(lines):
        start = lo + i * width
        for _, locs in plain:
            for a, b in locs:
                for stop, out in ((min(start + width, hi), want_boxes), (start + width, uncut)):
                    a2, b2 = max(a, start), min(b, stop - 1)
                    if a2 <= b2:
                        out.append((i, float(a2 - start), float(b2 - a2 + 1)))
    boxes = sorted((int(round((r.get_y() + r.get_height() / 2 - 0.5) / (spacing + 1))), round(r.get_x(), 6), round(r.get_width(), 6)) for r in rectangles if close(r.get_facecolor(), orange, 1e-3))
    want_boxes, uncut, boxes = sorted(set(want_boxes)), sorted(set(uncut)), sorted(set(boxes))  # parts of two features that are equal after the cut are drawn once
    check(boxes == sorted(want_boxes) or boxes != sorted(uncut), "A feature map draws features after the end of the requested range, when the last line is not full",
          "feature map: after the range", sorted(want_boxes), boxes, harness.LOW)
    check(boxes == sorted(want_boxes), "A feature map does not draw each feature once per line that it touches, at its position in the line and cut at the requested range",
          "feature map: boxes", sorted(want_boxes), boxes)
    ticks = [(round(float(y), 6), t.get_text()) for y, t in zip(ax.get_yticks(), ax.get_yticklabels())]
    want_ticks = [(round(0.5 + i * (spacing + 1), 6), str(hi - 1 if i == lines - 1 else lo + (i + 1) * width - 1)) for i in range(lines)] if show_numbers else []
    check(ticks == want_ticks, "A feature map does not number each line with its last position", "feature map: numbers", want_ticks, ticks, harness.MID)
    check(close(ax.get_xlim(), (0, width)), "The feature map is not as wide as one line", "feature map: width", (0, width), ax.get_xlim(), harness.MID)


def mode_plasmid(p):
    size = p.pick([1000, 300, 2500, 60])
    annotation, features, code = random_features(p, size, origin=True)
    step = p.pick([200, 100, 50, 1000, 7])
    label = p.pick([None, "pBR322"])
    width, gap = p.pick([(0.06, 0.01), (0.2, 0.05), (0.5, 0.0)])
    given_size = size if p.int(0, 5) else None
    ax = axes(projection="polar")
    harness.code(code, "fig = plt.figure(); ax = fig.add_subplot(111, projection='polar')",
                 f"graphics.plot_plasmid_map(ax, annotation, {given_size}, tick_step={step}, label={label!r}, feature_width={width}, spacing={gap})", "fig.canvas.draw()", imports=IMPORTS)
    harness.feature("plasmid", size, step, len(features), width, given_size is None)
    if given_size is None and not features:
        return
    graphics.plot_plasmid_map(ax, annotation, given_size, tick_step=step, label=label, feature_width=width, spacing=gap)
    render()
    if given_size is None:
        check(True, "", "plasmid: size from features")
        return  # the size is then taken from the features; the checks below need the true size
    ticks = [(round(float(a), 6), t.get_text()) for a, t in zip(ax.get_xticks(), ax.get_xticklabels())]
    want = [(round((t - 1) / size * 2 * math.pi, 6), str(t)) for t in [1] + list(range(step, size, step))]
    check(ticks == want, "A plasmid map does not put the tick of each position at its angle", "plasmid: ticks", want, ticks)
    indicators = [a for a in ax.artists if type(a).__name__ == "FeatureIndicator"]
    pieces = sum(1 if len(locs) == 2 and locs[0][1] == size and locs[1][0] == 1 else len(locs) for _, locs, _, _ in features)
    check(len(indicators) == pieces, "A plasmid map does not draw one arrow per location of each feature (a feature that spans the origin is one arrow)", "plasmid: arrows", pieces, len(indicators))
    placed = [i._bbox for i in indicators if i._bbox.width or i._bbox.height]
    for i, a in enumerate(placed):
        for b in placed[:i]:
            overlap = min(a.x1, b.x1) - max(a.x0, b.x0) > 1e-9 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1e-9
            check(not overlap, "Two features of a plasmid map that overlap on the sequence are drawn in the same ring, on top of each other", "plasmid: overlap", None,
                  (a.extents.tolist(), b.extents.tolist()), harness.MID)
        check(a.x0 <= a.x1 <= 2 * math.pi + 1e-9 and a.x1 - a.x0 <= 2 * math.pi + 1e-9, "A feature of a plasmid map ends before it starts, or is longer than the circle", "plasmid: angles",
              None, a.extents.tolist())
    if label is not None:
        check(any(t.get_text() == label for t in ax.texts), "The plasmid map does not show its label", "plasmid: label", priority=harness.MID)


# --------------------------------------------------------------------------- molecules


def mode_atoms(p):
    atoms, source = btgen.atoms(p, 2, 8, with_bonds=True)
    ball = p.bool()
    n = atoms.array_length()
    colors = np.round(np.random.default_rng(p.int(0, 99)).uniform(0, 1, (n, 3)), 2)
    center = p.pick([None, (0.0, 1.0, 2.0)])
    size = p.pick([None, 10.0])
    zoom = p.pick([1.0, 2.0, 0.5])
    background = p.pick([None, "black"])
    no_bonds = p.int(0, 9) == 9
    if no_bonds:
        atoms.bonds = None
    ax = axes(projection="3d") if p.int(0, 9) else axes()
    function = sgraphics.plot_ball_and_stick_model if ball else sgraphics.plot_atoms
    harness.code(*source, "import biotite.structure.graphics as sgraphics", "fig = plt.figure(); ax = fig.add_subplot(111, projection='3d')",
                 f"sgraphics.{function.__name__}(ax, atoms, np.array({colors.tolist()!r}), center={center}, size={size}, zoom={zoom}, background_color={background!r})",
                 imports=IMPORTS + btgen.IMPORTS)
    harness.feature("atoms", ball, n, center is None, size is None)
    try:
        function(ax, atoms, colors, center=center, size=size, zoom=zoom, background_color=background)
    except ValueError as e:
        if (no_bonds or ax.name != "3d") and harness.is_refusal(e):
            return
        raise
    check(not no_bonds and ax.name == "3d", "A structure plot accepts atoms without bonds, or axes that are not three-dimensional", "atoms: accepted", priority=harness.LOW)
    render()
    pairs = atoms.bonds.as_array()[:, :2]
    coord = atoms.coord
    collection = [c for c in ax.collections if type(c).__name__ == "Line3DCollection"][0]
    segments = [np.asarray(s) for s in collection._segments3d]
    if ball:
        want = [(coord[i], coord[j]) for i, j in pairs]
    else:
        want = [x for i, j in pairs for x in ((coord[i], (coord[i] + coord[j]) / 2), (coord[j], (coord[i] + coord[j]) / 2))]
        drawn = collection.get_edgecolor()
        want_colors = [to_rgba(tuple(colors[k])) for i, j in pairs for k in (i, j)]
        check(len(drawn) == len(want_colors) and close(drawn, want_colors, 1e-3) if len(want_colors) else True, "plot_atoms does not draw each half of a bond in the color of its atom",
              "atoms: colors", want_colors, np.asarray(drawn).tolist())
    check(len(segments) == len(want) and all(close(s, np.asarray(w), 1e-4) for s, w in zip(segments, want)), "A structure plot does not draw each bond as a line between its two atoms",
          "atoms: bonds", [np.asarray(w).tolist() for w in want], [s.tolist() for s in segments])
    middle = center if center is not None else tuple((coord[:, k].max() + coord[:, k].min()) / 2 for k in range(3))
    extent = size if size is not None else max(coord[:, k].max() - coord[:, k].min() for k in range(3))
    want_limits = [(middle[k] - extent / (2 * zoom), middle[k] + extent / (2 * zoom)) for k in range(3)]
    got_limits = [ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]
    check(close(got_limits, want_limits, 1e-3) or extent == 0, "A structure plot does not show the box around the given center with the given size and zoom", "atoms: box", want_limits,
          got_limits, harness.MID)


# --------------------------------------------------------------------------- text and color schemes


def mode_text(p):
    what = p.pick(["text", "text", "schemes", "arrow"])
    if what == "text":
        text = btgen.letters(p, "ACGTWMIgjy", 1, 3)
        x, y = p.int(-5, 5), p.int(-5, 5)
        width, height = p.pick([1.0, 0.5, 3.0, None]), p.pick([1.0, 2.0, 0.25, None])
        mode = p.pick(["unlocked", "proportional", "maximum", "minimum"])
        ax = axes()
        harness.code("import biotite.visualize as visualize", "fig, ax = plt.subplots()", f"visualize.plot_scaled_text(ax, {text!r}, {x}, {y}, width={width}, height={height}, mode={mode!r})",
                     imports=IMPORTS)
        harness.feature("text", mode, width is None, height is None)
        valid = (width is None) != (height is None) if mode == "proportional" else width is not None and height is not None
        try:
            patch = visualize.plot_scaled_text(ax, text, x, y, width=width, height=height, mode=mode)
        except (ValueError, TypeError) as e:
            check(not valid, "plot_scaled_text refuses a valid combination of width, height and mode", "text: refused", "a text", repr(e), harness.MID)
            check(isinstance(e, ValueError), "plot_scaled_text fails with a TypeError inside its computation, not with a clear refusal, when a size that the mode needs is missing",
                  "text: missing size", "ValueError that names the missing size", repr(e), harness.LOW)
            return
        check(valid, "plot_scaled_text accepts a combination of width, height and mode that cannot be scaled", "text: accepted", priority=harness.LOW)
        render()
        box = patch.get_path().get_extents()
        if mode == "unlocked":
            ok = close((box.width, box.height), (width, height), 1e-3)
        elif mode == "proportional":
            ok = close(box.width, width, 1e-3) if width is not None else close(box.height, height, 1e-3)
        elif mode == "maximum":
            ok = box.width <= width + 1e-3 and box.height <= height + 1e-3 and (close(box.width, width, 1e-3) or close(box.height, height, 1e-3))
        else:
            ok = box.width >= width - 1e-3 and box.height >= height - 1e-3 and (close(box.width, width, 1e-3) or close(box.height, height, 1e-3))
        check(ok, "plot_scaled_text does not scale the text to the requested width and height in the requested mode", "text: size", (width, height, mode), (box.width, box.height))
        return
    if what == "arrow":
        dx, tail, head, ratio, draw_head = p.pick([5.0, -5.0, 0.5, 100.0]), p.pick([0.5, 0.2]), p.pick([0.8, 1.0]), p.pick([0.5, 0.1, 2.0]), p.bool()
        ax = axes()
        ax.set_xlim(-110, 110)
        ax.set_ylim(-2, 2)
        harness.code("import biotite.visualize as visualize", "fig, ax = plt.subplots()", f"ax.add_patch(visualize.AdaptiveFancyArrow(0, 0, {dx}, 0, {tail}, {head}, {ratio}, draw_head={draw_head}))",
                     "fig.canvas.draw()", imports=IMPORTS)
        arrow = visualize.AdaptiveFancyArrow(0, 0, dx, 0, tail, head, ratio, draw_head=draw_head)
        ax.add_patch(arrow)
        render()
        box = arrow.get_path().get_extents() if hasattr(arrow, "get_path") else None
        check(box is None or (close(min(box.x0, box.x1), min(0, dx), 1e-3) and close(max(box.x0, box.x1), max(0, dx), 1e-3)), "An adaptive arrow does not reach from its start to its end",
              "arrow: length", (min(0, dx), max(0, dx)), None if box is None else (box.x0, box.x1), harness.MID)
        return
    alphabet, name_ = p.pick([(PROTEIN, "protein"), (seq.NucleotideSequence.alphabet_unambiguous, "dna"), (seq.NucleotideSequence.alphabet_ambiguous, "ambiguous dna"),
                              (seq.LetterAlphabet("ACGU"), "rna")])
    strict = p.bool()
    harness.code(f"# alphabet: {name_}", f"graphics.list_color_scheme_names(alphabet, strict={strict})", imports=IMPORTS)
    names = graphics.list_color_scheme_names(alphabet, strict=strict)
    symbols = list(alphabet.get_symbols())
    want = [s["name"] for s in SCHEMES if (s["alphabet"] == symbols if strict else s["alphabet"][:len(symbols)] == symbols)]
    check(sorted(names) == sorted(want), "list_color_scheme_names does not list the schemes that cover the alphabet", "schemes: names", sorted(want), sorted(names), harness.MID)
    for name in names:
        colors = graphics.get_color_scheme(name, alphabet)
        own = scheme_colors(name, alphabet)
        check(len(colors) == len(alphabet) and [to_rgba(c) for c in colors] == [to_rgba(c) for c in own], "get_color_scheme does not give one color per symbol of the alphabet, as the scheme defines them",
              "schemes: colors", own, colors, harness.MID)
    path = Path(graphics.__file__).parent / "color_schemes" / "flower.json"
    scheme = graphics.ColorScheme.load(path)
    try:
        fitted = scheme.fit(alphabet, default="#000000")
        check(scheme.alphabet.extends(alphabet) and len(fitted) == len(alphabet), "ColorScheme.fit accepts an alphabet that the scheme does not cover", "schemes: fit", priority=harness.LOW)
    except ValueError:
        check(not scheme.alphabet.extends(alphabet), "ColorScheme.fit refuses an alphabet that the scheme covers", "schemes: fit refused", priority=harness.MID)


MODES = [mode_alignment, mode_logo, mode_dendrogram, mode_features, mode_plasmid, mode_atoms, mode_text]

if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(len(MODES)))
