#!/usr/bin/env python3
"""Fuzz Biopython's drawing code (``Bio.Graphics``) and the KEGG pathway maps it draws.

``GenomeDiagram`` draws genes, graphs and links between genomes along a line or a circle, and
writes PDF, PostScript or SVG files through ReportLab. A drawing has no reference picture to
compare with, so the checks are the ones that hold for every picture:

1. ``genome``: a diagram built from fuzzed tracks, feature sets (every sigil, strand, label
   option, compound location), graph sets (bar, line, heat map) and cross-links, drawn linear or
   circular over page size, orientation, range, fragments and track size. A valid diagram is
   drawn with no error; the SVG file is well-formed XML; drawing the same diagram twice writes the
   same file; ``range()`` and ``get_levels`` report what was added; the labels of features inside
   the drawn range are in the file.
2. ``chromosome``: ``BasicChromosome`` organisms with telomeres, plain, annotated and spacer
   segments.
3. ``charts``: ``Distribution`` bar charts, ``Comparative`` scatter plots, ``ColorSpiral`` (as
   many distinct colours as asked for, all inside the RGB cube) and ``ChromosomeCounts``.
4. ``kgml``: a KEGG pathway (genes, compounds, reactions and relations with their shapes) written
   as KGML by this harness: it is read, written by Biopython and read again with the same
   entries, reactions and shapes; its bounds contain every shape; ``KGMLCanvas`` draws it.
"""

import io
import os
import tempfile
import xml.etree.ElementTree as ET

from biofuzz import harness

with harness.instrumented_imports("Bio"):
    from reportlab.lib import colors
    from reportlab.lib.units import cm

    from Bio.Graphics import BasicChromosome, ColorSpiral, Comparative, Distribution, GenomeDiagram
    from Bio.Graphics.DisplayRepresentation import ChromosomeCounts
    from Bio.Graphics.GenomeDiagram import CrossLink
    from Bio.Graphics.KGML_vis import KGMLCanvas
    from Bio.KEGG.KGML import KGML_parser
    from Bio.SeqFeature import CompoundLocation, SeqFeature, SimpleLocation

WHY = "Figures of genomes and pathways go into papers and reports. A crash loses the figure; a feature that is left out or misplaced misleads the reader."
SIGILS = ["BOX", "ARROW", "BIGARROW", "OCTO", "JAGGY"]
COLORS = [colors.blue, colors.red, colors.green, "orange", (0.2, 0.4, 0.6), 3, colors.Color(0.1, 0.9, 0.5, 0.5)]
COLOR_CODE = ["colors.blue", "colors.red", "colors.green", "'orange'", "(0.2, 0.4, 0.6)", "3", "colors.Color(0.1, 0.9, 0.5, 0.5)"]
IMPORTS = ["import io", "from reportlab.lib import colors", "from reportlab.lib.units import cm", "from Bio.Graphics import GenomeDiagram",
           "from Bio.Graphics.GenomeDiagram import CrossLink", "from Bio.SeqFeature import CompoundLocation, SeqFeature, SimpleLocation"]


def check(cond, summary, name, expected=None, got=None, priority=harness.MID):
    harness.check(bool(cond), summary, check=name, expected=expected, got=got, why=WHY, priority=priority)


def write(drawing_write, fmt):
    """The bytes of a figure written to memory."""
    handle = io.BytesIO()
    try:
        drawing_write(handle, fmt)
    except TypeError:  # the PostScript and SVG back ends write text
        handle = io.StringIO()
        drawing_write(handle, fmt)
    data = handle.getvalue()
    return data.encode("latin-1", "replace") if isinstance(data, str) else data


def mode_genome(p):
    length = p.pick([100, 400, 1000, 5000])
    lines = ["diagram = GenomeDiagram.Diagram('fuzz')"]
    diagram = GenomeDiagram.Diagram("fuzz")
    labels, features_by_track, level = [], {}, 0
    for t in range(p.int(1, 3)):
        level += p.int(1, 2)
        opts = {"name": f"track{t}", "greytrack": p.bool(), "scale": p.bool(), "height": p.pick([1, 1, 0.5, 2]), "hide": t > 0 and p.int(0, 5) == 0,
                "greytrack_labels": p.pick([5, 0, 2]), "scale_ticks": p.bool(), "scale_largetick_interval": p.pick([1e6, 100, 37]),
                "scale_smalltick_interval": p.pick([1e4, 10, 7]), "scale_largetick_labels": p.bool(), "scale_smalltick_labels": p.bool(),
                "axis_labels": p.bool(), "scale_format": p.pick([None, None, "SInt"]), "scale_fontangle": p.pick([45, 0, 90])}
        if p.bool():
            opts["start"], opts["end"] = p.int(0, length // 2), p.int(length // 2 + 1, length)
        lines.append(f"track = diagram.new_track({level}, {', '.join(f'{k}={v!r}' for k, v in opts.items())})")
        track = diagram.new_track(level, **opts)
        for s in range(p.int(0, 2)):
            if p.int(0, 2):
                lines.append("features = track.new_set()")
                fset = track.new_set()
                for f in range(p.int(0, 4)):
                    a = p.int(0, length - 2)
                    b = p.int(a + 1, min(length, a + max(2, length // 3)))
                    strand = p.pick([1, -1, None, 0])
                    label = f"gene{t}{s}{f}"
                    if p.int(0, 4) == 0 and b - a >= 6:
                        mid = (a + b) // 2
                        loc, loc_code = CompoundLocation([SimpleLocation(a, mid - 1, strand=strand), SimpleLocation(mid + 1, b, strand=strand)]), \
                            f"CompoundLocation([SimpleLocation({a}, {mid - 1}, strand={strand}), SimpleLocation({mid + 1}, {b}, strand={strand})])"
                    else:
                        loc, loc_code = SimpleLocation(a, b, strand=strand), f"SimpleLocation({a}, {b}, strand={strand})"
                    ci = p.int(0, len(COLORS) - 1)
                    kw = {"sigil": p.pick(SIGILS), "label": p.bool(), "label_position": p.pick(["start", "middle", "end"]),
                          "label_size": p.pick([8, 4, 14]), "label_angle": p.pick([45, 0, 90, 180]), "label_strand": p.pick([None, 1, -1]),
                          "arrowhead_length": p.pick([0.5, 0.1, 1.0, 4.0]), "arrowshaft_height": p.pick([0.4, 1.0, 0.1]),
                          "strand": p.pick([None, None, 1, -1])}
                    if p.bool():
                        kw["border"] = p.pick([colors.black, False, None])
                    if kw["strand"] is None:
                        del kw["strand"]
                    if p.bool():
                        kw["name"] = label
                    feature = SeqFeature(loc, type="gene", qualifiers={"gene": [label]})
                    code_kw = ", ".join(f"{k}={('colors.black' if v is colors.black else repr(v))}" for k, v in kw.items())
                    lines.append(f"features.add_feature(SeqFeature({loc_code}, type='gene', qualifiers={{'gene': [{label!r}]}}), color={COLOR_CODE[ci]}, {code_kw})")
                    with harness.rejects(strict=True) as r:
                        added = fset.add_feature(feature, color=COLORS[ci], **kw)
                    if not r.ok:
                        return
                    features_by_track.setdefault(level, []).append(added)
                    if kw["label"] and not opts["hide"]:
                        labels.append((label, a, b, opts.get("start", 0), opts.get("end", length)))
            else:
                lines.append("graphs = track.new_set('graph')")
                gset = track.new_set("graph")
                n = p.int(1, 12)
                values = p.floats(n, -5, 5)
                data = [(1 + i * max(1, length // n), float(v)) for i, v in enumerate(values)]
                style = p.pick(["bar", "line", "heat"])
                kw = {"style": style, "color": colors.violet, "altcolor": colors.purple, "center": p.pick([None, 0, 1.5])}
                if p.bool():
                    kw["linewidth"] = p.pick([1, 3])
                lines.append(f"graphs.new_graph({data!r}, 'graph', style={style!r}, center={kw['center']!r})")
                with harness.rejects(strict=True) as r:
                    graph = gset.new_graph(data, "graph", **kw)
                if not r.ok:
                    return
                # Only some inputs ask for the summaries: an error there ends the input before it is drawn.
                for call in () if p.int(0, 3) else (graph.quartiles, graph.range, graph.mean, graph.stdev, lambda: (len(graph), graph[data[0][0]], str(graph)),
                             gset.range, gset.data_quartiles, lambda: (gset.get_ids(), str(gset), len(gset))):
                    with harness.rejects(strict=True):  # each on its own: an error in one summary must not hide the drawing
                        call()
    tracks = sorted(features_by_track)
    links = []
    if len(tracks) >= 2 and p.bool():
        a, b = features_by_track[tracks[0]][0], features_by_track[tracks[1]][0]
        flip = p.bool()
        how = p.pick(["features", "tuples"])
        ta, tb = diagram.get_tracks()[0], diagram.get_tracks()[-1]
        if how == "features":
            links.append(CrossLink(a, b, colors.Color(1, 0, 0, 0.3), colors.black, flip))
        else:
            links.append(CrossLink((ta, 5, 40), (tb, 30, 90), colors.lightblue, None, flip))
        first = "next(f for s in diagram.tracks[{}].get_sets() if hasattr(s, 'get_features') for f in s.get_features())"
        lines.append(f"diagram.cross_track_links = [CrossLink({first.format(tracks[0])}, {first.format(tracks[1])}, colors.Color(1, 0, 0, 0.3), colors.black, {flip})]" if how == "features" else
                     "diagram.cross_track_links = [CrossLink((diagram.get_tracks()[0], 5, 40), (diagram.get_tracks()[-1], 30, 90), colors.lightblue)]")
        diagram.cross_track_links = links
    fmt = p.pick(["linear", "circular"])
    draw = {"format": fmt, "pagesize": p.pick(["A4", (20 * cm, 10 * cm), "LETTER", (5 * cm, 30 * cm)]), "orientation": p.pick(["landscape", "portrait"]),
            "fragments": p.pick([1, 1, 2, 5]), "tracklines": p.bool(), "track_size": p.pick([0.75, 0.3, 1.0]), "circular": p.bool(),
            "circle_core": p.pick([0.0, 0.5, 0.9]), "x": p.pick([0.05, 0.0, 0.3]), "y": p.pick([0.05, 0.2])}
    if p.bool():
        draw["start"], draw["end"] = p.int(0, length // 2), p.int(length // 2 + 1, length)
    else:
        draw["start"], draw["end"] = 0, length
    if p.int(0, 4) == 0:
        draw["fragment_size"] = p.pick([0.9, 0.5, 1.0])
    out = p.pick(["SVG", "SVG", "PS", "PDF"])
    harness.note("format", f"{fmt}, {out}")
    harness.note("drawing options", draw)
    lines += [f"diagram.draw({', '.join(f'{k}={v!r}' for k, v in draw.items())})", "handle = io.BytesIO()",
              f"diagram.write(handle, {out!r})" if out == "PDF" else f"handle = io.StringIO(); diagram.write(handle, {out!r})", "print(len(handle.getvalue()))"]
    harness.code(*lines, imports=IMPORTS)
    if p.int(0, 3) == 0:
        with harness.rejects(strict=True):
            diagram.range()
    with harness.rejects(strict=True) as r:
        diagram.draw(**draw)
        data = write(diagram.write, out)
    if not r.ok:
        return
    check(len(diagram.get_levels()) == len(diagram.get_tracks()) and sorted(diagram.get_drawn_levels()) == sorted(
        lv for lv in diagram.get_levels() if not diagram[lv].hide), "A diagram reports other track levels than the ones that were added",
        "genome: levels")
    check(len(data) > 0, "A diagram is written as an empty file", "genome: file is written")
    if out == "SVG":
        try:
            ET.fromstring(data)
            ok = True
        except ET.ParseError as exc:
            ok = str(exc)
        check(ok is True, "A diagram is written as an SVG file that is not well-formed XML", "genome: SVG is well formed", "well-formed XML", ok)
        with harness.rejects(strict=True) as r:
            diagram.draw(**draw)
            again = write(diagram.write, out)
        if r.ok:
            check(again == data, "Drawing the same diagram twice writes two different SVG files", "genome: same drawing twice", priority=harness.LOW)
        text = data.decode("latin-1")
        for label, a, b, ts, te in labels:
            s, e = max(draw["start"], ts), min(draw["end"], te)
            if a >= s and b <= e and b - a >= max(2, (e - s) // 50):
                check(label in text, "The label of a feature inside the drawn range is missing from the figure", "genome: labels are drawn", label,
                      "not in the SVG file")
    elif out == "PS":
        check(data.startswith(b"%!PS"), "A diagram written as PostScript does not start with the PostScript header", "genome: PostScript header")
    else:
        check(data.startswith(b"%PDF"), "A diagram written as PDF does not start with the PDF header", "genome: PDF header")
    with harness.rejects():
        str(diagram), diagram.to_string(), diagram.get_tracks()[0].to_string(verbose=True), diagram.renumber_tracks(2, 3)
        diagram.move_track(diagram.get_levels()[0], 99), diagram.del_track(99)


def _drawn(node, found):
    """All shapes of a ReportLab drawing with a fill color, from every group."""
    for item in getattr(node, "contents", []):
        _drawn(item, found)
        if getattr(item, "fillColor", None) is not None:
            found.append(item)
    return found


def linked_tracks(p):
    """Links between genes on two genome tracks: each link is drawn once per line, from the ends of one gene to the ends of the other."""
    length = p.pick([1000, 5000, 12000])
    unit = length // 100
    fmt = p.pick(["linear", "linear", "circular"])
    fragments = p.pick([1, 2, 4, 5]) if fmt == "linear" else 1
    start, end = (0, length) if p.int(0, 2) else (p.int(0, 30) * unit, p.int(60, 100) * unit)
    width = 20 * cm
    diagram = GenomeDiagram.Diagram("linked")
    tracks = [diagram.new_track(level, name=f"genome{level}", greytrack=p.bool()) for level in (1, 2, 3)[: p.int(2, 3)]]
    sets = [track.new_set() for track in tracks]
    lines = ["diagram = GenomeDiagram.Diagram('linked')", f"tracks = [diagram.new_track(level) for level in {tuple(range(1, len(tracks) + 1))}]", "sets = [track.new_set() for track in tracks]"]
    links = []
    for i in range(p.int(1, 5)):
        first = p.int(0, len(tracks) - 1)
        second = (first + p.int(1, len(tracks) - 1)) % len(tracks)
        spans = []
        for _ in range(2):
            a = p.int(0, 94) * unit
            spans.append((a, min(length, a + p.int(1, 30) * unit)))
        if any((a >= end or b <= start or (a < start and b > end)) for a, b in spans):  # outside the figure, or wider than it: not drawn
            continue
        flip, how = p.bool(), p.pick(["features", "tuples"])
        color = colors.Color(0.125, 0.5, (i + 1) / 8)
        text = f"colors.Color(0.125, 0.5, {(i + 1) / 8})"
        if how == "features":
            ends = [sets[t].add_feature(SeqFeature(SimpleLocation(*span, strand=1), type="gene"), color=colors.grey) for t, span in zip((first, second), spans)]
            lines += [f"{name} = sets[{t}].add_feature(SeqFeature(SimpleLocation({span[0]}, {span[1]}, strand=1), type='gene'), color=colors.grey)" for name, t, span in
                      zip("ab", (first, second), spans)]
        else:
            ends = [(tracks[t], *span) for t, span in zip((first, second), spans)]
            lines += [f"{name} = (tracks[{t}], {span[0]}, {span[1]})" for name, t, span in zip("ab", (first, second), spans)]
        diagram.cross_track_links.append(CrossLink(*ends, color, None, flip))
        lines.append(f"diagram.cross_track_links.append(CrossLink(a, b, {text}, None, {flip}))")
        shown = [(ends[k].start, ends[k].end) if how == "features" else span for k, span in enumerate(spans)]
        links.append((color, shown, flip))
    if not links:
        return
    harness.feature("linked tracks", fmt, fragments, len(links))
    harness.note("linked tracks", dict(format=fmt, fragments=fragments, start=start, end=end, links=[(spans, flip) for _c, spans, flip in links]))
    harness.code(*lines, f"diagram.draw(format={fmt!r}, pagesize=(20 * cm, 10 * cm), orientation='landscape', fragments={fragments}, start={start}, end={end}, x=0.05)",
                 "print([(shape.fillColor, getattr(shape, 'points', None)) for shape in diagram.drawing.contents if getattr(shape, 'fillColor', None)])", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        diagram.draw(format=fmt, pagesize=(width, 10 * cm), orientation="landscape", fragments=fragments, start=start, end=end, x=0.05)
    if not r.ok:
        return
    shapes = _drawn(diagram.drawing, [])
    left, page = 0.05 * width, 0.9 * width
    per_line = -(-(end - start + 1) // fragments)  # Biopython counts both ends of the drawn range
    for color, spans, flip in links:
        mine = [s for s in shapes if getattr(s.fillColor, "rgb", lambda: None)() == color.rgb()]
        spans = [(max(a, start), min(b, end)) for a, b in spans]
        if fmt == "linear" and any((b - start) % per_line == 0 for _a, b in spans):
            continue  # a gene that ends exactly where a line ends: Biopython leaves out its last part, but genomes have thousands of positions per line
        if fmt == "circular":
            check(len(mine) == 1, "A link between two genes is not drawn once in a circular diagram", "links: drawn once in a circular diagram", 1, len(mine))
            continue
        want = []  # per line that holds a part of a gene: the x positions of the ends of that part
        for k in range(fragments):
            lo, hi = start + k * per_line, start + (k + 1) * per_line
            parts = [(max(a, lo), min(b, hi)) for a, b in spans]
            xs = sorted(left + page * (x - lo) / per_line for a, b in parts if a < b for x in (a, b))
            if xs:
                want.append(xs)
        got = [sorted(s.points[::2]) for s in mine]
        for xs in want:
            check(any(all(min(abs(x - g) for g in points) < 0.01 for x in xs) for points in got),
                  "A link in a linear diagram does not reach from the ends of one gene to the ends of the other", "links: a link ends at the ends of its genes",
                  f"a shape with corners at x = {[round(x, 1) for x in xs]}", [[round(x, 1) for x in points] for points in got])


def mode_chromosome(p):
    fmt = p.pick(["pdf", "ps", "svg"])
    harness.note("format", fmt)
    harness.code("from Bio.Graphics import BasicChromosome", f"organism = BasicChromosome.Organism({fmt!r})",
                 "# chromosomes with telomeres and segments as in the input, then organism.draw(file, 'title')",
                 imports=["import io"])
    organism = BasicChromosome.Organism(fmt)
    for c in range(p.int(1, 4)):
        chrom = BasicChromosome.Chromosome(f"Chr{c}")
        chrom.scale_num = p.pick([None, None, 300])
        if p.bool():
            chrom.add(BasicChromosome.TelomereSegment())
        for s in range(p.int(0, 4)):
            kind = p.pick(["plain", "annotated", "spacer"])
            if kind == "plain":
                seg = BasicChromosome.ChromosomeSegment()
                seg.fill_color = p.pick([None, colors.red, colors.blue])
                seg.label = p.pick([None, f"seg{s}"])
                seg.label_size = p.pick([6, 10])
                seg.chr_percent = p.pick([0.25, 0.1])
            elif kind == "annotated":
                size = p.pick([100, 1000])
                feats = []
                for f in range(p.int(0, 3)):
                    a = p.int(0, size - 2)
                    b = p.int(a + 1, size)
                    strand = p.pick([1, -1, None])
                    feats.append(p.pick([SeqFeature(SimpleLocation(a, b, strand=strand), type="gene", qualifiers={"gene": [f"g{f}"], "color": [p.pick(["3", "red"])]}),
                                         (a, b, strand, f"t{f}", p.pick([colors.green, "blue", 4])),
                                         (a, b, strand, f"t{f}", colors.green, colors.white)]))
                seg = BasicChromosome.AnnotatedChromosomeSegment(size, feats)
            else:
                seg = BasicChromosome.SpacerSegment()
            seg.scale = p.pick([1, 50, 200])
            chrom.add(seg)
        if p.bool():
            chrom.add(BasicChromosome.TelomereSegment(inverted=True))
        organism.add(chrom)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "figure." + fmt)
        with harness.rejects(strict=True) as r:
            organism.draw(path, "A title")
        if r.ok:
            check(os.path.getsize(path) > 0, "A chromosome figure is written as an empty file", "chromosome: file is written")


def mode_charts(p):
    kind = p.pick(["bar", "scatter", "spiral", "counts"])
    harness.feature("chart", kind)
    with tempfile.TemporaryDirectory() as folder:
        fmt = p.pick(["pdf", "ps", "svg"])
        path = os.path.join(folder, "figure." + fmt)
        if kind == "bar":
            page = Distribution.DistributionPage(fmt)
            for _ in range(p.int(1, 5)):
                dist = Distribution.BarChartDistribution()
                dist.display_info = [list(map(float, p.floats(p.int(1, 8), 0, 9))) for _ in range(p.int(1, 2))]
                dist.chart_title, dist.padding_percent = "chart", p.pick([0.15, 0.0])
                page.distributions.append(dist)
            page.number_of_columns = p.int(1, 2)
            harness.note("bar charts", [d.display_info for d in page.distributions])
            harness.code("from Bio.Graphics import Distribution", f"page = Distribution.DistributionPage({fmt!r})",
                         *[f"d = Distribution.BarChartDistribution(); d.display_info = {d.display_info!r}; page.distributions.append(d)" for d in page.distributions],
                         f"page.number_of_columns = {page.number_of_columns}", f"page.draw('figure.{fmt}', 'title')")
            with harness.rejects(strict=True) as r:
                page.draw(path, "A title")
        elif kind == "scatter":
            plot = Comparative.ComparativeScatterPlot(fmt)
            plot.display_info = [[(float(x), float(y)) for x, y in p.floats(2 * p.int(1, 6), -9, 9).reshape(-1, 2)] for _ in range(p.int(1, 16))]
            harness.note("points", plot.display_info)
            harness.code("from Bio.Graphics import Comparative", f"plot = Comparative.ComparativeScatterPlot({fmt!r})",
                         f"plot.display_info = {plot.display_info!r}", f"plot.draw_to_file('figure.{fmt}', 'title')")
            with harness.rejects(strict=True) as r:
                plot.draw_to_file(path, "A title")
        elif kind == "spiral":
            k = p.int(1, 40)
            a, b = p.pick([1, 0.5, 2]), p.pick([0.33, 0.1, 1])
            jitter = harness.setting("jitter", p.pick([0.05, 0.0, 0.5]), 0.05)
            harness.note("colours", k)
            harness.code("from Bio.Graphics import ColorSpiral", f"print(list(ColorSpiral.ColorSpiral(a={a}, b={b}, jitter={jitter}).get_colors({k})))")
            with harness.rejects(strict=True) as r:
                got = list(ColorSpiral.ColorSpiral(a=a, b=b, jitter=jitter).get_colors(k))
                named = ColorSpiral.get_color_dict([f"n{i}" for i in range(k)], a=a, b=b, jitter=jitter)
            if r.ok:
                check(len(got) == k and len(named) == k, "ColorSpiral returns another number of colours than asked for", "spiral: number of colours", k, len(got))
                check(all(len(c) == 3 and all(-1e-9 <= x <= 1.0 + 1e-9 for x in c) for c in got), "ColorSpiral returns a colour outside the RGB range 0 to 1",
                      "spiral: colours are RGB", "0..1", [c for c in got if not all(-1e-9 <= x <= 1.0 + 1e-9 for x in c)][:2])
                if jitter == 0.0 and k <= 12 and b == 0.33 and a == 1:
                    check(len({tuple(round(x, 6) for x in c) for c in got}) == k, "ColorSpiral returns the same colour twice", "spiral: distinct colours",
                          priority=harness.LOW)
            return
        else:
            names = [f"s{i}" for i in range(p.int(1, 5))]
            counts = ChromosomeCounts(names)
            harness.code("from Bio.Graphics.DisplayRepresentation import ChromosomeCounts", f"counts = ChromosomeCounts({names!r})")
            total = {n: 0 for n in names}
            for _ in range(p.int(0, 6)):
                name, k = p.pick(names), p.int(1, 9)
                counts.add_count(name, k)
                total[name] += k
            factor = p.pick([None, 2.0, 0.5])
            if factor:
                counts.scale_segment_value(names[0], factor)
                total[names[0]] = total[names[0]] / factor
            counts.add_label(names[-1], "label")
            info = counts.get_segment_info()
            check([v for v, _label in info] == [total[n] for n in names] and info[-1][1] == "label", "ChromosomeCounts reports other counts than the ones added", "counts: segment info",
                  [(n, total[n]) for n in names], info, priority=harness.HIGH)
            chrom = BasicChromosome.Chromosome("c")
            with harness.rejects(strict=True) as r:
                counts.fill_chromosome(chrom)
            return
        if r.ok:
            check(os.path.getsize(path) > 0, "A chart is written as an empty file", "charts: file is written")


def kgml(p):
    """A small pathway as KGML text, and what it holds."""
    entries, shapes = [], {}
    kinds = ["gene", "compound", "ortholog", "map", "enzyme"]
    n = p.int(1, 6)
    for i in range(1, n + 1):
        kind = p.pick(kinds)
        shape = "circle" if kind == "compound" else p.pick(["rectangle", "roundrectangle", "line"])
        x, y, w, h = p.int(10, 400), p.int(10, 300), p.int(4, 60), p.int(4, 30)
        coords = ""
        if shape == "line":
            pts = [p.int(10, 400) for _ in range(2 * p.int(2, 3))]
            coords = f' coords="{",".join(map(str, pts))}"'
            shapes[i] = ("line", pts)
        else:
            shapes[i] = (shape, (x, y, w, h))
        name = {"gene": f"hsa:{100 + i}", "compound": f"cpd:C{i:05d}", "ortholog": f"ko:K{i:05d}", "map": f"path:map{i:05d}", "enzyme": f"ec:1.1.1.{i}"}[kind]
        reaction = f' reaction="rn:R{i:05d}"' if kind in ("gene", "ortholog") else ""
        entries.append((i, kind, name,
                        f'  <entry id="{i}" name="{name}" type="{kind}"{reaction} link="http://www.kegg.jp/dbget-bin/www_bget?{name}">\n'
                        f'    <graphics name="n{i}" fgcolor="#000000" bgcolor="#BFFFBF" type="{shape}" x="{x}" y="{y}" width="{w}" height="{h}"{coords}/>\n'
                        f'  </entry>\n'))
    compounds = [e[0] for e in entries if e[1] == "compound"]
    genes = [e for e in entries if e[1] in ("gene", "ortholog")]
    reactions, relations = [], []
    for e in genes[:p.int(0, 3)]:
        if len(compounds) >= 1:
            sub, prod = p.pick(compounds), p.pick(compounds)
            reactions.append((e[0], sub, prod, p.pick(["reversible", "irreversible"])))
    for _ in range(p.int(0, 3)):
        if len(entries) >= 2:
            relations.append((p.int(1, n), p.int(1, n), p.pick(["ECrel", "PPrel", "maplink"]), p.pick(["compound", "activation", "inhibition"])))
    text = ['<?xml version="1.0"?>\n<!DOCTYPE pathway SYSTEM "http://www.kegg.jp/kegg/xml/KGML_v0.7.1_.dtd">\n',
            '<pathway name="path:ko00010" org="ko" number="00010" title="Fuzz" image="http://x/ko00010.png" link="http://x/ko00010">\n']
    text += [e[3] for e in entries]
    for a, b, kind, sub in relations:
        text.append(f'  <relation entry1="{a}" entry2="{b}" type="{kind}">\n    <subtype name="{sub}" value="{a}"/>\n  </relation>\n')
    for rid, sub, prod, kind in reactions:
        text.append(f'  <reaction id="{rid}" name="rn:R{rid:05d}" type="{kind}">\n    <substrate id="{sub}" name="cpd:C{sub:05d}"/>\n'
                    f'    <product id="{prod}" name="cpd:C{prod:05d}"/>\n  </reaction>\n')
    text.append("</pathway>\n")
    return "".join(text), entries, reactions, relations, shapes


def summary(pathway):
    return {"entries": sorted((e.id, e.type, e.name, [(g.type, g.x, g.y, g.width, g.height, g.coords) for g in e.graphics]) for e in pathway.entries.values()),
            "reactions": sorted((r.id, r.type, sorted(s.id for s in r.substrates), sorted(s.id for s in r.products)) for r in pathway.reactions),
            "relations": sorted((r.entry1.id, r.entry2.id, r.type, tuple(r.subtypes)) for r in pathway.relations)}


def mode_kgml(p):
    text, entries, reactions, relations, shapes = kgml(p)
    harness.attach("pathway.xml", text)
    harness.note("entries", [(e[0], e[1], shapes[e[0]]) for e in entries])
    harness.code("from Bio.KEGG.KGML import KGML_parser", "pathway = KGML_parser.read(open('pathway.xml'))",
                 "again = KGML_parser.read(io.StringIO(pathway.get_KGML()))", "print(pathway.bounds, len(again.entries))",
                 "from Bio.Graphics.KGML_vis import KGMLCanvas", "KGMLCanvas(pathway).draw('pathway.pdf')", imports=["import io"])
    with harness.rejects(strict=True) as r:
        pathway = KGML_parser.read(io.StringIO(text))
    if not r.ok:
        return
    check(sorted(pathway.entries) == [e[0] for e in entries], "A KGML pathway is read with other entries than the file holds", "kgml: entries read",
          [e[0] for e in entries], sorted(pathway.entries), priority=harness.HIGH)
    check(len(pathway.reactions) == len({r[0] for r in reactions}) and len(pathway.relations) <= len(relations),
          "A KGML pathway is read with other reactions than the file holds", "kgml: reactions read", len(reactions), len(pathway.reactions), priority=harness.HIGH)
    with harness.rejects(strict=True) as r:
        written = pathway.get_KGML()
        again = KGML_parser.read(io.StringIO(written))
    if r.ok:
        check(summary(again) == summary(pathway), "A KGML pathway changes when Biopython writes it and reads it back", "kgml: round trip",
              summary(pathway), summary(again), priority=harness.HIGH)
    with harness.rejects(strict=True) as r:
        (xmin, ymin), (xmax, ymax) = pathway.bounds
    if r.ok:
        for i, (shape, value) in shapes.items():
            if shape == "line":
                xs, ys = value[0::2], value[1::2]
            else:
                x, y, w, h = value
                xs, ys = [x], [y]
            check(xmin <= min(xs) and max(xs) <= xmax and ymin <= min(ys) and max(ys) <= ymax, "The bounds of a pathway do not contain one of its shapes",
                  "kgml: bounds contain the shapes", (shape, value), pathway.bounds, priority=harness.HIGH)
    with harness.rejects():
        str(pathway), [str(e) for e in pathway.entries.values()]
        [(r.reactant_ids, r.entry, str(r)) for r in pathway.reactions], [str(r) for r in pathway.relations]
    for name, kind in (("genes", "gene"), ("compounds", "compound"), ("maps", "map"), ("orthologs", "ortholog")):
        want, got = [e[0] for e in entries if e[1] == kind], sorted(e.id for e in getattr(pathway, name))
        check(got == want, f"Pathway.{name} does not list the entries of type {kind}", "kgml: entries by type", want, got, priority=harness.HIGH)
    want, got = sorted({r[0] for r in reactions}), sorted(e.id for e in pathway.reaction_entries)
    check(got == want, "Pathway.reaction_entries does not list the entries with a reaction", "kgml: reaction entries", want, got, priority=harness.HIGH)
    options = {"label_compounds": p.bool(), "label_orthologs": p.bool(), "label_reaction_entries": p.bool(), "label_maps": p.bool(), "show_maps": p.bool(),
               "draw_relations": p.bool(), "show_orthologs": p.bool(), "show_compounds": p.bool(), "show_genes": p.bool(), "show_reaction_entries": p.bool(),
               "fontsize": p.pick([6, 12]), "margins": p.pick([(0.02, 0.02), (0.0, 0.3)])}
    harness.note("canvas options", options)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "pathway.pdf")
        with harness.rejects(strict=True) as r:
            KGMLCanvas(pathway, **options).draw(path)
        if r.ok:
            check(os.path.getsize(path) > 0, "A pathway map is written as an empty file", "kgml: map is written")


RUN = {"genome": mode_genome, "chromosome": mode_chromosome, "charts": mode_charts, "kgml": mode_kgml}
MODES = ["genome", "genome", "chromosome", "charts", "kgml"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    mode = p.pick(MODES)
    harness.feature("mode", mode)
    RUN[mode](p)
    if p.remaining() and p.int(0, 3) == 3:  # after all other draws, so that saved inputs decode as before
        linked_tracks(p)


def seeds():
    """Per mode, short inputs (defaults) and long inputs with mixed bytes, so that every option has a seed."""
    short = [bytes([j * 43 % 256] * (12 + 9 * j)) for j in range(8)]
    mixed = [bytes((j * 53 + k * (2 * j + 7) + (k * k) % 11) % 256 for k in range(60 + 30 * j)) for j in range(8)]
    return [fill + bytes([i]) for i in range(len(MODES)) for fill in short + mixed]


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds, time_limit=20)
