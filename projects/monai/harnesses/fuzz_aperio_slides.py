#!/usr/bin/env python3
"""Fuzz MONAI's whole-slide readers with slides in the layout of Aperio scanners (.svs).

An SVS file holds the full image, then a thumbnail, then the smaller levels, then a label and a macro picture. The colors of
the test slide give the position of each pixel at level 0. The OpenSlide and the tifffile backend must both report the size and the
ratio of each real level, and a patch must show the requested place. Four of four slides from the TCGA archive have this layout.
"""

import atexit
import os
import shutil
import tempfile
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import tifffile

    from monai.data import WSIReader

warnings.filterwarnings("ignore")
FOLDER = tempfile.mkdtemp(prefix="aperio-slides-")
atexit.register(shutil.rmtree, FOLDER, ignore_errors=True)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    height, width = 64 * p.int(6, 8), 64 * p.int(6, 8)
    scales = p.pick([[1, 2], [1, 4], [1, 2, 4]])
    extra = p.bool()
    backend = p.pick(["tifffile", "openslide"])
    level = p.int(0, len(scales) - 1)
    scale = scales[level]
    size = p.pick([16, 32])
    top, left = p.int(0, height // scale - size) * scale, p.int(0, width // scale - size) * scale
    lines = [
        "def picture(rows, columns):  # red = row / 2, green = column / 2, in pixels of level 0",
        "    y, x = np.mgrid[:rows, :columns]",
        f"    return np.stack([y * {height} // rows // 2, x * {width} // columns // 2, 0 * y], -1).astype('uint8')",
        "",
        f"text = 'Aperio Image Library v11.2.1\\r\\n{width}x{height} (64x64)|AppMag = 20|MPP = 0.5'",
        "with tifffile.TiffWriter('slide.svs') as file:  # the full image, a thumbnail, the smaller levels" + (", a label" if extra else ""),
        f"    file.write(picture({height}, {width}), tile=(64, 64), photometric='rgb', description=text, metadata=None)",
        f"    file.write(picture({height // 8}, {width // 8}), photometric='rgb', description=text, metadata=None)",
        f"    for scale in {scales[1:]}:",
        f"        file.write(picture({height} // scale, {width} // scale), tile=(64, 64), photometric='rgb', description=text, metadata=None)",
        *(["    file.write(np.zeros((40, 40, 3), 'uint8'), photometric='rgb', subfiletype=1, description=text + '\\nlabel 40x40', metadata=None)"] if extra else []),
        "",
        f"reader = WSIReader('{backend}')",
        "slide = reader.read('slide.svs')",
        f"patch = reader.get_data(slide, location=({top}, {left}), size=({size}, {size}), level={level})[0]",
        f"expected = {{'size': {(height // scale, width // scale)}, 'ratio': {float(scale)}, 'center of the patch': {[top + size * scale // 2, left + size * scale // 2]}}}",
        f"found = {{'size': tuple(reader.get_size(slide, {level})), 'ratio': float(reader.get_downsample_ratio(slide, {level})), 'center of the patch': [round(2 * float(patch[k].mean())) if patch.size else None for k in (0, 1)]}}",
    ]
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", found)', imports=["import numpy as np", "import tifffile", "from monai.data import WSIReader"])
    harness.feature("layout", backend, len(scales), level)
    space = {"np": np, "tifffile": tifffile, "WSIReader": WSIReader}
    exec("\n".join(lines).replace("'slide.svs'", repr(os.path.join(FOLDER, "slide.svs"))), space)  # noqa: S102 -- source from the lines above
    want, got = space["expected"], space["found"]
    space["slide"].close()
    right = got["size"] == want["size"] and abs(got["ratio"] - want["ratio"]) < 0.01 and all(
        g is not None and abs(g - w) <= scale + 1 for g, w in zip(got["center of the patch"], want["center of the patch"]))
    harness.check(right, f"The {backend} slide reader takes the thumbnail of an Aperio slide for level 1" if backend == "tifffile" else "The OpenSlide reader gives a wrong place or size in an Aperio slide",
                  check="aperio thumbnail as level" if backend == "tifffile" else "aperio openslide", expected=want, got=got, priority=harness.HIGH,
                  why="The reader gets the size and the ratio of a level from slide.pages[level], and page 1 of an SVS file is the thumbnail. It gets the pixels from the real level. "
                      "With the wrong ratio, the patch comes from another place in the slide, without a warning." if backend == "tifffile" else "")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(6, per=8))
