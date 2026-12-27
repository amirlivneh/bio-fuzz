#!/usr/bin/env python3
"""Fuzz options of MONAI's peak detection and occlusion maps on images with a known answer.

1. ``smoothed_peaks``: ``ProbNMS`` with ``sigma`` smooths the probability map, so a wide lesion wins over a single noisy pixel.
2. ``occlusion``: ``OcclusionSensitivity`` shows which part of an image a classifier uses, for gray and color images and for one or more classes.
"""

import logging
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.apps.pathology.utils  # noqa: F401
    import monai.transforms  # noqa: F401
    import monai.visualize  # noqa: F401
    import torch

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["smoothed_peaks", "occlusion"]
PEAKS = ["import numpy as np", "import scipy.ndimage", "from monai.apps.pathology.utils import PathologyProbNMS", "from monai.transforms import ProbNMS"]
MAPS = ["import torch", "from monai.visualize import OcclusionSensitivity"]


def run(lines, imports):
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", got)', imports=imports)
    space = {}
    exec("\n".join([*imports, *lines]), space)  # noqa: S102 -- source from the lines above
    return space["expected"], space["got"]


def mode_smoothed_peaks(p):
    row, col = p.int(16, 23), p.int(16, 23)
    sigma = p.pick([1.0, 1.5, 2.0])
    call = p.pick([f"ProbNMS(sigma={sigma}, prob_threshold=0.3, box_size=20)(image)", f"PathologyProbNMS(sigma={sigma}, prob_threshold=0.3, box_size=20)(image, 0)"])
    want, got = run([
        "# A lesion of 9 x 9 pixels, and one noisy pixel far away from it.",
        "image = np.zeros((40, 40), dtype=np.float32)",
        f"image[{row - 4}:{row + 5}, {col - 4}:{col + 5}] = 0.8",
        f"image[{p.int(2, 4)}, {p.int(2, 4)}] = 1.0",
        f"smooth = scipy.ndimage.gaussian_filter(image, {sigma})",
        "expected = [int(i) for i in np.unravel_index(smooth.argmax(), smooth.shape)]",
        f"peaks = {call}",
        "got = [int(i) for i in peaks[0][1:]]",
    ], PEAKS)
    harness.check(max(abs(a - b) for a, b in zip(got, want)) <= 4, "ProbNMS ignores sigma: it does not smooth the probability map", check="peaks without smoothing",
                  expected=want, got=got, priority=harness.HIGH,
                  why="ProbNMS gives the map to a Gaussian filter that needs a batch axis and a channel axis first. The map has neither, so the filter "
                      "finds no axis to smooth and returns the map as it was. Single noisy pixels then count as lesions, also in LesionFROC with nms_sigma.")


def mode_occlusion(p):
    channels, classes = p.pick([1, 3]), p.pick([1, 3])
    row, col = p.int(2, 14), p.int(2, 14)
    want, got = run([
        "class Classifier(torch.nn.Module):",
        '    """Its first output depends on one square of the image only."""',
        "    def forward(self, x):",
        f"        score = 4 * x[:, :, {row}:{row + 8}, {col}:{col + 8}].mean((1, 2, 3)) - 2",
        f"        return torch.stack([score] + [torch.zeros_like(score)] * {classes - 1}, dim=1)",
        "",
        "model = Classifier()",
        f"image = torch.ones(1, {channels}, 24, 24)",
        "def probability(x):",
        f"    return float(model(x).{'sigmoid()' if classes == 1 else 'softmax(1)'}[0, 0])",
        "hidden = image.clone()",
        f"hidden[:, :, {row}:{row + 8}, {col}:{col + 8}] = 0",
        "# A mask on the square must lower the probability of the first class from one value to the other.",
        "expected = [round(probability(hidden), 3), round(probability(image), 3)]",
        "maps, _ = OcclusionSensitivity(model, mask_size=8, mode=0.0, overlap=0.875, verbose=False)(image)",
        "got = [round(float(maps[0, 0].min()), 3), round(float(maps[0, 0].max()), 3)]",
    ], MAPS)
    # The map averages over neighboring masks, so its values lie between the two probabilities.
    low, high = want
    harness.check(low - 0.01 <= got[0] <= high - 0.05 and got[1] <= high + 0.01, "OcclusionSensitivity chooses sigmoid or softmax by the channels of the image, not by the number of classes",
                  check="occlusion activation", expected=want, got=got, priority=harness.HIGH,
                  why="A color image with a model of one output gets softmax over one class, which is always 1, so the map is flat and shows nothing. "
                      "A gray image with several classes gets sigmoid instead of softmax. The documentation says that several classes get softmax.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
