#!/usr/bin/env python3
"""Fuzz MONAI's signal transforms with ECG-like signals of one or more channels.

1. ``shift``: ``SignalRandShift`` moves a signal in time. Each channel keeps its own values, in every mode for the edges.
2. ``partial``: ``SignalRandAddSinePartial`` and ``SignalRandAddSquarePulsePartial`` add a wave to a part of the signal, as documented.
3. ``chain``: a signal with one channel keeps its shape, so a second transform can follow.
4. ``notch``: ``SignalRemoveFrequency`` removes one frequency and equals SciPy's ``filtfilt``, also for signals in millivolts.
"""

import logging
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import monai.transforms  # noqa: F401
    import torch

import scipy.ndimage  # noqa: F401
import scipy.signal  # noqa: F401

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
torch.set_num_threads(1)

MODES = ["shift", "partial", "chain", "notch"]
IMPORTS = ["import numpy as np", "import scipy.ndimage", "import scipy.signal", "from monai import transforms"]


def run(lines):
    harness.code(*lines, 'print("expected", expected)', 'print("got     ", got)', imports=IMPORTS)
    space = {}
    exec("\n".join([*IMPORTS, *lines]), space)  # noqa: S102 -- source from the lines above
    return space["expected"], space["got"]


def mode_shift(p):
    channels, length = p.int(1, 4), p.int(8, 24)
    steps = p.int(1, length - 2) * p.pick([1, -1])
    mode = p.pick(["wrap", "constant", "nearest"])
    want, got = run([
        "# Channel i holds the values 100 * i + 1, 100 * i + 2 and so on.",
        f"signal = np.stack([np.arange(1, {length + 1}) + 100.0 * i for i in range({channels})])",
        f"fraction = {steps} / {length}",
        f"shift = transforms.SignalRandShift(mode={mode!r}, boundaries=(fraction, fraction))",
        f"expected = [scipy.ndimage.shift(channel, {steps}, mode={mode!r}).round(3).tolist() for channel in signal]",
        "got = np.asarray(shift(signal)).round(3).tolist()",
    ])
    harness.check(got == want, "SignalRandShift also shifts across the channels, so channels are copied over each other or erased", check="signal shift across channels",
                  expected=want, got=got, priority=harness.HIGH,
                  why="SciPy's shift gets one number for an array with two axes and applies it to both, so channels move along with time. "
                      "With the default mode, leads of an ECG are replaced by other leads. With mode='constant' the whole signal becomes the filling value.")


def mode_partial(p):
    name = p.pick(["SignalRandAddSinePartial", "SignalRandAddSquarePulsePartial"])
    full = name.replace("Partial", "")
    size, base = p.pick([0.1, 0.25, 0.5]), p.pick([2.0, 5.0, -3.0])
    want, got = run([
        f"signal = np.full((2, {p.int(20, 60)}), {base})",
        f"options = dict(boundaries=({size}, {size}), frequencies=(0.2, 0.2))",
        f"add = transforms.{name}(**options, fraction=(0.5, 0.5)).set_random_state({p.int(0, 99)})",
        "result = np.asarray(add(signal.copy()))",
        f"# The wave is at most {size} high, so no value moves further than that. {full} keeps to this.",
        f"whole = np.asarray(transforms.{full}(**options)(signal.copy()))",
        f"assert np.abs(whole - signal).max() <= {size} + 1e-5",
        f"expected = 'largest change at most {size}'",
        "change = float(np.abs(result - signal).max())",
        f"got = expected if change <= {size} + 1e-5 else f'largest change {{change:.3f}}'",
    ])
    harness.check(got == want, "SignalRandAddSinePartial and SignalRandAddSquarePulsePartial overwrite the signal instead of adding to it", check="partial wave replaces the signal",
                  expected=want, got=got, priority=harness.HIGH,
                  why="The documentation says that a partial wave is added to the signal. The code pastes the wave over it, "
                      "so that part of the recording is lost. The transforms for the whole signal add the wave correctly.")


def mode_chain(p):
    first = p.pick(["SignalRandDrop", "SignalRandAddSinePartial", "SignalRandAddSquarePulsePartial"])
    want, got = run([
        f"signal = np.random.RandomState(0).normal(size=(1, {p.int(20, 60)}))",
        f"first = transforms.{first}().set_random_state({p.int(0, 99)})",
        "expected = list(signal.shape)",
        "got = list(first(signal.copy()).shape)",
    ])
    harness.check(got == want, "SignalRandDrop and the partial-wave transforms drop the channel axis of a signal with one channel", check="one channel loses its axis",
                  expected=want, got=got, priority=harness.MID,
                  why="A signal of shape (1, length) comes back as (length,). The next signal transform, for example SignalRandShift, then fails, "
                      "and a network gets an input without a channel axis. Signals with two or more channels keep their shape.")


def mode_notch(p):
    try:
        import torchaudio.functional  # noqa: F401
    except (ImportError, OSError):
        return
    height, hum = p.pick([0.2, 0.5, 1.5, 3.0]), p.pick([50.0, 60.0])
    want, got = run([
        "time = np.arange(2000) / 500.0",
        f"beat = {height} * np.sin(2 * np.pi * {p.int(2, 8)} * time)",
        f"signal = (beat + 0.1 * np.sin(2 * np.pi * {hum} * time))[None].astype(np.float32)",
        f"b, a = scipy.signal.iirnotch({hum}, 30.0, 500.0)",
        "# Look at the middle only: the two programs treat the ends differently.",
        "expected = round(float(scipy.signal.filtfilt(b, a, signal)[0, 700:1300].max()), 2)",
        f"filtered = transforms.SignalRemoveFrequency(frequency={hum}, quality_factor=30.0, sampling_freq=500.0)(signal)",
        "got = round(float(filtered[0, 700:1300].max()), 2)",
    ])
    harness.check(abs(got - want) <= 0.03, "SignalRemoveFrequency cuts off every value above 1 and below -1", check="notch filter clips the signal",
                  expected=want, got=got, priority=harness.HIGH,
                  why="torchaudio's filtfilt clamps its output to [-1, 1] by default, which fits sound but not an ECG in millivolts. "
                      "MONAI does not turn this off, so the peaks of the heartbeats are cut off without a warning.")


def test_one_input(data):
    p = harness.Params(data)
    globals()[f"mode_{p.pick(MODES)}"](p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(MODES), per=12))
