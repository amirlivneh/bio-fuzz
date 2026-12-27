#!/usr/bin/env python3
"""Fuzz the evaluation steps of MONAI's DeepEdit with organs of a known place.

DeepEdit renumbers the labels, turns the prediction and the label into one channel for each class, and splits them into one entry
for each organ. The prediction here is perfect, so the entry of each organ must hold exactly the voxels of that organ in the
label that the user gave.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import torch

    from monai.apps.deepedit.transforms import RemapLabelsToSequentiald, SplitPredsLabeld
    from monai.transforms import AsDiscreted

warnings.filterwarnings("ignore")
ORGANS = ["spleen", "liver", "right kidney", "aorta", "pancreas"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    count = p.int(1, 4)
    organs = [ORGANS[(p.int(0, 4) + 2 * i) % 5] for i in range(count)]
    organs = list(dict.fromkeys(organs))
    values = {}
    for organ in organs:
        value = p.int(1, 14)
        while value in values.values():
            value = value % 14 + 1
        values[organ] = value
    background = p.bool()
    names = {**values, "background": 0} if background else dict(values)
    if background and p.bool():
        names = {"background": 0, **values}
    channels = len(values) + 1
    lines = [
        f"names = {names}",
        f"original = torch.zeros(1, {2 * channels}, 4, 4)  # each organ fills two rows",
        *[f"original[0, {2 * i + 2}:{2 * i + 4}] = names[{organ!r}]" for i, organ in enumerate(values)],
        "data = RemapLabelsToSequentiald(keys='label', label_names=names)({'label': original.numpy().copy()})",
        "data['label'] = torch.as_tensor(data['label'])",
        "data['pred'] = data['label'].clone()  # a perfect prediction",
        f"data = AsDiscreted(keys=('pred', 'label'), to_onehot={channels})(data)",
    ]
    finish = [
        "data = SplitPredsLabeld(keys='pred')(data)",
        f"organs = {list(values)}",
        "expected = {organ: int((original == names[organ]).sum()) for organ in organs}",
        "found = {organ: int((torch.as_tensor(data['pred_' + organ])[0] * (original[0] == names[organ])).sum()) for organ in organs}",
    ]
    harness.code(*lines, *finish, 'print("voxels in the right place: expected", expected, "got", found)',
                 imports=["import torch", "from monai.apps.deepedit.transforms import RemapLabelsToSequentiald, SplitPredsLabeld", "from monai.transforms import AsDiscreted"])
    harness.feature("organs", len(values), background)
    space = {"torch": torch, "RemapLabelsToSequentiald": RemapLabelsToSequentiald, "SplitPredsLabeld": SplitPredsLabeld, "AsDiscreted": AsDiscreted}
    want = {organ: 32 for organ in values}
    try:
        exec("\n".join(lines + finish), space)  # noqa: S102 -- source from the lines above
        got = space["found"]
    except IndexError as e:
        got = f"IndexError: {e}"
    harness.check(got == want, "SplitPredsLabeld gives each organ the channel of the next organ after RemapLabelsToSequentiald", check="organ channels", expected=want, got=got, priority=harness.HIGH,
                  why="SplitPredsLabeld takes the channel after the position of each organ in label_names, which is right only if the background is not before the organs. RemapLabelsToSequentiald "
                      "always puts the background first. The last organ then has no channel, so the evaluation of DeepEdit fails.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=10))
