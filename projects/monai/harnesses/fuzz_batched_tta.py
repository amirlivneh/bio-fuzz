#!/usr/bin/env python3
"""Fuzz MONAI's ``TestTimeAugmentation`` with transforms that change the image size.

The class augments an image several times, runs the model on batches, and undoes each augmentation. If the images in a batch
have different sizes, it pads them and removes the padding later. The model here doubles its input, so every restored
prediction must be the doubled image. Random crops and zooms lose voxels, so only flips and rotations by 90 degrees are used.
All size differences are even, because the crop for odd differences is a separate known issue.

Only one batch is made, so that an input gives the same result each time: undoing an augmentation seeds the transforms again at
random (``Compose.inverse`` builds a new ``Compose`` around them), and the next batch would differ in each run.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import torch

    from monai.data import MetaTensor, TestTimeAugmentation
    from monai.transforms import Compose, RandFlipd, RandRotate90d

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    batch = p.int(1, 4)
    height = 2 * p.int(3, 8)
    width = 2 * p.int(3, 8)
    depth = p.pick([None, 4])
    shape = (1, height, width) + ((depth,) if depth else ())
    count = 1
    for n in shape:
        count *= n
    steps = ["RandRotate90d(['image', 'label'], prob=0.5, spatial_axes=(0, 1))"]
    if p.bool():
        steps.append("RandFlipd(['image', 'label'], prob=0.5, spatial_axis=0)")
    lines = [
        f"image = torch.arange(1.0, {count + 1}).reshape{shape}",
        f"augment = Compose([{', '.join(steps)}])",
        f"torch.manual_seed({1 + p.int(0, 99)})  # MONAI's DataLoader seeds the transforms from PyTorch's generator",
        f"tta = TestTimeAugmentation(augment, batch_size={batch}, inferrer_fn=lambda x: 2 * x, progress=False, return_full_data=True)",
        "data = {'image': MetaTensor(image.clone()), 'label': MetaTensor(image.clone())}",
        f"found = torch.as_tensor(tta(data, num_examples={batch})).as_subclass(torch.Tensor)",
        f"expected = torch.stack([2 * image] * {batch})  # each augmentation is undone",
    ]
    imports = ["import torch", "from monai.data import MetaTensor, TestTimeAugmentation", "from monai.transforms import Compose, RandFlipd, RandRotate90d"]
    space = {"torch": torch, "MetaTensor": MetaTensor, "TestTimeAugmentation": TestTimeAugmentation, "Compose": Compose, "RandFlipd": RandFlipd, "RandRotate90d": RandRotate90d}
    harness.code(*lines, 'print("shape: expected", tuple(expected.shape), "got", tuple(found.shape))', imports=imports)
    error = None
    try:
        exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    except RuntimeError as e:  # predictions of different sizes cannot be stacked
        if "stack expects" not in str(e):
            raise
        error = f"RuntimeError: {e}"
    want = [batch, *shape]
    got = error or list(space["found"].shape)
    right = not error and got == want and torch.equal(space["found"], space["expected"])
    harness.feature("tta", batch > 1, height == width, len(steps), bool(depth))
    harness.check(right, "TestTimeAugmentation keeps the padding of a batch in its predictions", check="tta padded batch", expected=want, got=got, priority=harness.HIGH,
                  why="The prediction and the image share one list of applied operations. PadListDataCollate.inverse removes the padding of the image and deletes the entry from the shared list, "
                      "so it does not see that the prediction is padded too. The predictions have another size and place than the image. With batch_size=1 the result is right.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=10))
