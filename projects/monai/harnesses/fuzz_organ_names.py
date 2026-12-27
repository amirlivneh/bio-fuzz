#!/usr/bin/env python3
"""Fuzz MONAI's ``VistaPreTransformd`` with organs that are given by name.

VISTA3D segments the organs in ``label_prompt``. The transform turns a name into the number of the organ. A known name must get its
own number. A name that is not in the list is a new class, so it must not get the number of a known organ.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    from monai.apps.vista3d.transforms import VistaPreTransformd

warnings.filterwarnings("ignore")
KNOWN = ["liver", "right kidney", "spleen", "pancreas", "aorta", "gallbladder", "esophagus"]
NEW = ["left atrial appendage", "knee cartilage"]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    count = p.int(2, 7)
    first = p.int(1, 3)
    names = {str(first + i): KNOWN[i] for i in range(count)}
    prompt = [p.pick(KNOWN[:count]) for _ in range(p.int(1, 2))]
    if p.bool():
        prompt.insert(p.int(0, len(prompt)), p.pick(NEW))
    subclass = p.pick(["None", "{}"])
    lines = [
        f"names = {names}",
        f"prompt = {prompt}",
        f"found = VistaPreTransformd(keys='image', labels_dict=names, subclass={subclass})({{'label_prompt': list(prompt)}})['label_prompt']",
        "numbers = {name: int(number) for number, name in names.items()}",
        "expected = [numbers.get(name, 'a new number') for name in prompt]",
    ]
    harness.code(*lines, 'print("expected", expected, "got", found)', imports=["from monai.apps.vista3d.transforms import VistaPreTransformd"])
    space = {"VistaPreTransformd": VistaPreTransformd}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    want, got = space["expected"], space["found"]
    harness.feature("names", subclass, len(prompt), any(n in NEW for n in prompt))
    numbers = all(isinstance(g, int) for g in got)
    harness.check(numbers, "VistaPreTransformd does not convert organ names to numbers without subclasses", check="organ names kept", expected=want, got=got,
                  priority=harness.MID, why="The transform converts the names, but it stores the result only if the subclass argument is set. The model needs numbers.")
    if not numbers:
        return
    used = set(space["numbers"].values())
    harness.check(all(g == w if isinstance(w, int) else g not in used for g, w in zip(got, want)), "VistaPreTransformd gives an unknown organ name the number of a known organ",
                  check="organ names new", expected=want, got=got, priority=harness.HIGH,
                  why="The number of a new class is the number of names in the list. The numbers of the known organs start at 1, so this number belongs to a known organ. "
                      "The model then segments another organ than the one that was asked for, without a warning.")


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(4, per=10))
