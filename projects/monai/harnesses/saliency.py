"""Frees the networks that MONAI's saliency maps keep in memory."""

import weakref

from monai.visualize.class_activation_maps import ModelWithHooks

_HOOKED = weakref.WeakSet()
_init = ModelWithHooks.__init__


def _remember(self, *args, **kwargs):
    _HOOKED.add(self)
    _init(self, *args, **kwargs)


ModelWithHooks.__init__ = _remember


def release() -> None:
    """Free the networks of earlier inputs. Call it at the start of ``test_one_input``.

    ``ModelWithHooks`` (``CAM``, ``GradCAM``, ``GradCAMpp``) keeps the class score. The score refers to its
    computation, which holds the hooks of the network, and the hooks refer to ``ModelWithHooks`` again. Part of
    this circle is in PyTorch's C++ code, which Python's garbage collector does not see, so every network would stay
    in memory until the fuzzer reaches its limit.
    """
    for hooked in list(_HOOKED):
        hooked.score = None
        hooked.gradients.clear()
        hooked.activations.clear()
    _HOOKED.clear()
