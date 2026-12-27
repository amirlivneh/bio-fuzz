#!/usr/bin/env python3
"""Fuzz the autoencoder of MONAI's MAISI model with volumes that it processes in several parts.

MAISI makes large CT volumes. To save memory, ``num_splits`` cuts each volume into parts along one axis before a
convolution. This must not change the result: the encoded and the decoded volume must equal those of the same network
without splits. The sizes are multiples of the network's stride, and each part is larger than the convolution.
"""

import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import torch

    from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    splits = p.pick([2, 3, 4])
    size = 4 * p.int(3 * splits, 3 * splits + 12)
    axis = p.int(0, 2)
    shape = [16, 16, 16]
    shape[axis] = size
    lines = [
        "def autoencoder(num_splits):",
        "    return AutoencoderKlMaisi(spatial_dims=3, in_channels=1, out_channels=1, num_res_blocks=(1, 1, 1), num_channels=(4, 4, 8), attention_levels=(False, False, False),",
        "                              latent_channels=2, norm_num_groups=4, norm_float16=False, with_encoder_nonlocal_attn=False, with_decoder_nonlocal_attn=False,",
        f"                              num_splits=num_splits, dim_split={axis}, print_info=False, save_mem=False).eval()",
        "",
        f"torch.manual_seed({p.int(0, 999)})",
        f"whole, parts = autoencoder(1), autoencoder({splits})",
        "parts.load_state_dict(whole.state_dict())  # the same weights",
        f"volume = torch.randn({(1, 1, *shape)})",
        "with torch.no_grad():",
        "    latent = whole.encode(volume)[0]",
        "    expected = whole.decode(latent)",
        "    found = parts.decode(latent)",
        "    found_latent = parts.encode(volume)[0]",
    ]
    harness.code(*lines, 'print("latent: expected", tuple(latent.shape), "got", tuple(found_latent.shape))', 'print("volume: expected", tuple(expected.shape), "got", tuple(found.shape))',
                 imports=["import torch", "from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi"])
    space = {"torch": torch, "AutoencoderKlMaisi": AutoencoderKlMaisi}
    exec("\n".join(lines), space)  # noqa: S102 -- source from the lines above
    want, got = [space[n] for n in ("latent", "expected")], [space[n] for n in ("found_latent", "found")]
    harness.check([w.shape for w in want] == [g.shape for g in got], "The MAISI autoencoder drops slices of a volume that num_splits does not divide evenly", check="split volume size",
                  expected=[tuple(w.shape) for w in want], got=[tuple(g.shape) for g in got], priority=harness.HIGH,
                  why="MaisiConvolution gives each part size // num_splits slices and adds the remainder to the last part, but it cuts every part to size // num_splits again when it joins them. "
                      "The last slices are lost at each level of the network, without an error.")
    harness.check(all(float((w - g).abs().max()) < 1e-3 * float(w.abs().max()) for w, g in zip(want, got)), "The MAISI autoencoder gives other values if it splits the volume",
                  check="split volume values", expected="the values without splits", got="other values", priority=harness.HIGH)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(3, per=8))
