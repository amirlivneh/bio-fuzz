"""Small ESMFold2 models with random weights, shared by the folding harnesses.

The published ESMFold2 weights need a GPU and several gigabytes. The properties the
harnesses check hold for any weights: a fold must not depend on how it was chunked,
padded or batched, and the same seed must give the same structure. A model of a few
thousand parameters runs the same code in a few milliseconds on one CPU core, so every
input builds one from a drawn configuration.
"""

import torch

from biofuzz import harness

# Importing esm.sdk.api first avoids the import cycle between esm.utils.decoding and
# esm.sdk.base_forge_client.
import esm.sdk.api  # noqa: F401
from esm.models.esmc.config import EsmcConfig
from esm.models.esmfold2.config import EsmFold2Config
from esm.models.esmfold2.experimental import EsmFold2ExperimentalModel
from esm.models.esmfold2.model import EsmFold2Model

IMPORTS = [
    "import torch",
    "from esm.models.esmc.config import EsmcConfig",
    "from esm.models.esmfold2.config import EsmFold2Config",
    "from esm.models.esmfold2.model import EsmFold2Model",
    "from esm.models.esmfold2.experimental import EsmFold2ExperimentalModel",
    "from esm.models.esmfold2.processor import ESMFold2InputBuilder",
]

# Per-token input features that do not come from the atom encoder: the residue type, the
# alignment profile and the deletion mean. The model adds them to half the atom width.
TOKEN_FEATURES = 67


def settings(p) -> dict:
    """Keyword arguments of a small :class:`EsmFold2Config`, drawn from the input.

    The widths are tied together the way the published configurations tie them: the
    single-input width is half the atom encoder's output plus the token features, and
    one attention head of the atom encoder has to hold every rotary pair.
    """
    kind = harness.setting("type", p.pick(["release", "experimental"]), "release")
    pair = p.pick([8, 4])
    atom_heads = p.pick([2, 1])
    atom_width = atom_heads * 8
    out = p.pick([16, 8])
    token = p.pick([16, 8])
    lm_layers = p.pick([1, 2])
    lm_width = p.pick([16, 8])
    single_inputs = out // 2 + TOKEN_FEATURES
    msa = harness.setting("msa_encoder.enabled", p.bool(), False)
    kwargs = dict(
        type=kind,
        single_inputs_size=single_inputs,
        hidden_size=token,
        pairwise_hidden_size=pair,
        sliding_window=p.pick([32, 64]),
        folding_trunk_num_hidden_layers=p.pick([1, 2]),
        parcae_num_coda_layers=p.pick([1, 0, 2]),
        num_loops=1,
        num_diffusion_samples=1,
        lm_d_model=lm_width,
        lm_num_layers=lm_layers,
        esmc_config=EsmcConfig(vocab_size=64, hidden_size=lm_width, num_attention_heads=2,
                               num_hidden_layers=lm_layers, pad_token_id=1).to_dict(),
        atom_encoder=dict(hidden_size=atom_width, output_dim=out, num_hidden_layers=p.pick([1, 2]),
                          num_attention_heads=atom_heads, n_uid_rope_pairs=1,
                          n_spatial_rope_pairs_per_axis=1),
        structure_head=dict(
            diffusion_module=dict(token_hidden_size=token, fourier_dim=8, token_num_blocks=p.pick([1, 2]),
                                  token_num_heads=2, c_z=pair, c_s_inputs=single_inputs,
                                  atom_encoder=dict(hidden_size=atom_width, num_hidden_layers=1,
                                                    num_attention_heads=atom_heads)),
            distogram_bins=8, inference_num_steps=2),
        confidence_head=dict(enabled=harness.setting("confidence_head.enabled", p.int(0, 7) != 7, True),
                             num_hidden_layers=1, num_plddt_bins=5, num_pde_bins=6, num_pae_bins=6,
                             distogram_bins=8),
        lm_encoder=dict(enabled=harness.setting("lm_encoder.enabled", p.int(0, 3) != 3, True),
                        num_hidden_layers=1, lm_dropout=0.0),
        parcae=dict(enabled=harness.setting("parcae.enabled", p.int(0, 3) != 3, True),
                    max_steps=p.pick([6, 1, None])),
        msa_encoder=dict(enabled=msa, overwrite=harness.setting("msa_encoder.overwrite", p.bool(), True),
                         hidden_size=8, outer_hidden_size=4, num_hidden_layers=1,
                         num_attention_heads=2, head_width=4, column_mask_rate=0.0),
    )
    return kwargs


def model_class(kwargs: dict):
    return EsmFold2ExperimentalModel if kwargs["type"] == "experimental" else EsmFold2Model


def build(p, kwargs: dict):
    """An ESMFold2 model with random weights, drawn from a seed so that a finding replays."""
    seed = harness.setting("weight seed", p.int(0, 99), 0)
    cls = model_class(kwargs)
    torch.manual_seed(seed)
    model = cls(EsmFold2Config(**kwargs))
    model.eval()
    harness.note("model", f"{cls.__name__}, pair width {kwargs['pairwise_hidden_size']}, "
                          f"trunk layers {kwargs['folding_trunk_num_hidden_layers']}, "
                          f"msa encoder {kwargs['msa_encoder']['enabled']}")
    harness.code(f"torch.manual_seed({seed})",
                 f"config = EsmFold2Config(**{kwargs!r})",
                 f"model = {cls.__name__}(config).eval()",
                 "builder = ESMFold2InputBuilder()", imports=IMPORTS)
    return model
