#!/usr/bin/env python3
"""Fuzz every network architecture MONAI ships, with small random configurations.

``networks`` checks six common networks in depth. This target goes wide: 56
architectures (auto-encoders, classifiers, GAN parts, DenseNet, EfficientNet, ResNet, SENet,
HighResNet, VNet, registration networks, SegResNet variants, UNet++, UNETR, SwinUNETR, ViT, masked
auto-encoder, MedNeXt, ConvNeXt, Quicknat, VQ-VAE, AutoencoderKL, diffusion UNet, ControlNet,
transformer decoder, patch discriminators, VoxelMorph, FlexibleUNet, HoVerNet, DiNTS, SPADE networks,
Restormer, NaViT, DAF3D, VISTA3D ...), each built from fuzzed
settings (dimensions, channels, depth, normalization, activation, dropout, flags) with fixed random
weights and run on a small input. A configuration that MONAI or PyTorch refuses with an error of
its own is skipped; an error on one of MONAI's own lines is a crash. For a network that is built:

1. Outputs are finite for a finite input.
2. In eval mode two forward passes give identical outputs.
3. In eval mode a sample gives the same output alone as inside a batch. A float32 difference is
   reported only if it survives in float64, because float32 rounding alone can exceed the
   tolerance (instance normalization over a 2x2 map amplifies it).
4. Loading the ``state_dict`` into a second network of the same configuration gives identical
   outputs.
"""

import copy
import warnings

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai.networks import nets
    from monai.networks.nets.restormer import Restormer
    from monai.networks.nets.vista3d import vista3d132

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

NORMS = ["batch", "instance", ("group", {"num_groups": 1}), "layer"]
ACTS = ["relu", "prelu", ("leakyrelu", {"negative_slope": 0.1}), "gelu", "elu", "swish", "mish", "selu", "tanh"]


def size(nd, side):
    return [side] * nd


# Each builder draws settings and returns (constructor kwargs, list of input shapes without batch).
def b_autoencoder(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 2), channels=(4, 8), strides=(2, p.pick([2, 1])),
                kernel_size=p.pick([3, 5]), num_res_units=p.int(0, 2), inter_channels=p.pick([None, [8]]),
                inter_dilations=None, num_inter_units=p.int(0, 2), act=p.pick(ACTS[:3]), norm=p.pick(NORMS[:2]),
                dropout=p.pick([None, 0.0])), [[cin, *size(nd, 8)]]


def b_varautoencoder(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_shape=[cin, *size(nd, 8)], out_channels=cin, latent_size=p.int(1, 4), channels=(4, 8),
                strides=(2, 2), num_res_units=p.int(0, 1), use_sigmoid=p.bool()), [[cin, *size(nd, 8)]]


def b_classifier(p, nd):
    cin = p.int(1, 2)
    return dict(in_shape=[cin, *size(nd, 8)], classes=p.int(1, 3), channels=(4, 8), strides=(2, 2), kernel_size=3,
                num_res_units=p.int(0, 2), act=p.pick(ACTS[:3]), norm=p.pick(NORMS[:2]), last_act=p.pick([None, "sigmoid"])), [[cin, *size(nd, 8)]]


def b_discriminator(p, nd):
    cin = p.int(1, 2)
    return dict(in_shape=[cin, *size(nd, 8)], channels=(4, 8), strides=(2, 2), num_res_units=p.int(0, 2), dropout=0.0), [[cin, *size(nd, 8)]]


def b_regressor(p, nd):
    cin = p.int(1, 2)
    return dict(in_shape=[cin, *size(nd, 8)], out_shape=[p.int(1, 3), p.int(1, 2)], channels=(4, 8), strides=(2, 2),
                num_res_units=p.int(0, 2)), [[cin, *size(nd, 8)]]


def b_generator(p, nd):
    latent = p.int(2, 6)
    return dict(latent_shape=[latent], start_shape=[4, *size(nd, 2)], channels=(4, p.int(1, 2)), strides=(2, 2),
                num_res_units=p.int(0, 2)), [[latent]]


def b_fcn(p, nd):
    cin = p.int(1, 6)
    return dict(in_channels=cin, out_channels=p.int(1, 4), hidden_channels=[p.int(1, 6) for _ in range(p.int(0, 3))],
                dropout=p.pick([None, 0.0]), act=p.pick(ACTS), bias=p.bool(), adn_ordering=p.pick([None, "NDA", "AN"])), [[cin]]


def b_varfcn(p, nd):
    cin = p.int(1, 6)
    return dict(in_channels=cin, out_channels=cin, latent_size=p.int(1, 4), encode_channels=[p.int(1, 6)], decode_channels=[p.int(1, 6)],
                act=p.pick(ACTS)), [[cin]]


def b_densenet(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 3), init_features=8, growth_rate=4,
                block_config=tuple(p.int(1, 2) for _ in range(p.int(1, 3))), bn_size=p.pick([4, 2]), act=p.pick(ACTS[:3]),
                norm=p.pick(NORMS[:2]), dropout_prob=0.0), [[cin, *size(nd, 32)]]


def b_efficientnet(p, nd):
    cin = p.int(1, 3)
    return dict(model_name=p.pick(["efficientnet-b0", "efficientnet-b1"]), pretrained=False, spatial_dims=nd, in_channels=cin,
                num_classes=p.int(1, 3), norm=p.pick([("batch", {"eps": 1e-3, "momentum": 0.01}), "instance"]) if nd == 2 else "batch",
                adv_prop=p.bool()), [[cin, *size(nd, 64 if nd == 2 else 32)]]


def b_resnet(p, nd):
    cin = p.int(1, 2)
    return dict(block=p.pick(["basic", "bottleneck"]), layers=[1, 1, 1, 1], block_inplanes=[4, 8, 16, 32], spatial_dims=nd,
                n_input_channels=cin, conv1_t_size=p.pick([7, 3]), conv1_t_stride=p.pick([1, 2]), no_max_pool=p.bool(),
                shortcut_type=p.pick(["B", "A"]), widen_factor=p.pick([1.0, 0.5]), num_classes=p.int(1, 3),
                feed_forward=p.bool() or True, bias_downsample=p.bool(), act=p.pick(ACTS[:3]), norm=p.pick(NORMS[:2])), [[cin, *size(nd, 16)]]


def b_senet(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, block=p.pick(["se_resnet_bottleneck", "se_resnetxt_bottleneck", "se_bottleneck"]),
                layers=(1, 1, 1, 1), groups=p.pick([1, 2]), reduction=p.pick([2, 4]), dropout_prob=None, inplanes=16,
                downsample_kernel_size=p.pick([1, 3]), input_3x3=p.bool(), num_classes=p.int(1, 3)), [[cin, *size(nd, 32 if nd == 2 else 16)]]


def b_highresnet(p, nd):
    cin = p.int(1, 2)
    layers = ({"name": "conv_0", "n_features": 4, "kernel_size": 3}, {"name": "res_1", "n_features": 4, "kernels": (3, 3), "repeat": p.int(1, 2)},
              {"name": "conv_1", "n_features": 4, "kernel_size": 1}, {"name": "conv_2", "kernel_size": 1})
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 3), norm_type=p.pick(NORMS[:2]), acti_type=p.pick(ACTS[:3]),
                dropout_prob=None, bias=p.bool(), layer_params=layers, channel_matching=p.pick(["pad", "project"])), [[cin, *size(nd, 8)]]


def b_vnet(p, nd):
    cin = p.pick([1, 16])
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 2), act=p.pick([("elu", {"inplace": True}), "relu", "prelu"]),
                dropout_prob_down=0.0, dropout_prob_up=(0.0, 0.0), bias=p.bool()), [[cin, *size(nd, 16)]]


def b_regunet(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, num_channel_initial=4, depth=p.int(1, 2), out_kernel_initializer=p.pick(["kaiming_uniform", "zeros"]),
                out_activation=p.pick([None, "sigmoid"]), out_channels=p.int(1, 3), pooling=p.bool(), concat_skip=p.bool(),
                encode_kernel_sizes=p.pick([3, 5])), [[cin, *size(nd, 16)]]


def b_localnet(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, num_channel_initial=4, extract_levels=p.pick([(0, 1), (0, 1, 2), (1,)]),
                out_activation=p.pick([None, "sigmoid"]), out_channels=p.int(1, 3), pooling=p.bool(), use_additive_sampling=p.bool(),
                concat_skip=p.bool(), mode=p.pick(["nearest", "bilinear" if nd == 2 else "trilinear"])), [[cin, *size(nd, 16)]]


def b_globalnet(p, nd):
    cin = p.int(1, 2)
    return dict(image_size=size(nd, 16), spatial_dims=nd, in_channels=cin, num_channel_initial=4, depth=p.int(1, 2), pooling=p.bool(),
                concat_skip=p.bool(), save_theta=p.bool()), [[cin, *size(nd, 16)]]


def b_segresnetvae(p, nd):
    cin = p.int(1, 2)
    return dict(input_image_size=size(nd, 16), vae_estimate_std=p.bool(), vae_nz=8, spatial_dims=nd, init_filters=4, in_channels=cin,
                out_channels=p.int(1, 2), blocks_down=(1, 1), blocks_up=(1,), norm=("group", {"num_groups": 2}),
                upsample_mode=p.pick(["nontrainable", "deconv", "pixelshuffle"])), [[cin, *size(nd, 16)]]


def b_segresnetds(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, init_filters=4, in_channels=cin, out_channels=p.int(1, 2), act=p.pick(ACTS[:3]), norm=p.pick(NORMS[:2]),
                blocks_down=tuple([1] * p.int(2, 3)), dsdepth=p.int(1, 2), preprocess=None, upsample_mode=p.pick(["deconv", "nontrainable"]),
                resolution=p.pick([None, None, tuple([1.0] * nd), tuple([1.0] * (nd - 1) + [3.0])])), [[cin, *size(nd, 16)]]


def b_unetpp(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 2), features=(4, 4, 8, 8, 16, 4), deep_supervision=p.bool(),
                act=p.pick(ACTS[:3]), norm=p.pick(NORMS[:2]), bias=p.bool(), dropout=0.0, upsample=p.pick(["deconv", "pixelshuffle", "nontrainable"])), [[cin, *size(nd, 32)]]


def b_unetr(p, nd):
    cin = p.int(1, 2)
    return dict(in_channels=cin, out_channels=p.int(1, 2), img_size=size(nd, 32), feature_size=4, hidden_size=24, mlp_dim=32, num_heads=p.pick([4, 2]),
                proj_type=p.pick(["conv", "perceptron"]), norm_name=p.pick(["instance", "batch"]), conv_block=p.bool(), res_block=p.bool(),
                dropout_rate=0.0, spatial_dims=nd, qkv_bias=p.bool(), save_attn=p.bool()), [[cin, *size(nd, 32)]]


def b_swinunetr(p, nd):
    cin = p.int(1, 2)
    return dict(in_channels=cin, out_channels=p.int(1, 2), depths=(1, 1, 1, 1), num_heads=(1, 2, 2, 4), feature_size=12,
                window_size=p.pick([7, 4, 2]), qkv_bias=p.bool(), mlp_ratio=p.pick([4.0, 2.0]), norm_name=p.pick(["instance", "batch"]) if nd == 2 else "batch",
                drop_rate=0.0, attn_drop_rate=0.0, dropout_path_rate=0.0, normalize=p.bool(), patch_norm=p.bool(), use_checkpoint=False,
                spatial_dims=nd, downsample=p.pick(["merging", "mergingv2"]), use_v2=p.bool()), [[cin, *size(nd, 64 if nd == 2 else 32)]]


def b_vit(p, nd):
    cin = p.int(1, 2)
    return dict(in_channels=cin, img_size=size(nd, 16), patch_size=size(nd, 8), hidden_size=24, mlp_dim=32, num_layers=p.int(1, 2),
                num_heads=p.pick([4, 2]), proj_type=p.pick(["conv", "perceptron"]), pos_embed_type=p.pick(["learnable", "sincos", "none"]),
                classification=p.bool(), num_classes=p.int(1, 3), dropout_rate=0.0, spatial_dims=nd, post_activation=p.pick(["Tanh", None]),
                qkv_bias=p.bool(), save_attn=p.bool()), [[cin, *size(nd, 16)]]


def b_vitautoenc(p, nd):
    cin = p.int(1, 2)
    return dict(in_channels=cin, img_size=size(nd, 16), patch_size=size(nd, 4), out_channels=p.int(1, 2), deconv_chns=4, hidden_size=24, mlp_dim=32,
                num_layers=p.int(1, 2), num_heads=p.pick([4, 2]), proj_type=p.pick(["conv", "perceptron"]), dropout_rate=0.0, spatial_dims=nd,
                qkv_bias=p.bool(), save_attn=p.bool()), [[cin, *size(nd, 16)]]


def b_mae(p, nd):
    cin = p.int(1, 2)
    return dict(in_channels=cin, img_size=size(nd, 16), patch_size=size(nd, 8), hidden_size=24, mlp_dim=32, num_layers=1, num_heads=4,
                masking_ratio=p.pick([0.75, 0.25, 0.5]), decoder_hidden_size=24, decoder_mlp_dim=32, decoder_num_layers=1, decoder_num_heads=4,
                proj_type=p.pick(["conv", "perceptron"]), pos_embed_type=p.pick(["sincos", "learnable"]), decoder_pos_embed_type=p.pick(["sincos", "learnable"]),
                dropout_rate=0.0, spatial_dims=nd, qkv_bias=p.bool(), save_attn=p.bool()), [[cin, *size(nd, 16)]]


def b_mednext(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, init_filters=4, in_channels=cin, out_channels=p.int(1, 2), encoder_expansion_ratio=p.pick([2, 1]),
                decoder_expansion_ratio=p.pick([2, 1]), bottleneck_expansion_ratio=2, kernel_size=p.pick([3, 5]), deep_supervision=p.bool(),
                use_residual_connection=p.bool(), blocks_down=(1, 1, 1, 1), blocks_bottleneck=1, blocks_up=(1, 1, 1, 1),
                norm_type=p.pick(["group", "layer"]), global_resp_norm=p.bool()), [[cin, *size(nd, 32)]]


def b_quicknat(p, nd):
    cin = p.int(1, 2)
    return dict(num_classes=p.int(1, 3), num_channels=cin, num_filters=4, kernel_size=p.pick([5, 3]), se_block=p.pick(["None", "CSE", "SSE", "CSSE"]),
                drop_out=0.0, act=p.pick(ACTS[:3]), norm=p.pick(NORMS[:2]), adn_ordering=p.pick(["NA", "AN"])), [[cin, 64, 64]]


def b_vqvae(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=cin, channels=(4, 8), num_res_layers=p.int(1, 2), num_res_channels=(4, 8),
                downsample_parameters=((2, 4, 1, 1), (2, 4, 1, 1)), upsample_parameters=((2, 4, 1, 1, 0), (2, 4, 1, 1, 0)),
                num_embeddings=p.pick([8, 2]), embedding_dim=p.pick([4, 2]), embedding_init=p.pick(["normal", "kaiming_uniform"]),
                commitment_cost=p.pick([0.25, 1.0]), decay=p.pick([0.5, 0.99]), dropout=0.0, act=p.pick(ACTS[:3]),
                output_act=p.pick([None, "tanh"]), ddp_sync=False, use_checkpointing=False), [[cin, *size(nd, 8)]]


def b_autoencoderkl(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=cin, num_res_blocks=p.pick([1, (1, 2)]), channels=(8, 8),
                attention_levels=(False, p.bool()), latent_channels=p.int(1, 3), norm_num_groups=p.pick([4, 8]), with_encoder_nonlocal_attn=p.bool(),
                with_decoder_nonlocal_attn=p.bool(), use_checkpoint=False, use_convtranspose=p.bool(), include_fc=p.bool(),
                use_combined_linear=p.bool()), [[cin, *size(nd, 8)]]


def b_diffusion(p, nd):
    cin = p.int(1, 2)
    cond = p.bool()
    classes = p.pick([None, None, 3])
    kw = dict(spatial_dims=nd, in_channels=cin, out_channels=cin, num_res_blocks=p.pick([1, (1, 2)]), channels=(8, 8),
              attention_levels=(p.bool(), True), norm_num_groups=p.pick([4, 8]), resblock_updown=p.bool(), num_head_channels=p.pick([4, 8, (4, 8)]),
              with_conditioning=cond, transformer_num_layers=1, cross_attention_dim=6 if cond else None, num_class_embeds=classes,
              upcast_attention=p.bool(), dropout_cattn=0.0, include_fc=p.bool(), use_combined_linear=p.bool())
    shapes = [[cin, *size(nd, 8)], "timesteps"] + ([[3, 6]] if cond else [None]) + (["classes"] if classes else [])
    return kw, shapes


def b_controlnet(p, nd):
    cin = p.int(1, 2)
    kw = dict(spatial_dims=nd, in_channels=cin, num_res_blocks=1, channels=(8, 8), attention_levels=(False, p.bool()), norm_num_groups=4,
              resblock_updown=p.bool(), num_head_channels=4, conditioning_embedding_in_channels=1, conditioning_embedding_num_channels=(4, 8),
              include_fc=p.bool(), use_combined_linear=p.bool())
    return kw, [[cin, *size(nd, 8)], "timesteps", [1, *size(nd, 16)]]


def b_decoder_transformer(p, nd):
    kw = dict(num_tokens=p.int(2, 12), max_seq_len=8, attn_layers_dim=8, attn_layers_depth=p.int(1, 2), attn_layers_heads=p.pick([2, 1, 4]),
              with_cross_attention=False, embedding_dropout_rate=0.0, include_fc=p.bool(), use_combined_linear=p.bool())
    return kw, [("tokens", kw["num_tokens"], p.int(1, 8))]


def b_patchdisc(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, channels=4, in_channels=cin, out_channels=1, num_layers_d=p.int(1, 2), kernel_size=p.pick([4, 3]),
                activation=p.pick(ACTS[:3]), norm=p.pick(NORMS[:2]), bias=p.bool(), padding=1, dropout=0.0, last_conv_kernel_size=p.pick([None, 3])), [[cin, *size(nd, 16)]]


def b_multiscale_disc(p, nd):
    cin = p.int(1, 2)
    return dict(num_d=p.int(1, 2), num_layers_d=1, spatial_dims=nd, channels=4, in_channels=cin, out_channels=1, kernel_size=4,
                norm=p.pick(NORMS[:2]), minimum_size_im=16), [[cin, *size(nd, 32)]]


def b_flexunet(p, nd):
    cin = p.int(1, 3)
    return dict(in_channels=cin, out_channels=p.int(1, 2), backbone=p.pick(["efficientnet-b0", "resnet10", "resnet18"]), pretrained=False,
                decoder_channels=(16, 8, 8, 4, 4), spatial_dims=nd, norm=p.pick([("batch", {"eps": 1e-3, "momentum": 0.1}), "instance"]),
                act=p.pick(ACTS[:3]), dropout=0.0, decoder_bias=p.bool(), upsample=p.pick(["nontrainable", "deconv", "pixelshuffle"]),
                interp_mode=p.pick(["nearest", "linear"]), is_pad=p.bool()), [[cin, *size(nd, 32)]]


def b_convnext(p, nd):
    cin = p.int(1, 3)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 3), depths=(1, 1, 1, 1), features=(4, 8, 16, 32),
                drop_path_rate=0.0, layer_scale_init_value=p.pick([1e-6, 0.0])), [[cin, *size(nd, 32)]]


def b_voxelmorph(p, nd):
    return dict(spatial_dims=nd, in_channels=2, unet_out_channels=8, channels=(4, 8, 8, 8, 8, 8), final_conv_channels=(4, 4),
                final_conv_act=p.pick(["LEAKYRELU", None]), kernel_size=3, up_kernel_size=3, act=p.pick(["LEAKYRELU", "relu"]),
                norm=p.pick([None, "instance"]), dropout=0.0, bias=p.bool(), use_maxpool=p.bool()), [[2, *size(nd, 16)]]


def b_ahnet(p, nd):
    cin = p.int(1, 2)
    return dict(layers=(1, 1, 1, 1), spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 2), psp_block_num=p.int(0, 2),
                upsample_mode=p.pick(["transpose", "bilinear" if nd == 2 else "trilinear", "nearest"]), pretrained=False), [[cin, *size(nd, 32)]]


def b_attention_unet(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 2), channels=(4, 8, 16), strides=(2, 2), kernel_size=p.pick([3, 5]),
                up_kernel_size=p.pick([3, 5]), dropout=0.0), [[cin, *size(nd, 16)]]


def b_unet(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 2), channels=(4, 8, 16), strides=(2, p.pick([2, 1])),
                kernel_size=p.pick([3, 5, 1]), up_kernel_size=p.pick([3, 5]), num_res_units=p.int(0, 3), act=p.pick(ACTS), norm=p.pick(NORMS[:3]),
                dropout=0.0, bias=p.bool(), adn_ordering=p.pick(["NDA", "ADN", "AN", "NA", "A"])), [[cin, *size(nd, 8)]]


def b_torchvision(p, nd):
    model, features = p.pick([("resnet18", 512), ("resnet34", 512), ("resnet50", 2048)])
    return dict(model_name=model, num_classes=p.int(1, 3), dim=2, in_channels=features, use_conv=p.bool(),
                pool=p.pick([("avg", {"kernel_size": 2, "stride": 1}), None]), bias=p.bool(), pretrained=False), [[3, 64, 64]]


def b_milmodel(p, nd):
    return dict(num_classes=p.int(1, 3), mil_mode=p.pick(["att", "mean", "max", "att_trans", "att_trans_pyramid"]), pretrained=False,
                backbone="resnet18", trans_blocks=1, trans_dropout=0.0), [[2, 3, 32, 32]]


def b_dynunet(p, nd):
    cin = p.int(1, 2)
    depth = p.int(3, 4)
    strides = [1] + [2] * (depth - 1)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 2), kernel_size=[p.pick([3, 1])] * depth, strides=strides,
                upsample_kernel_size=strides[1:], filters=[4 * 2**i for i in range(depth)], dropout=None, norm_name=p.pick(["instance", "batch"]),
                act_name=p.pick([("leakyrelu", {"inplace": True, "negative_slope": 0.01}), "relu"]), deep_supervision=p.bool(), deep_supr_num=1,
                res_block=p.bool(), trans_bias=p.bool()), [[cin, *size(nd, 16)]]


def b_segresnet(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, init_filters=4, in_channels=cin, out_channels=p.int(1, 2), dropout_prob=None, act=p.pick(ACTS[:3]),
                norm=p.pick([("group", {"num_groups": 2}), "batch", "instance"]), use_conv_final=p.bool(), blocks_down=(1, p.int(1, 2)),
                blocks_up=(1,), upsample_mode=p.pick(["nontrainable", "deconv", "pixelshuffle"])), [[cin, *size(nd, 8)]]


def b_basicunet(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 2), features=(4, 4, 8, 8, 16, 4), act=p.pick(ACTS), norm=p.pick(NORMS[:3]),
                bias=p.bool(), dropout=0.0, upsample=p.pick(["deconv", "pixelshuffle", "nontrainable"])), [[cin, *size(nd, 32)]]


def b_spade_autoencoder(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, label_nc=2, in_channels=cin, out_channels=cin, num_res_blocks=1, channels=(8, 8), attention_levels=(False, False),
                latent_channels=2, norm_num_groups=4, with_encoder_nonlocal_attn=p.bool(), with_decoder_nonlocal_attn=p.bool(),
                spade_intermediate_channels=8), [[cin, *size(nd, 8)], [2, *size(nd, 8)]]


def b_hovernet(p, nd):  # FAST mode takes 256 x 256 images only; a forward pass takes seconds
    return dict(mode="fast", in_channels=p.int(1, 3), np_out_channels=2, out_classes=p.pick([0, 3]), decoder_padding=p.bool(),
                dropout_prob=0.0, act=p.pick(["relu", ("leakyrelu", {"negative_slope": 0.1})]), norm=p.pick(["batch", "instance"])), [["cin", 256, 256]]


def b_dints(p, nd):
    cin = p.int(1, 2)
    down = p.bool()
    act = p.pick(["RELU", ("leakyrelu", {"negative_slope": 0.1})])
    norm = p.pick([("INSTANCE", {"affine": True}), "BATCH"])
    space = dict(channel_mul=p.pick([0.25, 0.5]), num_blocks=p.int(1, 3), num_depths=p.int(2, 4), spatial_dims=nd, use_downsample=down,
                 act_name=act, norm_name=norm)
    return dict(dints_space=space, in_channels=cin, num_classes=p.int(1, 3), act_name=act, norm_name=norm, spatial_dims=nd,
                use_downsample=down), [[cin, *size(nd, 32)]]


def b_spade_net(p, nd):
    cin = p.int(1, 2)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 2), label_nc=2, input_shape=size(nd, 16), channels=[4, 8],
                z_dim=p.pick([4, 8]), is_vae=p.bool(), spade_intermediate_channels=4, norm=p.pick(["INSTANCE", "BATCH"]),
                kernel_size=p.pick([3, 5]), upsampling_mode=p.pick(["nearest", "bilinear" if nd == 2 else "trilinear"])), [[2, *size(nd, 16)], [cin, *size(nd, 16)]]


def b_spade_diffusion(p, nd):
    cin = p.int(1, 2)
    cond = p.bool()
    classes = p.pick([None, None, 3])
    kw = dict(spatial_dims=nd, in_channels=cin, out_channels=cin, label_nc=2, num_res_blocks=p.pick([1, (1, 2)]), channels=(8, 8),
              attention_levels=(p.bool(), True), norm_num_groups=p.pick([4, 8]), resblock_updown=p.bool(), num_head_channels=p.pick([4, 8, (4, 8)]),
              with_conditioning=cond, transformer_num_layers=1, cross_attention_dim=6 if cond else None, num_class_embeds=classes,
              upcast_attention=p.bool(), spade_intermediate_channels=p.pick([4, 8]), include_fc=p.bool(), use_combined_linear=p.bool())
    shapes = [[cin, *size(nd, 8)], "timesteps", [2, *size(nd, 8)]] + ([[3, 6]] if cond else [None]) + (["classes"] if classes else [])
    return kw, shapes


def b_restormer(p, nd):
    cin = p.int(1, 3)
    return dict(spatial_dims=nd, in_channels=cin, out_channels=p.int(1, 3), dim=8, num_blocks=p.pick([(1, 1, 1, 1), (1, 2, 1, 2)]),
                heads=p.pick([(1, 1, 1, 1), (1, 2, 4, 8)]), num_refinement_blocks=p.int(1, 2), ffn_expansion_factor=p.pick([1.0, 2.66]),
                bias=p.bool(), layer_norm_use_bias=p.bool(), dual_pixel_task=False), [[cin, *size(nd, 16)]]


def b_navit(p, nd):
    cin = p.int(1, 2)
    heads = p.pick([1, 2, 4])
    return dict(image_size=16, patch_size=p.pick([4, 8]), num_classes=p.int(1, 3), hidden_size=16, mlp_dim=p.pick([16, 32]), num_layers=p.int(1, 2),
                num_heads=heads, in_channels=cin, dim_head=p.pick([None, 4]), dropout_rate=0.0, emb_dropout_rate=0.0, spatial_dims=nd,
                qkv_bias=p.bool()), [[cin, *size(nd, 16)]]


def b_daf3d(p, nd):
    cin = p.int(1, 2)
    return dict(in_channels=cin, out_channels=p.int(1, 2)), [[cin, 16, 16, 16]]


def b_vista3d(p, nd):
    classes = p.pick([[1], [1, 3], [5, 140]])  # 140 is past the 132 supported classes: zero-shot
    return dict(encoder_embed_dim=p.pick([8, 16]), in_channels=1, class_vector=classes), [[1, 32, 32, 32]]


BUILDERS = {
    "UNet": b_unet, "AutoEncoder": b_autoencoder, "VarAutoEncoder": b_varautoencoder, "Classifier": b_classifier,
    "Discriminator": b_discriminator, "Critic": b_discriminator, "Regressor": b_regressor, "Generator": b_generator,
    "FullyConnectedNet": b_fcn, "VarFullyConnectedNet": b_varfcn, "DenseNet": b_densenet, "EfficientNetBN": b_efficientnet,
    "EfficientNetBNFeatures": b_efficientnet, "ResNet": b_resnet, "SENet": b_senet, "HighResNet": b_highresnet, "VNet": b_vnet,
    "RegUNet": b_regunet, "LocalNet": b_localnet, "GlobalNet": b_globalnet, "SegResNetVAE": b_segresnetvae, "SegResNetDS": b_segresnetds,
    "SegResNetDS2": b_segresnetds, "BasicUNetPlusPlus": b_unetpp, "UNETR": b_unetr, "SwinUNETR": b_swinunetr, "ViT": b_vit,
    "ViTAutoEnc": b_vitautoenc, "MaskedAutoEncoderViT": b_mae, "MedNeXt": b_mednext, "Quicknat": b_quicknat, "VQVAE": b_vqvae,
    "AutoencoderKL": b_autoencoderkl, "DiffusionModelUNet": b_diffusion, "ControlNet": b_controlnet,
    "DecoderOnlyTransformer": b_decoder_transformer, "PatchDiscriminator": b_patchdisc, "MultiScalePatchDiscriminator": b_multiscale_disc,
    "FlexibleUNet": b_flexunet, "ConvNeXt": b_convnext, "VoxelMorphUNet": b_voxelmorph, "AHNet": b_ahnet, "AttentionUnet": b_attention_unet,
    "TorchVisionFCModel": b_torchvision, "MILModel": b_milmodel, "DynUNet": b_dynunet, "SegResNet": b_segresnet, "BasicUNet": b_basicunet,
    "SPADEAutoencoderKL": b_spade_autoencoder,
}
NAMES = list(BUILDERS)
# Added later. The first draw picks the network from one byte: values below 240 still pick
# NAMES[byte % len(NAMES)] as before, so saved inputs (open issues, the corpus) replay unchanged,
# and the 16 values from 240 pick these.
LATER = {"HoVerNet": b_hovernet, "DiNTS": b_dints, "SPADENet": b_spade_net, "SPADEDiffusionModelUNet": b_spade_diffusion,
         "Restormer": b_restormer, "NaViT": b_navit, "DAF3D": b_daf3d, "VISTA3D": b_vista3d}
BUILDERS.update(LATER)
LATER_NAMES = list(LATER)
ONLY_3D = {"DAF3D", "VISTA3D"}
ONLY_2D = {"Quicknat", "TorchVisionFCModel", "MILModel", "AHNet", "FlexibleUNet", "VNet"}  # the others also take 3-D input
RANDOM_IN_EVAL = {"VarAutoEncoder", "VarFullyConnectedNet", "SegResNetVAE", "MaskedAutoEncoderViT", "SPADEAutoencoderKL", "AutoencoderKL",
                  "SPADENet"}  # sample noise in forward
NO_BATCH_AXIS = {"VISTA3D"}  # the first output axis is the prompted class, not the sample


def pick_network(p):
    b = p.int(0, 255)
    return NAMES[b % len(NAMES)] if b < 240 else LATER_NAMES[(b - 240) % len(LATER_NAMES)]


def construct(name, kw):
    """Build the network; also return the call that builds it, for the issue's reproduction code."""
    kw = dict(kw)
    if name == "DiNTS":
        space = kw.pop("dints_space")
        text = f"nets.DiNTS(dints_space=nets.TopologyInstance({_args(space)}), {_args(kw)})"
        return (lambda: nets.DiNTS(dints_space=nets.TopologyInstance(**space), **kw)), text
    if name == "VISTA3D":
        kw.pop("class_vector")
        return (lambda: vista3d132(**kw)), f"vista3d132({_args(kw)})"
    if name == "Restormer":
        return (lambda: Restormer(**kw)), f"Restormer({_args(kw)})"
    return (lambda: getattr(nets, name)(**kw)), f"nets.{name}({_args(kw)})"


def _args(kw):
    return ", ".join(f"{k}={v!r}" for k, v in kw.items())


def make_inputs(shapes, batch, seed, kw):
    rng = np.random.default_rng(seed)
    out = []
    for s in shapes:
        if s is None:
            out.append(None)
        elif s == "timesteps":
            out.append(torch.from_numpy(rng.integers(0, 1000, size=[batch])).long())
        elif s == "classes":
            out.append(torch.from_numpy(rng.integers(0, 3, size=[batch])).long())
        elif isinstance(s, tuple):
            out.append(torch.from_numpy(rng.integers(0, s[1], size=[batch, s[2]])).long())
        else:
            s = [kw.get("in_channels", 1) if d == "cin" else d for d in s]
            out.append(torch.from_numpy(rng.normal(size=[batch, *s]).astype(np.float32)))
    return out


def call(net, name, inputs):
    if name == "DiffusionModelUNet":
        x, t, ctx, *cls = inputs
        return net(x, timesteps=t, context=ctx, class_labels=cls[0] if cls else None)
    if name == "ControlNet":
        x, t, cond = inputs
        return net(x, timesteps=t, controlnet_cond=cond)
    if name == "SPADEDiffusionModelUNet":
        x, t, seg, ctx, *cls = inputs
        return net(x, timesteps=t, seg=seg, context=ctx, class_labels=cls[0] if cls else None)
    if name == "NaViT":  # one image per packed sequence
        return net([[img] for img in inputs[0]])
    if name == "VISTA3D":
        return net(inputs[0], class_vector=torch.tensor([[c] for c in net.biofuzz_classes]))
    return net(*inputs)


def tensors(out):
    """Every tensor in a network's output (tensor, tuple, list or dict, nested), in order."""
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, dict):
        out = list(out.values())
    if isinstance(out, (list, tuple)):
        return [t for item in out for t in tensors(item)]
    return []


def float32_rounding(net, name, inputs, pos, scale) -> bool:
    """True if the network is batch invariant in float64, so a float32 difference is only rounding.

    Deep networks amplify float32 rounding, and the rounding depends on the batch size, the
    thread count and the CPU. Without this check the same input fails on one runner and passes
    on another, so its issue keeps closing and reopening.
    """
    try:
        wide = copy.deepcopy(net).double()
        wide.biofuzz_classes = getattr(net, "biofuzz_classes", None)
        cast = [t.double() if t is not None and t.is_floating_point() else t for t in inputs]
        whole = tensors(call(wide, name, cast))
        one = tensors(call(wide, name, [None if t is None else t[pos:pos + 1] for t in cast]))
    except Exception:  # some layers have no float64 kernel: keep the float32 verdict
        return False
    return len(whole) == len(one) and all(
        float((w[pos:pos + 1].double() - o.double()).abs().max()) <= 1e-7 * max(1.0, scale)
        for w, o in zip(whole, one) if w.is_floating_point() and o.shape[:1] == (1,) and w.shape[1:] == o.shape[1:])


_cache: dict = {}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    name = pick_network(p)
    nd = 2 if name in ONLY_2D else p.pick([2, 3])
    nd = 3 if name in ONLY_3D else nd
    harness.feature("net", name, nd)
    kw, shapes = BUILDERS[name](p, nd)
    batch = p.int(2, 3)
    if name == "HoVerNet":  # seconds per image: keep the input within the time limit
        batch = 2
    pos = p.int(0, batch - 1)
    seed = p.int(0, 1000)
    data_seed = p.int(0, 2**31 - 1)
    cells = sum(int(np.prod([d for d in s if isinstance(d, int)])) for s in shapes if isinstance(s, list))
    if cells > 70000:
        return
    build, call_text = construct(name, kw)
    harness.note("network", call_text)
    harness.note("input", f"batch {batch}, shapes {shapes}, standard normal (seed {data_seed}); sample {pos} also run alone")
    if name == "VISTA3D":
        harness.note("prompt", f"class_vector {[[c] for c in kw['class_vector']]}")
    harness.code(f"torch.manual_seed({seed})", f"net = {call_text}.eval()", f"# inputs: batch {batch} of shapes {shapes}, np.random.default_rng({data_seed}).normal",
                 imports=["import numpy as np", "import torch", "from monai.networks import nets"]
                 + (["from monai.networks.nets.restormer import Restormer"] if name == "Restormer" else [])
                 + (["from monai.networks.nets.vista3d import vista3d132"] if name == "VISTA3D" else []))
    key = (name, repr(sorted(kw.items(), key=lambda kv: kv[0])), seed)
    with harness.rejects(strict=True) as built:  # a combination of settings the constructor or PyTorch refuses
        if key not in _cache:
            if len(_cache) > 24:
                _cache.clear()
            torch.manual_seed(seed)
            net = build()
            net.biofuzz_classes = kw.get("class_vector")
            with torch.no_grad():
                for m in net.modules():
                    if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                        m.running_mean.uniform_(-0.5, 0.5)
                        m.running_var.uniform_(0.5, 2.0)
            _cache[key] = net.eval()
        net = _cache[key]
        inputs = make_inputs(shapes, batch, data_seed, kw)
        with torch.no_grad():
            out = tensors(call(net, name, inputs))
    if not built.ok or not out:
        return
    harness.feature("built", name, nd)
    with torch.no_grad():
        for t in out:
            harness.check(bool(torch.isfinite(t.float()).all()), f"{name} returns NaN or inf for a finite input", check="finite output", got=t)
        if name in RANDOM_IN_EVAL:
            return
        again = tensors(call(net, name, inputs))
        harness.check(len(again) == len(out) and all(torch.equal(a, b) for a, b in zip(out, again)),
                      f"{name} in eval mode gives different outputs for two identical forward passes", check="determinism",
                      expected=out[0], got=again[0], why="Inference should be reproducible.")
        if name == "NaViT":
            # Patch n' Pack: images packed into one sequence are kept apart by the attention mask,
            # so packing must not change any image's prediction.
            packed = net([list(inputs[0])])
            harness.check(torch.allclose(packed.float(), out[0].float(), atol=1e-4, rtol=1e-3),
                          "NaViT predicts differently for images packed into one sequence than for the same images apart",
                          check="packing invariance", expected=out[0], got=packed,
                          why="Packing is an efficiency device; the attention mask must keep each image's prediction independent of its neighbours.")
        if name not in ("MILModel", *NO_BATCH_AXIS):
            with harness.rejects(strict=True) as alone:  # instance normalization refuses a single sample with one voxel
                solo = tensors(call(net, name, [None if t is None else t[pos:pos + 1] for t in inputs]))
            for whole, one in zip(out, solo if alone.ok else []):
                if whole.shape[:1] != (batch,) or one.shape[:1] != (1,) or whole.shape[1:] != one.shape[1:]:
                    continue
                err = float((whole[pos:pos + 1].float() - one.float()).abs().max())
                scale = float(whole.float().abs().max()) + 1e-6
                if err > 1e-3 * max(1.0, scale) and float32_rounding(net, name, inputs, pos, scale):
                    continue
                harness.check(err <= 1e-3 * max(1.0, scale), f"{name} in eval mode predicts differently for a sample inside a batch than alone",
                              check="batch invariance (eval)", expected=one, got=whole[pos:pos + 1],
                              why="In eval mode each sample's prediction must not depend on the other samples in the batch.")
        torch.manual_seed(seed + 1)
        fresh = build()
        fresh.biofuzz_classes = kw.get("class_vector")
        fresh.load_state_dict(net.state_dict())
        fresh.eval()
        rel = tensors(call(fresh, name, inputs))
        harness.check(len(rel) == len(out) and all(torch.allclose(a.float(), b.float(), atol=1e-5, rtol=1e-4) for a, b in zip(out, rel)),
                      f"{name} predicts differently after a state_dict round trip", check="state_dict round trip", expected=out[0], got=rel[0],
                      why="A saved checkpoint must reproduce the model that was validated.")


def seeds():
    """One seed per architecture and dimension, so every network is built from the first second."""
    # integers are drawn from the end of the input: the last byte picks the network, the one before it the dimension
    picks = list(range(len(NAMES))) + [240 + i for i in range(len(LATER_NAMES))]
    return [bytes(40) + bytes([d, i]) for i in picks for d in (0, 1)] + \
           [bytes([(7 * i + 3 * j) % 256 for j in range(48)]) + bytes([d, i]) for i in picks for d in (0, 1)]


if __name__ == "__main__":
    harness.run(test_one_input, seeds=seeds)
