"""
Siamese DINOv3 (ViT-L/16, SAT-493M) change-detection backbone.

Assembled from the repo's generic components:

    encoders/dino_v3.vit_large              shared ViT-L/16 (both dates in one pass)
      └─ get_intermediate_layers             4 blocks -> 4 maps at stride 16
    necks/multilevel_neck.MultiLevelNeck     -> strides 4, 8, 16, 32
    segformer_cd.BiTemporalFusion            pre/post fusion per scale
    decoders/upernet.UperNetDecoder          FPN + PPM -> stride 4
    heads/fcn_head.FCNHead                   final logits
    heads/segmentation_head.SegmentationHead auxiliary logits (deep supervision)

Output contract (same as the other sub-models): ``[p_c4, p_c3, p_c2, p_c1,
final]``, each ``[B, output_nc, H, W]`` — compatible with deep supervision and DFA.

Pretrained weights: Meta's ``dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth``
(license-gated, https://github.com/facebookresearch/dinov3). Put it in
``$TORCH_HOME/hub/checkpoints/`` or pass ``weights_path``. These weights were
learned on optical RGB (Maxar): the RGB patch embedding is expanded to the SAR
bands with :func:`geo_deep_learning.models.utils.patch_first_conv` and kept
trainable by default (``train_patch_embed``) to bridge the SAR/optical gap.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from geo_deep_learning.models.change_detection.sub_models.segformer_cd import (
    BiTemporalFusion,
)
from geo_deep_learning.models.decoders.upernet import UperNetDecoder
from geo_deep_learning.models.encoders.dino_v3 import vit_large
from geo_deep_learning.models.heads.fcn_head import FCNHead
from geo_deep_learning.models.heads.segmentation_head import SegmentationHead
from geo_deep_learning.models.necks.multilevel_neck import MultiLevelNeck
from geo_deep_learning.models.utils import patch_first_conv

logger = logging.getLogger(__name__)

DINOV3_SAT_WEIGHTS = "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
RGB_CHANNELS = 3
# Stride-16 ViT maps -> strides 4, 8, 16, 32 (c1..c4).
NECK_SCALES = (4.0, 2.0, 1.0, 0.5)


def _default_weights_path() -> Path:
    return Path(torch.hub.get_dir()) / "checkpoints" / DINOV3_SAT_WEIGHTS


class DINOv3ChangeDetection(nn.Module):
    """
    Siamese DINOv3 ViT-L/16 + MultiLevelNeck + UperNet for change detection.

    Args:
        input_nc: Input channels per date (after the optional signed-difference
            concat done by ``ChangeDetectionModel``).
        output_nc: Number of output classes.
        pretrained: Load the SAT-493M weights. Raises if the file is missing
            (a frozen, randomly initialised ViT would be useless).
        weights_path: Explicit path to the DINOv3 ``.pth``. Defaults to
            ``$TORCH_HOME/hub/checkpoints/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth``.
        freeze_encoder: Freeze the ViT blocks (recommended: 300M parameters).
            The frozen ViT is also kept in ``eval`` mode (disables DINOv3's RoPE
            coordinate jitter).
        train_patch_embed: Keep the (SAR-adapted) patch embedding trainable even
            when ``freeze_encoder`` is True.
        layer_indices: The 4 ViT blocks (0-based) feeding the neck.
        neck_channels: Channels of the neck / fusion outputs.
        embed_dim: UperNet channels (registry default ``256``).
        fusion: ``BiTemporalFusion`` mode (``concat_diff`` | ``concat`` |
            ``diff`` | ``signed_diff``).
        decoder_dropout: Dropout before the final classifier.
        drop_path_rate: Stochastic depth inside the ViT (only if not frozen).
        decoder_softmax: Apply softmax to every output (keep False: the task's
            losses expect logits).

    """

    def __init__(  # noqa: PLR0913
        self,
        input_nc: int = 3,
        output_nc: int = 2,
        pretrained: bool = True,
        weights_path: str | None = None,
        freeze_encoder: bool = True,
        train_patch_embed: bool = True,
        layer_indices: tuple[int, ...] | list[int] = (5, 11, 17, 23),
        neck_channels: int = 256,
        embed_dim: int = 256,
        fusion: str = "concat_diff",
        decoder_dropout: float = 0.1,
        drop_path_rate: float = 0.0,
        decoder_softmax: bool = False,
        **kwargs: Any,  # noqa: ARG002 — accept extra kwargs for compatibility
    ) -> None:
        super().__init__()
        self.backbone = vit_large(pretrained=False, drop_path_rate=drop_path_rate)
        if pretrained:
            self._load_weights(
                Path(weights_path) if weights_path else _default_weights_path()
            )
        if input_nc != RGB_CHANNELS:
            patch_first_conv(
                model=self.backbone.patch_embed,
                new_in_channels=input_nc,
                pretrained=pretrained,
            )
            self.backbone.patch_embed.in_chans = input_nc

        n_blocks = self.backbone.n_blocks
        self.layer_indices = list(layer_indices)
        if len(self.layer_indices) != len(NECK_SCALES) or not all(
            0 <= i < n_blocks for i in self.layer_indices
        ):
            msg = f"layer_indices must be {len(NECK_SCALES)} block indices in [0, {n_blocks}), got {layer_indices}"
            raise ValueError(msg)

        # Only used by DINOv3 pre-training (local crops); never in this forward.
        self.backbone.local_cls_norm.requires_grad_(False)
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            self.backbone.requires_grad_(False)
            if train_patch_embed:
                self.backbone.patch_embed.requires_grad_(True)

        vit_dim = self.backbone.embed_dim
        self.neck = MultiLevelNeck(
            in_channels=[vit_dim] * len(NECK_SCALES),
            out_channels=[neck_channels] * len(NECK_SCALES),
            scales=list(NECK_SCALES),
            norm_cfg={"type": "BN"},
            act_cfg={"type": "ReLU"},
        )
        self.neck.init_weights()
        fused_channels = neck_channels
        self.fusions = nn.ModuleList(
            [BiTemporalFusion(fused_channels, mode=fusion) for _ in NECK_SCALES],
        )
        self.decoder = UperNetDecoder(
            embed_dim=[fused_channels] * len(NECK_SCALES),
            channels=embed_dim,
            align_corners=False,
        )
        self.head = FCNHead(
            in_channels=embed_dim,
            channels=embed_dim,
            num_convs=1,
            num_classes=output_nc,
            dropout_ratio=decoder_dropout,
        )
        # One per fused scale, ordered c4 -> c1 like the ChangeFormer heads.
        self.aux_heads = nn.ModuleList(
            [SegmentationHead(fused_channels, output_nc) for _ in NECK_SCALES],
        )
        self.apply_softmax = decoder_softmax

        logger.info(
            "DINOv3ChangeDetection: input_nc=%d, output_nc=%d, pretrained=%s, freeze_encoder=%s, "
            "train_patch_embed=%s, layers=%s, fusion=%s",
            input_nc,
            output_nc,
            pretrained,
            freeze_encoder,
            train_patch_embed,
            self.layer_indices,
            fusion,
        )

    def _load_weights(self, path: Path) -> None:
        if not path.is_file():
            msg = (
                f"DINOv3 weights not found: {path}. Download {DINOV3_SAT_WEIGHTS} "
                "(https://github.com/facebookresearch/dinov3) into $TORCH_HOME/hub/checkpoints/, "
                "set backbone_kwargs.weights_path, or use pretrained: false."
            )
            raise FileNotFoundError(msg)
        self.backbone.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        logger.info("Loaded DINOv3 weights from %s", path)

    def train(self, mode: bool = True) -> DINOv3ChangeDetection:  # noqa: FBT001, FBT002
        """Keep a frozen ViT in eval mode (no RoPE jitter) while the rest trains."""
        super().train(mode)
        if self.freeze_encoder:
            self.backbone.eval()
        return self

    def _encode(self, x: Tensor) -> list[Tensor]:
        needs_grad = torch.is_grad_enabled() and any(
            p.requires_grad for p in self.backbone.parameters()
        )
        with torch.set_grad_enabled(needs_grad):
            feats = self.backbone.get_intermediate_layers(
                x, n=self.layer_indices, reshape=True, norm=True
            )
        return list(self.neck(list(feats)))

    def forward(self, x1: Tensor, x2: Tensor) -> list[Tensor]:
        """Return ``[p_c4, p_c3, p_c2, p_c1, final]``, each ``[B, output_nc, H, W]``."""
        batch, _, height, width = x1.shape
        patch = self.backbone.patch_size
        pad_h, pad_w = (-height) % patch, (-width) % patch
        x = torch.cat((x1, x2), dim=0)
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        feats = self._encode(x)
        fused = [
            fuse(f[:batch], f[batch:])
            for fuse, f in zip(self.fusions, feats, strict=True)
        ]
        padded_size = x.shape[2:]
        aux = [head(f) for head, f in zip(self.aux_heads, reversed(fused), strict=True)]
        final = self.head(self.decoder(fused))
        outputs = [
            F.interpolate(o, size=padded_size, mode="bilinear", align_corners=False)[
                ..., :height, :width
            ]
            for o in [*aux, final]
        ]
        if self.apply_softmax:
            outputs = [torch.softmax(o, dim=1) for o in outputs]
        return outputs
