"""Tests for the siamese DINOv3 change-detection backbone."""

import pytest

torch = pytest.importorskip("torch")

from geo_deep_learning.models.change_detection.change_detection_model import (  # noqa: E402
    ChangeDetectionModel,
)
from geo_deep_learning.models.change_detection.sub_models.dinov3_cd import (  # noqa: E402
    DINOv3ChangeDetection,
)


@pytest.fixture(scope="module")
def frozen_model() -> DINOv3ChangeDetection:
    return DINOv3ChangeDetection(
        input_nc=10, output_nc=2, pretrained=False, neck_channels=32, embed_dim=32
    )


@pytest.mark.parametrize(
    "size", [(64, 64), (40, 56)]
)  # 40x56: not a multiple of the 16-px patch
def test_output_contract(
    frozen_model: DINOv3ChangeDetection, size: tuple[int, int]
) -> None:
    frozen_model.train()
    outputs = frozen_model(torch.randn(2, 10, *size), torch.randn(2, 10, *size))
    assert len(outputs) == 5  # [p_c4, p_c3, p_c2, p_c1, final]
    for out in outputs:
        assert out.shape == (2, 2, *size)


def test_frozen_encoder_trains_only_patch_embed(
    frozen_model: DINOv3ChangeDetection,
) -> None:
    frozen_model.train()
    assert (
        not frozen_model.backbone.training
    )  # frozen ViT stays in eval (no RoPE jitter)
    frozen_model.zero_grad()
    sum(
        o.sum()
        for o in frozen_model(torch.randn(2, 10, 32, 32), torch.randn(2, 10, 32, 32))
    ).backward()
    trainable = {n for n, p in frozen_model.named_parameters() if p.requires_grad}
    assert {n for n in trainable if n.startswith("backbone.")} == {
        "backbone.patch_embed.proj.weight",
        "backbone.patch_embed.proj.bias",
    }
    missing = [
        n
        for n, p in frozen_model.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    assert not missing


def test_missing_weights_raise(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="DINOv3 weights not found"):
        DINOv3ChangeDetection(input_nc=4, weights_path=str(tmp_path / "missing.pth"))


def test_change_detection_model_dinov3_with_extras() -> None:
    model = ChangeDetectionModel(
        change_detection_model="dinov3",
        in_channels=9,
        out_channels=2,
        use_dfa=True,
        use_signed_difference=True,
        pretrained=False,
        neck_channels=32,
        embed_dim=32,
    )
    outputs = model(torch.randn(2, 9, 32, 32), torch.randn(2, 9, 32, 32))
    assert len(outputs) == 5
    assert outputs[-1].shape == (2, 2, 32, 32)
