import pytest

torch = pytest.importorskip("torch")

from research_extensions.deep_learning import (
    PatchTransformerSegmenter,
    UNetSegmenter,
    train_synthetic_segmenter,
)


@pytest.mark.parametrize("model_class", [UNetSegmenter, PatchTransformerSegmenter])
def test_segmentation_models_preserve_image_shape(model_class):
    model = model_class()
    images = torch.randn(2, 1, 96, 96)
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == (2, 1, 96, 96)


def test_unet_training_loop_runs_on_a_small_synthetic_split():
    result = train_synthetic_segmenter(
        model_name="unet",
        n_train=20,
        n_test=10,
        epochs=1,
        batch_size=10,
        seed=11,
        device="cpu",
    )
    assert 0.0 <= result["metrics"]["internal_test_dice"] <= 1.0
