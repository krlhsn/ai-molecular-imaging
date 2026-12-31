import numpy as np

from molimage import phantom
from research_extensions.explainability import permutation_importance_report
from research_extensions.federated import run_federated_demo
from research_extensions.multimodal import train_synthetic_multimodal_model
from research_extensions.radiomics import extract_2d_radiomics


def test_radiomics_features_are_finite_and_named():
    image, mask = phantom(np.random.default_rng(4))
    features = extract_2d_radiomics(image, mask)
    assert "firstorder_mean" in features
    assert "shape_area_pixels" in features
    assert "glcm_contrast" in features
    assert all(np.isfinite(value) for value in features.values())


def test_radiomics_rejects_empty_mask():
    image = np.ones((8, 8), dtype=float)
    mask = np.zeros((8, 8), dtype=bool)
    try:
        extract_2d_radiomics(image, mask)
    except ValueError as exc:
        assert "foreground" in str(exc)
    else:
        raise AssertionError("empty masks must be rejected")


def test_multimodal_model_and_explanation_run_on_synthetic_data():
    experiment = train_synthetic_multimodal_model(n=160, seed=3)
    assert 0.0 <= experiment["metrics"]["synthetic_internal_test_roc_auc"] <= 1.0
    report = permutation_importance_report(
        experiment["model"],
        experiment["X_test"],
        experiment["y_test"],
        experiment["feature_names"],
        n_repeats=2,
        seed=3,
    )
    assert len(report) == len(experiment["feature_names"])
    assert all("importance_mean" in item for item in report)


def test_federated_demo_returns_bounded_metrics():
    result = run_federated_demo(
        n_sites=3, samples_per_site=60, rounds=5, local_steps=2, seed=3
    )
    assert result["n_sites"] == 3
    assert 0.0 <= result["federated"]["roc_auc"] <= 1.0
    assert "no secure aggregation" in result["scope"]
