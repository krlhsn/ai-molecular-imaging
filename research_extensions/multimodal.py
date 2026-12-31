"""Synthetic imaging + clinical + molecular-feature integration demonstration."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_NAMES = (
    "imaging_lesion_mean_uptake",
    "imaging_lesion_uptake_std",
    "imaging_lesion_area",
    "imaging_texture_contrast",
    "clinical_age_synthetic",
    "clinical_stage_synthetic",
    "molecular_marker_a_synthetic",
    "molecular_marker_b_synthetic",
    "molecular_marker_c_synthetic",
)


def make_synthetic_multimodal_cohort(n: int = 600, seed: int = 7):
    """Create fictional, non-patient records with a deliberately simulated outcome."""
    if n < 40:
        raise ValueError("n must be at least 40 for a useful train/test split")
    rng = np.random.default_rng(seed)

    imaging = np.column_stack([
        rng.normal(2.8, 0.65, n),
        np.abs(rng.normal(0.75, 0.28, n)),
        np.clip(rng.gamma(2.2, 18.0, n), 3, 160),
        np.abs(rng.normal(4.0, 1.8, n)),
    ])
    clinical = np.column_stack([
        rng.normal(56, 13, n).clip(18, 90),
        rng.integers(1, 5, n).astype(float),
    ])
    molecular = rng.normal(0, 1, (n, 3))

    z = (
        -0.35
        - 0.48 * (imaging[:, 0] - 2.8)
        - 0.22 * (imaging[:, 2] - 40) / 25
        - 0.35 * (clinical[:, 1] - 2.5)
        + 0.55 * molecular[:, 0]
        - 0.30 * molecular[:, 1]
        + 0.18 * molecular[:, 2]
    )
    probability = 1.0 / (1.0 + np.exp(-z))
    outcome = rng.binomial(1, probability, n).astype(int)
    features = np.column_stack([imaging, clinical, molecular]).astype(float)
    return features, outcome, FEATURE_NAMES


def train_synthetic_multimodal_model(
    n: int = 600,
    seed: int = 7,
    test_size: float = 0.25,
):
    """Fit and internally test a simple fused-feature logistic-regression model."""
    x, y, names = make_synthetic_multimodal_cohort(n=n, seed=seed)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
    )
    model.fit(x_train, y_train)
    probability = model.predict_proba(x_test)[:, 1]
    metrics = {
        "synthetic_internal_test_roc_auc": float(roc_auc_score(y_test, probability)),
        "synthetic_internal_test_accuracy": float(accuracy_score(y_test, probability >= 0.5)),
        "n_synthetic_records": int(n),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }
    return {
        "model": model,
        "X_test": x_test,
        "y_test": y_test,
        "feature_names": names,
        "metrics": metrics,
    }
