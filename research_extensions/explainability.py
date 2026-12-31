"""Transparent model-agnostic explanation utilities for the synthetic demo."""
from __future__ import annotations

from sklearn.inspection import permutation_importance


def permutation_importance_report(
    model,
    X_test,
    y_test,
    feature_names,
    n_repeats: int = 10,
    seed: int = 7,
):
    """Return global permutation importance ranked by ROC-AUC decrease.

    This measures predictive reliance in the supplied test set; it is not a
    causal explanation and can be misleading when predictors are correlated.
    """
    if len(feature_names) != X_test.shape[1]:
        raise ValueError("feature_names length must match the number of columns")
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=-1,
    )
    rows = [
        {
            "feature": name,
            "importance_mean": float(mean),
            "importance_std": float(std),
        }
        for name, mean, std in zip(
            feature_names, result.importances_mean, result.importances_std
        )
    ]
    return sorted(rows, key=lambda row: row["importance_mean"], reverse=True)
