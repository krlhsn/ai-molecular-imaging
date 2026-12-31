"""Run the synthetic radiomics, multimodal, explainability and FedAvg demos."""
from __future__ import annotations

import json
import numpy as np

from molimage import phantom
from research_extensions.explainability import permutation_importance_report
from research_extensions.federated import run_federated_demo
from research_extensions.multimodal import train_synthetic_multimodal_model
from research_extensions.radiomics import extract_2d_radiomics


def main():
    clean, mask = phantom(np.random.default_rng(7))
    radiomics = extract_2d_radiomics(clean, mask)

    experiment = train_synthetic_multimodal_model(n=600, seed=7)
    explanations = permutation_importance_report(
        experiment["model"],
        experiment["X_test"],
        experiment["y_test"],
        experiment["feature_names"],
        n_repeats=8,
        seed=7,
    )
    federated = run_federated_demo(seed=7)

    print(json.dumps({
        "radiomics_features": radiomics,
        "synthetic_multimodal_metrics": experiment["metrics"],
        "permutation_importance": explanations,
        "federated_learning": federated,
        "warning": (
            "All records and images are synthetic. These results are not "
            "clinical performance evidence or a privacy guarantee."
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
