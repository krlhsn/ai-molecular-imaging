"""Toy horizontal federated-learning simulation using FedAvg logistic regression.

Only model parameters are exchanged in this local simulation. It does not
provide differential privacy, secure aggregation or a real privacy guarantee.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score


def _sigmoid(values):
    values = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-values))


def _local_train(theta, X, y, learning_rate, steps, l2):
    weights = theta[:-1].copy()
    bias = float(theta[-1])
    n = len(y)
    for _ in range(steps):
        probability = _sigmoid(X @ weights + bias)
        error = probability - y
        grad_w = (X.T @ error) / n + l2 * weights
        grad_b = float(np.mean(error))
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b
    return np.concatenate([weights, [bias]])


def _metrics(theta, X, y):
    p = _sigmoid(X @ theta[:-1] + theta[-1])
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
    }


def run_federated_demo(
    n_sites: int = 3,
    samples_per_site: int = 180,
    rounds: int = 25,
    local_steps: int = 5,
    seed: int = 7,
):
    """Train on simulated sites and aggregate parameters with sample weighting."""
    if n_sites < 2:
        raise ValueError("n_sites must be at least 2")
    if samples_per_site < 30:
        raise ValueError("samples_per_site must be at least 30")
    if rounds < 1 or local_steps < 1:
        raise ValueError("rounds and local_steps must be positive")

    rng = np.random.default_rng(seed)
    true_weights = np.array([0.9, -0.75, 0.55, -0.35], dtype=float)
    clients = []
    for site in range(n_sites):
        X = rng.normal(size=(samples_per_site, len(true_weights)))
        # Introduce modest site-to-site feature-distribution differences.
        X[:, 0] += (site - (n_sites - 1) / 2) * 0.30
        p = _sigmoid(X @ true_weights + 0.12 * (site - (n_sites - 1) / 2))
        y = rng.binomial(1, p).astype(float)
        split = int(samples_per_site * 0.75)
        clients.append((X[:split], y[:split], X[split:], y[split:]))

    theta = np.zeros(len(true_weights) + 1, dtype=float)
    for _ in range(rounds):
        local_parameters = []
        local_sizes = []
        for X_train, y_train, _, _ in clients:
            updated = _local_train(
                theta, X_train, y_train,
                learning_rate=0.12, steps=local_steps, l2=0.01
            )
            local_parameters.append(updated)
            local_sizes.append(len(y_train))
        theta = np.average(local_parameters, axis=0, weights=local_sizes)

    X_test = np.vstack([client[2] for client in clients])
    y_test = np.concatenate([client[3] for client in clients])
    federated_metrics = _metrics(theta, X_test, y_test)

    # Centralised comparator is included only as a simulated reference.
    X_train = np.vstack([client[0] for client in clients])
    y_train = np.concatenate([client[1] for client in clients])
    central_theta = np.zeros_like(theta)
    central_theta = _local_train(
        central_theta, X_train, y_train,
        learning_rate=0.12, steps=rounds * local_steps, l2=0.01
    )
    central_metrics = _metrics(central_theta, X_test, y_test)

    return {
        "federated": federated_metrics,
        "centralised_reference": central_metrics,
        "n_sites": int(n_sites),
        "samples_per_site": int(samples_per_site),
        "rounds": int(rounds),
        "scope": "synthetic simulation; no secure aggregation or differential privacy",
    }
