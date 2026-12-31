"""Synthetic PET-like demo: low-dose noise -> denoise -> segment lesions -> quantify.
Research/education only. Not for clinical use.
"""
import argparse
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier

SIZE = 96


def phantom(rng):
    """Return (clean activity image, lesion mask)."""
    y, x = np.mgrid[:SIZE, :SIZE]
    body = ((x - 48) / 40) ** 2 + ((y - 48) / 32) ** 2 <= 1
    img = body * 1.0
    img[((x - 34) / 12) ** 2 + ((y - 52) / 10) ** 2 <= 1] = 2.2  # normal high-uptake organ
    mask = np.zeros_like(body)
    for _ in range(rng.integers(1, 4)):
        cx, cy, r = rng.integers(28, 68), rng.integers(30, 66), rng.integers(3, 7)
        lesion = (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2
        img[lesion] = rng.uniform(2.5, 5.0)
        mask |= lesion
    return ndi.gaussian_filter(img, 1.0), mask


def acquire(clean, dose, rng):
    """Poisson counting noise; lower dose means fewer counts."""
    counts = 20 * dose
    return rng.poisson(clean * counts) / counts


def denoise(img):
    """Apply Gaussian smoothing to a noisy synthetic image."""
    return ndi.gaussian_filter(img, 1.2)


def features(img):
    """Build six local intensity/filter feature maps for pixel classification."""
    maps = [img] + [ndi.gaussian_filter(img, s) for s in (1, 2, 4)]
    maps += [ndi.median_filter(img, 5), ndi.gaussian_gradient_magnitude(img, 1)]
    return np.stack(maps, axis=-1).reshape(-1, len(maps))


def dice(a, b):
    """Compute Dice overlap for two boolean masks."""
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else 2 * (a & b).sum() / total


def train(dose, n=40, seed=0):
    """Train a dose-specific random forest on procedurally generated phantoms."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        clean, mask = phantom(rng)
        X.append(features(acquire(clean, dose, rng)))
        y.append(mask.ravel())
    model = RandomForestClassifier(n_estimators=40, max_depth=12, random_state=seed, n_jobs=-1)
    return model.fit(np.concatenate(X), np.concatenate(y))


def evaluate(model, dose, n=20, seed=1000):
    """Compare threshold and forest masks on independently generated test phantoms."""
    rng = np.random.default_rng(seed)
    base, ml, err = [], [], []
    for _ in range(n):
        clean, mask = phantom(rng)
        noisy = acquire(clean, dose, rng)
        smooth = denoise(noisy)
        thr = smooth > 0.41 * smooth.max()  # illustrative 41%-of-maximum threshold
        pred = model.predict(features(noisy)).reshape(mask.shape)
        base.append(dice(thr, mask))
        ml.append(dice(pred, mask))
        if pred.any():
            err.append(abs(noisy[pred].mean() - clean[mask].mean()) / clean[mask].mean())
    return float(np.mean(base)), float(np.mean(ml)), float(np.mean(err))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--doses", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.1])
    args = p.parse_args()
    if any(d <= 0 for d in args.doses):
        p.error("all dose levels must be greater than zero")
    print("dose  threshold_dice  forest_dice  uptake_error")
    for d in args.doses:
        b, m, e = evaluate(train(d), d)
        print(f"{d:<5} {b:<15.3f} {m:<12.3f} {e:.1%}")


if __name__ == "__main__":
    main()
