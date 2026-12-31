"""Small 2D radiomics feature extractor for synthetic PET-like images.

Features are illustrative first-order, shape and GLCM descriptors. This
implementation is not IBSI-compliant and must not be described as such.
"""
from __future__ import annotations

import numpy as np


def _glcm_features(image: np.ndarray, mask: np.ndarray, levels: int = 16) -> dict[str, float]:
    image = np.asarray(image, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        raise ValueError("mask must contain at least one foreground pixel")

    lo = float(np.min(image))
    hi = float(np.max(image))
    if hi <= lo:
        quantized = np.zeros(image.shape, dtype=np.int32)
    else:
        quantized = np.floor((image - lo) / (hi - lo) * (levels - 1)).astype(np.int32)
        quantized = np.clip(quantized, 0, levels - 1)

    matrices = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        if dx >= 0:
            a = quantized[max(0, -dy): image.shape[0] - max(0, dy),
                          max(0, -dx): image.shape[1] - max(0, dx)]
            b = quantized[max(0, dy): image.shape[0] - max(0, -dy),
                          max(0, dx): image.shape[1] - max(0, -dx)]
            ma = mask[max(0, -dy): image.shape[0] - max(0, dy),
                      max(0, -dx): image.shape[1] - max(0, dx)]
            mb = mask[max(0, dy): image.shape[0] - max(0, -dy),
                      max(0, dx): image.shape[1] - max(0, -dx)]
        else:
            # For the down-right/up-left diagonal, shift the first view right.
            a = quantized[max(0, -dy): image.shape[0] - max(0, dy),
                          max(0, -dx): image.shape[1] - max(0, -dx)]
            b = quantized[max(0, dy): image.shape[0] - max(0, -dy),
                          max(0, dx): image.shape[1] - max(0, dx)]
            ma = mask[max(0, -dy): image.shape[0] - max(0, dy),
                      max(0, -dx): image.shape[1] - max(0, -dx)]
            mb = mask[max(0, dy): image.shape[0] - max(0, -dy),
                      max(0, dx): image.shape[1] - max(0, dx)]
        valid = ma & mb
        if not np.any(valid):
            continue
        pairs = a[valid] * levels + b[valid]
        matrix = np.bincount(pairs, minlength=levels * levels).reshape(levels, levels).astype(float)
        matrix += matrix.T
        total = matrix.sum()
        if total:
            matrices.append(matrix / total)

    if not matrices:
        return {
            "glcm_contrast": 0.0,
            "glcm_homogeneity": 0.0,
            "glcm_energy": 0.0,
            "glcm_correlation": 0.0,
        }

    p = np.mean(matrices, axis=0)
    i, j = np.indices(p.shape)
    diff = i - j
    contrast = float(np.sum(p * diff**2))
    homogeneity = float(np.sum(p / (1.0 + diff**2)))
    energy = float(np.sum(p**2))
    px = p.sum(axis=1)
    py = p.sum(axis=0)
    mean_x = float(np.sum(np.arange(levels) * px))
    mean_y = float(np.sum(np.arange(levels) * py))
    std_x = float(np.sqrt(np.sum((np.arange(levels) - mean_x) ** 2 * px)))
    std_y = float(np.sqrt(np.sum((np.arange(levels) - mean_y) ** 2 * py)))
    if std_x == 0.0 or std_y == 0.0:
        correlation = 1.0
    else:
        correlation = float(np.sum(p * (i - mean_x) * (j - mean_y)) / (std_x * std_y))
    return {
        "glcm_contrast": contrast,
        "glcm_homogeneity": homogeneity,
        "glcm_energy": energy,
        "glcm_correlation": correlation,
    }


def extract_2d_radiomics(image: np.ndarray, mask: np.ndarray, levels: int = 16) -> dict[str, float]:
    """Extract demonstrative first-order, 2D shape and texture features.

    The caller is responsible for image/mask registration, intensity
    preprocessing and choosing a defensible discretisation strategy.
    """
    image = np.asarray(image, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if image.ndim != 2 or mask.ndim != 2 or image.shape != mask.shape:
        raise ValueError("image and mask must be 2D arrays with identical shapes")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must contain only finite values")
    if not np.any(mask):
        raise ValueError("mask must contain at least one foreground pixel")
    if levels < 2:
        raise ValueError("levels must be at least 2")

    values = image[mask]
    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    height = int(y1 - y0 + 1)
    width = int(x1 - x0 + 1)
    area = int(mask.sum())

    padded = np.pad(mask, 1, constant_values=False)
    perimeter = int(
        np.sum(padded[1:-1, 1:-1] & ~padded[:-2, 1:-1])
        + np.sum(padded[1:-1, 1:-1] & ~padded[2:, 1:-1])
        + np.sum(padded[1:-1, 1:-1] & ~padded[1:-1, :-2])
        + np.sum(padded[1:-1, 1:-1] & ~padded[1:-1, 2:])
    )

    hist, _ = np.histogram(values, bins=levels)
    probs = hist[hist > 0] / hist.sum()
    entropy = float(-np.sum(probs * np.log2(probs)))

    result = {
        "firstorder_mean": float(np.mean(values)),
        "firstorder_std": float(np.std(values)),
        "firstorder_median": float(np.median(values)),
        "firstorder_p10": float(np.percentile(values, 10)),
        "firstorder_p90": float(np.percentile(values, 90)),
        "firstorder_entropy_bits": entropy,
        "shape_area_pixels": float(area),
        "shape_perimeter_4neighbour_pixels": float(perimeter),
        "shape_compactness": float(4.0 * np.pi * area / (perimeter**2)) if perimeter else 0.0,
        "shape_bbox_aspect_ratio": float(width / height),
        "shape_bbox_extent": float(area / (height * width)),
    }
    result.update(_glcm_features(image, mask, levels=levels))
    return result
