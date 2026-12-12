"""Plane-to-plane homography: normalized DLT fit, RANSAC for outlier correspondences, reprojection error.

Points are (x, y) pixel coordinates on the image side, and (X, Y) world coordinates on the flat-surface side.
H maps image pixels to world coordinates, so a measured pixel distance becomes a world distance.
"""
from __future__ import annotations

import numpy as np


def _normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalization: centre the points and scale their mean distance to sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c, axis=1).mean()
    s = np.sqrt(2.0) / d if d > 0 else 1.0
    T = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    ph = np.c_[pts, np.ones(len(pts))]
    return (T @ ph.T).T, T


def fit_homography(src, dst) -> np.ndarray:
    """Least-squares homography from at least 4 correspondences, using normalized DLT."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 matching point pairs")
    s, Ts = _normalize(src)
    d, Td = _normalize(dst)
    rows = []
    for (x, y, _), (u, v, _) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    ph = np.c_[pts, np.ones(len(pts))]
    w = (H @ ph.T).T
    return w[:, :2] / w[:, 2:3]


def reprojection_errors(H: np.ndarray, src, dst) -> np.ndarray:
    return np.linalg.norm(apply(H, src) - np.asarray(dst, dtype=np.float64), axis=1)


def rmse(H: np.ndarray, src, dst) -> float:
    e = reprojection_errors(H, src, dst)
    return float(np.sqrt(np.mean(e ** 2)))


def ransac(src, dst, threshold: float = 2.0, iterations: int = 500, seed: int = 0):
    """Robust fit. Returns (H refit on all inliers, inlier mask). Threshold is in world units."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    rng = np.random.default_rng(seed)
    best_mask = None
    for _ in range(iterations):
        idx = rng.choice(len(src), size=4, replace=False)
        try:
            H = fit_homography(src[idx], dst[idx])
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.all(np.isfinite(H)):
            continue
        mask = reprojection_errors(H, src, dst) < threshold
        if best_mask is None or mask.sum() > best_mask.sum():
            best_mask = mask
    if best_mask is None or best_mask.sum() < 4:
        raise ValueError("RANSAC found no consensus set of at least 4 points")
    H = fit_homography(src[best_mask], dst[best_mask])
    return H, best_mask
