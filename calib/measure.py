"""Measure real-world distances on a calibrated plane, with uncertainty from pixel noise."""
from __future__ import annotations

import numpy as np

from .homography import apply


def measure(H: np.ndarray, p1, p2) -> float:
    """World distance between two image points, in the calibration's world units (for example mm)."""
    a, b = apply(H, [p1, p2])
    return float(np.linalg.norm(a - b))


def measure_with_uncertainty(H: np.ndarray, p1, p2, pixel_sigma: float = 0.5,
                             samples: int = 4000, seed: int = 0) -> tuple[float, float]:
    """Mean and standard deviation of the measured distance when each clicked pixel has Gaussian error.

    Monte Carlo propagation: the clicked points are jittered by pixel_sigma, mapped through H, and the
    spread of the resulting distances is reported. The seed is fixed, so results are repeatable.
    """
    rng = np.random.default_rng(seed)
    base1 = np.asarray(p1, dtype=np.float64)
    base2 = np.asarray(p2, dtype=np.float64)
    j1 = base1 + rng.normal(0.0, pixel_sigma, size=(samples, 2))
    j2 = base2 + rng.normal(0.0, pixel_sigma, size=(samples, 2))
    a = apply(H, j1)
    b = apply(H, j2)
    d = np.linalg.norm(a - b, axis=1)
    return float(d.mean()), float(d.std(ddof=1))
