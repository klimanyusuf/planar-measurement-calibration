import numpy as np
import pytest

from calib import apply, fit_homography, measure, measure_with_uncertainty, ransac, rmse

# A known perspective transform. Pixel -> world, so the test can compare against exact answers.
H_TRUE = np.array([[1.0, 0.2, 50.0],
                   [0.05, 1.1, 30.0],
                   [0.0008, 0.0004, 1.0]])
H_TRUE_INV = np.linalg.inv(H_TRUE)


def world_grid():
    xs, ys = np.meshgrid(np.arange(0, 200, 25.0), np.arange(0, 175, 25.0))
    return np.c_[xs.ravel(), ys.ravel()]  # 8 x 7 grid in mm, 56 points


def pixels_for(world):
    return apply(H_TRUE_INV, world)


def test_recovers_the_homography_from_exact_points():
    w = world_grid()
    p = pixels_for(w)
    H = fit_homography(p, w)
    assert np.allclose(apply(H, p), w, atol=1e-6)
    assert rmse(H, p, w) < 1e-6


def test_fit_needs_at_least_four_points():
    with pytest.raises(ValueError):
        fit_homography([(0, 0), (1, 0), (0, 1)], [(0, 0), (1, 0), (0, 1)])


def test_ransac_rejects_gross_outliers():
    rng = np.random.default_rng(4)
    w = world_grid()
    p = pixels_for(w)
    bad = rng.choice(len(w), size=12, replace=False)  # about 20% of the points
    w_noisy = w.copy()
    w_noisy[bad] += rng.uniform(40, 80, size=(12, 2))  # clicked on the wrong corner
    H, inliers = ransac(p, w_noisy, threshold=1.0, iterations=800, seed=1)
    assert set(np.where(~inliers)[0]) == set(bad)
    assert rmse(H, p[inliers], w[inliers]) < 1e-5


def test_noisy_clicks_give_a_small_reprojection_error():
    rng = np.random.default_rng(7)
    w = world_grid()
    p = pixels_for(w) + rng.normal(0, 0.5, size=(len(w), 2))  # 0.5 px of clicking error
    H, inliers = ransac(p, w, threshold=5.0, iterations=400, seed=2)
    assert inliers.all()
    assert rmse(H, p, w) < 2.0  # in mm


def test_measured_distance_matches_the_true_distance():
    p = pixels_for(np.array([[25.0, 25.0], [175.0, 125.0]]))
    H = fit_homography(pixels_for(world_grid()), world_grid())
    true = float(np.linalg.norm(np.array([150.0, 100.0])))
    assert measure(H, p[0], p[1]) == pytest.approx(true, rel=1e-6)


def test_uncertainty_grows_with_pixel_noise_to_first_order():
    H = fit_homography(pixels_for(world_grid()), world_grid())
    a = pixels_for(np.array([[25.0, 25.0], [175.0, 125.0]]))
    _, s_small = measure_with_uncertainty(H, a[0], a[1], pixel_sigma=0.5, seed=0)
    _, s_double = measure_with_uncertainty(H, a[0], a[1], pixel_sigma=1.0, seed=0)
    assert s_small > 0
    # First-order propagation predicts a factor of 2. The homography is nonlinear, so allow 1%.
    assert s_double / s_small == pytest.approx(2.0, rel=1e-2)


def test_uncertainty_is_repeatable_with_a_fixed_seed():
    H = fit_homography(pixels_for(world_grid()), world_grid())
    a = pixels_for(np.array([[25.0, 25.0], [175.0, 125.0]]))
    assert measure_with_uncertainty(H, a[0], a[1], seed=3) == measure_with_uncertainty(H, a[0], a[1], seed=3)
