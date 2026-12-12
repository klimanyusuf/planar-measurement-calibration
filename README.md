# planar-measurement-calibration

Turns clicks on a photo of a flat surface into real-world measurements in millimetres, with an uncertainty estimate. Typical uses are a conveyor belt, a floor plan, a printed jig, or a parts tray photographed at an angle.

## What it does

- **Homography from correspondences.** Fits the plane-to-plane mapping from matched pixel and world points, using normalized DLT (Hartley normalization) for numerical stability.
- **Robust fit with RANSAC.** Picks 4-point samples, keeps the model with the most inliers, then refits on them. One mis-clicked corner does not corrupt the calibration.
- **Reprojection error.** Reports the RMSE in world units, so a calibration can be accepted or rejected on evidence.
- **Measurement with uncertainty.** Jitters the clicked pixels by a stated sigma, maps them through the homography, and reports the mean and standard deviation of the distance (Monte Carlo propagation).

## Run

```bash
pip install -r requirements.txt
pytest -q   # 7 tests
```

## What the tests check

- An exact homography is recovered to 1e-6 mm from 56 points
- RANSAC identifies 12 corrupted correspondences out of 56 and excludes exactly those
- Half-pixel clicking noise gives under 2 mm reprojection RMSE
- The measured distance between two points matches the true distance to 1e-6 relative error
- Uncertainty doubles with doubled pixel noise, to first order (within 1%, since the homography is nonlinear)
- The uncertainty estimate is repeatable with a fixed seed

## Limits

- **Flat surfaces only.** A homography holds only for points on one plane. A box's top and side faces need separate calibrations, or full camera calibration with a lens model.
- **No lens distortion.** Barrel or pincushion distortion adds error near the image edges. Calibrate the lens first and undistort the image before using this module.
- **Pixel noise only.** The uncertainty covers clicking and detection noise, not error in the world coordinates of the reference points, which should be measured separately.
- **Monte Carlo cost.** 4000 samples is fast here. A closed-form Jacobian would be cheaper, but the sampling version is easier to check.
