"""Cubic-spline DEM resampling and deterministic multi-scale micro-relief synthesis."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from ..schema import DemPatch, TerrainPrior


def _synthesize_micro_relief(
    shape: tuple[int, int],
    spacing_m: float,
    micro_relief_m: float,
    seed: int,
) -> np.ndarray:
    """Generate deterministic multi-scale Gaussian-filtered fBm micro-relief."""
    ny, nx = shape
    rng = np.random.default_rng(int(seed))
    octaves = (
        (3.6, 0.50),
        (1.6, 0.28),
        (0.75, 0.15),
        (0.35, 0.07),
    )
    accum = np.zeros((ny, nx), dtype=np.float64)
    for wavelength_m, weight in octaves:
        sigma_px = max(0.6, (wavelength_m / spacing_m) / 2.4)
        noise = rng.standard_normal((ny, nx))
        smooth = gaussian_filter(noise, sigma=sigma_px, mode="reflect")
        std = float(np.std(smooth))
        if std > 1e-8:
            accum += (smooth / std) * weight

    accum -= float(np.mean(accum))
    std_total = float(np.std(accum))
    if std_total <= 1e-8:
        return np.zeros((ny, nx), dtype=np.float64)

    # Map ~2.5-sigma excursions to micro_relief_m so local detail stays natural and bounded.
    scaled = np.tanh(accum / (2.5 * std_total)) * float(micro_relief_m)
    return scaled


def prepare_terrain_prior(
    patch: DemPatch,
    target_spacing_m: float = 0.10,
    pre_smooth_sigma: float = 0.7,
    micro_relief_m: float = 0.08,
    seed: int = 20261208,
) -> TerrainPrior:
    """Resample a coarse metric DEM patch to a smooth cubic-spline ``TerrainPrior``.

    Applies optional Gaussian pre-smoothing on the coarse DEM, resamples via
    ``scipy.ndimage.map_coordinates(..., order=3, mode="nearest")`` to eliminate
    bilinear cross-hatch striations, optionally adds deterministic multi-scale
    micro-relief, and computes analytic central-difference slopes and gradients.
    """
    if target_spacing_m <= 0.0:
        raise ValueError(f"target_spacing_m must be positive, got {target_spacing_m}")
    if pre_smooth_sigma < 0.0:
        raise ValueError(f"pre_smooth_sigma must be non-negative, got {pre_smooth_sigma}")
    if micro_relief_m < 0.0:
        raise ValueError(f"micro_relief_m must be non-negative, got {micro_relief_m}")

    coarse = np.asarray(patch.heights_m, dtype=np.float64)
    if coarse.ndim != 2 or coarse.shape[0] < 2 or coarse.shape[1] < 2:
        raise ValueError(f"Invalid DEM grid shape: {coarse.shape}")
    if not np.all(np.isfinite(coarse)):
        raise ValueError("Input DemPatch contains non-finite elevation values")

    if pre_smooth_sigma > 0.0:
        smoothed = gaussian_filter(coarse, sigma=float(pre_smooth_sigma), mode="nearest")
    else:
        smoothed = coarse

    ny_in, nx_in = smoothed.shape
    ny_out = int(round(float(patch.height_m) / float(target_spacing_m))) + 1
    nx_out = int(round(float(patch.width_m) / float(target_spacing_m))) + 1

    y_coords = np.linspace(0.0, float(ny_in - 1), ny_out, dtype=np.float64)
    x_coords = np.linspace(0.0, float(nx_in - 1), nx_out, dtype=np.float64)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")

    base_f64 = map_coordinates(smoothed, [yy, xx], order=3, mode="nearest")

    if micro_relief_m > 0.0:
        micro = _synthesize_micro_relief(
            shape=(ny_out, nx_out),
            spacing_m=float(target_spacing_m),
            micro_relief_m=float(micro_relief_m),
            seed=int(seed),
        )
        heights_f64 = base_f64 + micro
    else:
        heights_f64 = base_f64.copy()

    base_heights_m = np.ascontiguousarray(base_f64, dtype=np.float32)
    heights_m = np.ascontiguousarray(heights_f64, dtype=np.float32)

    grad_y_f64, grad_x_f64 = np.gradient(
        heights_m.astype(np.float64), float(target_spacing_m)
    )
    slope_deg = np.degrees(np.arctan(np.hypot(grad_x_f64, grad_y_f64))).astype(np.float32)
    grad_x = np.ascontiguousarray(grad_x_f64, dtype=np.float32)
    grad_y = np.ascontiguousarray(grad_y_f64, dtype=np.float32)

    return TerrainPrior(
        dem_id=patch.dem_id,
        heights_m=heights_m,
        base_heights_m=base_heights_m,
        spacing_m=float(target_spacing_m),
        width_m=float(patch.width_m),
        height_m=float(patch.height_m),
        slope_deg=np.ascontiguousarray(slope_deg, dtype=np.float32),
        grad_x=grad_x,
        grad_y=grad_y,
        metadata={
            "source_spacing_m": float(patch.spacing_m),
            "pre_smooth_sigma": float(pre_smooth_sigma),
            "micro_relief_m": float(micro_relief_m),
            "seed": int(seed),
            "interpolation_order": 3,
        },
    )
