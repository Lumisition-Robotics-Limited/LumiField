"""D8 hydrological flow accumulation, Topographic Wetness Index (TWI), and terramechanics fields."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from ..core.math_utils import fbm_grid, smooth


@dataclass
class HydrologyTerramechanics:
    """Spatially coupled hydrological wetness, friction, sinkage, and surface class grids."""

    flow_accum: np.ndarray        # Normalized log flow accumulation in [0, 1]
    wetness: np.ndarray           # Topographic Wetness Index normalized to [0, 1]
    friction_mu: np.ndarray       # Static friction coefficient mu(x, y) in [0.18, 0.80]
    sinkage_depth_m: np.ndarray   # Bekker-style wheel/foot sinkage proxy in [0.0, 0.095] m
    surface_class: np.ndarray     # uint8 semantic code (0=earth,1=gravel,2=mud,3=water,4=moss,5=snow,6=humus)
    stats: dict[str, Any]


SURFACE_CLASS_LABELS: dict[int, str] = {
    0: "compacted_earth",
    1: "loose_gravel_scree",
    2: "wet_mud_mire",
    3: "standing_water_puddle",
    4: "moss_meadow",
    5: "alpine_snow",
    6: "forest_humus",
}

_BIOME_WETNESS_BIAS: dict[str, float] = {
    "river": 0.30,
    "wetland": 0.36,
    "valley": 0.12,
    "woodland": 0.12,
    "alpine": 0.04,
    "glacial": 0.10,
    "scree": -0.14,
}


def _compute_d8_flow_accumulation(heights_coarse: np.ndarray) -> np.ndarray:
    """Deterministic D8 steepest-descent flow accumulation on a coarse (~0.5 m) grid."""
    h = np.asarray(heights_coarse, dtype=np.float64)
    ny, nx = h.shape
    # Slight pre-blur fills single-cell noise pits so drainage channels connect naturally
    hs = gaussian_filter(h, sigma=1.1, mode="nearest")

    # Identify steepest downhill neighbor for each cell
    offsets = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.41421356),
        (-1, 1, 1.41421356),
        (1, -1, 1.41421356),
        (1, 1, 1.41421356),
    )

    best_drop = np.zeros((ny, nx), dtype=np.float64)
    rcv_y = np.full((ny, nx), -1, dtype=np.int32)
    rcv_x = np.full((ny, nx), -1, dtype=np.int32)

    ys = np.arange(ny, dtype=np.int32)[:, None]
    xs = np.arange(nx, dtype=np.int32)[None, :]

    for dy, dx, dist in offsets:
        sy = np.clip(ys + dy, 0, ny - 1)
        sx = np.clip(xs + dx, 0, nx - 1)
        drop = (hs - hs[sy, sx]) / dist
        better = drop > best_drop
        best_drop = np.where(better, drop, best_drop)
        rcv_y = np.where(better, sy, rcv_y)
        rcv_x = np.where(better, sx, rcv_x)

    # Topological accumulation from highest cell to lowest cell
    order = np.argsort(hs.ravel())[::-1]
    accum = np.ones(ny * nx, dtype=np.float32)
    ry_flat = rcv_y.ravel()
    rx_flat = rcv_x.ravel()

    for idx in order:
        ty = int(ry_flat[idx])
        tx = int(rx_flat[idx])
        if ty >= 0:
            accum[ty * nx + tx] += accum[idx]

    return accum.reshape(ny, nx)


def compute_hydrology_terramechanics(
    heights_m: np.ndarray,
    edge_sdf_m: np.ndarray,
    wear_field: np.ndarray,
    slope_deg: np.ndarray,
    *,
    spacing_m: float,
    biome: str,
    rng: np.random.Generator,
) -> HydrologyTerramechanics:
    """Compute D8 hydrology, Topographic Wetness Index, friction mu(x,y), and sinkage depth."""
    ny, nx = heights_m.shape
    stride = max(1, int(round(0.50 / max(spacing_m, 0.05))))
    h_coarse = heights_m[::stride, ::stride]

    accum_coarse = _compute_d8_flow_accumulation(h_coarse)
    log_accum = np.log1p(accum_coarse.astype(np.float64))
    p99 = max(float(np.percentile(log_accum, 99.2)), 1.0)
    flow_coarse = np.clip(log_accum / p99, 0.0, 1.0).astype(np.float32)

    # Upsample smoothly back to 0.10 m terrain grid
    zy = ny / float(flow_coarse.shape[0])
    zx = nx / float(flow_coarse.shape[1])
    flow_full = np.clip(zoom(flow_coarse, (zy, zx), order=1), 0.0, 1.0)
    flow_full = flow_full[:ny, :nx].astype(np.float32)

    # Concavity (local depression indicator: positive where ground dips below 2.5 m neighborhood)
    h64 = heights_m.astype(np.float64)
    smooth_h = gaussian_filter(h64, sigma=max(2.0, 2.5 / spacing_m), mode="nearest")
    concavity = np.clip((smooth_h - h64) / 0.35, 0.0, 1.0)

    # Topographic Wetness Index proxy combining flow accumulation, flat slope, and concavity
    tan_slope = np.maximum(np.tan(np.radians(slope_deg.astype(np.float64))), 0.04)
    twi_raw = np.log((1.0 + 35.0 * flow_full.astype(np.float64)) / tan_slope)
    twi_lo, twi_hi = float(np.percentile(twi_raw, 5)), max(float(np.percentile(twi_raw, 98)), 1.0)
    twi_norm = np.clip((twi_raw - twi_lo) / max(twi_hi - twi_lo, 1e-4), 0.0, 1.0)

    # Low-frequency moisture patch variation
    moist_noise = fbm_grid((ny, nx), [max(2.0, 5.0 / spacing_m), max(1.0, 1.8 / spacing_m)], [0.65, 0.35], rng)
    moist_unit = 0.5 + 0.5 * np.tanh(moist_noise.astype(np.float64))

    biome_key = biome.strip().lower()
    bias = _BIOME_WETNESS_BIAS.get(biome_key, 0.05)
    wetness = np.clip(
        0.52 * twi_norm + 0.28 * concavity + 0.20 * moist_unit + bias - 0.35 * smooth((slope_deg - 16.0) / 14.0),
        0.0,
        1.0,
    ).astype(np.float32)

    # Spatially varying static friction mu(x, y) in [0.18, 0.80]
    base_mu = {
        "alpine": 0.66,
        "woodland": 0.68,
        "valley": 0.66,
        "glacial": 0.44,
        "river": 0.52,
        "wetland": 0.42,
        "scree": 0.54,
    }.get(biome_key, 0.64)

    mu = np.full((ny, nx), base_mu, dtype=np.float64)
    mu += 0.10 * wear_field.astype(np.float64)                    # Compacted dry trail tread improves grip
    mu -= 0.36 * np.square(wetness.astype(np.float64))            # Wet mud / drainage sharply reduces friction
    mu -= 0.14 * smooth((slope_deg.astype(np.float64) - 14.0) / 22.0)  # Loose scree on steep slopes slips
    mu = np.clip(mu, 0.18, 0.80).astype(np.float32)

    # Bekker-style wheel/foot sinkage depth proxy (0 .. 0.095 m)
    mud_factor = smooth((wetness.astype(np.float64) - 0.52) / 0.36)
    scree_factor = smooth((slope_deg.astype(np.float64) - 20.0) / 18.0) * (1.0 - wear_field.astype(np.float64))
    sinkage = (0.005 + 0.082 * mud_factor + 0.022 * scree_factor) * (1.0 - 0.35 * wear_field.astype(np.float64) * (1.0 - mud_factor))
    sinkage = np.clip(sinkage, 0.0, 0.095).astype(np.float32)

    # Semantic surface classification
    z_norm = (h64 - float(h64.min())) / max(float(h64.max() - h64.min()), 1.0)
    surf = np.full((ny, nx), 6, dtype=np.uint8)  # Default: forest humus / alpine earth
    surf[edge_sdf_m <= 0.15] = 0                 # Compacted trail earth
    surf[(edge_sdf_m > 0.15) & (edge_sdf_m <= 1.6) & (wetness < 0.72)] = 4  # Shoulder moss / meadow
    surf[slope_deg >= 19.0] = 1                  # Loose gravel / scree
    if biome_key in ("alpine", "glacial"):
        snow_thresh = 0.68 if biome_key == "alpine" else 0.48
        snow_mask = (z_norm + 0.18 * (moist_unit - 0.5) > snow_thresh) & (edge_sdf_m > 0.35) & (slope_deg < 32.0)
        surf[snow_mask] = 5
    surf[wetness >= 0.74] = 2                    # Wet mud mire
    surf[(wetness >= 0.86) & (concavity >= 0.38)] = 3  # Standing water puddle candidate

    class_fracs = {
        label: round(float(np.mean(surf == code)), 4)
        for code, label in SURFACE_CLASS_LABELS.items()
    }
    stats = {
        "wetness_p50": round(float(np.percentile(wetness, 50)), 3),
        "wetness_p90": round(float(np.percentile(wetness, 90)), 3),
        "friction_mu_min": round(float(mu.min()), 3),
        "friction_mu_mean": round(float(mu.mean()), 3),
        "friction_mu_max": round(float(mu.max()), 3),
        "sinkage_max_cm": round(float(sinkage.max()) * 100.0, 2),
        "sinkage_p90_cm": round(float(np.percentile(sinkage, 90)) * 100.0, 2),
        "surface_class_ratios": class_fracs,
    }
    return HydrologyTerramechanics(
        flow_accum=flow_full,
        wetness=wetness,
        friction_mu=mu,
        sinkage_depth_m=sinkage,
        surface_class=surf,
        stats=stats,
    )
