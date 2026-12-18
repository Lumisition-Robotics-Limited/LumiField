"""Procedural 5-layer PBR soil albedo, roughness, and rock/tree Contact-AO vertex baker.

Computes full-resolution (0.10 m) linear-RGB vertex colors and roughness directly from
topography, D8 hydrology, trail wear, biome palettes, and obstacle footprints—enabling
rich photorealistic OpenUSD stages with ZERO external texture dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from ..core.math_utils import fbm_grid, smooth
from .hydrology import HydrologyTerramechanics


@dataclass
class PbrSurfaceBake:
    """Per-vertex linear RGB colors and roughness grids matching terrain mesh shape."""

    albedo_rgb: np.ndarray    # (ny, nx, 3) float32 linear RGB in [0, 1]
    roughness: np.ndarray     # (ny, nx) float32 in [0.18, 0.96]
    ao_factor: np.ndarray     # (ny, nx) float32 in [0.55, 1.0]


# Linear-space RGB palettes calibrated for AgX / ACEScg tone mapping
_BIOME_PALETTES: dict[str, dict[str, tuple[float, float, float]]] = {
    "alpine": {
        "tread": (0.27, 0.20, 0.135),
        "gravel": (0.40, 0.36, 0.30),
        "mud": (0.085, 0.064, 0.046),
        "moss": (0.095, 0.155, 0.062),
        "humus": (0.145, 0.120, 0.082),
        "snow": (0.78, 0.82, 0.88),
    },
    "woodland": {
        "tread": (0.24, 0.165, 0.105),
        "gravel": (0.35, 0.29, 0.22),
        "mud": (0.072, 0.052, 0.036),
        "moss": (0.078, 0.150, 0.052),
        "humus": (0.115, 0.088, 0.056),
        "snow": (0.68, 0.72, 0.76),
    },
    "valley": {
        "tread": (0.25, 0.175, 0.112),
        "gravel": (0.37, 0.31, 0.24),
        "mud": (0.078, 0.056, 0.039),
        "moss": (0.085, 0.162, 0.058),
        "humus": (0.125, 0.098, 0.064),
        "snow": (0.72, 0.76, 0.80),
    },
    "glacial": {
        "tread": (0.24, 0.22, 0.20),
        "gravel": (0.38, 0.37, 0.36),
        "mud": (0.10, 0.095, 0.09),
        "moss": (0.105, 0.135, 0.078),
        "humus": (0.19, 0.19, 0.185),
        "snow": (0.82, 0.86, 0.92),
    },
    "river": {
        "tread": (0.26, 0.21, 0.145),
        "gravel": (0.40, 0.36, 0.29),
        "mud": (0.075, 0.060, 0.044),
        "moss": (0.095, 0.185, 0.068),
        "humus": (0.135, 0.145, 0.085),
        "snow": (0.72, 0.76, 0.80),
    },
    "scree": {
        "tread": (0.31, 0.21, 0.135),
        "gravel": (0.44, 0.33, 0.24),
        "mud": (0.12, 0.085, 0.060),
        "moss": (0.14, 0.15, 0.082),
        "humus": (0.26, 0.185, 0.125),
        "snow": (0.76, 0.79, 0.84),
    },
}


def _splat_contact_ao(
    shape: tuple[int, int],
    spacing_m: float,
    circles: list[tuple[float, float, float, float]],
) -> np.ndarray:
    """Bake soft exponential contact ambient occlusion around rock/log/tree footprints."""
    ny, nx = shape
    ao = np.ones((ny, nx), dtype=np.float32)
    for cx, cy, rad, strength in circles:
        if rad <= 0.0 or strength <= 0.0:
            continue
        reach = rad * 2.15 + 0.25
        ix0 = max(0, int(np.floor((cx - reach) / spacing_m)))
        ix1 = min(nx - 1, int(np.ceil((cx + reach) / spacing_m)))
        iy0 = max(0, int(np.floor((cy - reach) / spacing_m)))
        iy1 = min(ny - 1, int(np.ceil((cy + reach) / spacing_m)))
        if ix0 > ix1 or iy0 > iy1:
            continue
        xs = np.arange(ix0, ix1 + 1, dtype=np.float32) * spacing_m
        ys = np.arange(iy0, iy1 + 1, dtype=np.float32) * spacing_m
        gx, gy = np.meshgrid(xs, ys)
        r2 = (gx - cx) ** 2 + (gy - cy) ** 2
        sigma2 = max((rad * 1.15 + 0.10) ** 2, 0.04)
        dark = 1.0 - np.float32(strength) * np.exp(-r2 / sigma2)
        ao[iy0 : iy1 + 1, ix0 : ix1 + 1] = np.minimum(ao[iy0 : iy1 + 1, ix0 : ix1 + 1], dark)
    return ao


def bake_pbr_terrain_surface(
    heights_m: np.ndarray,
    edge_sdf_m: np.ndarray,
    wear_field: np.ndarray,
    slope_deg: np.ndarray,
    hydro: HydrologyTerramechanics,
    *,
    spacing_m: float,
    biome: str,
    rock_footprints: list[dict[str, Any]],
    tree_positions: np.ndarray | None,
    rng: np.random.Generator,
) -> PbrSurfaceBake:
    """Bake domain-warped 5-layer soil albedo, roughness, and rock/tree Contact-AO."""
    ny, nx = heights_m.shape
    pal = _BIOME_PALETTES.get(biome.strip().lower(), _BIOME_PALETTES["alpine"])

    c_tread = np.array(pal["tread"], dtype=np.float32)
    c_gravel = np.array(pal["gravel"], dtype=np.float32)
    c_mud = np.array(pal["mud"], dtype=np.float32)
    c_moss = np.array(pal["moss"], dtype=np.float32)
    c_humus = np.array(pal["humus"], dtype=np.float32)
    c_snow = np.array(pal["snow"], dtype=np.float32)

    # Multi-scale organic fBm fields for domain-warped mottling (prevents flat CG uniformity)
    n_macro = fbm_grid((ny, nx), [max(2.0, 4.5 / spacing_m), max(1.0, 1.6 / spacing_m)], [0.65, 0.35], rng)
    n_micro = fbm_grid((ny, nx), [max(0.8, 0.55 / spacing_m), max(0.5, 0.22 / spacing_m)], [0.60, 0.40], rng)
    u_macro = (0.5 + 0.5 * np.tanh(n_macro * 1.15)).astype(np.float32)
    u_micro = (0.5 + 0.5 * np.tanh(n_micro * 1.25)).astype(np.float32)

    # Start from Layer 5: rich off-trail humus / alpine earth
    col = np.broadcast_to(c_humus, (ny, nx, 3)).astype(np.float32).copy()
    rough = np.full((ny, nx), 0.88, dtype=np.float32)

    # Subtle micro-tone earth mottling
    col *= (0.86 + 0.28 * u_macro[:, :, None]) * (0.92 + 0.16 * u_micro[:, :, None])

    # Layer 4: Shoulder moss / alpine meadow grass hugging trail shoulders & gentle clearings
    shoulder_band = (1.0 - smooth((edge_sdf_m - 0.10) / 3.8)) * smooth((edge_sdf_m + 0.20) / 0.65)
    off_meadow = smooth((edge_sdf_m - 0.4) / 2.2) * (1.0 - smooth((slope_deg - 15.0) / 12.0)) * u_macro
    w_moss = np.clip(0.72 * shoulder_band * (0.45 + 0.55 * u_macro) + 0.55 * off_meadow, 0.0, 0.88).astype(np.float32)
    col = col * (1.0 - w_moss[:, :, None]) + c_moss * w_moss[:, :, None]
    rough = rough * (1.0 - w_moss) + 0.90 * w_moss

    # Layer 1: Compacted warm clay/earth trail tread (with faint center grass on low-wear secondary spurs)
    w_tread = np.clip(wear_field * (1.0 - smooth((edge_sdf_m - 0.15) / 0.55)), 0.0, 1.0).astype(np.float32)
    tread_tone = c_tread * (0.88 + 0.24 * u_micro[:, :, None])
    col = col * (1.0 - w_tread[:, :, None]) + tread_tone * w_tread[:, :, None]
    rough = rough * (1.0 - w_tread) + 0.80 * w_tread

    # Layer 2: Washed pale sandy gravel streaks on steeper slopes and D8 drainage channels
    w_gravel = np.clip(
        0.65 * smooth((slope_deg - 14.0) / 14.0) + 0.55 * smooth((hydro.flow_accum - 0.42) / 0.40) * (0.5 + 0.5 * u_micro),
        0.0,
        0.82,
    ).astype(np.float32)
    col = col * (1.0 - w_gravel[:, :, None]) + c_gravel * w_gravel[:, :, None]
    rough = rough * (1.0 - w_gravel) + 0.92 * w_gravel

    # Layer 5b: High-elevation alpine/glacial snowline drifts (quantile-calibrated + feathered!)
    # Using elevation quantiles (p68..p98) prevents flat plateau DEMs from whitewashing 80% of the map.
    if biome.strip().lower() in ("alpine", "glacial"):
        h64 = heights_m.astype(np.float64)
        z_lo = float(np.percentile(h64, 62 if biome.strip().lower() == "alpine" else 48))
        z_hi = float(np.percentile(h64, 98))
        z_q = np.clip((h64 - z_lo) / max(z_hi - z_lo, 1.2), 0.0, 1.0).astype(np.float32)
        w_snow = (
            smooth((z_q + 0.30 * (u_macro - 0.5) - 0.32) / 0.42)
            * (1.0 - smooth((slope_deg - 24.0) / 11.0))
            * smooth((edge_sdf_m - 0.08) / 1.45)
        ).astype(np.float32)
        w_snow = gaussian_filter(w_snow, sigma=2.5)
        col = col * (1.0 - w_snow[:, :, None]) + c_snow * w_snow[:, :, None]
        rough = rough * (1.0 - w_snow) + 0.62 * w_snow

    # Layer 5c: Geomorphological Curvature & Ridge-Gully Micro-Shading
    # Convex crests weather to exposed pale scree/rock; concave gullies & bench-cuts collect dark sediment.
    h_smooth = gaussian_filter(heights_m.astype(np.float32), sigma=max(2.0, 1.6 / spacing_m))
    curv = heights_m.astype(np.float32) - h_smooth  # >0 convex ridge, <0 concave gully/cutbank
    ridge_w = np.clip(np.tanh(np.maximum(curv, 0.0) * 2.2), 0.0, 1.0) * 0.42
    gully_w = np.clip(np.tanh(np.maximum(-curv, 0.0) * 2.6), 0.0, 1.0) * 0.36
    # Subtle ridge lightening toward weathered gravel/slate & gully cavity darkening
    col = col * (1.0 - ridge_w[:, :, None]) + (0.65 * c_gravel + 0.35 * col) * ridge_w[:, :, None]
    col = col * (1.0 - 0.34 * gully_w[:, :, None])
    rough = np.clip(rough + 0.05 * ridge_w - 0.08 * gully_w, 0.18, 0.96)

    # Layer 3: Dark damp loamy hollows, mud mires & puddle rims (feathered shoreline, zero jagged pixels!)
    mud_or_water = (hydro.surface_class == 2) | (hydro.surface_class == 3)
    mud_soft = gaussian_filter(mud_or_water.astype(np.float32), sigma=4.0)
    wet_smooth = gaussian_filter(hydro.wetness.astype(np.float32), sigma=2.5)
    w_wet = np.clip(
        0.72 * smooth((wet_smooth - 0.62) / 0.30) + 0.68 * mud_soft,
        0.0,
        0.92,
    ).astype(np.float32)
    col = col * (1.0 - w_wet[:, :, None]) + c_mud * w_wet[:, :, None]
    rough = rough * (1.0 - w_wet) + 0.26 * w_wet

    # Soft exponential Contact-AO under every rock footprint & rigid tree trunk
    ao_circles: list[tuple[float, float, float, float]] = []
    for fp in rock_footprints:
        cx = float(fp.get("cx", fp.get("center_xy", [0.0, 0.0])[0]))
        cy = float(fp.get("cy", fp.get("center_xy", [0.0, 0.0])[1]))
        rad = float(fp.get("radius_m", fp.get("radius", 0.25)))
        h_obs = float(fp.get("height_m", fp.get("height", 0.15)))
        strength = 0.34 if h_obs > 0.15 else 0.18
        ao_circles.append((cx, cy, rad, strength))

    if tree_positions is not None and len(tree_positions) > 0:
        for pt in np.asarray(tree_positions, dtype=np.float32):
            ao_circles.append((float(pt[0]), float(pt[1]), 1.35, 0.26))

    ao = _splat_contact_ao((ny, nx), spacing_m, ao_circles)
    col = np.clip(col * ao[:, :, None], 0.02, 0.96).astype(np.float32)
    rough = np.clip(rough, 0.18, 0.96).astype(np.float32)

    return PbrSurfaceBake(albedo_rgb=col, roughness=rough, ao_factor=ao)
