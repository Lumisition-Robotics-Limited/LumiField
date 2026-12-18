"""Multi-branch trail SDF fusion, sidehill bench-cut carving, and micro-relief."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from lumifield.schema import RouteData, TerrainPrior, WorldPlan

from .math_utils import (
    fbm_grid,
    sample_bilinear,
    smin,
    smooth,
    terrain_slope_grad,
)
from .routes import Route, build_routes, detect_junctions, evaluate_routes

_JUNCTION_FADE_RADIUS_M = 3.5
_JUNCTION_SMIN_K = 0.72
_EDGE_WARP_AMP_M = 0.14


@dataclass
class CarvedTerrain:
    """Carved metric topography and evaluated multi-branch route fields."""

    heights_m: np.ndarray
    edge_sdf_m: np.ndarray
    wear_field: np.ndarray
    slope_deg: np.ndarray
    routes: list[Route]
    route_data: list[RouteData]
    junctions: list[dict[str, Any]]


def _smooth_centerline_elevation(
    z_base: np.ndarray,
    rt: Route,
    spacing: float,
) -> np.ndarray:
    """Smooth centerline elevation along base terrain while preserving linear end trends."""
    cz_raw = sample_bilinear(z_base, rt.xy[:, 0], rt.xy[:, 1], spacing=spacing)
    if len(cz_raw) < 3:
        return cz_raw
    ds_rt = float(rt.s[1] - rt.s[0])
    sigma_m = 1.6 if rt.tier == "primary" else 1.2
    sigma_idx = sigma_m / max(ds_rt, 1e-6)
    u = np.linspace(0.0, 1.0, len(cz_raw), dtype=np.float64)
    trend = cz_raw[0] * (1.0 - u) + cz_raw[-1] * u
    return trend + gaussian_filter1d(cz_raw - trend, sigma=sigma_idx, mode="nearest")


def carve_terrain(
    prior: TerrainPrior,
    plan: WorldPlan,
    rng: np.random.Generator,
) -> CarvedTerrain:
    """Carve declarative multi-branch routes, POI zones, and micro-relief into ``prior``.

    Works identically on real resampled LiDAR DEMs and procedural ``TerrainPrior`` grids,
    producing deterministic results for identical ``(prior, plan, rng)`` inputs.
    """
    ny, nx = prior.heights_m.shape
    spacing = float(prior.spacing_m)
    width_m = float(prior.width_m)
    height_m = float(prior.height_m)

    xs = np.arange(nx, dtype=np.float64) * spacing
    ys = np.arange(ny, dtype=np.float64) * spacing
    X, Y = np.meshgrid(xs, ys)

    z_base = prior.heights_m.astype(np.float64, copy=True)
    z = z_base.copy()

    routes = build_routes(plan)
    junctions = detect_junctions(routes)

    wear_field = np.zeros((ny, nx), dtype=np.float32)

    if routes:
        # Organic 2D fBm edge width modulation (~±0.14 m, scale-invariant in meters).
        warp_sigmas = [max(1.0, s_m / spacing) for s_m in (2.4, 1.0, 0.42)]
        warp_noise = fbm_grid((ny, nx), warp_sigmas, [0.55, 0.30, 0.15], rng)
        warp_unit = np.tanh(warp_noise.astype(np.float64) * 1.1)

        # Precompute per-route distances so competing sidehill benches yield cleanly
        # to whichever route centerline is closest (C1-smooth across Voronoi bisectors).
        route_evals: list[tuple[Route, np.ndarray, np.ndarray, np.ndarray]] = []
        d_min = np.full((ny, nx), np.inf, dtype=np.float64)
        for rt in routes:
            s, _off, dist = rt.nearest(X, Y)
            hw = np.asarray(rt.half_width(s), dtype=np.float64)
            route_evals.append((rt, s, dist, hw))
            d_min = np.minimum(d_min, dist)

        # Fade sidehill bench-cut smoothly to zero within 3.5 m of every junction.
        if junctions:
            junc_dist_min = np.full((ny, nx), np.inf, dtype=np.float64)
            for j in junctions:
                jx, jy = float(j["xy"][0]), float(j["xy"][1])
                dj = np.hypot(X - jx, Y - jy)
                junc_dist_min = np.minimum(junc_dist_min, dj)
            w_junc_grid = smooth(junc_dist_min / _JUNCTION_FADE_RADIUS_M)
        else:
            w_junc_grid = np.ones((ny, nx), dtype=np.float64)

        bench_delta = np.zeros((ny, nx), dtype=np.float64)
        bench_weight = np.zeros((ny, nx), dtype=np.float64)
        edge_union: np.ndarray | None = None

        for rt, s, dist, hw in route_evals:
            raw_edge = dist - hw
            # Keep organic edge modulation bounded so narrow trails never pinch shut.
            warp_amp = np.minimum(_EDGE_WARP_AMP_M, 0.35 * hw)
            warped_edge = raw_edge + warp_amp * warp_unit

            if edge_union is None:
                edge_union = warped_edge.copy()
            else:
                edge_union = smin(edge_union, warped_edge, k=_JUNCTION_SMIN_K)

            bf = float(np.clip(rt.bench_flatten, 0.0, 1.0))
            if bf > 0.0:
                cz_smooth = _smooth_centerline_elevation(z_base, rt, spacing)
                cz_target = np.interp(s, rt.s, cz_smooth)
                shoulder_m = 1.65 if rt.tier == "primary" else 1.25
                lat_w = 1.0 - smooth((dist - hw * 0.72) / shoulder_m)
                prox_w = np.exp(-((dist - d_min) / 0.45) ** 2)
                bw = lat_w * prox_w * w_junc_grid * bf
                bench_delta += bw * (cz_target - z_base)
                bench_weight += bw

            rt_wear = float(np.clip(rt.wear, 0.0, 1.0))
            t_wear = (1.0 - smooth((warped_edge + 0.06) / 0.52)) * rt_wear
            wear_field = np.maximum(wear_field, t_wear.astype(np.float32))

        assert edge_union is not None
        z = z_base + bench_delta / np.maximum(1.0, bench_weight)
    else:
        edge_union = np.full((ny, nx), float(np.hypot(width_m, height_m)), dtype=np.float64)

    # Gentle radial flattening for functional POI zones (e.g., camp clearing).
    zone_flat_mask = np.zeros((ny, nx), dtype=np.float64)
    for zone in plan.zones:
        strength = float(np.clip(zone.flatten_strength, 0.0, 1.0))
        radius = float(zone.radius_m)
        if strength <= 0.0 or radius <= 0.0:
            continue
        zx, zy = float(zone.center_xy[0]), float(zone.center_xy[1])
        r = np.hypot(X - zx, Y - zy)
        core = r <= max(radius * 0.5, spacing * 1.5)
        if np.any(core):
            z_target = float(np.mean(z[core]))
        else:
            z_target = float(sample_bilinear(z, zx, zy, spacing=spacing))
        zw = (1.0 - smooth((r - radius * 0.55) / max(radius * 0.60, 0.5))) * strength
        z = z + zw * (z_target - z)
        zone_flat_mask = np.maximum(zone_flat_mask, zw)

    # Restrained concave tread wear (1.5-4.0 cm scaled by wear) on active corridors.
    if routes:
        tread_in = 1.0 - smooth((edge_union + 0.12) / 0.48)
        wear_f64 = np.clip(wear_field.astype(np.float64), 0.0, 1.0)
        tread_depth_m = (0.015 + 0.025 * wear_f64) * smooth(wear_f64 / 0.25)
        z -= tread_depth_m * tread_in

    # Subtle off-trail vs on-trail fBm micro-relief.
    mr = float(plan.micro_relief_m)
    if mr > 0.0:
        scale = mr / 0.08
        off_trail = smooth((edge_union - 0.05) / 0.85) if routes else np.ones((ny, nx), dtype=np.float64)
        zone_atten = 1.0 - 0.75 * zone_flat_mask
        med_sig = [max(0.8, s_m / spacing) for s_m in (0.70, 0.32)]
        fine_sig = [max(0.5, s_m / spacing) for s_m in (0.16, 0.085)]
        med_n = fbm_grid((ny, nx), med_sig, [0.60, 0.40], rng).astype(np.float64)
        fine_n = fbm_grid((ny, nx), fine_sig, [0.65, 0.35], rng).astype(np.float64)
        z += med_n * (0.008 * (1.0 - off_trail) + 0.045 * off_trail) * scale * zone_atten
        z += fine_n * (0.003 * (1.0 - off_trail) + 0.015 * off_trail) * scale * zone_atten

    heights_out = z.astype(np.float32)
    _, _, slope_deg = terrain_slope_grad(heights_out, spacing=spacing)
    route_data = evaluate_routes(
        routes,
        heights_out,
        width_m=width_m,
        height_m=height_m,
        spacing_m=spacing,
    )

    return CarvedTerrain(
        heights_m=heights_out,
        edge_sdf_m=edge_union.astype(np.float32),
        wear_field=np.clip(wear_field, 0.0, 1.0).astype(np.float32),
        slope_deg=slope_deg.astype(np.float32),
        routes=routes,
        route_data=route_data,
        junctions=junctions,
    )
