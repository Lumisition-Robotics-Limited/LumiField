"""Environmental special hazards: flooded trail puddles, deep mud mires, and steep talus scree."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from ..core.math_utils import sample_bilinear, smooth
from ..schema import MeshData, RouteData, WorldPlan
from .hydrology import HydrologyTerramechanics


@dataclass
class HazardLayerResult:
    """Generated environmental hazard meshes, modified terramechanics fields, and semantic records."""

    heights_m: np.ndarray
    friction_mu: np.ndarray
    sinkage_depth_m: np.ndarray
    surface_class: np.ndarray
    meshes: dict[str, MeshData] = field(default_factory=dict)
    hazard_zones: list[dict[str, Any]] = field(default_factory=list)


def _make_water_disc_mesh(
    cx: float,
    cy: float,
    z_surface: float,
    rx: float,
    ry: float,
    yaw: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Irregular organic water puddle surface polygon mesh (visual-only, zero collision)."""
    n_ring = 18
    angles = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    wobble = 1.0 + 0.14 * np.sin(2.0 * angles + float(rng.uniform(0, 6.28))) + 0.08 * np.cos(
        3.0 * angles + float(rng.uniform(0, 6.28))
    )
    ca, sa = math.cos(yaw), math.sin(yaw)
    pts: list[tuple[float, float, float]] = [(cx, cy, z_surface)]
    for a, w in zip(angles, wobble):
        lx = math.cos(a) * rx * float(w)
        ly = math.sin(a) * ry * float(w)
        pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca, z_surface))
    faces = [(0, i + 1, ((i + 1) % n_ring) + 1) for i in range(n_ring)]
    return np.asarray(pts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def synthesize_environmental_hazards(
    heights_m: np.ndarray,
    edge_sdf_m: np.ndarray,
    routes: list[RouteData],
    hydro: HydrologyTerramechanics,
    plan: WorldPlan,
    rng: np.random.Generator,
    *,
    enable_puddles: bool = True,
    enable_mud_mires: bool = True,
) -> HazardLayerResult:
    """Synthesize physically coupled flooded trail puddles and deep mud ruts on low-lying segments.

    Modifies local basin/rut relief softly (preserving robot traversability limits), lowers
    local friction mu and raises sinkage_depth_m inside mud/puddle zones, and emits zero-collision
    reflective water surface meshes for USD rendering.
    """
    ny, nx = heights_m.shape
    sp = float(plan.spacing_m)
    z = heights_m.astype(np.float64, copy=True)
    mu = hydro.friction_mu.astype(np.float32, copy=True)
    sink = hydro.sinkage_depth_m.astype(np.float32, copy=True)
    surf = hydro.surface_class.astype(np.uint8, copy=True)

    xs = np.arange(nx, dtype=np.float64) * sp
    ys = np.arange(ny, dtype=np.float64) * sp
    X, Y = np.meshgrid(xs, ys)

    biome = plan.biome.strip().lower()
    puddle_budget = {"river": 3, "wetland": 3, "valley": 2, "woodland": 2, "alpine": 1, "glacial": 2, "scree": 0}.get(biome, 1)
    mud_budget = {"river": 3, "wetland": 3, "valley": 2, "woodland": 2, "alpine": 1, "glacial": 1, "scree": 0}.get(biome, 1)

    zones: list[dict[str, Any]] = []
    water_pts: list[np.ndarray] = []
    water_faces: list[np.ndarray] = []
    v_off = 0

    # Collect gentle low-grade candidate stations along routes (never on steep climbs or junctions)
    candidates: list[tuple[float, str, float, float, float, float, float]] = []
    for rt in routes:
        if len(rt.xy_m) < 12:
            continue
        for idx in range(4, len(rt.xy_m) - 4, 8):
            px, py = float(rt.xy_m[idx, 0]), float(rt.xy_m[idx, 1])
            if px < 6.0 or px > plan.width_m - 6.0 or py < 6.0 or py > plan.height_m - 6.0:
                continue
            g_abs = abs(float(rt.grade_deg[idx]))
            c_abs = abs(float(rt.cross_slope_deg[idx]))
            if g_abs > 8.5 or c_abs > 7.5:
                continue
            w_val = float(sample_bilinear(hydro.wetness, px, py, spacing=sp))
            tang = rt.xy_m[min(len(rt.xy_m) - 1, idx + 1)] - rt.xy_m[max(0, idx - 1)]
            yaw = math.atan2(float(tang[1]), float(tang[0]))
            hw = float(rt.half_width_m[idx])
            candidates.append((w_val, rt.name, px, py, yaw, hw, float(rt.s_m[idx])))

    candidates.sort(key=lambda item: item[0], reverse=True)
    placed_xy: list[tuple[float, float]] = []

    def _far_enough(px: float, py: float, min_sep: float = 11.0) -> bool:
        return all(math.hypot(px - qx, py - qy) >= min_sep for qx, qy in placed_xy)

    # 1. Flooded Puddles
    puddles_made = 0
    if enable_puddles and puddle_budget > 0:
        for w_val, rname, px, py, yaw, hw, s_m in candidates:
            if puddles_made >= puddle_budget:
                break
            if not _far_enough(px, py, 12.0):
                continue
            rx = float(rng.uniform(1.15, 1.85))
            ry = float(min(hw * 0.78, rng.uniform(0.62, 0.92)))
            depth_m = float(rng.uniform(0.055, 0.095))  # Kept below robot step/clearance limits while realistic

            # Elliptical local coordinates aligned with trail
            ca, sa = math.cos(-yaw), math.sin(-yaw)
            dx = X - px
            dy = Y - py
            lx = dx * ca - dy * sa
            ly = dx * sa + dy * ca
            r_ell = np.hypot(lx / rx, ly / ry)
            in_basin = r_ell < 1.25
            if not np.any(in_basin):
                continue

            # Flatten rim softly and depress basin below water surface
            z_center = float(sample_bilinear(z, px, py, spacing=sp))
            bowl = 1.0 - smooth((r_ell - 0.35) / 0.85)
            z = np.where(in_basin, z - depth_m * bowl, z)
            z_water = z_center - depth_m * 0.28

            # Mark water + wet splash halo in terramechanics grids
            water_mask = r_ell <= 0.92
            halo_mask = (r_ell > 0.92) & (r_ell <= 1.45)
            mu = np.where(water_mask, np.minimum(mu, 0.24), mu)
            mu = np.where(halo_mask, np.minimum(mu, 0.34), mu)
            sink = np.where(water_mask, np.maximum(sink, 0.045), sink)
            surf = np.where(water_mask, 3, surf)
            surf = np.where(halo_mask, 2, surf)

            pts, faces = _make_water_disc_mesh(px, py, z_water, rx * 0.92, ry * 0.92, yaw, rng)
            water_pts.append(pts)
            water_faces.append(faces + v_off)
            v_off += len(pts)

            placed_xy.append((px, py))
            puddles_made += 1
            zones.append(
                {
                    "id": f"puddle_{puddles_made}",
                    "kind": "water_puddle",
                    "route_name": rname,
                    "station_s_m": round(s_m, 2),
                    "center_xy": [round(px, 2), round(py, 2)],
                    "rx_m": round(rx, 2),
                    "ry_m": round(ry, 2),
                    "depth_cm": round(depth_m * 100.0, 1),
                    "friction_mu": 0.24,
                }
            )

    # 2. Deep Mud Mires with Carved Dual Wheel/Foot Ruts
    muds_made = 0
    if enable_mud_mires and mud_budget > 0:
        for w_val, rname, px, py, yaw, hw, s_m in candidates:
            if muds_made >= mud_budget:
                break
            if not _far_enough(px, py, 10.5):
                continue
            rx = float(rng.uniform(2.0, 3.2))
            ry = float(min(hw * 0.92, rng.uniform(0.75, 1.05)))
            rut_depth = float(rng.uniform(0.035, 0.065))

            ca, sa = math.cos(-yaw), math.sin(-yaw)
            dx = X - px
            dy = Y - py
            lx = dx * ca - dy * sa
            ly = dx * sa + dy * ca
            r_ell = np.hypot(lx / rx, ly / ry)
            mud_w = 1.0 - smooth((r_ell - 0.45) / 0.75)

            # Dual wheel/leg tracks at ly = ±0.32 m inside the mud mire
            rut_track = np.exp(-((np.abs(ly) - 0.32) / 0.16) ** 2)
            z -= rut_depth * mud_w * (0.35 + 0.65 * rut_track)

            mud_mask = r_ell <= 1.05
            mud_mu = round(float(rng.uniform(0.18, 0.26)), 3)
            mud_sink = round(float(rng.uniform(0.068, 0.092)), 4)
            mu = np.where(mud_mask, np.minimum(mu, mud_mu), mu)
            sink = np.where(mud_mask, np.maximum(sink, mud_sink), sink)
            surf = np.where(mud_mask, 2, surf)

            placed_xy.append((px, py))
            muds_made += 1
            zones.append(
                {
                    "id": f"mud_mire_{muds_made}",
                    "kind": "deep_mud_mire",
                    "route_name": rname,
                    "station_s_m": round(s_m, 2),
                    "center_xy": [round(px, 2), round(py, 2)],
                    "rx_m": round(rx, 2),
                    "ry_m": round(ry, 2),
                    "rut_depth_cm": round(rut_depth * 100.0, 1),
                    "sinkage_cm": round(mud_sink * 100.0, 1),
                    "friction_mu": mud_mu,
                }
            )

    meshes: dict[str, MeshData] = {}
    if water_pts:
        meshes["water_puddles"] = MeshData(
            name="water_puddles",
            points=np.vstack(water_pts),
            faces=np.vstack(water_faces),
            collision=False,  # Zero-collision water surface so robot wheels/feet enter puddles naturally
            material_tag="water",
            static_friction=0.22,
            dynamic_friction=0.18,
        )

    return HazardLayerResult(
        heights_m=z.astype(np.float32),
        friction_mu=mu,
        sinkage_depth_m=sink,
        surface_class=surf,
        meshes=meshes,
        hazard_zones=zones,
    )
