"""Dual-layer vegetation & surface litter scatter (rigid trunks vs zero-collision Fake-Depth)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from ..schema import InstanceLayer, WorldPlan
from .rocks import (
    _WIND_DIR,
    _extract_junction_xy,
    _sample_barycentric,
    _sample_bilinear,
    _smooth,
)


def _fbm_grid(
    shape: tuple[int, int],
    sigmas: list[float],
    weights: list[float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Continuous multi-octave Gaussian-filtered noise for organic grove clustering."""
    acc = np.zeros(shape, dtype=np.float32)
    wsum = 0.0
    for sig, w in zip(sigmas, weights):
        if sig >= 18.0 and min(shape) >= 40:
            ds = max(2, int(sig // 8))
            sh = (max(8, shape[0] // ds + 2), max(8, shape[1] // ds + 2))
            base = rng.standard_normal(sh).astype(np.float32)
            blur = gaussian_filter(base, sig / ds, mode="reflect")
            yy = np.linspace(0.0, sh[0] - 1, shape[0], dtype=np.float32)
            xx = np.linspace(0.0, sh[1] - 1, shape[1], dtype=np.float32)
            gy, gx = np.meshgrid(yy, xx, indexing="ij")
            layer = map_coordinates(blur, (gy, gx), order=3, mode="nearest")
        else:
            base = rng.standard_normal(shape).astype(np.float32)
            layer = gaussian_filter(base, sig, mode="reflect")
        std = float(layer.std())
        if std > 1e-6:
            layer /= std
        acc += np.float32(w) * layer
        wsum += w
    return acc / max(wsum, 1e-6)


def _make_instance_layer(
    name: str,
    positions: list[tuple[float, float, float]],
    rotations_xyz: list[tuple[float, float, float]],
    scales: list[tuple[float, float, float]],
    proto_ids: list[int],
    *,
    collision: bool,
    category: str,
) -> InstanceLayer:
    if not positions:
        return InstanceLayer(
            name=name,
            positions=np.zeros((0, 3), dtype=np.float32),
            rotations_xyz=np.zeros((0, 3), dtype=np.float32),
            scales=np.zeros((0, 3), dtype=np.float32),
            proto_ids=np.zeros((0,), dtype=np.int32),
            collision=collision,
            category=category,
        )
    return InstanceLayer(
        name=name,
        positions=np.asarray(positions, dtype=np.float32),
        rotations_xyz=np.asarray(rotations_xyz, dtype=np.float32),
        scales=np.asarray(scales, dtype=np.float32),
        proto_ids=np.asarray(proto_ids, dtype=np.int32),
        collision=collision,
        category=category,
    )


def generate_vegetation(
    heights_m: np.ndarray,
    edge_sdf_m: np.ndarray,
    slope_deg: np.ndarray,
    junctions: list[dict[str, Any]],
    plan: WorldPlan,
    rng: np.random.Generator,
) -> dict[str, InstanceLayer]:
    """Generate dual-layer vegetation & surface litter instancing layers.

    Rigid collider layers (``collision=True``):
      - ``trees`` (``category="tree"``): kept outside trail corridor (``edge_sdf_m > 1.2 m``)
        and outside POI clearing zones.
      - ``snags`` (``category="snag"``): sparse standing deadwood outside trail corridor.

    Zero-collision Fake-Depth visual layers (``collision=False``):
      - ``shrubs`` (``category="shrub"``): cleared from trail tread and within ``2.6 m`` of
        every junction so Y-forks remain visually clear.
      - ``tussocks`` (``category="tussock"``): grass/sedge tufts kissing shoulders & islands.
      - ``pebbles`` (``category="pebble"``): 3-11 cm gravel along shoulders & slopes.
      - ``twigs`` (``category="twig"``): fallen litter near trees/shoulders.
    """
    spacing_m = float(plan.spacing_m)
    ny, nx = heights_m.shape
    map_w = (nx - 1) * spacing_m
    map_h = (ny - 1) * spacing_m
    recipe = plan.obstacles

    z_min = float(np.min(heights_m))
    z_span = max(float(np.max(heights_m)) - z_min, 1.0)
    junc_xy = _extract_junction_xy(junctions)

    grove_n = _fbm_grid(heights_m.shape, [48.0, 20.0], [0.68, 0.32], rng)

    def near_junction(x: float, y: float, min_dist: float) -> bool:
        if len(junc_xy) == 0:
            return False
        d = np.hypot(junc_xy[:, 0] - x, junc_xy[:, 1] - y)
        return bool(np.any(d < min_dist))

    def in_poi_zone(x: float, y: float, pad_m: float = 0.0) -> bool:
        for z in plan.zones:
            r = float(z.radius_m) + pad_m
            if math.hypot(x - float(z.center_xy[0]), y - float(z.center_xy[1])) < r:
                return True
        return False

    # ------------------------------------------------------------------
    # 1. Trees (collision=True, category="tree")
    # ------------------------------------------------------------------
    tree_target = max(0, int(recipe.tree_count))
    tree_pos: list[tuple[float, float, float]] = []
    tree_rot: list[tuple[float, float, float]] = []
    tree_scl: list[tuple[float, float, float]] = []
    tree_pid: list[int] = []
    tree_xy: list[tuple[float, float]] = []
    tree_wells: list[tuple[float, float, float]] = []

    margin_t = min(1.2, 0.1 * min(map_w, map_h))
    max_tree_att = max(2500, tree_target * 45)
    for _ in range(max_tree_att):
        if len(tree_pos) >= tree_target:
            break
        x = float(rng.uniform(margin_t, max(margin_t + 0.1, map_w - margin_t)))
        y = float(rng.uniform(margin_t, max(margin_t + 0.1, map_h - margin_t)))
        eu = float(_sample_bilinear(edge_sdf_m, x, y, spacing_m=spacing_m))
        if eu <= 1.2:
            continue
        if in_poi_zone(x, y, pad_m=0.35) or near_junction(x, y, 3.0):
            continue
        sl = float(_sample_bilinear(slope_deg, x, y, spacing_m=spacing_m))
        if sl > 31.5:
            continue
        z = float(_sample_barycentric(heights_m, x, y, spacing_m=spacing_m))
        z_rel = (z - z_min) / z_span
        alt_p = float(np.clip(1.0 - float(_smooth((z_rel - 0.62) / 0.45)), 0.15, 1.0))
        gv = float(_sample_bilinear(grove_n, x, y, spacing_m=spacing_m))
        grove_p = float(np.clip(0.64 + 0.30 * gv, 0.20, 0.98))
        if float(rng.random()) > alt_p * grove_p:
            continue

        base_scl = float(rng.uniform(0.66, 1.32)) * (0.55 + 0.48 * alt_p)
        # Keep larger crowns slightly farther from the trail edge
        if eu < (1.25 + 0.55 * base_scl):
            continue
        min_sp = 1.55 + 0.95 * base_scl
        if any(math.hypot(x - ox, y - oy) < min_sp for ox, oy in tree_xy):
            continue

        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        lean_x = float(_WIND_DIR[0] * rng.uniform(0.0, 0.05) + rng.normal(0.0, 0.02))
        lean_y = float(_WIND_DIR[1] * rng.uniform(0.0, 0.05) + rng.normal(0.0, 0.02))
        sz = base_scl * float(rng.uniform(0.92, 1.08))

        tree_pos.append((x, y, z - 0.12))
        tree_rot.append((lean_x, lean_y, yaw))
        tree_scl.append((base_scl, base_scl, sz))
        tree_pid.append(int(rng.integers(5)))
        tree_xy.append((x, y))
        tree_wells.append((x, y, 1.35 * base_scl + 0.45))

    # ------------------------------------------------------------------
    # 2. Snags (collision=True, category="snag")
    # ------------------------------------------------------------------
    snag_target = max(2, int(round(tree_target * 0.10))) if tree_target > 0 else 0
    snag_pos: list[tuple[float, float, float]] = []
    snag_rot: list[tuple[float, float, float]] = []
    snag_scl: list[tuple[float, float, float]] = []
    snag_pid: list[int] = []

    margin_s = min(1.8, 0.12 * min(map_w, map_h))
    for _ in range(max(400, snag_target * 60)):
        if len(snag_pos) >= snag_target:
            break
        x = float(rng.uniform(margin_s, max(margin_s + 0.1, map_w - margin_s)))
        y = float(rng.uniform(margin_s, max(margin_s + 0.1, map_h - margin_s)))
        eu = float(_sample_bilinear(edge_sdf_m, x, y, spacing_m=spacing_m))
        if eu <= 1.6:
            continue
        if in_poi_zone(x, y, pad_m=0.4) or near_junction(x, y, 3.2):
            continue
        sl = float(_sample_bilinear(slope_deg, x, y, spacing_m=spacing_m))
        if sl > 33.0:
            continue
        if any(math.hypot(x - ox, y - oy) < 2.0 for ox, oy in tree_xy):
            continue

        z = float(_sample_barycentric(heights_m, x, y, spacing_m=spacing_m))
        scl = float(rng.uniform(0.65, 1.20))
        snag_pos.append((x, y, z - 0.12))
        snag_rot.append(
            (
                float(rng.normal(0.03, 0.04)),
                float(rng.normal(-0.03, 0.04)),
                float(rng.uniform(0.0, 2.0 * math.pi)),
            )
        )
        snag_scl.append((scl, scl, scl * float(rng.uniform(0.90, 1.12))))
        snag_pid.append(int(rng.integers(2)))
        tree_xy.append((x, y))
        tree_wells.append((x, y, 1.0 * scl + 0.4))

    # ------------------------------------------------------------------
    # 3. Shrubs (collision=False, category="shrub")
    # ------------------------------------------------------------------
    shrub_target = max(0, int(recipe.shrub_count))
    shrub_pos: list[tuple[float, float, float]] = []
    shrub_rot: list[tuple[float, float, float]] = []
    shrub_scl: list[tuple[float, float, float]] = []
    shrub_pid: list[int] = []

    margin_sh = min(0.8, 0.08 * min(map_w, map_h))
    for _ in range(max(1800, shrub_target * 25)):
        if len(shrub_pos) >= shrub_target:
            break
        x = float(rng.uniform(margin_sh, max(margin_sh + 0.1, map_w - margin_sh)))
        y = float(rng.uniform(margin_sh, max(margin_sh + 0.1, map_h - margin_sh)))
        # Strictly clear trail tread AND 2.6 m radius around every junction!
        eu = float(_sample_bilinear(edge_sdf_m, x, y, spacing_m=spacing_m))
        if eu < float(rng.uniform(0.55, 1.15)):
            continue
        if near_junction(x, y, 2.65):
            continue
        if in_poi_zone(x, y, pad_m=-0.15):
            continue
        sl = float(_sample_bilinear(slope_deg, x, y, spacing_m=spacing_m))
        if sl > 35.0:
            continue
        z = float(_sample_barycentric(heights_m, x, y, spacing_m=spacing_m))
        z_rel = (z - z_min) / z_span
        alt_p = float(np.clip(1.0 - float(_smooth((z_rel - 0.72) / 0.40)), 0.20, 1.0))
        if float(rng.random()) > (0.15 + 0.85 * alt_p):
            continue

        scl = float(rng.uniform(0.55, 1.38)) * (0.62 + 0.42 * alt_p)
        shrub_pos.append((x, y, z - 0.05))
        shrub_rot.append(
            (
                float(rng.uniform(-0.08, 0.08)),
                float(rng.uniform(-0.08, 0.08)),
                float(rng.uniform(0.0, 2.0 * math.pi)),
            )
        )
        shrub_scl.append((scl, scl * float(rng.uniform(0.85, 1.15)), scl * float(rng.uniform(0.80, 1.10))))
        shrub_pid.append(int(rng.integers(3)))

    # ------------------------------------------------------------------
    # 4. Tussocks (collision=False, category="tussock")
    # ------------------------------------------------------------------
    tussock_target = max(0, int(recipe.tussock_count))
    tuss_pos: list[tuple[float, float, float]] = []
    tuss_rot: list[tuple[float, float, float]] = []
    tuss_scl: list[tuple[float, float, float]] = []
    tuss_pid: list[int] = []

    if tussock_target > 0:
        n_clusters = max(12, int(round(tussock_target / 6.0)))
        tuss_centers: list[tuple[float, float, float, int]] = []
        margin_tu = min(0.7, 0.06 * min(map_w, map_h))
        for _ in range(max(1200, n_clusters * 18)):
            if len(tuss_centers) >= n_clusters:
                break
            cx = float(rng.uniform(margin_tu, max(margin_tu + 0.1, map_w - margin_tu)))
            cy = float(rng.uniform(margin_tu, max(margin_tu + 0.1, map_h - margin_tu)))
            sl = float(_sample_bilinear(slope_deg, cx, cy, spacing_m=spacing_m))
            if sl > 34.0:
                continue
            eu = float(_sample_bilinear(edge_sdf_m, cx, cy, spacing_m=spacing_m))
            near_sh = 0.08 < eu < 2.1
            if not near_sh and (eu <= 0.08 or float(rng.random()) > 0.22):
                continue
            tuss_centers.append((cx, cy, float(rng.uniform(0.32, 0.88)), int(rng.integers(4, 10))))

        for cx, cy, spread, cnt in tuss_centers:
            if len(tuss_pos) >= tussock_target:
                break
            for _ in range(cnt):
                if len(tuss_pos) >= tussock_target:
                    break
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                r = abs(float(rng.normal(0.0, spread * 0.55)))
                x = cx + math.cos(ang) * r
                y = cy + math.sin(ang) * r
                if not (0.35 < x < map_w - 0.35 and 0.35 < y < map_h - 0.35):
                    continue
                if float(_sample_bilinear(edge_sdf_m, x, y, spacing_m=spacing_m)) < 0.05:
                    continue
                z = float(_sample_barycentric(heights_m, x, y, spacing_m=spacing_m))
                scl = float(rng.uniform(0.48, 1.25))
                tuss_pos.append((x, y, z - 0.02))
                tuss_rot.append(
                    (
                        float(rng.uniform(-0.10, 0.10)),
                        float(rng.uniform(-0.10, 0.10)),
                        float(rng.uniform(0.0, 2.0 * math.pi)),
                    )
                )
                tuss_scl.append((scl, scl, scl * float(rng.uniform(0.85, 1.20))))
                tuss_pid.append(int(rng.integers(3)))

    # ------------------------------------------------------------------
    # 5. Pebbles (collision=False, category="pebble", 3-11 cm gravel)
    # ------------------------------------------------------------------
    pebble_target = max(0, int(recipe.pebble_count))
    peb_pos: list[tuple[float, float, float]] = []
    peb_rot: list[tuple[float, float, float]] = []
    peb_scl: list[tuple[float, float, float]] = []
    peb_pid: list[int] = []

    if pebble_target > 0:
        margin_p = min(0.4, 0.04 * min(map_w, map_h))
        for _ in range(max(2000, pebble_target * 6)):
            if len(peb_pos) >= pebble_target:
                break
            px = float(rng.uniform(margin_p, max(margin_p + 0.1, map_w - margin_p)))
            py = float(rng.uniform(margin_p, max(margin_p + 0.1, map_h - margin_p)))
            eu = float(_sample_bilinear(edge_sdf_m, px, py, spacing_m=spacing_m))
            sl = float(_sample_bilinear(slope_deg, px, py, spacing_m=spacing_m))
            on_shoulder_or_slope = (-0.50 < eu < 1.55) or (sl > 19.0)
            if not on_shoulder_or_slope and float(rng.random()) > 0.18:
                continue
            pz = float(_sample_barycentric(heights_m, px, py, spacing_m=spacing_m))
            sx = float(rng.uniform(0.030, 0.110))
            sy = sx * float(rng.uniform(0.55, 0.95))
            sz = sx * float(rng.uniform(0.28, 0.60))
            peb_pos.append((px, py, pz + sz * 0.24))
            peb_rot.append(
                (
                    float(rng.uniform(-0.38, 0.38)),
                    float(rng.uniform(-0.38, 0.38)),
                    float(rng.uniform(0.0, 2.0 * math.pi)),
                )
            )
            peb_scl.append((sx, sy, sz))
            peb_pid.append(int(rng.integers(6)))

    # ------------------------------------------------------------------
    # 6. Twigs (collision=False, category="twig")
    # ------------------------------------------------------------------
    twig_target = max(0, int(recipe.twig_count))
    twig_pos: list[tuple[float, float, float]] = []
    twig_rot: list[tuple[float, float, float]] = []
    twig_scl: list[tuple[float, float, float]] = []
    twig_pid: list[int] = []

    if twig_target > 0:
        margin_tw = min(0.4, 0.04 * min(map_w, map_h))
        if tree_wells:
            tw_arr = np.asarray(tree_wells, dtype=np.float64)
            for _ in range(max(1200, twig_target * 3)):
                if len(twig_pos) >= twig_target:
                    break
                ti = int(rng.integers(len(tw_arr)))
                tx, ty, tr = float(tw_arr[ti, 0]), float(tw_arr[ti, 1]), float(tw_arr[ti, 2])
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                r = abs(float(rng.normal(0.0, tr * 1.15)))
                px, py = tx + math.cos(ang) * r, ty + math.sin(ang) * r
                if not (margin_tw < px < map_w - margin_tw and margin_tw < py < map_h - margin_tw):
                    continue
                pz = float(_sample_barycentric(heights_m, px, py, spacing_m=spacing_m))
                scl = float(rng.uniform(0.65, 1.65))
                twig_pos.append((px, py, pz + 0.008))
                twig_rot.append(
                    (
                        float(rng.uniform(-0.12, 0.12)),
                        float(rng.uniform(-0.12, 0.12)),
                        float(rng.uniform(0.0, 2.0 * math.pi)),
                    )
                )
                twig_scl.append((scl, scl, scl))
                twig_pid.append(int(rng.integers(3)))
        else:
            # Fallback if tree_count == 0: sparse shoulder litter
            for _ in range(max(800, twig_target * 4)):
                if len(twig_pos) >= twig_target:
                    break
                px = float(rng.uniform(margin_tw, max(margin_tw + 0.1, map_w - margin_tw)))
                py = float(rng.uniform(margin_tw, max(margin_tw + 0.1, map_h - margin_tw)))
                eu = float(_sample_bilinear(edge_sdf_m, px, py, spacing_m=spacing_m))
                if eu < 0.0 and float(rng.random()) > 0.2:
                    continue
                pz = float(_sample_barycentric(heights_m, px, py, spacing_m=spacing_m))
                scl = float(rng.uniform(0.65, 1.55))
                twig_pos.append((px, py, pz + 0.008))
                twig_rot.append(
                    (
                        float(rng.uniform(-0.12, 0.12)),
                        float(rng.uniform(-0.12, 0.12)),
                        float(rng.uniform(0.0, 2.0 * math.pi)),
                    )
                )
                twig_scl.append((scl, scl, scl))
                twig_pid.append(int(rng.integers(3)))

    return {
        "trees": _make_instance_layer(
            "trees", tree_pos, tree_rot, tree_scl, tree_pid, collision=True, category="tree"
        ),
        "snags": _make_instance_layer(
            "snags", snag_pos, snag_rot, snag_scl, snag_pid, collision=True, category="snag"
        ),
        "shrubs": _make_instance_layer(
            "shrubs", shrub_pos, shrub_rot, shrub_scl, shrub_pid, collision=False, category="shrub"
        ),
        "tussocks": _make_instance_layer(
            "tussocks", tuss_pos, tuss_rot, tuss_scl, tuss_pid, collision=False, category="tussock"
        ),
        "pebbles": _make_instance_layer(
            "pebbles", peb_pos, peb_rot, peb_scl, peb_pid, collision=False, category="pebble"
        ),
        "twigs": _make_instance_layer(
            "twigs", twig_pos, twig_rot, twig_scl, twig_pid, collision=False, category="twig"
        ),
    }
