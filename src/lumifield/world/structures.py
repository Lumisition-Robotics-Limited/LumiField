"""Procedural outdoor field structures: timber boardwalks, junction cairns/signposts, camp stone pads & task props."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from ..core.math_utils import sample_bilinear
from ..schema import MeshData, RouteData, WorldPlan


@dataclass
class StructuresResult:
    """Generated field structure meshes and semantic landmark/task-prop records."""

    meshes: dict[str, MeshData] = field(default_factory=dict)
    landmarks: list[dict[str, Any]] = field(default_factory=list)
    task_props: dict[str, Any] = field(default_factory=dict)


def _box_mesh(
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
    yaw: float = 0.0,
    pitch: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned box centered at (0,0,0) rotated by pitch (Y) then yaw (Z) and translated to (cx,cy,cz)."""
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    local = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    cp, sp = math.cos(pitch), math.sin(pitch)
    cyw, syw = math.cos(yaw), math.sin(yaw)
    # Pitch around local Y, then yaw around world Z
    x1 = local[:, 0] * cp + local[:, 2] * sp
    y1 = local[:, 1]
    z1 = -local[:, 0] * sp + local[:, 2] * cp

    xw = x1 * cyw - y1 * syw + cx
    yw = x1 * syw + y1 * cyw + cy
    zw = z1 + cz

    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom
            [4, 5, 6], [4, 6, 7],  # top
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [1, 2, 6], [1, 6, 5],  # +x
            [3, 0, 4], [3, 4, 7],  # -x
        ],
        dtype=np.int32,
    )
    return np.column_stack((xw, yw, zw)).astype(np.float32), faces


def _disc_stone(
    cx: float,
    cy: float,
    z_bot: float,
    radius: float,
    thickness: float,
    rng: np.random.Generator,
    sides: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Flat irregular stacked stone disc for alpine trail cairns."""
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False) + rng.uniform(-0.14, 0.14, sides)
    rad = radius * rng.uniform(0.84, 1.12, sides)
    pts: list[tuple[float, float, float]] = []
    for a, r in zip(ang, rad):
        pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r, z_bot))
    for a, r in zip(ang, rad):
        pts.append((cx + math.cos(a) * r * 0.90, cy + math.sin(a) * r * 0.90, z_bot + thickness))
    pts.append((cx, cy, z_bot))
    pts.append((cx, cy, z_bot + thickness))
    bot_c, top_c = 2 * sides, 2 * sides + 1
    faces: list[tuple[int, int, int]] = []
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((i, j, sides + j))
        faces.append((i, sides + j, sides + i))
        faces.append((bot_c, j, i))
        faces.append((top_c, sides + i, sides + j))
    return np.asarray(pts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    if not parts:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    pts_all: list[np.ndarray] = []
    faces_all: list[np.ndarray] = []
    off = 0
    for pts, faces in parts:
        pts_all.append(pts)
        faces_all.append(faces + off)
        off += len(pts)
    return np.vstack(pts_all).astype(np.float32), np.vstack(faces_all).astype(np.int32)


def _min_route_dist(px: float, py: float, routes: list[RouteData]) -> float:
    best = float("inf")
    for rt in routes:
        if len(rt.xy_m) == 0:
            continue
        d = float(np.min(np.hypot(rt.xy_m[:, 0] - px, rt.xy_m[:, 1] - py)))
        if d < best:
            best = d
    return best


def synthesize_field_structures(
    heights_m: np.ndarray,
    routes: list[RouteData],
    junctions: list[dict[str, Any]],
    hazard_zones: list[dict[str, Any]],
    plan: WorldPlan,
    rng: np.random.Generator,
) -> StructuresResult:
    """Build timber boardwalks, junction cairns/signposts, camp stone pads & Task 03 supply box."""
    sp = float(plan.spacing_m)
    req_half = 0.5 * float(plan.embodiment.footprint_width_m) + float(plan.embodiment.clearance_margin_m)
    landmarks: list[dict[str, Any]] = []
    meshes: dict[str, MeshData] = {}
    task_props: dict[str, Any] = {}

    # 1. Timber Boardwalk / Drainage Crossing Deck (placed on one gentle wet or secondary stretch)
    bw_parts: list[tuple[np.ndarray, np.ndarray]] = []
    bw_placed = False
    preferred_routes = sorted(routes, key=lambda r: (0 if r.tier in ("secondary", "bypass") else 1, -r.length_m))
    for rt in preferred_routes:
        if bw_placed or len(rt.xy_m) < 20:
            continue
        # Search for a gentle ~4.0 m segment away from junctions
        best_idx = -1
        best_score = float("inf")
        for idx in range(8, len(rt.xy_m) - 8, 4):
            px, py = float(rt.xy_m[idx, 0]), float(rt.xy_m[idx, 1])
            if px < 8.0 or px > plan.width_m - 8.0 or py < 8.0 or py > plan.height_m - 8.0:
                continue
            if any(math.hypot(px - float(j["xy"][0]), py - float(j["xy"][1])) < 5.5 for j in junctions if "xy" in j):
                continue
            g = abs(float(rt.grade_deg[idx]))
            c = abs(float(rt.cross_slope_deg[idx]))
            if g > 7.0 or c > 6.5:
                continue
            score = g + c
            if score < best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0:
            continue

        cx, cy = float(rt.xy_m[best_idx, 0]), float(rt.xy_m[best_idx, 1])
        cz = float(sample_bilinear(heights_m, cx, cy, spacing=sp))
        p_prev = rt.xy_m[max(0, best_idx - 3)]
        p_next = rt.xy_m[min(len(rt.xy_m) - 1, best_idx + 3)]
        dx, dy = float(p_next[0] - p_prev[0]), float(p_next[1] - p_prev[1])
        seg_len = max(math.hypot(dx, dy), 1e-6)
        yaw = math.atan2(dy, dx)
        dz = float(sample_bilinear(heights_m, float(p_next[0]), float(p_next[1]), spacing=sp)) - float(
            sample_bilinear(heights_m, float(p_prev[0]), float(p_prev[1]), spacing=sp)
        )
        pitch = -math.atan2(dz, seg_len)  # Positive pitch tilts +X down in _box_mesh

        deck_len = 4.2
        deck_w = max(1.45, float(rt.half_width_m[best_idx]) * 1.55)
        ca, sa = math.cos(yaw), math.sin(yaw)

        # Twin longitudinal stringer beams seated into soil
        for side in (-0.36 * deck_w, 0.36 * deck_w):
            sx = cx - side * sa
            sy = cy + side * ca
            bw_parts.append(_box_mesh(sx, sy, cz - 0.01, deck_len, 0.11, 0.10, yaw=yaw, pitch=pitch))

        # 18 crosswise timber planks flush just ~4 cm above ground (step-over friendly entry)
        n_planks = 18
        for k in range(n_planks):
            u = -0.48 * deck_len + (k / max(1, n_planks - 1)) * (0.96 * deck_len)
            px_k = cx + u * ca
            py_k = cy + u * sa
            pz_k = float(sample_bilinear(heights_m, px_k, py_k, spacing=sp)) + 0.032
            bw_parts.append(_box_mesh(px_k, py_k, pz_k, 0.185, deck_w, 0.038, yaw=yaw, pitch=pitch))

        # Low outer toe-curbs along edges (outside robot swept path!)
        for side in (-0.47 * deck_w, 0.47 * deck_w):
            sx = cx - side * sa
            sy = cy + side * ca
            bw_parts.append(_box_mesh(sx, sy, cz + 0.065, deck_len * 0.94, 0.06, 0.055, yaw=yaw, pitch=pitch))

        bw_placed = True
        landmarks.append(
            {
                "id": "boardwalk_1",
                "kind": "timber_boardwalk",
                "route_name": rt.name,
                "center_xy": [round(cx, 2), round(cy, 2)],
                "length_m": deck_len,
                "width_m": round(deck_w, 2),
                "yaw_deg": round(math.degrees(yaw), 1),
            }
        )

    if bw_parts:
        pts, faces = _merge_parts(bw_parts)
        meshes["timber_boardwalk"] = MeshData(
            name="timber_boardwalk",
            points=pts,
            faces=faces,
            collision=True,
            material_tag="wood",
            static_friction=0.74,
            dynamic_friction=0.64,
        )

    # 2. Junction Wooden Signposts & Stacked Alpine Stone Cairns (strictly outside swept corridor!)
    sign_parts: list[tuple[np.ndarray, np.ndarray]] = []
    cairn_parts: list[tuple[np.ndarray, np.ndarray]] = []
    for j_idx, junc in enumerate(junctions[:3]):
        if "xy" not in junc:
            continue
        jx, jy = float(junc["xy"][0]), float(junc["xy"][1])
        # Probe radial offsets around junction to find a safe shoulder position >= req_half + 1.15 m from ALL routes
        placed_pt: tuple[float, float, float] | None = None
        for ang_deg in range(0, 360, 30):
            ang = math.radians(ang_deg + 15 * j_idx)
            for rad in (2.3, 2.8, 3.3):
                tx = jx + rad * math.cos(ang)
                ty = jy + rad * math.sin(ang)
                if tx < 3.0 or tx > plan.width_m - 3.0 or ty < 3.0 or ty > plan.height_m - 3.0:
                    continue
                if _min_route_dist(tx, ty, routes) >= req_half + 1.05:
                    placed_pt = (tx, ty, ang)
                    break
            if placed_pt is not None:
                break
        if placed_pt is None:
            continue

        lx, ly, lang = placed_pt
        lz = float(sample_bilinear(heights_m, lx, ly, spacing=sp))

        if j_idx == 0:
            # Rustic wooden trail signpost (post + directional blade)
            sign_parts.append(_box_mesh(lx, ly, lz + 0.62, 0.11, 0.11, 1.55, yaw=lang))
            arm_yaw = lang + 0.6
            sign_parts.append(
                _box_mesh(
                    lx + 0.24 * math.cos(arm_yaw),
                    ly + 0.24 * math.sin(arm_yaw),
                    lz + 1.18,
                    0.56,
                    0.04,
                    0.15,
                    yaw=arm_yaw,
                )
            )
            landmarks.append(
                {
                    "id": f"signpost_{j_idx}",
                    "kind": "trail_signpost",
                    "junction_id": junc.get("id", f"j_{j_idx}"),
                    "xy": [round(lx, 2), round(ly, 2)],
                    "z_m": round(lz, 3),
                }
            )
        else:
            # Stacked 4-tier stone trail cairn
            cur_z = lz - 0.04
            for tier, (rad_m, thk_m) in enumerate(((0.32, 0.13), (0.24, 0.11), (0.17, 0.095), (0.11, 0.08))):
                ox = float(rng.uniform(-0.025, 0.025))
                oy = float(rng.uniform(-0.025, 0.025))
                cairn_parts.append(_disc_stone(lx + ox, ly + oy, cur_z, rad_m, thk_m, rng))
                cur_z += thk_m * 0.90
            landmarks.append(
                {
                    "id": f"cairn_{j_idx}",
                    "kind": "stone_cairn",
                    "junction_id": junc.get("id", f"j_{j_idx}"),
                    "xy": [round(lx, 2), round(ly, 2)],
                    "z_m": round(lz, 3),
                }
            )

    if sign_parts:
        pts, faces = _merge_parts(sign_parts)
        meshes["trail_signposts"] = MeshData(
            name="trail_signposts",
            points=pts,
            faces=faces,
            collision=True,
            material_tag="wood",
            static_friction=0.72,
            dynamic_friction=0.62,
        )
    if cairn_parts:
        pts, faces = _merge_parts(cairn_parts)
        meshes["trail_cairns"] = MeshData(
            name="trail_cairns",
            points=pts,
            faces=faces,
            collision=True,
            material_tag="rock",
            static_friction=0.78,
            dynamic_friction=0.68,
        )

    # 3. Camp Clearing Stone Pad & Rigid Red Supply Box (Task 03 Mobile Manipulation Props)
    camp_zone = next((z for z in plan.zones if z.kind in ("clearing", "overlook", "camp")), plan.zones[0] if plan.zones else None)
    if camp_zone is not None:
        zx, zy = float(camp_zone.center_xy[0]), float(camp_zone.center_xy[1])
        # Keep camp pad clear of active trail centerlines
        if _min_route_dist(zx, zy, routes) < req_half + 1.2:
            # Offset slightly into clearing margin
            zx = min(plan.width_m - 5.0, max(5.0, zx + 2.2))
            zy = min(plan.height_m - 5.0, max(5.0, zy + 1.8))

        pad_x, pad_y = zx, zy
        pad_z = float(sample_bilinear(heights_m, pad_x, pad_y, spacing=sp))
        box_x, box_y = min(plan.width_m - 3.0, pad_x + 1.65), pad_y
        box_z = float(sample_bilinear(heights_m, box_x, box_y, spacing=sp))

        # Fitted flat stone target pad (1.20 x 1.20 x 0.12 m, embedded 6 cm into ground)
        pad_pts, pad_faces = _box_mesh(pad_x, pad_y, pad_z + 0.01, 1.20, 1.20, 0.12, yaw=0.22)
        meshes["camp_stone_pad"] = MeshData(
            name="camp_stone_pad",
            points=pad_pts,
            faces=pad_faces,
            collision=True,
            material_tag="stone_pad",
            static_friction=0.80,
            dynamic_friction=0.70,
        )

        # Rigid Red Supply Box (0.36 x 0.26 x 0.22 m — Task 03 graspable prop)
        box_pts, box_faces = _box_mesh(box_x, box_y, box_z + 0.11, 0.36, 0.26, 0.22, yaw=-0.35)
        meshes["supply_box"] = MeshData(
            name="supply_box",
            points=box_pts,
            faces=box_faces,
            collision=True,
            material_tag="supply_box_red",
            static_friction=0.76,
            dynamic_friction=0.65,
        )

        task_props = {
            "zone_name": camp_zone.name,
            "supply_box": {
                "prim_path": "/World/Physics/Obstacles/supply_box",
                "size_xyz_m": [0.36, 0.26, 0.22],
                "position_xyz_m": [round(box_x, 3), round(box_y, 3), round(box_z + 0.11, 3)],
                "mass_kg": 2.4,
            },
            "target_stone_pad": {
                "prim_path": "/World/Physics/Obstacles/camp_stone_pad",
                "size_xyz_m": [1.20, 1.20, 0.12],
                "position_xyz_m": [round(pad_x, 3), round(pad_y, 3), round(pad_z + 0.07, 3)],
            },
        }
        landmarks.append(
            {
                "id": "camp_supply_station",
                "kind": "manipulation_station",
                "zone_name": camp_zone.name,
                "supply_box_xy": [round(box_x, 2), round(box_y, 2)],
                "target_pad_xy": [round(pad_x, 2), round(pad_y, 2)],
            }
        )

    return StructuresResult(meshes=meshes, landmarks=landmarks, task_props=task_props)
