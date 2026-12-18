"""T0 -> T1 dynamic world mutation engine (blockage injection, rockfall, layer re-seed)."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np

from ..pipeline import build_scene
from ..schema import MeshData, SceneData
from ..traversability import compute_cost_field_for_scene, plan_path_astar_25d
from ..variation import SeedSpec, array_sha256


@dataclass
class MutationReport:
    """Quantitative T0 -> T1 delta summary verifying terrain preservation & detour impact."""

    mutation_kind: str
    t0_scene_id: str
    t1_scene_id: str
    terrain_preserved: bool
    t0_heights_sha256: str
    t1_heights_sha256: str
    injected_hazards: list[dict[str, Any]] = field(default_factory=list)
    route_detour_deltas: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _make_fallen_log_mesh(
    cx: float,
    cy: float,
    cz: float,
    yaw_rad: float,
    length_m: float,
    radius_m: float,
) -> MeshData:
    """Create a rigid horizontal fallen-log cylinder mesh across a trail corridor."""
    n_ring = 10
    n_len = 4
    us = np.linspace(-0.5 * length_m, 0.5 * length_m, n_len)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)

    verts: list[list[float]] = []
    for u in us:
        for th in thetas:
            ly = radius_m * math.cos(th)
            lz = radius_m * math.sin(th) + radius_m * 0.72
            wx = cx + u * ca - ly * sa
            wy = cy + u * sa + ly * ca
            wz = cz + lz
            verts.append([wx, wy, wz])

    faces: list[list[int]] = []
    for i in range(n_len - 1):
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            a = i * n_ring + j
            b = i * n_ring + jn
            c = (i + 1) * n_ring + jn
            d = (i + 1) * n_ring + j
            faces.append([a, b, c])
            faces.append([a, c, d])

    return MeshData(
        name="t1_injected_fallen_log",
        points=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        collision=True,
        material_tag="wood_deadfall",
        static_friction=0.68,
        dynamic_friction=0.58,
    )


def mutate_scene_t1(
    t0_scene: SceneData,
    *,
    kind: str = "fallen_log_blockage",
    route_name: str | None = None,
    station_frac: float = 0.50,
    mutation_seed: int = 99173,
    difficulty: float | str | None = None,
) -> tuple[SceneData, MutationReport]:
    """Fork a nominal T0 ``SceneData`` into a mutated T1 scenario on identical base terrain.

    Supported mutation kinds:
      - ``fallen_log_blockage``: Injects a rigid fallen timber blockage across the chosen
        route station and measures exact 2.5D A* detour delta (T0 vs T1).
      - ``rockfall_cluster``: Injects a deterministic rigid boulder cluster onto a trail
        shoulder / corridor edge without modifying terrain elevation.
      - ``obstacle_reseed``: Rebuilds obstacles/vegetation with an isolated ``obstacle_seed``
        while preserving ``base_heights_m`` and carved ``heights_m`` bit-for-bit.
      - ``difficulty_escalation``: Escalates difficulty profile while keeping terrain seed fixed.
    """
    t0_hash = array_sha256(t0_scene.heights_m)
    kind_norm = kind.strip().lower()

    if kind_norm == "obstacle_reseed":
        ss = SeedSpec(
            master_seed=t0_scene.seed,
            obstacle_seed=int(mutation_seed),
            vegetation_seed=int(mutation_seed) + 17,
        )
        t1 = build_scene(t0_scene.world_plan, seed_spec=ss)
        t1.scene_id = f"{t0_scene.scene_id}_t1_reseed_{mutation_seed}"
        t1.metadata["t1_mutation"] = {"kind": kind_norm, "mutation_seed": int(mutation_seed)}
        t1_hash = array_sha256(t1.heights_m)
        return t1, MutationReport(
            mutation_kind=kind_norm,
            t0_scene_id=t0_scene.scene_id,
            t1_scene_id=t1.scene_id,
            terrain_preserved=(t0_hash == t1_hash),
            t0_heights_sha256=t0_hash,
            t1_heights_sha256=t1_hash,
            injected_hazards=[{"kind": "obstacle_reseed", "obstacle_seed": int(mutation_seed)}],
        )

    if kind_norm == "difficulty_escalation":
        t1 = build_scene(
            t0_scene.world_plan,
            seed=t0_scene.seed,
            difficulty=difficulty if difficulty is not None else "hard",
        )
        t1.scene_id = f"{t0_scene.scene_id}_t1_diff"
        t1.metadata["t1_mutation"] = {"kind": kind_norm, "difficulty": difficulty or "hard"}
        t1_hash = array_sha256(t1.heights_m)
        return t1, MutationReport(
            mutation_kind=kind_norm,
            t0_scene_id=t0_scene.scene_id,
            t1_scene_id=t1.scene_id,
            terrain_preserved=(t0_hash == t1_hash),
            t0_heights_sha256=t0_hash,
            t1_heights_sha256=t1_hash,
            injected_hazards=[{"kind": "difficulty_escalation", "difficulty": difficulty or "hard"}],
        )

    # In-place geometric fork preserving exact terrain grids
    t1 = copy.deepcopy(t0_scene)
    t1.scene_id = f"{t0_scene.scene_id}_t1_{kind_norm}"

    # Select target route & station
    if not t1.routes:
        raise ValueError("Cannot inject route hazard into a scene with no routes")
    target_rt = next((r for r in t1.routes if r.name == route_name), t1.routes[0])
    frac = float(np.clip(station_frac, 0.15, 0.85))
    idx = int(round(frac * (len(target_rt.xy_m) - 1)))
    idx = max(1, min(len(target_rt.xy_m) - 2, idx))

    cx, cy = float(target_rt.xy_m[idx, 0]), float(target_rt.xy_m[idx, 1])
    cz = float(target_rt.z_m[idx])
    tang = target_rt.xy_m[min(len(target_rt.xy_m) - 1, idx + 1)] - target_rt.xy_m[max(0, idx - 1)]
    tang_yaw = math.atan2(float(tang[1]), float(tang[0]))
    perp_yaw = tang_yaw + 0.5 * math.pi

    injected: list[dict[str, Any]] = []
    if kind_norm == "fallen_log_blockage":
        half_w = float(target_rt.half_width_m[idx])
        log_len = max(2.8, 2.5 * half_w)
        log_rad = max(0.28, float(t1.world_plan.embodiment.step_over_height_m) + 0.16)
        log_mesh = _make_fallen_log_mesh(cx, cy, cz, perp_yaw, log_len, log_rad)
        t1.meshes[log_mesh.name] = log_mesh

        # Stamp 5 overlapping rigid footprints spanning the fallen trunk so A* & Nav2 see the barrier
        ca, sa = math.cos(perp_yaw), math.sin(perp_yaw)
        for k, u in enumerate(np.linspace(-0.42 * log_len, 0.42 * log_len, 5)):
            fx = cx + float(u) * ca
            fy = cy + float(u) * sa
            fp = {
                "id": f"t1_fallen_log_{k}",
                "kind": "fallen_log_blockage",
                "cx": round(fx, 3),
                "cy": round(fy, 3),
                "center_xy": [round(fx, 3), round(fy, 3)],
                "radius_m": round(log_rad * 1.15, 3),
                "height_m": round(log_rad * 1.85, 3),
                "collision": True,
                "t1_injected": True,
            }
            t1.rock_footprints.append(fp)
        injected.append(
            {
                "kind": "fallen_log_blockage",
                "route_name": target_rt.name,
                "station_s_m": round(float(target_rt.s_m[idx]), 2),
                "center_xy": [round(cx, 2), round(cy, 2)],
                "length_m": round(log_len, 2),
                "height_m": round(log_rad * 1.85, 2),
            }
        )
    elif kind_norm == "rockfall_cluster":
        rng = np.random.default_rng(int(mutation_seed))
        for k in range(5):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(rng.uniform(0.15, 1.35))
            fx = cx + dist * math.cos(ang)
            fy = cy + dist * math.sin(ang)
            rad = float(rng.uniform(0.28, 0.52))
            h_m = float(rng.uniform(0.32, 0.62))
            fp = {
                "id": f"t1_rockfall_{k}",
                "kind": "rockfall_boulder",
                "cx": round(fx, 3),
                "cy": round(fy, 3),
                "center_xy": [round(fx, 3), round(fy, 3)],
                "radius_m": round(rad, 3),
                "height_m": round(h_m, 3),
                "collision": True,
                "t1_injected": True,
            }
            t1.rock_footprints.append(fp)
            injected.append(fp)
    else:
        raise ValueError(
            f"Unsupported mutation kind {kind!r}. Choose from: "
            "fallen_log_blockage, rockfall_cluster, obstacle_reseed, difficulty_escalation"
        )

    # Measure exact T0 vs T1 2.5D A* replanning detour delta on the affected route
    tf_t0 = compute_cost_field_for_scene(t0_scene, plan_spacing_m=0.50)
    tf_t1 = compute_cost_field_for_scene(t1, plan_spacing_m=0.50)

    deltas: dict[str, dict[str, Any]] = {}
    for rt in [target_rt]:
        s_xy = (float(rt.xy_m[0, 0]), float(rt.xy_m[0, 1]))
        g_xy = (float(rt.xy_m[-1, 0]), float(rt.xy_m[-1, 1]))
        r0 = plan_path_astar_25d(tf_t0, s_xy, g_xy, grade_margin_factor=1.12, cross_slope_margin_factor=1.25)
        r1 = plan_path_astar_25d(tf_t1, s_xy, g_xy, grade_margin_factor=1.12, cross_slope_margin_factor=1.25)
        deltas[rt.name] = {
            "t0_reachable": r0.reachable,
            "t1_reachable": r1.reachable,
            "t0_length_m": round(r0.length_m, 2),
            "t1_length_m": round(r1.length_m, 2),
            "detour_delta_m": round(r1.length_m - r0.length_m, 2) if (r0.reachable and r1.reachable) else None,
            "t0_cost": round(r0.total_cost, 2) if math.isfinite(r0.total_cost) else None,
            "t1_cost": round(r1.total_cost, 2) if math.isfinite(r1.total_cost) else None,
        }

    t1.metadata["t1_mutation"] = {
        "kind": kind_norm,
        "parent_scene_id": t0_scene.scene_id,
        "injected_hazards": injected,
        "route_detour_deltas": deltas,
    }
    t1_hash = array_sha256(t1.heights_m)

    return t1, MutationReport(
        mutation_kind=kind_norm,
        t0_scene_id=t0_scene.scene_id,
        t1_scene_id=t1.scene_id,
        terrain_preserved=(t0_hash == t1_hash),
        t0_heights_sha256=t0_hash,
        t1_heights_sha256=t1_hash,
        injected_hazards=injected,
        route_detour_deltas=deltas,
    )
