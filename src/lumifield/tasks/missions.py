"""Embodied Task 01-03 Mission & 6-DoF Reference Trajectory Generator."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..core.math_utils import sample_bilinear, terrain_slope_grad
from ..schema import SceneData
from ..traversability import compute_cost_field_for_scene, plan_path_astar_25d
from .rollout import run_closed_loop_rollout


def _sample_6dof_trajectory(scene: SceneData, path_xy: np.ndarray) -> np.ndarray:
    """Convert 2D metric path into (N, 8) array: [x, y, z, roll, pitch, yaw, mu, sinkage_m]."""
    pts = np.asarray(path_xy, dtype=np.float64)
    if len(pts) < 2:
        return np.zeros((0, 8), dtype=np.float32)

    sp = float(scene.spacing_m)
    gx, gy, _ = terrain_slope_grad(scene.heights_m, spacing=sp)
    mu_grid = scene.extra_grids.get("friction_mu")
    sink_grid = scene.extra_grids.get("sinkage_depth_m")

    rows: list[list[float]] = []
    for i in range(len(pts)):
        x, y = float(pts[i, 0]), float(pts[i, 1])
        j = min(len(pts) - 1, i + 1) if i < len(pts) - 1 else max(0, i - 1)
        dx = float(pts[j, 0] - pts[i, 0]) if i < len(pts) - 1 else float(pts[i, 0] - pts[j, 0])
        dy = float(pts[j, 1] - pts[i, 1]) if i < len(pts) - 1 else float(pts[i, 1] - pts[j, 1])
        yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-6 else 0.0

        z = float(sample_bilinear(scene.heights_m, x, y, spacing=sp))
        dz_dx = float(sample_bilinear(gx, x, y, spacing=sp))
        dz_dy = float(sample_bilinear(gy, x, y, spacing=sp))
        ca, sa = math.cos(yaw), math.sin(yaw)
        # Longitudinal pitch & lateral roll from terrain gradient projected onto robot frame
        pitch = -math.atan(ca * dz_dx + sa * dz_dy)
        roll = math.atan(-sa * dz_dx + ca * dz_dy)
        mu = float(sample_bilinear(mu_grid, x, y, spacing=sp)) if mu_grid is not None else 0.65
        sink = float(sample_bilinear(sink_grid, x, y, spacing=sp)) if sink_grid is not None else 0.01
        rows.append([x, y, z, roll, pitch, yaw, mu, sink])

    return np.asarray(rows, dtype=np.float32)


def generate_embodied_task_pack(
    scene: SceneData,
    out_dir: str | Path | None = None,
    *,
    run_rollouts: bool = True,
) -> dict[str, Any]:
    """Generate Task 01 (All-Terrain), Task 02 (Dynamic VLN T0->T1), and Task 03 (Mobile Manip)."""
    if not scene.routes:
        raise ValueError("Scene must contain at least one route to generate embodied tasks")

    main_rt = scene.routes[0]
    start_xy = (float(main_rt.xy_m[0, 0]), float(main_rt.xy_m[0, 1]))
    goal_xy = (float(main_rt.xy_m[-1, 0]), float(main_rt.xy_m[-1, 1]))

    tf_t0 = compute_cost_field_for_scene(scene, plan_spacing_m=0.50)
    astar_t0 = plan_path_astar_25d(tf_t0, start_xy, goal_xy, grade_margin_factor=1.12, cross_slope_margin_factor=1.25)
    t0_path = astar_t0.path_xy if astar_t0.reachable and len(astar_t0.path_xy) >= 2 else main_rt.xy_m
    traj_t0_6dof = _sample_6dof_trajectory(scene, t0_path)

    # Task 01: All-Terrain Locomotion across T0 scene
    task01: dict[str, Any] = {
        "task_id": "task01_all_terrain_locomotion",
        "scene_id": scene.scene_id,
        "biome": scene.world_plan.biome,
        "route_name": main_rt.name,
        "start_xy": [round(start_xy[0], 2), round(start_xy[1], 2)],
        "goal_xy": [round(goal_xy[0], 2), round(goal_xy[1], 2)],
        "reference_length_m": round(astar_t0.length_m, 2),
        "waypoints_count": int(len(traj_t0_6dof)),
        "hazard_count": len(scene.metadata.get("hazard_zones", [])),
    }

    # Task 02: Dynamic Wild VLN (T0 -> T1 fallen_log_blockage replanning)
    from ..agent.mutator import mutate_scene_t1

    t1_scene, mut_rep = mutate_scene_t1(scene, kind="fallen_log_blockage", route_name=main_rt.name, station_frac=0.50)
    tf_t1 = compute_cost_field_for_scene(t1_scene, plan_spacing_m=0.50)
    astar_t1 = plan_path_astar_25d(tf_t1, start_xy, goal_xy, grade_margin_factor=1.12, cross_slope_margin_factor=1.25)
    t1_path = astar_t1.path_xy if astar_t1.reachable and len(astar_t1.path_xy) >= 2 else t0_path
    traj_t1_6dof = _sample_6dof_trajectory(t1_scene, t1_path)

    haz_info = mut_rep.injected_hazards[0] if mut_rep.injected_hazards else {}
    block_s = haz_info.get("station_s_m", 45.0)
    landmarks = scene.metadata.get("landmarks", [])
    lm_hint = landmarks[0]["kind"].replace("_", " ") if landmarks else "trail fork"
    instruction = (
        f"Start at the west trailhead of {main_rt.label} ({start_xy[0]:.1f}, {start_xy[1]:.1f}) m, "
        f"follow the carved corridor past the {lm_hint}; when encountering the fallen timber blockage "
        f"near station {block_s} m, execute a kinodynamic shoulder detour and reach the east exit "
        f"({goal_xy[0]:.1f}, {goal_xy[1]:.1f}) m."
    )
    task02: dict[str, Any] = {
        "task_id": "task02_dynamic_wild_vln",
        "t0_scene_id": scene.scene_id,
        "t1_scene_id": t1_scene.scene_id,
        "terrain_preserved": mut_rep.terrain_preserved,
        "vln_instruction": instruction,
        "blockage": haz_info,
        "t0_length_m": round(astar_t0.length_m, 2),
        "t1_length_m": round(astar_t1.length_m, 2),
        "detour_delta_m": round(astar_t1.length_m - astar_t0.length_m, 2),
        "t1_reachable": astar_t1.reachable,
    }

    # Task 03: Wild Navigation + Mobile Manipulation (approach -> grasp SupplyBox -> place on StonePad)
    tprops = scene.metadata.get("task_props", {})
    traj_t3_6dof = np.zeros((0, 8), dtype=np.float32)
    task03: dict[str, Any] = {"task_id": "task03_mobile_manipulation", "available": bool(tprops)}
    if tprops:
        box_pos = tprops["supply_box"]["position_xyz_m"]
        pad_pos = tprops["target_stone_pad"]["position_xyz_m"]
        approach_goal = (float(box_pos[0]) - 0.65, float(box_pos[1]))
        astar_t3 = plan_path_astar_25d(tf_t0, start_xy, approach_goal, grade_margin_factor=1.15, cross_slope_margin_factor=1.30)
        if astar_t3.reachable and len(astar_t3.path_xy) >= 2:
            traj_t3_6dof = _sample_6dof_trajectory(scene, astar_t3.path_xy)
        task03.update(
            {
                "zone_name": tprops["zone_name"],
                "approach_reachable": astar_t3.reachable,
                "approach_length_m": round(astar_t3.length_m, 2),
                "supply_box": tprops["supply_box"],
                "target_stone_pad": tprops["target_stone_pad"],
                "grasp_lift_dz_m": 0.28,
            }
        )

    # Optional closed-loop kinematic + slip rollout evaluation on T0 and T1
    rollout_t0_xy = np.zeros((0, 4), dtype=np.float32)
    rollout_t1_xy = np.zeros((0, 4), dtype=np.float32)
    if run_rollouts:
        rollout_t0_xy, m_t0 = run_closed_loop_rollout(scene, t0_path)
        rollout_t1_xy, m_t1 = run_closed_loop_rollout(t1_scene, t1_path)
        task01["rollout_t0"] = m_t0.to_dict()
        task02["rollout_t0"] = m_t0.to_dict()
        task02["rollout_t1"] = m_t1.to_dict()

    pack_meta = {
        "scene_id": scene.scene_id,
        "dem_id": scene.world_plan.dem_id,
        "biome": scene.world_plan.biome,
        "tasks": [task01, task02, task03],
        "hydrology_stats": scene.metadata.get("hydrology_stats", {}),
        "hazard_zones": scene.metadata.get("hazard_zones", []),
        "landmarks": landmarks,
    }

    if out_dir is not None:
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "tasks.json").write_text(json.dumps(pack_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(
            dest / "trajectories.npz",
            task01_t0_6dof=traj_t0_6dof,
            task02_t1_6dof=traj_t1_6dof,
            task03_approach_6dof=traj_t3_6dof,
            rollout_t0_xyzyaw=rollout_t0_xy,
            rollout_t1_xyzyaw=rollout_t1_xy,
        )

    return pack_meta
