"""Closed-loop kinematic + terramechanics slip/sinkage rollout evaluator on FieldIR scenes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

from ..core.math_utils import sample_bilinear
from ..schema import SceneData


@dataclass
class RolloutMetrics:
    """Quantitative closed-loop execution metrics on a LumiField terrain + terramechanics field."""

    success: bool
    steps: int
    duration_s: float
    path_length_m: float
    goal_error_m: float
    mean_tracking_err_m: float
    min_obstacle_clearance_m: float
    collision_count: int
    peak_grade_deg: float
    peak_torque_multiplier: float
    mean_friction_mu: float
    slip_energy_index: float
    mud_exposure_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_closed_loop_rollout(
    scene: SceneData,
    waypoints_xy: np.ndarray,
    *,
    dt: float = 0.05,
    nominal_speed_mps: float = 1.35,
    lookahead_m: float = 1.6,
    max_time_s: float = 160.0,
) -> tuple[np.ndarray, RolloutMetrics]:
    """Simulate a 20 Hz pure-pursuit + reactive obstacle-avoidance robot on 2.5D terrain.

    Couples terrain grade, D8 hydrological friction ``mu(x,y)``, Bekker sinkage depth,
    and rigid obstacle footprints so T0 vs T1 detours and mud mires produce realistic
    tracking, slip, clearance, and torque-multiplier measurements.
    """
    wps = np.asarray(waypoints_xy, dtype=np.float64)
    if len(wps) < 2:
        return wps, RolloutMetrics(
            success=False,
            steps=0,
            duration_s=0.0,
            path_length_m=0.0,
            goal_error_m=float("inf"),
            mean_tracking_err_m=0.0,
            min_obstacle_clearance_m=float("inf"),
            collision_count=0,
            peak_grade_deg=0.0,
            peak_torque_multiplier=1.0,
            mean_friction_mu=0.65,
            slip_energy_index=0.0,
            mud_exposure_s=0.0,
        )

    sp = float(scene.spacing_m)
    heights = scene.heights_m
    mu_grid = scene.extra_grids.get("friction_mu")
    sink_grid = scene.extra_grids.get("sinkage_depth_m")

    # Extract rigid non-step-over obstacle circles
    step_over = float(scene.world_plan.embodiment.step_over_height_m)
    robot_r = 0.5 * float(scene.world_plan.embodiment.footprint_width_m)
    obs_list: list[tuple[float, float, float]] = []
    for fp in scene.rock_footprints:
        if fp.get("collision") is False:
            continue
        if float(fp.get("height_m", fp.get("height", 0.0))) <= step_over:
            continue
        cx = float(fp.get("cx", fp.get("center_xy", [0.0, 0.0])[0]))
        cy = float(fp.get("cy", fp.get("center_xy", [0.0, 0.0])[1]))
        rad = float(fp.get("radius_m", fp.get("radius", 0.25)))
        obs_list.append((cx, cy, rad))
    obs_arr = np.asarray(obs_list, dtype=np.float64) if obs_list else np.zeros((0, 3), dtype=np.float64)

    x, y = float(wps[0, 0]), float(wps[0, 1])
    yaw = math.atan2(float(wps[1, 1] - y), float(wps[1, 0] - x))
    goal_x, goal_y = float(wps[-1, 0]), float(wps[-1, 1])

    max_steps = int(max_time_s / dt)
    traj: list[list[float]] = []
    wp_idx = 0
    total_dist = 0.0
    track_errs: list[float] = []
    mus: list[float] = []
    min_clr = float("inf")
    collisions = 0
    peak_grade = 0.0
    peak_torque = 1.0
    slip_energy = 0.0
    mud_time = 0.0
    reached = False

    for step in range(max_steps):
        z = float(sample_bilinear(heights, x, y, spacing=sp))
        traj.append([x, y, z, yaw])

        dist_goal = math.hypot(goal_x - x, goal_y - y)
        if dist_goal <= 0.85:
            reached = True
            break

        # Advance pure-pursuit target along reference polyline
        while wp_idx < len(wps) - 1 and math.hypot(wps[wp_idx, 0] - x, wps[wp_idx, 1] - y) < lookahead_m:
            wp_idx += 1
        tx, ty = float(wps[wp_idx, 0]), float(wps[wp_idx, 1])

        # Tracking error to nearest waypoint
        d_all = np.hypot(wps[:, 0] - x, wps[:, 1] - y)
        track_errs.append(float(np.min(d_all)))

        # Desired heading + reactive obstacle repulsion field
        des_dx, des_dy = tx - x, ty - y
        des_norm = max(math.hypot(des_dx, des_dy), 1e-6)
        des_ux, des_uy = des_dx / des_norm, des_dy / des_norm

        rep_x, rep_y = 0.0, 0.0
        if len(obs_arr) > 0:
            odx = x - obs_arr[:, 0]
            ody = y - obs_arr[:, 1]
            odist = np.hypot(odx, ody) - obs_arr[:, 2] - robot_r
            step_min = float(np.min(odist))
            min_clr = min(min_clr, step_min)
            if step_min < 0.0:
                collisions += 1
            near = odist < 1.15
            if np.any(near):
                for ox, oy, od in zip(odx[near], ody[near], odist[near]):
                    mag = max(0.0, 1.15 - float(od)) / max(float(od) + 0.25, 0.12)
                    nrm = max(math.hypot(float(ox), float(oy)), 1e-6)
                    rep_x += (float(ox) / nrm) * mag * 0.85
                    rep_y += (float(oy) / nrm) * mag * 0.85

        comb_x = des_ux + rep_x
        comb_y = des_uy + rep_y
        target_yaw = math.atan2(comb_y, comb_x)
        yaw_err = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))

        # Sample local terramechanics (friction mu & Bekker sinkage)
        mu = float(sample_bilinear(mu_grid, x, y, spacing=sp)) if mu_grid is not None else 0.65
        sink = float(sample_bilinear(sink_grid, x, y, spacing=sp)) if sink_grid is not None else 0.01
        mus.append(mu)
        if mu < 0.35 or sink > 0.055:
            mud_time += dt

        # Forward grade along heading
        fx = min(scene.width_m, max(0.0, x + 0.35 * math.cos(yaw)))
        fy = min(scene.height_m, max(0.0, y + 0.35 * math.sin(yaw)))
        z_fwd = float(sample_bilinear(heights, fx, fy, spacing=sp))
        grade_rad = math.atan2(z_fwd - z, 0.35)
        grade_deg = abs(math.degrees(grade_rad))
        peak_grade = max(peak_grade, grade_deg)

        # Speed & slip response modulated by friction and sinkage
        turn_slow = max(0.35, 1.0 - 0.55 * abs(yaw_err))
        terrain_slow = max(0.42, 1.0 - 0.35 * max(0.0, grade_deg / 25.0) - 2.2 * sink)
        v_cmd = nominal_speed_mps * turn_slow * terrain_slow
        slip_ratio = max(0.0, min(0.45, (0.62 - mu) * 0.85 + 2.4 * sink))
        v_eff = v_cmd * (1.0 - slip_ratio)

        # Torque multiplier proxy (flat firm ground = 1.0x; deep mud + steep climb ~ 2.5-4.5x)
        torque_mult = 1.0 + 2.6 * max(0.0, math.sin(grade_rad)) + 3.8 * (sink / 0.085) + 0.9 * slip_ratio
        peak_torque = max(peak_torque, torque_mult)
        slip_energy += slip_ratio * v_cmd * torque_mult * dt

        omega = float(np.clip(2.4 * yaw_err, -1.65, 1.65))
        yaw += omega * dt
        dx_step = v_eff * math.cos(yaw) * dt
        dy_step = v_eff * math.sin(yaw) * dt
        x = float(np.clip(x + dx_step, 0.0, scene.width_m))
        y = float(np.clip(y + dy_step, 0.0, scene.height_m))
        total_dist += math.hypot(dx_step, dy_step)

    final_err = math.hypot(goal_x - x, goal_y - y)
    metrics = RolloutMetrics(
        success=reached,
        steps=len(traj),
        duration_s=round(len(traj) * dt, 2),
        path_length_m=round(total_dist, 2),
        goal_error_m=round(final_err, 3),
        mean_tracking_err_m=round(float(np.mean(track_errs)), 3) if track_errs else 0.0,
        min_obstacle_clearance_m=round(min_clr, 3) if math.isfinite(min_clr) else 9.99,
        collision_count=collisions,
        peak_grade_deg=round(peak_grade, 2),
        peak_torque_multiplier=round(peak_torque, 2),
        mean_friction_mu=round(float(np.mean(mus)), 3) if mus else 0.65,
        slip_energy_index=round(slip_energy, 3),
        mud_exposure_s=round(mud_time, 2),
    )
    return np.asarray(traj, dtype=np.float32), metrics
