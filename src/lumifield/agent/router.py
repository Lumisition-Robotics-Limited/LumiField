"""2.5D kinodynamic automatic route & multi-branch network synthesizer."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..schema import DemPatch, RobotEnvelope, RouteSpec
from ..topo.bank import OpenDemBank
from ..traversability import (
    AStarResult,
    compute_cost_field_for_patch,
    plan_path_astar_25d,
    simplify_path_to_control_points,
)


def synthesize_route_astar(
    dem: DemPatch | str,
    envelope: RobotEnvelope,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    *,
    name: str = "Main",
    label: str | None = None,
    tier: str = "primary",
    half_width_m: float = 1.05,
    wear: float = 0.85,
    bench_flatten: float = 0.72,
    plan_spacing_m: float = 0.50,
    biome: str = "alpine",
    epsilon_m: float = 1.8,
) -> tuple[RouteSpec | None, AStarResult]:
    """Synthesize a grade- and cross-slope-aware RouteSpec via 2.5D kinodynamic A*."""
    patch = OpenDemBank().load(dem) if isinstance(dem, str) else dem
    tf = compute_cost_field_for_patch(patch, envelope, plan_spacing_m=plan_spacing_m, biome=biome)

    # First try strict directional grade/cross-slope constraints; fallback to slightly relaxed
    # pre-carving limits (since bench-cut carving flattens cross-slope by ~50-75%).
    res = plan_path_astar_25d(
        tf,
        start_xy,
        goal_xy,
        enforce_directional_grade=True,
        grade_margin_factor=0.95,
        cross_slope_margin_factor=1.35,
    )
    if not res.reachable:
        res = plan_path_astar_25d(
            tf,
            start_xy,
            goal_xy,
            enforce_directional_grade=True,
            grade_margin_factor=1.15,
            cross_slope_margin_factor=1.80,
        )
    if not res.reachable:
        res = plan_path_astar_25d(
            tf,
            start_xy,
            goal_xy,
            enforce_directional_grade=False,
        )

    if not res.reachable or len(res.path_xy) < 2:
        return None, res

    ctrl_pts = simplify_path_to_control_points(
        res.path_xy,
        epsilon_m=epsilon_m,
        min_spacing_m=7.5,
        max_points=9,
    )
    # Anchor exact requested endpoints if within bounds
    ctrl_pts[0] = [round(float(start_xy[0]), 2), round(float(start_xy[1]), 2)]
    ctrl_pts[-1] = [round(float(goal_xy[0]), 2), round(float(goal_xy[1]), 2)]

    spec = RouteSpec(
        name=name,
        label=label or f"{name} Trail",
        tier=tier,
        control_points_xy=ctrl_pts,
        half_width_m=float(half_width_m),
        wear=float(wear),
        bench_flatten=float(bench_flatten),
        is_loop=False,
    )
    return spec, res


def _pick_gentle_edge_point(
    patch: DemPatch,
    edge: str,
    margin_m: float = 4.0,
) -> tuple[float, float]:
    """Choose a low-slope anchor point along the west/east/north/south edge of a DEM."""
    ny, nx = patch.heights_m.shape
    sp = float(patch.spacing_m)
    w = float(patch.width_m)
    h = float(patch.height_m)
    gy, gx = np.gradient(patch.heights_m.astype(np.float64), sp)
    slope = np.hypot(gx, gy)

    if edge == "west":
        ix = min(nx - 1, max(0, int(round(margin_m / sp))))
        y_lo = max(2, int(round(0.20 * ny)))
        y_hi = min(ny - 3, int(round(0.80 * ny)))
        iy = y_lo + int(np.argmin(slope[y_lo:y_hi, ix]))
        return round(ix * sp, 1), round(iy * sp, 1)
    if edge == "east":
        ix = max(0, min(nx - 1, int(round((w - margin_m) / sp))))
        y_lo = max(2, int(round(0.20 * ny)))
        y_hi = min(ny - 3, int(round(0.80 * ny)))
        iy = y_lo + int(np.argmin(slope[y_lo:y_hi, ix]))
        return round(ix * sp, 1), round(iy * sp, 1)
    if edge == "north":
        iy = max(0, min(ny - 1, int(round((h - margin_m) / sp))))
        x_lo = max(2, int(round(0.18 * nx)))
        x_hi = min(nx - 3, int(round(0.82 * nx)))
        ix = x_lo + int(np.argmin(slope[iy, x_lo:x_hi]))
        return round(ix * sp, 1), round(iy * sp, 1)
    # south
    iy = min(ny - 1, max(0, int(round(margin_m / sp))))
    x_lo = max(2, int(round(0.18 * nx)))
    x_hi = min(nx - 3, int(round(0.82 * nx)))
    ix = x_lo + int(np.argmin(slope[iy, x_lo:x_hi]))
    return round(ix * sp, 1), round(iy * sp, 1)


def synthesize_network_for_dem(
    dem: DemPatch | str,
    envelope: RobotEnvelope,
    *,
    num_branches: int = 3,
    biome: str = "alpine",
) -> tuple[list[RouteSpec], list[dict[str, Any]]]:
    """Synthesize a hierarchical multi-branch staggered-Y trail network directly from a DEM.

    Follows the procedural outdoor craft rules:
      - Primary route connects opposite map edges along a 2.5D kinodynamic A* corridor.
      - Secondary branches attach at staggered stations (>= 8 m apart) to avoid sterile
        X-crossroads.
      - Corridor half-widths obey RobotEnvelope + margin and tier hierarchy.
    """
    patch = OpenDemBank().load(dem) if isinstance(dem, str) else dem
    start_xy = _pick_gentle_edge_point(patch, "west", margin_m=3.0)
    goal_xy = _pick_gentle_edge_point(patch, "east", margin_m=3.0)

    min_hw = max(0.88, 0.5 * envelope.footprint_width_m + envelope.clearance_margin_m + 0.35)
    routes: list[RouteSpec] = []
    summaries: list[dict[str, Any]] = []

    main_spec, main_res = synthesize_route_astar(
        patch,
        envelope,
        start_xy,
        goal_xy,
        name="Main",
        label="Primary Kinodynamic Trail",
        tier="primary",
        half_width_m=round(min_hw + 0.20, 2),
        wear=0.88,
        bench_flatten=0.78,
        biome=biome,
    )
    if main_spec is None:
        return [], [{"name": "Main", **main_res.to_summary_dict()}]
    routes.append(main_spec)
    summaries.append({"name": "Main", **main_res.to_summary_dict()})

    pts = np.asarray(main_spec.control_points_xy, dtype=np.float64)
    if num_branches >= 2 and len(pts) >= 3:
        # Branch 1 (north fork) anchored around ~35% of main control points
        anchor_n_idx = max(1, len(pts) // 3)
        anchor_n = (float(pts[anchor_n_idx, 0]), float(pts[anchor_n_idx, 1]))
        north_goal = _pick_gentle_edge_point(patch, "north", margin_m=5.0)
        if math.hypot(north_goal[0] - anchor_n[0], north_goal[1] - anchor_n[1]) > 10.0:
            b1, b1_res = synthesize_route_astar(
                patch,
                envelope,
                anchor_n,
                north_goal,
                name="ForkNorth",
                label="Northern Secondary Fork",
                tier="secondary",
                half_width_m=round(min_hw + 0.05, 2),
                wear=0.72,
                bench_flatten=0.75,
                biome=biome,
            )
            if b1 is not None:
                routes.append(b1)
                summaries.append({"name": "ForkNorth", **b1_res.to_summary_dict()})

    if num_branches >= 3 and len(pts) >= 4:
        # Branch 2 (south spur) staggered significantly downstream (~67% of main) to form organic Y-forks
        anchor_s_idx = min(len(pts) - 2, max(2, (2 * len(pts)) // 3))
        if len(routes) >= 2:
            # Guarantee >= 8 m stagger from north fork anchor
            ax0, ay0 = routes[1].control_points_xy[0]
            if math.hypot(pts[anchor_s_idx, 0] - ax0, pts[anchor_s_idx, 1] - ay0) < 8.0 and anchor_s_idx + 1 < len(pts) - 1:
                anchor_s_idx += 1
        anchor_s = (float(pts[anchor_s_idx, 0]), float(pts[anchor_s_idx, 1]))
        south_goal = _pick_gentle_edge_point(patch, "south", margin_m=6.0)
        if math.hypot(south_goal[0] - anchor_s[0], south_goal[1] - anchor_s[1]) > 10.0:
            b2, b2_res = synthesize_route_astar(
                patch,
                envelope,
                anchor_s,
                south_goal,
                name="SpurSouth",
                label="Southern Bypass Spur",
                tier="spur",
                half_width_m=round(min_hw, 2),
                wear=0.64,
                bench_flatten=0.72,
                biome=biome,
            )
            if b2 is not None:
                routes.append(b2)
                summaries.append({"name": "SpurSouth", **b2_res.to_summary_dict()})

    return routes, summaries
