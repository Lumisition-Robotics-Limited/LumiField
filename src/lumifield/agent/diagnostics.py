"""3-Gate Critic Diagnostics (Kinodynamic A*, Procedural Craft Anti-Patterns, Geometry/Clearance) & SceneCard."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..export.field_ir import verify_scene
from ..schema import SceneData, ValidationReport
from ..traversability import (
    AStarResult,
    TraversabilityField,
    compute_cost_field_for_scene,
    plan_path_astar_25d,
)
from .protocol import FixHint, Issue


@dataclass
class CriticReport:
    """Comprehensive 3-Gate scene audit report powering the Agent Repair loop."""

    passed: bool
    gate_status: dict[str, str]
    issues: list[Issue] = field(default_factory=list)
    scene_card: dict[str, Any] = field(default_factory=dict)
    astar_routes: dict[str, dict[str, Any]] = field(default_factory=dict)
    static_report: ValidationReport | None = None

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "gate_status": dict(self.gate_status),
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "issues": [i.to_dict() for i in self.issues],
            "astar_routes": dict(self.astar_routes),
            "scene_card": dict(self.scene_card),
        }


def _terrain_roughness_tri(heights_m: np.ndarray) -> float:
    """Terrain Ruggedness Index (mean abs elevation diff to 4-neighbors)."""
    h = np.asarray(heights_m, dtype=np.float64)
    if h.shape[0] < 3 or h.shape[1] < 3:
        return 0.0
    c = h[1:-1, 1:-1]
    diffs = (
        np.abs(c - h[:-2, 1:-1])
        + np.abs(c - h[2:, 1:-1])
        + np.abs(c - h[1:-1, :-2])
        + np.abs(c - h[1:-1, 2:])
    ) * 0.25
    return float(np.mean(diffs))


def _audit_gate1_kinodynamic(
    scene: SceneData,
    tf: TraversabilityField,
) -> tuple[list[Issue], dict[str, AStarResult]]:
    """Gate 1: Verify 2.5D kinodynamic A* reachability for every route start -> end."""
    issues: list[Issue] = []
    results: dict[str, AStarResult] = {}

    for idx, rt in enumerate(scene.routes):
        xy = np.asarray(rt.xy_m, dtype=np.float64)
        if len(xy) < 2:
            continue
        in_b = (
            (xy[:, 0] >= 0.0)
            & (xy[:, 0] <= scene.width_m)
            & (xy[:, 1] >= 0.0)
            & (xy[:, 1] <= scene.height_m)
        )
        valid_xy = xy[in_b] if np.any(in_b) else xy
        if len(valid_xy) < 2:
            continue

        start_xy = (float(valid_xy[0, 0]), float(valid_xy[0, 1]))
        goal_xy = (float(valid_xy[-1, 0]), float(valid_xy[-1, 1]))
        res = plan_path_astar_25d(
            tf,
            start_xy,
            goal_xy,
            enforce_directional_grade=True,
            grade_margin_factor=1.12,
            cross_slope_margin_factor=1.25,
            snap_endpoints_m=1.8,
        )
        results[rt.name] = res

        if not res.reachable:
            issues.append(
                Issue(
                    code="ASTAR_ROUTE_UNREACHABLE",
                    gate="gate1_kinodynamic",
                    severity="error",
                    message=(
                        f"Route '{rt.name}' has no feasible 2.5D kinodynamic A* path from "
                        f"{[round(start_xy[0], 1), round(start_xy[1], 1)]} to "
                        f"{[round(goal_xy[0], 1), round(goal_xy[1], 1)]} ({res.reason})"
                    ),
                    where={
                        "route_index": idx,
                        "route_name": rt.name,
                        "start_xy": [round(start_xy[0], 2), round(start_xy[1], 2)],
                        "goal_xy": [round(goal_xy[0], 2), round(goal_xy[1], 2)],
                    },
                    measured=0,
                    limit=1,
                    fix_hints=[
                        FixHint(
                            path=f"/routes/{idx}/control_points_xy",
                            action="reroute_astar",
                            suggestion={"start_xy": list(start_xy), "goal_xy": list(goal_xy)},
                            note="Synthesize a kinodynamically feasible spline with plan_route_astar.",
                        ),
                        FixHint(
                            path=f"/routes/{idx}/bench_flatten",
                            action="increase",
                            suggestion=min(0.95, round(scene.world_plan.routes[idx].bench_flatten + 0.15, 2))
                            if idx < len(scene.world_plan.routes)
                            else 0.85,
                            note="Increase sidehill bench-cut flattening to reduce cross-slope.",
                        ),
                    ],
                )
            )
        elif res.detour_ratio > 2.25 and res.euclidean_m > 12.0:
            issues.append(
                Issue(
                    code="ASTAR_HIGH_DETOUR_RATIO",
                    gate="gate1_kinodynamic",
                    severity="warning",
                    message=(
                        f"Route '{rt.name}' requires a large kinodynamic detour "
                        f"(ratio={res.detour_ratio:.2f}x > 2.25x)"
                    ),
                    where={"route_index": idx, "route_name": rt.name},
                    measured=round(res.detour_ratio, 3),
                    limit=2.25,
                    fix_hints=[
                        FixHint(
                            path=f"/routes/{idx}/control_points_xy",
                            action="reroute_astar",
                            suggestion={"start_xy": list(start_xy), "goal_xy": list(goal_xy)},
                            note="Align route spline with lower-cost terrain contours.",
                        )
                    ],
                )
            )

    return issues, results


def _audit_gate2_realism_craft(
    scene: SceneData,
    *,
    strict_craft: bool = False,
) -> tuple[list[Issue], dict[str, Any]]:
    """Gate 2: Quantitative procedural realism & anti-pattern audit distilled from craft checklist."""
    issues: list[Issue] = []
    craft_sev = "error" if strict_craft else "warning"
    routes = scene.routes
    plan = scene.world_plan

    # 1. Multi-branch hierarchy check (anti-pattern: single isolated ribbon)
    if len(routes) < 2:
        issues.append(
            Issue(
                code="SINGLE_RIBBON_NETWORK",
                gate="gate2_realism_craft",
                severity=craft_sev,
                message=(
                    f"Trail network has only {len(routes)} route(s); natural outdoor scenes "
                    "should include at least one secondary bypass loop or spur branch."
                ),
                where={"route_count": len(routes)},
                measured=len(routes),
                limit=2,
                fix_hints=[
                    FixHint(
                        path="/routes/-",
                        action="add_secondary_branch",
                        note="Add a staggered Y-fork secondary loop or exit spur via plan_route_astar.",
                    )
                ],
            )
        )

    # 2. Primary route boundary extension check (anti-pattern: ribbon hanging mid-map)
    primary_idx = 0
    for idx, rspec in enumerate(plan.routes):
        if rspec.tier == "primary":
            primary_idx = idx
            break
    primary_edge_gap_m = 0.0
    if routes and primary_idx < len(routes):
        p_xy = np.asarray(routes[primary_idx].xy_m, dtype=np.float64)
        if len(p_xy) >= 2:
            def _edge_dist(pt: np.ndarray) -> float:
                return float(min(pt[0], scene.width_m - pt[0], pt[1], scene.height_m - pt[1]))

            d0 = max(0.0, _edge_dist(p_xy[0]))
            d1 = max(0.0, _edge_dist(p_xy[-1]))
            primary_edge_gap_m = max(d0, d1)
            if primary_edge_gap_m > 12.0:
                issues.append(
                    Issue(
                        code="UNEXTENDED_PRIMARY_ROUTE",
                        gate="gate2_realism_craft",
                        severity=craft_sev,
                        message=(
                            f"Primary route '{routes[primary_idx].name}' ends {primary_edge_gap_m:.1f} m "
                            "inside tile bounds (> 12 m); extend primary trail toward stage edges."
                        ),
                        where={
                            "route_index": primary_idx,
                            "route_name": routes[primary_idx].name,
                            "start_edge_gap_m": round(d0, 2),
                            "end_edge_gap_m": round(d1, 2),
                        },
                        measured=round(primary_edge_gap_m, 2),
                        limit=12.0,
                        fix_hints=[
                            FixHint(
                                path=f"/routes/{primary_idx}/control_points_xy",
                                action="extend_endpoints_to_edge",
                                note="Extend primary route start/end control points within 4 m of tile edges.",
                            )
                        ],
                    )
                )

    # 3. Sterile X-crossroad detection (anti-pattern: 3+ branches colliding at same junction)
    min_junction_sep_m: float | None = None
    j_pts = [np.asarray(j["xy"], dtype=np.float64) for j in scene.junctions if "xy" in j]
    for i in range(len(j_pts)):
        for k in range(i + 1, len(j_pts)):
            d = float(np.hypot(j_pts[i][0] - j_pts[k][0], j_pts[i][1] - j_pts[k][1]))
            if min_junction_sep_m is None or d < min_junction_sep_m:
                min_junction_sep_m = d
            if d < 2.8:
                # Identify second branch involved so Repair can stagger it
                r_names = list(scene.junctions[k].get("routes", []))
                sec_name = r_names[-1] if r_names else ""
                sec_idx = next(
                    (ri for ri, r in enumerate(plan.routes) if r.name == sec_name),
                    min(1, len(plan.routes) - 1),
                )
                issues.append(
                    Issue(
                        code="STERILE_X_CROSSROAD",
                        gate="gate2_realism_craft",
                        severity="error" if d < 1.5 else craft_sev,
                        message=(
                            f"Junctions {i} and {k} are only {d:.2f} m apart (< 2.8 m), forming a "
                            "sterile X-crossroad; stagger opposite forks by 3-6 m into organic Y-junctions."
                        ),
                        where={
                            "junction_indices": [i, k],
                            "xy_a": [round(float(j_pts[i][0]), 2), round(float(j_pts[i][1]), 2)],
                            "xy_b": [round(float(j_pts[k][0]), 2), round(float(j_pts[k][1]), 2)],
                            "route_index": sec_idx,
                            "route_name": sec_name,
                        },
                        measured=round(d, 2),
                        limit=2.8,
                        fix_hints=[
                            FixHint(
                                path=f"/routes/{sec_idx}/control_points_xy/0",
                                action="stagger_junction_anchor",
                                note="Shift branch attachment point 4-6 m along primary centerline.",
                            )
                        ],
                    )
                )

    # 4. Junction sightline occlusion (shrubs inside 2.4 m junction apron)
    shrub_occlusions = 0
    shrubs = scene.instances.get("shrubs")
    if shrubs is not None and len(shrubs.positions) > 0 and j_pts:
        sxy = np.asarray(shrubs.positions[:, :2], dtype=np.float64)
        for jxy in j_pts:
            dists = np.hypot(sxy[:, 0] - jxy[0], sxy[:, 1] - jxy[1])
            shrub_occlusions += int(np.count_nonzero(dists < 2.4))
    if shrub_occlusions > 0:
        issues.append(
            Issue(
                code="SHRUB_JUNCTION_OCCLUSION",
                gate="gate2_realism_craft",
                severity="warning",
                message=f"{shrub_occlusions} shrub instance(s) lie within 2.4 m of a trail junction apron.",
                where={"occluding_shrubs": shrub_occlusions},
                measured=shrub_occlusions,
                limit=0,
                fix_hints=[
                    FixHint(
                        path="/obstacles/shrub_count",
                        action="reduce",
                        suggestion=max(40, int(plan.obstacles.shrub_count * 0.7)),
                        note="Reduce shrub density near junctions to preserve Y-fork sightlines.",
                    )
                ],
            )
        )

    # 5. Obstacle richness check (anti-pattern: sterile empty map)
    area_100m2 = max(1e-3, (scene.width_m * scene.height_m) / 100.0)
    rock_density_per_100m2 = len(scene.rock_footprints) / area_100m2
    if plan.obstacles.rock_density > 0.0 and rock_density_per_100m2 < 0.25:
        issues.append(
            Issue(
                code="STERILE_OBSTACLE_DENSITY",
                gate="gate2_realism_craft",
                severity="warning",
                message=(
                    f"Low geological obstacle coverage ({rock_density_per_100m2:.2f} rocks/100m^2 < 0.25); "
                    "scene may appear overly sparse."
                ),
                measured=round(rock_density_per_100m2, 3),
                limit=0.25,
                fix_hints=[
                    FixHint(
                        path="/obstacles/rock_density",
                        action="increase",
                        suggestion=round(min(1.6, max(0.8, plan.obstacles.rock_density * 1.4)), 2),
                    )
                ],
            )
        )

    craft_metrics = {
        "route_count": len(routes),
        "junction_count": len(scene.junctions),
        "primary_edge_gap_m": round(primary_edge_gap_m, 2),
        "min_junction_separation_m": round(min_junction_sep_m, 2) if min_junction_sep_m is not None else None,
        "junction_shrub_occlusions": shrub_occlusions,
        "rock_density_per_100m2": round(rock_density_per_100m2, 3),
    }
    return issues, craft_metrics


def _audit_gate3_geometry_clearance(
    scene: SceneData,
    static_report: ValidationReport,
) -> list[Issue]:
    """Gate 3: Translate static geometric/slope/clearance checks into pinpoint Issues with FixHints."""
    issues: list[Issue] = []
    emb = scene.world_plan.embodiment
    plan_routes = scene.world_plan.routes

    # Pinpoint route longitudinal grade & cross-slope excesses
    for idx, rt in enumerate(scene.routes):
        xy = np.asarray(rt.xy_m, dtype=np.float64)
        grade = np.abs(np.asarray(rt.grade_deg, dtype=np.float64))
        cross = np.abs(np.asarray(rt.cross_slope_deg, dtype=np.float64))
        s_arr = np.asarray(rt.s_m, dtype=np.float64)
        if len(xy) < 2:
            continue
        in_b = (
            (xy[:, 0] >= 0.0)
            & (xy[:, 0] <= scene.width_m)
            & (xy[:, 1] >= 0.0)
            & (xy[:, 1] <= scene.height_m)
        )
        if not np.any(in_b):
            in_b = np.ones(len(xy), dtype=bool)
        valid_indices = np.flatnonzero(in_b)

        g_sub = grade[valid_indices]
        worst_g_local = int(np.argmax(g_sub))
        worst_g_idx = int(valid_indices[worst_g_local])
        max_g = float(g_sub[worst_g_local])

        if max_g > emb.max_grade_deg:
            wxy = [round(float(xy[worst_g_idx, 0]), 2), round(float(xy[worst_g_idx, 1]), 2)]
            issues.append(
                Issue(
                    code="ROUTE_GRADE_EXCEEDED",
                    gate="gate3_geometry_clearance",
                    severity="error",
                    message=(
                        f"Route '{rt.name}' exceeds max longitudinal grade at s={float(s_arr[worst_g_idx]):.1f} m "
                        f"(xy={wxy}): {max_g:.2f} deg > {emb.max_grade_deg:.2f} deg"
                    ),
                    where={
                        "route_index": idx,
                        "route_name": rt.name,
                        "s_m": round(float(s_arr[worst_g_idx]), 2),
                        "xy": wxy,
                        "start_xy": [round(float(xy[valid_indices[0], 0]), 2), round(float(xy[valid_indices[0], 1]), 2)],
                        "goal_xy": [round(float(xy[valid_indices[-1], 0]), 2), round(float(xy[valid_indices[-1], 1]), 2)],
                    },
                    measured=round(max_g, 2),
                    limit=round(float(emb.max_grade_deg), 2),
                    fix_hints=[
                        FixHint(
                            path=f"/routes/{idx}/control_points_xy",
                            action="reroute_astar",
                            suggestion={
                                "start_xy": [round(float(xy[valid_indices[0], 0]), 2), round(float(xy[valid_indices[0], 1]), 2)],
                                "goal_xy": [round(float(xy[valid_indices[-1], 0]), 2), round(float(xy[valid_indices[-1], 1]), 2)],
                            },
                            note="Reroute around steep slope using 2.5D kinodynamic A*.",
                        )
                    ],
                )
            )

        c_sub = cross[valid_indices]
        worst_c_local = int(np.argmax(c_sub))
        worst_c_idx = int(valid_indices[worst_c_local])
        max_c = float(c_sub[worst_c_local])

        if max_c > emb.max_cross_slope_deg:
            wxy = [round(float(xy[worst_c_idx, 0]), 2), round(float(xy[worst_c_idx, 1]), 2)]
            cur_bf = plan_routes[idx].bench_flatten if idx < len(plan_routes) else 0.65
            hints: list[FixHint] = []
            if cur_bf < 0.92:
                hints.append(
                    FixHint(
                        path=f"/routes/{idx}/bench_flatten",
                        action="increase_bench_flatten",
                        suggestion=round(min(0.95, max(cur_bf + 0.18, 0.85)), 2),
                        note="Stronger sidehill bench-cut flattens cross-slope along the tread.",
                    )
                )
            hints.append(
                FixHint(
                    path=f"/routes/{idx}/control_points_xy",
                    action="reroute_astar",
                    suggestion={
                        "start_xy": [round(float(xy[valid_indices[0], 0]), 2), round(float(xy[valid_indices[0], 1]), 2)],
                        "goal_xy": [round(float(xy[valid_indices[-1], 0]), 2), round(float(xy[valid_indices[-1], 1]), 2)],
                    },
                    note="Shift spline toward gentler contour lines using 2.5D A*.",
                )
            )
            issues.append(
                Issue(
                    code="ROUTE_CROSS_SLOPE_EXCEEDED",
                    gate="gate3_geometry_clearance",
                    severity="error",
                    message=(
                        f"Route '{rt.name}' exceeds max cross-slope at s={float(s_arr[worst_c_idx]):.1f} m "
                        f"(xy={wxy}): {max_c:.2f} deg > {emb.max_cross_slope_deg:.2f} deg"
                    ),
                    where={
                        "route_index": idx,
                        "route_name": rt.name,
                        "s_m": round(float(s_arr[worst_c_idx]), 2),
                        "xy": wxy,
                        "start_xy": [round(float(xy[valid_indices[0], 0]), 2), round(float(xy[valid_indices[0], 1]), 2)],
                        "goal_xy": [round(float(xy[valid_indices[-1], 0]), 2), round(float(xy[valid_indices[-1], 1]), 2)],
                    },
                    measured=round(max_c, 2),
                    limit=round(float(emb.max_cross_slope_deg), 2),
                    fix_hints=hints,
                )
            )

    # Translate remaining static check failures (junction jump, clearance intrusion, mesh/array errors)
    for chk in static_report.checks:
        if chk.status != "failed":
            continue
        if chk.name == "corridor_clearance":
            viols = chk.metrics.get("violations", [])
            for v in viols[:5]:
                issues.append(
                    Issue(
                        code="CORRIDOR_CLEARANCE_VIOLATION",
                        gate="gate3_geometry_clearance",
                        severity="error",
                        message=(
                            f"Rigid obstacle '{v['obstacle_id']}' intrudes on '{v['route_name']}': "
                            f"clearance {v['available_clearance_m']:.3f} m < {v['required_clearance_m']:.3f} m"
                        ),
                        where=v,
                        measured=v["available_clearance_m"],
                        limit=v["required_clearance_m"],
                        fix_hints=[
                            FixHint(
                                path="/obstacles/rock_density",
                                action="reduce",
                                suggestion=round(max(0.25, scene.world_plan.obstacles.rock_density * 0.75), 2),
                                note="Reduce rock clutter density near swept corridors.",
                            )
                        ],
                    )
                )
        elif chk.name == "route_continuity_and_slopes":
            for j in chk.metrics.get("junctions", []):
                if float(j.get("z_jump_m", 0.0)) > 0.15:
                    issues.append(
                        Issue(
                            code="JUNCTION_STEP_DISCONTINUITY",
                            gate="gate3_geometry_clearance",
                            severity="error",
                            message=(
                                f"Junction '{j['id']}' has vertical discontinuity "
                                f"{j['z_jump_m']:.3f} m > 0.15 m"
                            ),
                            where=j,
                            measured=j["z_jump_m"],
                            limit=0.15,
                            fix_hints=[
                                FixHint(
                                    path="/routes/0/bench_flatten",
                                    action="reduce",
                                    suggestion=0.55,
                                    note="Lower bench_flatten near steep junctions to smooth elevation transitions.",
                                )
                            ],
                        )
                    )
        else:
            issues.append(
                Issue(
                    code=f"STATIC_CHECK_{chk.name.upper()}",
                    gate="gate3_geometry_clearance",
                    severity="error",
                    message=chk.message,
                    where={"check_name": chk.name},
                )
            )

    # Check high clearance rejection pressure (warning signal for overly crowded obstacle recipes)
    total_ev = len(scene.clearance_events)
    rej_ev = sum(1 for e in scene.clearance_events if e.action == "rejected")
    if total_ev >= 10 and (rej_ev / total_ev) > 0.45:
        issues.append(
            Issue(
                code="HIGH_CLEARANCE_REJECTION_RATE",
                gate="gate3_geometry_clearance",
                severity="warning",
                message=(
                    f"{rej_ev}/{total_ev} ({100.0 * rej_ev / total_ev:.1f}%) clearance events "
                    "had to be rejected; obstacle density or cluster budget may be excessive."
                ),
                measured=round(rej_ev / total_ev, 3),
                limit=0.45,
                fix_hints=[
                    FixHint(
                        path="/obstacles/rock_density",
                        action="reduce",
                        suggestion=round(max(0.4, scene.world_plan.obstacles.rock_density * 0.8), 2),
                    )
                ],
            )
        )

    return issues


def compute_scene_card(
    scene: SceneData,
    tf: TraversabilityField,
    astar_results: dict[str, AStarResult],
    craft_metrics: dict[str, Any],
    issues: list[Issue],
) -> dict[str, Any]:
    """Assemble standardized quantitative SceneCard metrics for reporting & dataset curation."""
    h = np.asarray(scene.heights_m, dtype=np.float64)
    slp = np.asarray(scene.slope_deg, dtype=np.float64)
    relief = float(np.max(h) - np.min(h))

    total_len = sum(float(r.length_m) for r in scene.routes)
    max_grade = max((float(np.max(np.abs(r.grade_deg))) for r in scene.routes if len(r.grade_deg)), default=0.0)
    max_cross = max(
        (float(np.max(np.abs(r.cross_slope_deg))) for r in scene.routes if len(r.cross_slope_deg)),
        default=0.0,
    )
    tortuosities: list[float] = []
    for r in scene.routes:
        if len(r.xy_m) >= 2:
            euc = float(np.hypot(r.xy_m[-1, 0] - r.xy_m[0, 0], r.xy_m[-1, 1] - r.xy_m[0, 1]))
            if euc > 1.0:
                tortuosities.append(float(r.length_m) / euc)

    step_over = float(scene.world_plan.embodiment.step_over_height_m)
    rigid_rocks = sum(
        1
        for fp in scene.rock_footprints
        if fp.get("collision", True) and float(fp.get("height_m", fp.get("height", 0.0))) > step_over
    )
    step_over_rocks = len(scene.rock_footprints) - rigid_rocks

    ev_counts = {"relocated": 0, "downgraded_step_over": 0, "rejected": 0}
    for ev in scene.clearance_events:
        if ev.action in ev_counts:
            ev_counts[ev.action] += 1

    reach_vals = [1.0 if r.reachable else 0.0 for r in astar_results.values()]
    detours = [r.detour_ratio for r in astar_results.values() if r.reachable and math.isfinite(r.detour_ratio)]

    err_cnt = sum(1 for i in issues if i.severity == "error")
    warn_cnt = sum(1 for i in issues if i.severity == "warning")
    # Transparent 0-100 quality score: starts at 100, deducts 25 per error, 6 per warning
    quality_score = max(0, min(100, 100 - 25 * err_cnt - 6 * warn_cnt))

    return {
        "scene_id": scene.scene_id,
        "dem_id": scene.world_plan.dem_id,
        "biome": scene.world_plan.biome,
        "seed": int(scene.seed),
        "quality_score": quality_score,
        "terrain": {
            "width_m": float(scene.width_m),
            "height_m": float(scene.height_m),
            "spacing_m": float(scene.spacing_m),
            "relief_m": round(relief, 3),
            "tri_roughness_m": round(_terrain_roughness_tri(h), 5),
            "slope_p50_deg": round(float(np.percentile(slp, 50)), 2),
            "slope_p90_deg": round(float(np.percentile(slp, 90)), 2),
            "slope_max_deg": round(float(np.max(slp)), 2),
            "friction_mu_mean": tf.stats.get("friction_mu_mean"),
        },
        "routes": {
            "count": len(scene.routes),
            "junction_count": len(scene.junctions),
            "total_length_m": round(total_len, 2),
            "mean_tortuosity": round(float(np.mean(tortuosities)), 3) if tortuosities else 1.0,
            "max_grade_deg": round(max_grade, 2),
            "max_cross_slope_deg": round(max_cross, 2),
            "primary_edge_gap_m": craft_metrics.get("primary_edge_gap_m"),
            "min_junction_separation_m": craft_metrics.get("min_junction_separation_m"),
        },
        "obstacles": {
            "total_rock_footprints": len(scene.rock_footprints),
            "rigid_rock_count": rigid_rocks,
            "step_over_rock_count": step_over_rocks,
            "rock_density_per_100m2": craft_metrics.get("rock_density_per_100m2"),
            "mesh_count": len(scene.meshes),
            "instance_counts": {k: int(len(v.positions)) for k, v in scene.instances.items()},
        },
        "clearance": {
            "total_events": len(scene.clearance_events),
            **ev_counts,
        },
        "traversability": {
            "traversable_area_ratio": tf.stats.get("traversable_ratio"),
            "astar_reachable_rate": round(float(np.mean(reach_vals)), 4) if reach_vals else 1.0,
            "astar_mean_detour_ratio": round(float(np.mean(detours)), 3) if detours else None,
        },
        "provenance": scene.metadata.get("provenance", {}),
    }


def critique_scene(
    scene: SceneData,
    *,
    strict_craft: bool = False,
    plan_spacing_m: float = 0.50,
    extra_blockages: list[tuple[float, float, float]] | None = None,
) -> CriticReport:
    """Run all 3 verification gates (Kinodynamic A*, Realism Craft, Geometry/Clearance)."""
    static_report = verify_scene(scene)
    tf = compute_cost_field_for_scene(
        scene,
        plan_spacing_m=plan_spacing_m,
        extra_blockages=extra_blockages,
    )

    g1_issues, astar_results = _audit_gate1_kinodynamic(scene, tf)
    g2_issues, craft_metrics = _audit_gate2_realism_craft(scene, strict_craft=strict_craft)
    g3_issues = _audit_gate3_geometry_clearance(scene, static_report)

    all_issues = g3_issues + g1_issues + g2_issues

    def _gate_state(items: list[Issue]) -> str:
        if any(i.severity == "error" for i in items):
            return "failed"
        if any(i.severity == "warning" for i in items):
            return "warn"
        return "passed"

    gate_status = {
        "gate1_kinodynamic": _gate_state(g1_issues),
        "gate2_realism_craft": _gate_state(g2_issues),
        "gate3_geometry_clearance": _gate_state(g3_issues),
    }
    passed = all(i.severity != "error" for i in all_issues)
    card = compute_scene_card(scene, tf, astar_results, craft_metrics, all_issues)

    return CriticReport(
        passed=passed,
        gate_status=gate_status,
        issues=all_issues,
        scene_card=card,
        astar_routes={k: v.to_summary_dict() for k, v in astar_results.items()},
        static_report=static_report,
    )


def render_scene_card_png(
    scene: SceneData,
    critic: CriticReport,
    out_path: str | Path,
) -> Path:
    """Render a compact visual SceneCard combining elevation/trails with key metrics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    card = critic.scene_card

    fig = plt.figure(figsize=(11.5, 5.4), dpi=130)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.14)

    ax_map = fig.add_subplot(gs[0, 0])
    extent = [0.0, scene.width_m, 0.0, scene.height_m]
    ax_map.imshow(scene.heights_m, origin="lower", extent=extent, cmap="terrain")
    for rt in scene.routes:
        if len(rt.xy_m) >= 2:
            lw = 2.4 if rt.tier == "primary" else 1.6
            ax_map.plot(rt.xy_m[:, 0], rt.xy_m[:, 1], linewidth=lw, label=rt.name)
    for j in scene.junctions:
        if "xy" in j:
            ax_map.scatter([j["xy"][0]], [j["xy"][1]], c="#EF4444", s=34, zorder=5)
    ax_map.set_title(f"{scene.scene_id} ({scene.world_plan.biome})", fontsize=10.5, fontweight="bold")
    ax_map.set_xlabel("X (m)")
    ax_map.set_ylabel("Y (m)")
    ax_map.set_aspect("equal")
    ax_map.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    ax_txt = fig.add_subplot(gs[0, 1])
    ax_txt.axis("off")
    verdict = "PASS" if critic.passed else "FAIL"
    lines = [
        f"SCENE CARD  [{verdict}]   Score: {card['quality_score']}/100",
        "-" * 42,
        f"DEM: {card['dem_id']}   Seed: {card['seed']}",
        f"Gates: G1={critic.gate_status['gate1_kinodynamic']} | "
        f"G2={critic.gate_status['gate2_realism_craft']} | "
        f"G3={critic.gate_status['gate3_geometry_clearance']}",
        "",
        "TERRAIN",
        f"  Relief: {card['terrain']['relief_m']:.2f} m   TRI: {card['terrain']['tri_roughness_m']:.4f} m",
        f"  Slope p50/p90/max: {card['terrain']['slope_p50_deg']:.1f} / {card['terrain']['slope_p90_deg']:.1f} / {card['terrain']['slope_max_deg']:.1f} deg",
        f"  Friction mu mean : {card['terrain']['friction_mu_mean']}",
        "",
        "ROUTES & TRAVERSABILITY",
        f"  Branches / Junctions: {card['routes']['count']} / {card['routes']['junction_count']}",
        f"  Total Length        : {card['routes']['total_length_m']:.1f} m",
        f"  Max Grade / Cross   : {card['routes']['max_grade_deg']:.1f} / {card['routes']['max_cross_slope_deg']:.1f} deg",
        f"  Traversable Area    : {100.0 * (card['traversability']['traversable_area_ratio'] or 0):.1f}%",
        f"  2.5D A* Reachable   : {100.0 * card['traversability']['astar_reachable_rate']:.0f}%",
        "",
        "OBSTACLES & CLEARANCE",
        f"  Rocks (rigid/step)  : {card['obstacles']['rigid_rock_count']} / {card['obstacles']['step_over_rock_count']}",
        f"  Clearance events    : {card['clearance']['total_events']} "
        f"(reloc={card['clearance']['relocated']}, down={card['clearance']['downgraded_step_over']}, rej={card['clearance']['rejected']})",
        f"  Issues (err/warn)   : {critic.error_count} / {critic.warning_count}",
    ]
    ax_txt.text(
        0.02,
        0.97,
        "\n".join(lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.4,
        bbox={"boxstyle": "round,pad=0.55", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out
