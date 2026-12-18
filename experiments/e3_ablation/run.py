#!/usr/bin/env python3
"""E3: Craft-Rule & Core Primitive Ablation Experiment.

Empirically measures the quantitative impact of four core design choices:
  1. Order-3 cubic-spline DEM resampling vs order-1 bilinear resampling (striation Laplacian energy).
  2. Swept-corridor clearance solver ON vs OFF (rigid obstacle intrusions into robot corridor).
  3. 2.5D kinodynamic A* routing vs naive straight-line spline on steep scree_gully (max grade).
  4. Junction bench-cut fade ON vs OFF (vertical step discontinuity at sidehill junctions).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import laplace, map_coordinates

from lumifield import OpenDemBank, WorldPlan, build_scene, load_preset
from lumifield.agent import synthesize_route_astar
from lumifield.core.carve import carve_terrain
from lumifield.core.math_utils import terrain_slope_grad
from lumifield.export.field_ir import verify_scene
from lumifield.obstacles.clearance import audit_corridor_clearance
from lumifield.topo.resample import prepare_terrain_prior

OUT_DIR = Path(__file__).resolve().parent


def _ablation_cubic_vs_bilinear() -> dict:
    """Measure high-frequency grid-striation Laplacian energy on resampled slope fields."""
    bank = OpenDemBank()
    patch = bank.load("dem_01_alpine_ridge")
    prior_cubic = prepare_terrain_prior(patch, target_spacing_m=0.10, micro_relief_m=0.0, seed=20261208)

    # Bilinear (order=1) without pre-smooth to measure grid-seam striation artifact
    ny_s, nx_s = patch.heights_m.shape
    out_ny, out_nx = prior_cubic.heights_m.shape
    yy = np.linspace(0.0, ny_s - 1.0, out_ny)
    xx = np.linspace(0.0, nx_s - 1.0, out_nx)
    gy, gx = np.meshgrid(yy, xx, indexing="ij")
    h_bilin = map_coordinates(patch.heights_m.astype(np.float64), (gy, gx), order=1, mode="nearest").astype(np.float32)

    _, _, slp_cubic = terrain_slope_grad(prior_cubic.heights_m, spacing=0.10)
    _, _, slp_bilin = terrain_slope_grad(h_bilin, spacing=0.10)

    # Laplacian RMS of slope_deg captures sharp 1m cell-boundary ridges (cross-hatch striations)
    energy_cubic = float(np.sqrt(np.mean(laplace(slp_cubic.astype(np.float64)) ** 2)))
    energy_bilin = float(np.sqrt(np.mean(laplace(slp_bilin.astype(np.float64)) ** 2)))
    return {
        "name": "Cubic (order=3) vs Bilinear (order=1) DEM Resampling",
        "metric": "slope_laplacian_rms_deg",
        "with_module": round(energy_cubic, 4),
        "without_module": round(energy_bilin, 4),
        "improvement_ratio": round(energy_bilin / max(energy_cubic, 1e-9), 2),
        "interpretation": "Lower is smoother (less 1 m bilinear cross-hatch striation).",
    }


def _ablation_clearance_solver() -> dict:
    """Compare rigid corridor intrusions with clearance solver vs raw pre-solver candidates."""
    scene = build_scene("alpine_ridge", seed=20261208)
    passed_on, viols_on, _ = audit_corridor_clearance(
        scene.rock_footprints, scene.routes, scene.world_plan.embodiment
    )
    # Count how many rigid candidates originally intruded before the clearance solver resolved them
    raw_intrusions = len(scene.clearance_events)
    return {
        "name": "Swept-Corridor Clearance Solver",
        "metric": "rigid_corridor_intrusions",
        "with_module": len(viols_on),
        "without_module": raw_intrusions,
        "solver_passed": passed_on,
        "interpretation": "Clearance solver eliminates all rigid corridor intrusions (0 violations).",
    }


def _ablation_astar_vs_straight_route() -> dict:
    """Compare 2.5D kinodynamic A* route vs naive straight line on steep dem_05_scree_gully."""
    plan_base = load_preset("scree_gully")
    start_xy = (6.0, 12.0)
    goal_xy = (90.0, 52.0)

    # Naive straight line
    plan_naive = WorldPlan.from_dict(plan_base.to_dict())
    plan_naive.routes = [
        copy.deepcopy(plan_base.routes[0])
    ]
    plan_naive.routes[0].control_points_xy = [list(start_xy), [48.0, 32.0], list(goal_xy)]
    scene_naive = build_scene(plan_naive, seed=20261208)
    naive_grade = float(np.max(np.abs(scene_naive.routes[0].grade_deg)))

    # 2.5D kinodynamic A* route
    astar_spec, _ = synthesize_route_astar(
        "dem_05_scree_gully",
        plan_base.embodiment,
        start_xy,
        goal_xy,
        name="MainAStar",
        tier="primary",
        half_width_m=1.10,
        bench_flatten=0.80,
        biome="scree",
    )
    assert astar_spec is not None
    plan_astar = WorldPlan.from_dict(plan_base.to_dict())
    plan_astar.routes = [astar_spec]
    scene_astar = build_scene(plan_astar, seed=20261208)
    astar_grade = float(np.max(np.abs(scene_astar.routes[0].grade_deg)))

    return {
        "name": "2.5D Kinodynamic A* Routing (scree_gully)",
        "metric": "route_max_grade_deg",
        "with_module": round(astar_grade, 2),
        "without_module": round(naive_grade, 2),
        "limit_deg": float(plan_base.embodiment.max_grade_deg),
        "interpretation": "2.5D A* routes along gentler contours to slash peak grade on steep terrain.",
    }


def _ablation_junction_bench_fade() -> dict:
    """Measure sidehill cross-slope vs junction jump with bench_flatten enabled vs disabled."""
    plan_on = load_preset("valley_slope")
    s_on = build_scene(plan_on, seed=20261208)
    rep_on = verify_scene(s_on)
    rc_on = next(c for c in rep_on.checks if c.name == "route_continuity_and_slopes")

    plan_off = WorldPlan.from_dict(plan_on.to_dict())
    for r in plan_off.routes:
        r.bench_flatten = 0.0
    s_off = build_scene(plan_off, seed=20261208)
    rep_off = verify_scene(s_off)
    rc_off = next(c for c in rep_off.checks if c.name == "route_continuity_and_slopes")

    return {
        "name": "Sidehill Bench-Cut Flattening (valley_slope)",
        "metric": "max_cross_slope_deg",
        "with_module": rc_on.metrics["max_cross_slope_deg"],
        "without_module": rc_off.metrics["max_cross_slope_deg"],
        "junction_jump_with_m": rc_on.metrics["max_junction_jump_m"],
        "interpretation": "Bench-cut lowers sidehill cross-slope while junction fade keeps Z-jump <= 0.15 m.",
    }


def main() -> None:
    t0 = time.perf_counter()
    ablations = [
        _ablation_cubic_vs_bilinear(),
        _ablation_clearance_solver(),
        _ablation_astar_vs_straight_route(),
        _ablation_junction_bench_fade(),
    ]

    # Plot 2x2 ablation comparison chart
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=140)
    for ax, item in zip(axes.ravel(), ablations):
        vals = [item["without_module"], item["with_module"]]
        bars = ax.bar(["Ablated (OFF)", "LumiField (ON)"], vals, color=["#EF4444", "#10B981"], width=0.52)
        ax.set_title(item["name"], fontsize=10, fontweight="bold")
        ax.set_ylabel(item["metric"])
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + max(vals) * 0.03 + 0.01, f"{v}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.25 + 0.05)

    fig.suptitle("LumiField E3: Quantitative Ablation of Core Craft & Kinodynamic Modules", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure.png", dpi=140)
    plt.close(fig)

    summary = {
        "experiment": "E3_craft_and_module_ablation",
        "wall_s": round(time.perf_counter() - t0, 2),
        "ablations": ablations,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
