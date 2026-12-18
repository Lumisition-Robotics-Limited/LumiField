#!/usr/bin/env python3
"""E2: Multi-Preset Difficulty Sweep & 2.5D Kinodynamic Traversability Analysis."""
from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lumifield import build_scene
from lumifield.agent import critique_scene

OUT_DIR = Path(__file__).resolve().parent
PRESETS = [
    "dem_01_alpine_ridge",
    "dem_02_valley_slope",
    "dem_03_glacial_basin",
    "dem_04_river_bench",
    "dem_05_scree_gully",
]
DIFFICULTIES = [0.0, 0.25, 0.50, 0.75, 1.0]
SEEDS = [20261208, 20261209]


def main() -> None:
    t0 = time.perf_counter()
    records = []

    for pid in PRESETS:
        for diff in DIFFICULTIES:
            for seed in SEEDS:
                ts = time.perf_counter()
                scene = build_scene(pid, seed=seed, difficulty=diff)
                build_ms = (time.perf_counter() - ts) * 1000.0
                crit = critique_scene(scene, strict_craft=False)
                card = crit.scene_card
                ev_total = max(1, card["clearance"]["total_events"])
                records.append(
                    {
                        "preset": pid,
                        "difficulty": diff,
                        "seed": seed,
                        "build_ms": round(build_ms, 1),
                        "passed": crit.passed,
                        "quality_score": card["quality_score"],
                        "rock_count": card["obstacles"]["total_rock_footprints"],
                        "rigid_rock_count": card["obstacles"]["rigid_rock_count"],
                        "rock_density_per_100m2": card["obstacles"]["rock_density_per_100m2"],
                        "clearance_total": card["clearance"]["total_events"],
                        "clearance_relocated": card["clearance"]["relocated"],
                        "clearance_downgraded": card["clearance"]["downgraded_step_over"],
                        "clearance_rejected": card["clearance"]["rejected"],
                        "clearance_reject_rate": round(card["clearance"]["rejected"] / ev_total, 4),
                        "traversable_area_ratio": card["traversability"]["traversable_area_ratio"],
                        "astar_reachable_rate": card["traversability"]["astar_reachable_rate"],
                        "astar_mean_detour_ratio": card["traversability"]["astar_mean_detour_ratio"],
                        "max_grade_deg": card["routes"]["max_grade_deg"],
                    }
                )

    # Aggregate by difficulty level
    by_diff = []
    for diff in DIFFICULTIES:
        sub = [r for r in records if r["difficulty"] == diff]
        by_diff.append(
            {
                "difficulty": diff,
                "n": len(sub),
                "pass_rate": round(float(np.mean([1.0 if r["passed"] else 0.0 for r in sub])), 4),
                "mean_rock_density": round(float(np.mean([r["rock_density_per_100m2"] for r in sub])), 3),
                "mean_traversable_ratio": round(float(np.mean([r["traversable_area_ratio"] for r in sub])), 4),
                "mean_astar_reachable": round(float(np.mean([r["astar_reachable_rate"] for r in sub])), 4),
                "mean_clearance_events": round(float(np.mean([r["clearance_total"] for r in sub])), 2),
                "mean_build_ms": round(float(np.mean([r["build_ms"] for r in sub])), 1),
            }
        )

    # Plot 3-panel difficulty sweep figure
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=140)
    colors = ["#2563EB", "#059669", "#7C3AED", "#D97706", "#DC2626"]
    short_names = {
        "dem_01_alpine_ridge": "Alpine Ridge",
        "dem_02_valley_slope": "Valley Slope",
        "dem_03_glacial_basin": "Glacial Basin",
        "dem_04_river_bench": "River Bench",
        "dem_05_scree_gully": "Scree Gully",
    }

    for pid, col in zip(PRESETS, colors):
        xs = DIFFICULTIES
        dens = [np.mean([r["rock_density_per_100m2"] for r in records if r["preset"] == pid and r["difficulty"] == d]) for d in xs]
        trav = [100.0 * np.mean([r["traversable_area_ratio"] for r in records if r["preset"] == pid and r["difficulty"] == d]) for d in xs]
        clr = [np.mean([r["clearance_total"] for r in records if r["preset"] == pid and r["difficulty"] == d]) for d in xs]
        lbl = short_names[pid]
        axes[0].plot(xs, dens, marker="o", color=col, linewidth=2.0, label=lbl)
        axes[1].plot(xs, trav, marker="s", color=col, linewidth=2.0, label=lbl)
        axes[2].plot(xs, clr, marker="^", color=col, linewidth=2.0, label=lbl)

    axes[0].set_title("Obstacle Density vs Difficulty", fontweight="bold")
    axes[0].set_xlabel("Difficulty Level")
    axes[0].set_ylabel("Rocks / 100 m^2")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("2.5D Traversable Area vs Difficulty", fontweight="bold")
    axes[1].set_xlabel("Difficulty Level")
    axes[1].set_ylabel("Traversable Area (%)")
    axes[1].grid(alpha=0.3)

    axes[2].set_title("Clearance Solver Interventions", fontweight="bold")
    axes[2].set_xlabel("Difficulty Level")
    axes[2].set_ylabel("Clearance Events / Scene")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8, loc="upper left")

    fig.suptitle(f"LumiField E2: Difficulty Sweep across 5 Real LiDAR DEMs ({len(records)} scenes)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure.png", dpi=140)
    plt.close(fig)

    out = {
        "experiment": "E2_difficulty_traversability_sweep",
        "total_scenes": len(records),
        "pass_count": sum(1 for r in records if r["passed"]),
        "overall_pass_rate": round(sum(1 for r in records if r["passed"]) / len(records), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
        "by_difficulty": by_diff,
        "records": records,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total_scenes": out["total_scenes"], "pass_count": out["pass_count"], "by_difficulty": by_diff}, indent=2))


if __name__ == "__main__":
    main()
