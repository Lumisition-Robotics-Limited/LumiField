#!/usr/bin/env python3
"""E4: Embodied Tasks (Task 01-03) & Closed-Loop T0 vs T1 Slip-Aware Rollout Benchmark."""
from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lumifield import build_scene
from lumifield.tasks import generate_embodied_task_pack

OUT_DIR = Path(__file__).resolve().parent
PRESETS = [
    "dem_01_alpine_ridge",
    "dem_02_valley_slope",
    "dem_03_glacial_basin",
    "dem_04_river_bench",
    "dem_05_scree_gully",
]


def main() -> None:
    t0 = time.perf_counter()
    rows = []

    for pid in PRESETS:
        scene = build_scene(pid, seed=20261208, embodiment="quadruped_go2")
        pack = generate_embodied_task_pack(scene, run_rollouts=True)
        t1_task, t2_task, t3_task = pack["tasks"]
        r0 = t2_task["rollout_t0"]
        r1 = t2_task["rollout_t1"]

        rows.append(
            {
                "preset": pid,
                "biome": scene.world_plan.biome,
                "hazard_count": len(pack["hazard_zones"]),
                "landmark_count": len(pack["landmarks"]),
                "t0_success": r0["success"],
                "t1_success": r1["success"],
                "t0_collisions": r0["collision_count"],
                "t1_collisions": r1["collision_count"],
                "t0_length_m": r0["path_length_m"],
                "t1_length_m": r1["path_length_m"],
                "t1_detour_delta_m": t2_task["detour_delta_m"],
                "t0_peak_torque_x": r0["peak_torque_multiplier"],
                "t1_peak_torque_x": r1["peak_torque_multiplier"],
                "t0_slip_energy": r0["slip_energy_index"],
                "t0_mud_exposure_s": r0["mud_exposure_s"],
                "task03_approach_reachable": t3_task.get("approach_reachable", False),
                "task03_approach_len_m": t3_task.get("approach_length_m", 0.0),
            }
        )

    # Plot E4 2-panel comparison (T0 vs T1 length & peak torque multiplier across 5 real DEMs)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=140)
    labels = ["Alpine", "Valley", "Glacial", "River", "Scree"]
    x = np.arange(len(labels))
    w = 0.36

    t0_lens = [r["t0_length_m"] for r in rows]
    t1_lens = [r["t1_length_m"] for r in rows]
    axes[0].bar(x - w / 2, t0_lens, width=w, color="#2563EB", label="T0 Nominal")
    axes[0].bar(x + w / 2, t1_lens, width=w, color="#EA580C", label="T1 Fallen-Log Detour")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Closed-Loop Path Length (m)")
    axes[0].set_title("Task 02 Dynamic Wild VLN: T0 vs T1 Rollout", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    torques = [r["t0_peak_torque_x"] for r in rows]
    slips = [r["t0_slip_energy"] for r in rows]
    bars = axes[1].bar(labels, torques, color="#7C3AED", width=0.52)
    axes[1].set_ylabel("Peak Torque Multiplier (x nominal)")
    axes[1].set_title("Terramechanics Demand (Grade + Mud Sinkage)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    for b, v, sl in zip(bars, torques, slips):
        axes[1].text(b.get_x() + b.get_width() / 2.0, v + 0.06, f"{v:.2f}x\n(slip {sl:.1f})", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, max(torques) * 1.28)

    fig.suptitle("LumiField E4: Closed-Loop Embodied Task & Terramechanics Rollouts (5 Real DEMs)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure.png", dpi=140)
    plt.close(fig)

    summary = {
        "experiment": "E4_embodied_tasks_closed_loop_rollout",
        "preset_count": len(rows),
        "t0_success_rate": round(float(np.mean([1.0 if r["t0_success"] else 0.0 for r in rows])), 4),
        "t1_success_rate": round(float(np.mean([1.0 if r["t1_success"] else 0.0 for r in rows])), 4),
        "task03_reachable_rate": round(float(np.mean([1.0 if r["task03_approach_reachable"] else 0.0 for r in rows])), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
        "rows": rows,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
