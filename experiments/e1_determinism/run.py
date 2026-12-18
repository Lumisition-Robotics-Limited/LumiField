#!/usr/bin/env python3
"""E1: Hierarchical Seed Determinism, Layer Isolation & T0->T1 Terrain Preservation Experiment."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

from lumifield import SeedSpec, build_scene, generate_and_export, load_preset
from lumifield.agent import mutate_scene_t1
from lumifield.export import load_scene_npz
from lumifield.variation import array_sha256, npz_content_sha256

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

    with tempfile.TemporaryDirectory(prefix="lumifield_e1_") as td:
        tmp = Path(td)
        for pid in PRESETS:
            plan = load_preset(pid)
            r1 = generate_and_export(plan, tmp / f"{pid}_a", seed=20261208, render_maps=False)
            r2 = generate_and_export(plan, tmp / f"{pid}_b", seed=20261208, render_maps=False)
            h1 = npz_content_sha256(load_scene_npz(tmp / f"{pid}_a" / "scene.npz"))
            h2 = npz_content_sha256(load_scene_npz(tmp / f"{pid}_b" / "scene.npz"))
            byte_exact = h1 == h2

            # Isolated obstacle_seed override: terrain hash MUST stay identical while rocks change
            s_base = r1["scene"]
            s_iso = build_scene(plan, seed_spec=SeedSpec(master_seed=20261208, obstacle_seed=90909))
            terrain_same = (
                array_sha256(s_base.heights_m) == array_sha256(s_iso.heights_m)
                and array_sha256(s_base.base_heights_m) == array_sha256(s_iso.base_heights_m)
            )
            obs_changed = s_base.rock_footprints != s_iso.rock_footprints

            # T0 -> T1 fallen_log_blockage mutation
            t1_scene, mut_rep = mutate_scene_t1(s_base, kind="fallen_log_blockage", station_frac=0.50)
            main_name = s_base.routes[0].name
            delta = mut_rep.route_detour_deltas[main_name]

            rows.append(
                {
                    "preset": pid,
                    "build_ms": r1["timings_ms"]["build_ms"],
                    "scene_npz_sha256_prefix": h1[:16],
                    "repeat_byte_exact": byte_exact,
                    "obstacle_reseed_preserves_terrain": terrain_same,
                    "obstacle_reseed_changes_rocks": obs_changed,
                    "t1_terrain_preserved": mut_rep.terrain_preserved,
                    "t0_route_len_m": delta["t0_length_m"],
                    "t1_route_len_m": delta["t1_length_m"],
                    "t1_detour_delta_m": delta["detour_delta_m"],
                    "t0_cost": delta["t0_cost"],
                    "t1_cost": delta["t1_cost"],
                }
            )

    summary = {
        "experiment": "E1_determinism_isolation_t1",
        "preset_count": len(rows),
        "all_repeat_byte_exact": all(r["repeat_byte_exact"] for r in rows),
        "all_obstacle_reseed_isolated": all(
            r["obstacle_reseed_preserves_terrain"] and r["obstacle_reseed_changes_rocks"] for r in rows
        ),
        "all_t1_terrain_preserved": all(r["t1_terrain_preserved"] for r in rows),
        "wall_s": round(time.perf_counter() - t0, 2),
        "rows": rows,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
