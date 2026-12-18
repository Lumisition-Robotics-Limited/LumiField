"""Tests for D8 hydrology, terramechanics hazards, field structures, PBR baking, and embodied tasks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lumifield import build_scene, generate_and_export
from lumifield.export.field_ir import load_scene_npz
from lumifield.tasks import generate_embodied_task_pack, run_closed_loop_rollout


def test_world_complexity_layers_in_field_ir(tmp_path: Path) -> None:
    """Hydrology, hazards, structures, and 5-layer PBR grids build cleanly and serialize without pickle."""
    res = generate_and_export("river_bench", tmp_path / "river", seed=20261208, render_maps=False)
    scene = res["scene"]
    assert res["report"].passed is True

    # Extra grids serialized cleanly into scene.npz
    arrays = load_scene_npz(tmp_path / "river" / "scene.npz")
    for key in (
        "grid_wetness",
        "grid_flow_accum",
        "grid_friction_mu",
        "grid_sinkage_depth_m",
        "grid_surface_class",
        "grid_terrain_colors",
        "grid_terrain_roughness",
        "grid_terrain_ao",
    ):
        assert key in arrays
        assert np.all(np.isfinite(arrays[key]))

    assert 0.18 <= float(arrays["grid_friction_mu"].min()) <= float(arrays["grid_friction_mu"].max()) <= 0.80
    assert arrays["grid_terrain_colors"].shape == (*scene.heights_m.shape, 3)

    # Hazards, boardwalk, landmarks & Task 03 supply props populated
    assert len(scene.metadata["hazard_zones"]) >= 2
    assert len(scene.metadata["landmarks"]) >= 2
    assert "supply_box" in scene.metadata["task_props"]
    assert "camp_stone_pad" in scene.meshes
    assert "supply_box" in scene.meshes
    assert "water_puddles" in scene.meshes
    assert scene.meshes["water_puddles"].collision is False


def test_embodied_tasks_pack_and_closed_loop_rollout(tmp_path: Path) -> None:
    """Task 01-03 mission pack exports 6-DoF trajectories and succeeds on T0 & T1 closed-loop rollouts."""
    scene = build_scene("alpine_ridge", seed=20261208, embodiment="quadruped_go2")
    pack = generate_embodied_task_pack(scene, out_dir=tmp_path / "tasks", run_rollouts=True)

    assert len(pack["tasks"]) == 3
    t1, t2, t3 = pack["tasks"]
    assert t1["rollout_t0"]["success"] is True
    assert t2["terrain_preserved"] is True
    assert t2["rollout_t1"]["success"] is True
    assert t2["rollout_t1"]["collision_count"] == 0
    assert t3["available"] is True and t3["approach_reachable"] is True

    assert (tmp_path / "tasks" / "tasks.json").is_file()
    traj = load_scene_npz(tmp_path / "tasks" / "trajectories.npz")
    assert traj["task01_t0_6dof"].shape[1] == 8
    assert traj["task02_t1_6dof"].shape[1] == 8

    # Standalone rollout API check
    path_xy = scene.routes[0].xy_m
    xyzyaw, metrics = run_closed_loop_rollout(scene, path_xy)
    assert metrics.success is True
    assert len(xyzyaw) > 10


def test_dem_bank_nonplanar_relief_morphology() -> None:
    """OpenDemBank quantifies non-planar relief so agents distinguish true ridges from tilted planes."""
    from lumifield.topo import OpenDemBank

    bank = OpenDemBank()
    patches = {p["dem_id"]: p["stats"] for p in bank.list_patches()}
    assert patches["dem_03_glacial_basin"]["nonplanar_relief_m"] > 12.0
    assert patches["dem_05_scree_gully"]["nonplanar_relief_m"] > 10.0
    assert patches["dem_02_valley_slope"]["plane_r2"] > 0.90

    dramatic = bank.retrieve(biome="alpine", min_nonplanar_relief_m=10.0)
    assert dramatic.dem_id == "dem_03_glacial_basin"
