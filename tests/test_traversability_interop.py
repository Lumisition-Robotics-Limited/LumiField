"""Tests for hierarchical seeds, difficulty/embodiments, 2.5D traversability, FieldIR query, and interop."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lumifield import (
    FieldIR,
    OpenDemBank,
    SeedSpec,
    apply_difficulty,
    apply_embodiment,
    build_scene,
    generate_and_export,
    load_preset,
)
from lumifield.cli import main as cli_main
from lumifield.export import load_scene_npz
from lumifield.interop import EXPORTER_REGISTRY, run_doctor
from lumifield.traversability import (
    compute_cost_field_for_patch,
    compute_cost_field_for_scene,
    plan_path_astar_25d,
    simplify_path_to_control_points,
)
from lumifield.variation import (
    array_sha256,
    npz_content_sha256,
    validate_world_plan_dict,
    world_plan_json_schema,
)


def test_hierarchical_seeds_determinism_and_layer_isolation(tmp_path: Path) -> None:
    """Identical seeds give identical npz hashes; changing obstacle_seed preserves terrain bit-for-bit."""
    plan = load_preset("river_bench")
    res_a = generate_and_export(plan, tmp_path / "run_a", seed=20261208, render_maps=False)
    res_b = generate_and_export(plan, tmp_path / "run_b", seed=20261208, render_maps=False)

    hash_a = npz_content_sha256(load_scene_npz(tmp_path / "run_a" / "scene.npz"))
    hash_b = npz_content_sha256(load_scene_npz(tmp_path / "run_b" / "scene.npz"))
    assert hash_a == hash_b

    # Isolate obstacle seed only: base_heights_m and carved heights_m must remain identical
    ss = SeedSpec(master_seed=20261208, obstacle_seed=77777)
    s_iso = build_scene(plan, seed_spec=ss)
    s_base = res_a["scene"]
    assert array_sha256(s_iso.base_heights_m) == array_sha256(s_base.base_heights_m)
    assert array_sha256(s_iso.heights_m) == array_sha256(s_base.heights_m)
    assert s_iso.rock_footprints != s_base.rock_footprints


def test_difficulty_embodiment_and_schema_validation() -> None:
    """Difficulty scales monotonically and schema validation reports errors without raising."""
    base = load_preset("alpine_ridge")
    easy = apply_difficulty(base, "easy")
    hard = apply_difficulty(base, "hard")
    assert easy.obstacles.rock_density < hard.obstacles.rock_density
    assert easy.obstacles.cluster_count < hard.obstacles.cluster_count
    assert easy.routes[0].half_width_m > hard.routes[0].half_width_m

    g1 = apply_embodiment(base, "humanoid_g1")
    assert g1.embodiment.max_grade_deg == pytest.approx(16.0)
    assert g1.embodiment.max_cross_slope_deg == pytest.approx(11.0)

    schema = world_plan_json_schema()
    assert schema["title"] == "LumiField WorldPlan"
    assert validate_world_plan_dict(base.to_dict()) == []

    broken = base.to_dict()
    broken["dem_id"] = "nonexistent_dem_xyz"
    broken["routes"][0]["half_width_m"] = 0.20
    issues = validate_world_plan_dict(broken)
    codes = {it["code"] for it in issues}
    assert "UNKNOWN_DEM_ID" in codes
    assert "ROUTE_TOO_NARROW_FOR_ROBOT" in codes


def test_traversability_cost_field_astar_and_field_query(tmp_path: Path) -> None:
    """2.5D kinodynamic A* finds feasible paths and FieldIR.load supports O(1) runtime queries."""
    plan = load_preset("alpine_ridge")
    res = generate_and_export(plan, tmp_path / "alpine", seed=20261208, render_maps=False)
    scene = res["scene"]

    tf = compute_cost_field_for_scene(scene, plan_spacing_m=0.50)
    assert 0.3 < tf.stats["traversable_ratio"] <= 1.0
    assert 0.18 <= tf.stats["friction_mu_min"] <= tf.stats["friction_mu_max"] <= 0.80

    main = scene.routes[0]
    start_xy = (float(main.xy_m[0, 0]), float(main.xy_m[0, 1]))
    goal_xy = (float(main.xy_m[-1, 0]), float(main.xy_m[-1, 1]))
    astar = plan_path_astar_25d(tf, start_xy, goal_xy, grade_margin_factor=1.12, cross_slope_margin_factor=1.25)
    assert astar.reachable is True
    assert astar.length_m >= astar.euclidean_m * 0.95
    knots = simplify_path_to_control_points(astar.path_xy)
    assert 2 <= len(knots) <= 10

    # Test pre-carving patch cost field
    patch = OpenDemBank().load("dem_04_river_bench")
    tf_patch = compute_cost_field_for_patch(patch, plan.embodiment)
    assert tf_patch.stats["traversable_ratio"] > 0.8

    # Test FieldIR.load query API
    ir = FieldIR.load(tmp_path / "alpine")
    mid_x, mid_y = float(main.xy_m[len(main.xy_m) // 2, 0]), float(main.xy_m[len(main.xy_m) // 2, 1])
    snap = ir.query_point(mid_x, mid_y)
    assert snap["in_bounds"] is True
    assert snap["is_traversable"] is True
    assert snap["normal"][2] > 0.5
    assert snap["nearest_route"]["route_name"] in {r.name for r in scene.routes}
    assert ir.plan_path(start_xy, goal_xy).reachable is True

    # CLI query, schema, doctor smoke tests
    assert cli_main(["query", str(tmp_path / "alpine"), "--x", f"{mid_x:.2f}", "--y", f"{mid_y:.2f}", "--json"]) == 0
    assert cli_main(["schema", "-o", str(tmp_path / "world_plan.schema.json")]) == 0
    assert (tmp_path / "world_plan.schema.json").is_file()
    assert cli_main(["doctor", "--json"]) == 0


def test_interop_exporters_roundtrip_and_doctor(tmp_path: Path) -> None:
    """All built-in simulator exporters produce artifacts and pass round-trip verification."""
    scene = build_scene("river_bench", seed=20261208)

    for target in ("nav2", "mujoco", "heightmap16", "obj"):
        exp = EXPORTER_REGISTRY.get(target)
        assert exp.available() is True
        res = exp.export(scene, tmp_path / f"exp_{target}")
        assert res.passed is True, f"{target} export failed: {res.to_dict()}"
        assert len(res.files) >= 2

    # OpenUSD adapter reports cleanly whether or not pxr is installed
    usd_exp = EXPORTER_REGISTRY.get("usd")
    usd_res = usd_exp.export(scene, tmp_path / "exp_usd")
    assert usd_res.passed is True  # passed or skipped, never failed

    diag = run_doctor()
    assert diag["healthy"] is True
    assert diag["dem_bank"]["patch_count"] == 5
    exp_names = {e["name"] for e in diag["exporters"]}
    assert {"nav2", "mujoco", "heightmap16", "obj", "usd"} <= exp_names
