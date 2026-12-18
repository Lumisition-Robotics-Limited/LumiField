"""End-to-end integration tests for LumiField presets, pipeline, CLI, and OpenUSD."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

import lumifield
from lumifield import (
    OpenDemBank,
    RobotEnvelope,
    RouteSpec,
    WorldPlan,
    build_scene,
    generate_and_export,
    list_presets,
    load_preset,
    verify_scene,
)
from lumifield.cli import main as cli_main
from lumifield.export import load_scene_npz
from lumifield.presets import PRESET_ALIASES, get_preset_path

def _find_blender_bin() -> Path | None:
    found = shutil.which("blender")
    if found:
        return Path(found)
    local_bin = Path.home() / ".local" / "bin" / "blender"
    return local_bin if local_bin.is_file() else None
ALL_PRESET_IDS = [
    "dem_01_alpine_ridge",
    "dem_02_valley_slope",
    "dem_03_glacial_basin",
    "dem_04_river_bench",
    "dem_05_scree_gully",
]


def test_top_level_exports_and_preset_discovery() -> None:
    """Top-level package exports and preset listing/aliases behave as documented."""
    for symbol in (
        "OpenDemBank",
        "build_scene",
        "generate_and_export",
        "list_presets",
        "load_preset",
        "verify_scene",
        "WorldPlan",
    ):
        assert hasattr(lumifield, symbol)

    presets = list_presets()
    ids = [p["plan_id"] for p in presets]
    assert ids == ALL_PRESET_IDS

    for item in presets:
        assert set(item.keys()) == {
            "plan_id",
            "dem_id",
            "biome",
            "route_count",
            "zone_count",
            "file",
        }
        assert item["route_count"] >= 2
        assert item["zone_count"] >= 2

    # Friendly aliases resolve to the exact canonical JSON files
    for alias, canonical in PRESET_ALIASES.items():
        assert get_preset_path(alias) == get_preset_path(canonical)
        plan = load_preset(alias)
        assert plan.plan_id == canonical

    # Hero alpine preset preserves the 4 reference branches and standard robot envelope
    alpine = load_preset("alpine_ridge")
    assert [r.name for r in alpine.routes] == ["Main", "LoopSE", "ForkNW", "ForkWest"]
    assert alpine.embodiment.footprint_width_m == pytest.approx(0.65)
    assert alpine.embodiment.max_grade_deg == pytest.approx(22.0)
    assert alpine.embodiment.max_cross_slope_deg == pytest.approx(15.0)
    assert alpine.embodiment.step_over_height_m == pytest.approx(0.15)

    with pytest.raises(KeyError):
        load_preset("nonexistent_preset_xyz")


def test_preset_jsons_contain_zero_geo_metadata() -> None:
    """Bundled preset JSON files contain zero EPSG codes, lat/lon keys, or geo metadata."""
    forbidden = re.compile(
        r"\b(EPSG|WGS84|NAD83|UTM|latitude|longitude|lat_deg|lon_deg|crs|proj4)\b",
        re.IGNORECASE,
    )
    for preset_id in ALL_PRESET_IDS:
        raw = get_preset_path(preset_id).read_text(encoding="utf-8")
        assert forbidden.search(raw) is None, f"Geo token found in {preset_id}"


@pytest.mark.parametrize("preset_id", ALL_PRESET_IDS)
def test_all_real_dem_presets_e2e(preset_id: str, tmp_path: Path) -> None:
    """Every bundled real-DEM preset builds, verifies cleanly, and exports FieldIR + maps."""
    out_dir = tmp_path / preset_id
    res = generate_and_export(preset_id, out_dir, seed=20261208, render_maps=True)

    scene = res["scene"]
    report = res["report"]
    files = res["files"]

    assert report.passed is True, f"{preset_id} failed: {report.to_json()}"
    for chk in report.checks:
        assert chk.status in ("passed", "skipped"), f"{chk.name}: {chk.message}"
        if chk.name != "usd_stage_audit":
            assert chk.status == "passed"

    expected_files = [
        "world_plan.json",
        "routes.json",
        "scene.npz",
        "report.json",
        "contour_map.png",
        "bev_overview.png",
        "clearance_overlay.png",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing/empty {fname}"

    assert set(files.keys()) >= {
        "scene_npz",
        "world_plan_json",
        "routes_json",
        "report_json",
        "contour_map_png",
        "bev_overview_png",
        "clearance_overlay_png",
    }

    # Strictly verify scene.npz loads with allow_pickle=False and finite arrays
    arrays = load_scene_npz(out_dir / "scene.npz")
    for key in ("base_heights_m", "heights_m", "edge_sdf_m", "wear_field", "slope_deg"):
        assert key in arrays
        assert np.all(np.isfinite(arrays[key]))

    # Verify rendered PNGs are valid non-empty RGB(A) images
    for png_name in ("contour_map.png", "bev_overview.png", "clearance_overlay.png"):
        with Image.open(out_dir / png_name) as img:
            assert img.width > 100 and img.height > 100

    # Verify JSON payloads parse cleanly
    saved_report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert saved_report["passed"] is True
    saved_routes = json.loads((out_dir / "routes.json").read_text(encoding="utf-8"))
    assert len(saved_routes["routes"]) == len(scene.routes)


def test_build_scene_determinism() -> None:
    """Identical preset + seed produces bit-for-bit identical grids and obstacle/instance counts."""
    scene_a = build_scene("alpine_ridge", seed=20261208)
    scene_b = build_scene("alpine_ridge", seed=20261208)

    assert np.array_equal(scene_a.base_heights_m, scene_b.base_heights_m)
    assert np.array_equal(scene_a.heights_m, scene_b.heights_m)
    assert np.array_equal(scene_a.edge_sdf_m, scene_b.edge_sdf_m)
    assert np.array_equal(scene_a.wear_field, scene_b.wear_field)
    assert np.array_equal(scene_a.slope_deg, scene_b.slope_deg)

    assert len(scene_a.rock_footprints) == len(scene_b.rock_footprints)
    assert len(scene_a.clearance_events) == len(scene_b.clearance_events)
    assert set(scene_a.instances.keys()) == set(scene_b.instances.keys())
    for k in scene_a.instances:
        assert len(scene_a.instances[k].positions) == len(scene_b.instances[k].positions)
        assert np.array_equal(scene_a.instances[k].positions, scene_b.instances[k].positions)
    assert set(scene_a.meshes.keys()) == set(scene_b.meshes.keys())
    for k in scene_a.meshes:
        assert np.array_equal(scene_a.meshes[k].points, scene_b.meshes[k].points)


def test_seed_variation_changes_micro_relief_and_obstacles_while_passing() -> None:
    """Different seeds change micro-relief and obstacle placements while both pass verify_scene."""
    scene_a = build_scene("alpine_ridge", seed=20261208)
    scene_b = build_scene("alpine_ridge", seed=99)

    rep_a = verify_scene(scene_a)
    rep_b = verify_scene(scene_b)
    assert rep_a.passed is True
    assert rep_b.passed is True

    # Base spline DEM is identical, but micro-relief + carved heights differ
    assert np.array_equal(scene_a.base_heights_m, scene_b.base_heights_m)
    assert not np.array_equal(scene_a.heights_m, scene_b.heights_m)

    # Obstacle & vegetation placements differ
    fp_a = [(round(r["cx"], 3), round(r["cy"], 3)) for r in scene_a.rock_footprints[:10]]
    fp_b = [(round(r["cx"], 3), round(r["cy"], 3)) for r in scene_b.rock_footprints[:10]]
    assert fp_a != fp_b
    assert not np.array_equal(
        scene_a.instances["trees"].positions,
        scene_b.instances["trees"].positions,
    )


def test_custom_external_dem_and_procedural_fallback(tmp_path: Path) -> None:
    """Pipeline supports custom external .npz DEMs and procedural fallback DEMs end-to-end."""
    # 1. Custom external DEM (.npz)
    width_m, height_m, spacing_m = 48.0, 32.0, 1.0
    nx, ny = int(width_m) + 1, int(height_m) + 1
    xs = np.linspace(0.0, width_m, nx, dtype=np.float32)
    ys = np.linspace(0.0, height_m, ny, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    custom_z = (2.0 + 0.08 * X + 0.35 * np.sin(Y * 0.25)).astype(np.float32)
    dem_file = tmp_path / "custom_hill.npz"
    np.savez_compressed(
        dem_file,
        heights_m=custom_z,
        spacing_m=np.float32(spacing_m),
        width_m=np.float32(width_m),
        height_m=np.float32(height_m),
    )

    custom_plan = WorldPlan(
        plan_id="custom_hill_plan",
        dem_id="custom_hill",
        biome="woodland",
        width_m=width_m,
        height_m=height_m,
        spacing_m=0.20,
        micro_relief_m=0.04,
        embodiment=RobotEnvelope(),
        routes=[
            RouteSpec(
                name="Main",
                label="Custom Main",
                tier="primary",
                control_points_xy=[[3.0, 16.0], [16.0, 16.5], [32.0, 16.0], [45.0, 15.5]],
                half_width_m=1.0,
            ),
            RouteSpec(
                name="Spur",
                label="Custom Spur",
                tier="spur",
                control_points_xy=[[24.0, 16.3], [28.0, 22.0], [34.0, 27.0]],
                half_width_m=0.85,
            ),
        ],
    )
    plan_json = tmp_path / "custom_plan.json"
    custom_plan.save(plan_json)

    res_custom = generate_and_export(
        plan_json,
        tmp_path / "out_custom",
        dem_path=dem_file,
        seed=7,
        render_maps=True,
    )
    assert res_custom["report"].passed is True
    assert res_custom["scene"].metadata["custom_dem"] is True
    assert (tmp_path / "out_custom" / "bev_overview.png").is_file()

    # 2. Procedural DEM fallback
    proc_plan = WorldPlan(
        plan_id="procedural_valley_plan",
        dem_id="procedural_fallback_dem",
        biome="alpine",
        width_m=64.0,
        height_m=48.0,
        spacing_m=0.20,
        micro_relief_m=0.05,
        embodiment=RobotEnvelope(max_grade_deg=32.0, max_cross_slope_deg=24.0),
        routes=[
            RouteSpec(
                name="ValleySpine",
                label="Procedural Valley Trail",
                tier="primary",
                control_points_xy=[[4.0, 22.0], [20.0, 26.0], [40.0, 22.0], [60.0, 24.0]],
                half_width_m=1.05,
                bench_flatten=0.80,
            ),
        ],
    )
    res_proc = generate_and_export(
        proc_plan,
        tmp_path / "out_proc",
        seed=20261208,
        use_procedural_fallback=True,
        render_maps=False,
    )
    assert res_proc["report"].passed is True
    assert res_proc["scene"].metadata["use_procedural_fallback"] is True
    assert (tmp_path / "out_proc" / "scene.npz").is_file()


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI supports dem list/retrieve/contour, preset list, build, and verify commands."""
    # 1. dem list --json
    assert cli_main(["dem", "list", "--json"]) == 0
    dem_list_out = json.loads(capsys.readouterr().out)
    assert len(dem_list_out) == 5

    # 2. dem retrieve --biome alpine --json
    assert cli_main(["dem", "retrieve", "--biome", "alpine", "--json"]) == 0
    dem_ret_out = json.loads(capsys.readouterr().out)
    assert dem_ret_out["dem_id"] == "dem_01_alpine_ridge"

    # 3. dem contour
    contour_png = tmp_path / "dem01_contour.png"
    assert cli_main(["dem", "contour", "dem_01_alpine_ridge", "-o", str(contour_png)]) == 0
    capsys.readouterr()
    assert contour_png.is_file() and contour_png.stat().st_size > 0

    # 4. preset list --json
    assert cli_main(["preset", "list", "--json"]) == 0
    preset_list_out = json.loads(capsys.readouterr().out)
    assert [p["plan_id"] for p in preset_list_out] == ALL_PRESET_IDS

    # 5. build --preset alpine_ridge --seed 20261208
    out_dir = tmp_path / "cli_alpine"
    rc = cli_main(
        [
            "build",
            "--preset",
            "alpine_ridge",
            "--seed",
            "20261208",
            "-o",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    build_payload = json.loads(capsys.readouterr().out)
    assert build_payload["passed"] is True
    assert build_payload["route_count"] == 4
    assert (out_dir / "scene.npz").is_file()
    assert (out_dir / "contour_map.png").is_file()

    # 6. verify <out_dir>
    assert cli_main(["verify", str(out_dir), "--json"]) == 0
    verify_payload = json.loads(capsys.readouterr().out)
    assert verify_payload["passed"] is True

    # 7. verify fails cleanly on incomplete directory
    bad_dir = tmp_path / "incomplete"
    bad_dir.mkdir()
    assert cli_main(["verify", str(bad_dir), "--json"]) == 1
    bad_payload = json.loads(capsys.readouterr().out)
    assert bad_payload["passed"] is False


def test_real_alpine_openusd_roundtrip(tmp_path: Path) -> None:
    """Export real dem_01_alpine_ridge scene to .usdc and verify with OpenUSD pxr."""
    has_pxr = importlib.util.find_spec("pxr") is not None
    blender_bin = _find_blender_bin()
    if not has_pxr and blender_bin is None:
        pytest.skip("Neither system pxr nor Blender OpenUSD runtime is available")

    if has_pxr:
        out_dir = tmp_path / "alpine_usd_native"
        res = generate_and_export(
            "alpine_ridge",
            out_dir,
            seed=20261208,
            export_usd_file=True,
            render_maps=False,
        )
        assert res["report"].passed is True
        usd_chk = next(c for c in res["report"].checks if c.name == "usd_stage_audit")
        assert usd_chk.status == "passed", usd_chk.message
        assert usd_chk.metrics["up_axis"] == "Z"
        assert usd_chk.metrics["meters_per_unit"] == pytest.approx(1.0)
        assert usd_chk.metrics["default_prim"] == "/World"
        assert usd_chk.metrics["terrain_has_collision"] is True
        assert usd_chk.metrics["physics_obstacle_meshes"] >= 5
        assert usd_chk.metrics["visual_prim_count"] >= 5
        assert usd_chk.metrics["visual_collision_violations"] == []
        assert usd_chk.metrics["external_references"] == []
        return

    # System Python lacks pxr: export FieldIR here, then run real OpenUSD export+verify in Blender
    field_ir_dir = tmp_path / "alpine_ir"
    res = generate_and_export(
        "alpine_ridge",
        field_ir_dir,
        seed=20261208,
        export_usd_file=False,
        render_maps=False,
    )
    assert res["report"].passed is True

    usdc_path = tmp_path / "dem_01_alpine_ridge.usdc"
    result_json = tmp_path / "alpine_usd_result.json"
    src_dir = Path(__file__).resolve().parent.parent / "src"
    driver_script = tmp_path / "run_alpine_usd_roundtrip.py"
    driver_script.write_text(
        f"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, {str(src_dir)!r})

from lumifield.export import export_usd, load_scene_npz, verify_scene, verify_usd
from lumifield.schema import InstanceLayer, MeshData, RouteData, SceneData, WorldPlan

ir_dir = Path({str(field_ir_dir)!r})
arrays = load_scene_npz(ir_dir / "scene.npz")
plan = WorldPlan.load(ir_dir / "world_plan.json")
routes_meta = json.loads((ir_dir / "routes.json").read_text(encoding="utf-8"))

routes = [
    RouteData(
        name=r["name"],
        label=r["label"],
        tier=r["tier"],
        s_m=np.asarray(r["s_m"], dtype=np.float32),
        xy_m=np.asarray(r["xy_m"], dtype=np.float32),
        z_m=np.asarray(r["z_m"], dtype=np.float32),
        half_width_m=np.asarray(r["half_width_m"], dtype=np.float32),
        grade_deg=np.asarray(r["grade_deg"], dtype=np.float32),
        cross_slope_deg=np.asarray(r["cross_slope_deg"], dtype=np.float32),
        length_m=float(r["length_m"]),
        in_bounds_length_m=float(r["in_bounds_length_m"]),
    )
    for r in routes_meta["routes"]
]

meshes = {{}}
for mname, minfo in routes_meta["mesh_counts"].items():
    uv_key = f"mesh_{{mname}}_uv"
    meshes[mname] = MeshData(
        name=mname,
        points=arrays[f"mesh_{{mname}}_pts"],
        faces=arrays[f"mesh_{{mname}}_faces"],
        uv=arrays[uv_key] if uv_key in arrays else None,
        collision=bool(minfo["collision"]),
        material_tag=str(minfo["material_tag"]),
    )

instances = {{}}
for iname, iinfo in routes_meta["instance_counts"].items():
    instances[iname] = InstanceLayer(
        name=iname,
        positions=arrays[f"inst_{{iname}}_pos"],
        rotations_xyz=arrays[f"inst_{{iname}}_rot"],
        scales=arrays[f"inst_{{iname}}_scl"],
        proto_ids=arrays[f"inst_{{iname}}_proto"],
        collision=bool(iinfo["collision"]),
        category=str(iinfo["category"]),
    )

scene = SceneData(
    scene_id=routes_meta["scene_id"],
    seed=int(routes_meta["seed"]),
    world_plan=plan,
    width_m=float(routes_meta["width_m"]),
    height_m=float(routes_meta["height_m"]),
    spacing_m=float(routes_meta["spacing_m"]),
    base_heights_m=arrays["base_heights_m"],
    heights_m=arrays["heights_m"],
    edge_sdf_m=arrays["edge_sdf_m"],
    wear_field=arrays["wear_field"],
    slope_deg=arrays["slope_deg"],
    routes=routes,
    junctions=routes_meta["junctions"],
    meshes=meshes,
    instances=instances,
    rock_footprints=routes_meta["rock_footprints"],
)

usdc_path = Path({str(usdc_path)!r})
exported = export_usd(scene, usdc_path)
assert exported.is_file() and exported.stat().st_size > 0

usd_res = verify_usd(exported)
full_rep = verify_scene(scene, usd_path=exported)

payload = {{
    "status": usd_res.status,
    "message": usd_res.message,
    "metrics": usd_res.metrics,
    "full_report_passed": full_rep.passed,
    "full_report_usd_status": next(c.status for c in full_rep.checks if c.name == "usd_stage_audit"),
}}
Path({str(result_json)!r}).write_text(json.dumps(payload, indent=2), encoding="utf-8")
assert usd_res.status == "passed", usd_res.message
assert full_rep.passed is True
""",
        encoding="utf-8",
    )

    assert blender_bin is not None
    proc = subprocess.run(
        [
            str(blender_bin),
            "--background",
            "--python-exit-code",
            "1",
            "--python",
            str(driver_script),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"Blender OpenUSD alpine round-trip failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert usdc_path.is_file() and usdc_path.stat().st_size > 0

    payload = json.loads(result_json.read_text(encoding="utf-8"))
    assert payload["status"] == "passed", payload["message"]
    assert payload["full_report_passed"] is True
    assert payload["full_report_usd_status"] == "passed"
    metrics = payload["metrics"]
    assert metrics["up_axis"] == "Z"
    assert metrics["meters_per_unit"] == pytest.approx(1.0)
    assert metrics["default_prim"] == "/World"
    assert metrics["terrain_has_collision"] is True
    assert metrics["physics_obstacle_meshes"] >= 5
    assert metrics["visual_prim_count"] >= 5
    assert metrics["visual_collision_violations"] == []
    assert metrics["external_references"] == []
