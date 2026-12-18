"""Unit and round-trip tests for lumifield.export (FieldIR, viz, and OpenUSD)."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

from lumifield.export import (
    export_field_ir,
    export_usd,
    load_scene_npz,
    render_bev_overview,
    render_clearance_overlay,
    verify_scene,
    verify_usd,
)
from lumifield.schema import (
    ClearanceViolation,
    InstanceLayer,
    MeshData,
    PoiZoneSpec,
    RobotEnvelope,
    RouteData,
    RouteSpec,
    SceneData,
    WorldPlan,
)

def _find_blender_bin() -> Path | None:
    found = shutil.which("blender")
    if found:
        return Path(found)
    local_candidate = Path.home() / ".local" / "bin" / "blender"
    return local_candidate if local_candidate.is_file() else None


BLENDER_BIN = _find_blender_bin()


def _make_box_mesh(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    *,
    collision: bool = True,
    material_tag: str = "rock",
) -> MeshData:
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    pts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    uv = np.column_stack(((pts[:, 0] - cx) + 0.5, (pts[:, 1] - cy) + 0.5)).astype(np.float32)
    return MeshData(
        name=name,
        points=pts,
        faces=faces,
        uv=uv,
        collision=collision,
        material_tag=material_tag,
        static_friction=0.78,
        dynamic_friction=0.66,
    )


def _make_synthetic_scene() -> SceneData:
    """Construct a self-contained, valid synthetic SceneData fixture."""
    width_m, height_m, spacing_m = 20.0, 14.0, 0.5
    nx = int(round(width_m / spacing_m)) + 1
    ny = int(round(height_m / spacing_m)) + 1
    xs = np.linspace(0.0, width_m, nx, dtype=np.float32)
    ys = np.linspace(0.0, height_m, ny, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    # Gentle alpine slope (~6 deg in X, gentle undulation in Y)
    base_heights = (1.5 + 0.10 * X + 0.25 * np.sin(Y * 0.35)).astype(np.float32)
    heights = base_heights.copy()

    # Main trail along y = 7.0 m, plus spur branching at (10.0, 7.0) toward (18.0, 11.0)
    n_main = 41
    mx = np.linspace(1.0, 19.0, n_main, dtype=np.float32)
    my = np.full(n_main, 7.0, dtype=np.float32)
    mz = (1.5 + 0.10 * mx + 0.25 * np.sin(my * 0.35)).astype(np.float32)
    ms = np.linspace(0.0, 18.0, n_main, dtype=np.float32)
    main_route = RouteData(
        name="main_trail",
        label="Main Trail",
        tier="primary",
        s_m=ms,
        xy_m=np.column_stack((mx, my)),
        z_m=mz,
        half_width_m=np.full(n_main, 1.1, dtype=np.float32),
        grade_deg=np.full(n_main, 5.7, dtype=np.float32),
        cross_slope_deg=np.full(n_main, 3.2, dtype=np.float32),
        length_m=18.0,
        in_bounds_length_m=18.0,
    )

    n_spur = 21
    sx = np.linspace(10.0, 18.0, n_spur, dtype=np.float32)
    sy = np.linspace(7.0, 11.0, n_spur, dtype=np.float32)
    sz = (1.5 + 0.10 * sx + 0.25 * np.sin(sy * 0.35)).astype(np.float32)
    spur_len = float(np.hypot(8.0, 4.0))
    ss = np.linspace(0.0, spur_len, n_spur, dtype=np.float32)
    spur_route = RouteData(
        name="north_spur",
        label="North Spur",
        tier="secondary",
        s_m=ss,
        xy_m=np.column_stack((sx, sy)),
        z_m=sz,
        half_width_m=np.full(n_spur, 0.95, dtype=np.float32),
        grade_deg=np.full(n_spur, 6.1, dtype=np.float32),
        cross_slope_deg=np.full(n_spur, 4.0, dtype=np.float32),
        length_m=spur_len,
        in_bounds_length_m=spur_len,
    )

    # Edge SDF (<0 inside corridor)
    d_main = np.abs(Y - 7.0) - 1.1
    edge_sdf = d_main.astype(np.float32)
    wear = np.clip(1.0 - np.maximum(edge_sdf + 1.1, 0.0) / 1.1, 0.0, 1.0).astype(np.float32)
    dy, dx = np.gradient(heights, spacing_m)
    slope_deg = np.degrees(np.arctan(np.hypot(dx, dy))).astype(np.float32)

    plan = WorldPlan(
        plan_id="test_plan_01",
        dem_id="dem_test_synthetic",
        biome="alpine",
        width_m=width_m,
        height_m=height_m,
        spacing_m=spacing_m,
        embodiment=RobotEnvelope(
            footprint_width_m=0.65,
            footprint_length_m=0.96,
            max_grade_deg=22.0,
            max_cross_slope_deg=15.0,
            step_over_height_m=0.15,
            clearance_margin_m=0.15,
        ),
        routes=[
            RouteSpec(name="main_trail", label="Main Trail", tier="primary", control_points_xy=[[1.0, 7.0], [19.0, 7.0]]),
            RouteSpec(name="north_spur", label="North Spur", tier="secondary", control_points_xy=[[10.0, 7.0], [18.0, 11.0]]),
        ],
        zones=[
            PoiZoneSpec(name="CampClearing", kind="clearing", center_xy=[10.0, 7.0], radius_m=2.0, flatten_strength=0.4)
        ],
    )

    j_z = float(1.5 + 0.10 * 10.0 + 0.25 * np.sin(7.0 * 0.35))
    junctions = [{"id": "J1_NorthSpur", "name": "North Spur Fork", "xy": [10.0, 7.0], "z": j_z, "radius": 1.4}]

    meshes = {
        "boulder_cluster": _make_box_mesh("boulder_cluster", (5.0, 3.0, 2.3), (0.8, 0.7, 0.6), collision=True, material_tag="rock"),
        "fallen_log": _make_box_mesh("fallen_log", (15.0, 3.5, 3.1), (1.8, 0.3, 0.3), collision=True, material_tag="wood"),
        "snow_caps": _make_box_mesh("snow_caps", (5.0, 3.0, 2.65), (0.7, 0.6, 0.12), collision=False, material_tag="snow"),
    }

    instances = {
        "trees": InstanceLayer(
            name="trees",
            positions=np.array([[3.0, 2.0, 1.9], [14.0, 2.5, 3.0], [6.0, 12.0, 2.0]], dtype=np.float32),
            rotations_xyz=np.array([[0.0, 0.0, 0.3], [0.02, -0.01, 1.4], [0.0, 0.02, 2.5]], dtype=np.float32),
            scales=np.array([[1.0, 1.0, 1.0], [0.9, 0.9, 1.1], [1.1, 1.1, 0.95]], dtype=np.float32),
            proto_ids=np.array([0, 1, 0], dtype=np.int32),
            collision=True,
            category="tree",
        ),
        "shrubs": InstanceLayer(
            name="shrubs",
            positions=np.array([[4.0, 4.5, 2.0], [12.0, 4.2, 2.8]], dtype=np.float32),
            rotations_xyz=np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 1.8]], dtype=np.float32),
            scales=np.array([[0.8, 0.8, 0.8], [1.0, 1.0, 0.9]], dtype=np.float32),
            proto_ids=np.array([0, 1], dtype=np.int32),
            collision=False,
            category="shrub",
        ),
        "tussocks": InstanceLayer(
            name="tussocks",
            positions=np.array([[7.5, 5.2, 2.4], [11.5, 5.3, 2.8]], dtype=np.float32),
            rotations_xyz=np.zeros((2, 3), dtype=np.float32),
            scales=np.ones((2, 3), dtype=np.float32),
            proto_ids=np.array([0, 0], dtype=np.int32),
            collision=False,
            category="tussock",
        ),
        "pebbles": InstanceLayer(
            name="pebbles",
            positions=np.array([[8.0, 6.7, 2.5], [12.0, 7.2, 2.9]], dtype=np.float32),
            rotations_xyz=np.zeros((2, 3), dtype=np.float32),
            scales=np.full((2, 3), 0.08, dtype=np.float32),
            proto_ids=np.array([0, 1], dtype=np.int32),
            collision=False,
            category="pebble",
        ),
        "twigs": InstanceLayer(
            name="twigs",
            positions=np.array([[9.0, 6.5, 2.6]], dtype=np.float32),
            rotations_xyz=np.array([[0.0, 0.0, 0.8]], dtype=np.float32),
            scales=np.ones((1, 3), dtype=np.float32),
            proto_ids=np.array([0], dtype=np.int32),
            collision=False,
            category="twig",
        ),
    }

    # Rocks: rigid boulder safely off-trail, plus a small step-over stone on the corridor
    rock_footprints = [
        {"id": "boulder_01", "center_xy": [5.0, 3.0], "radius_m": 0.45, "height_m": 0.55},
        {"id": "cobble_stepover", "center_xy": [8.0, 7.05], "radius_m": 0.18, "height_m": 0.10},
    ]

    clearance_events = [
        ClearanceViolation(
            route_name="main_trail",
            s_m=4.0,
            obstacle_id="boulder_01",
            center_xy=[5.0, 6.8],
            obstacle_radius_m=0.45,
            obstacle_height_m=0.55,
            available_clearance_m=-0.25,
            required_clearance_m=0.325,
            action="relocated",
        ),
        ClearanceViolation(
            route_name="main_trail",
            s_m=7.0,
            obstacle_id="cobble_stepover",
            center_xy=[8.0, 7.05],
            obstacle_radius_m=0.18,
            obstacle_height_m=0.10,
            available_clearance_m=-0.13,
            required_clearance_m=0.325,
            action="downgraded",
        ),
    ]

    return SceneData(
        scene_id="alpine_test_v1",
        seed=20261208,
        world_plan=plan,
        width_m=width_m,
        height_m=height_m,
        spacing_m=spacing_m,
        base_heights_m=base_heights,
        heights_m=heights,
        edge_sdf_m=edge_sdf,
        wear_field=wear,
        slope_deg=slope_deg,
        routes=[main_route, spur_route],
        junctions=junctions,
        meshes=meshes,
        instances=instances,
        rock_footprints=rock_footprints,
        clearance_events=clearance_events,
        metadata={"generator": "synthetic_test_fixture"},
    )


def _check_by_name(report, name: str):
    for check in report.checks:
        if check.name == name:
            return check
    raise AssertionError(f"Check '{name}' not found in report")


# ---------------------------------------------------------------------------
# 1. Positive FieldIR Round-Trip & Verification Tests
# ---------------------------------------------------------------------------


def test_export_field_ir_round_trip(tmp_path: Path) -> None:
    scene = _make_synthetic_scene()
    out_dir = tmp_path / "field_ir_out"

    paths = export_field_ir(scene, out_dir)
    assert set(paths.keys()) == {"scene_npz", "world_plan_json", "routes_json", "report_json"}
    for p in paths.values():
        assert p.is_file()
        assert p.stat().st_size > 0

    # Strict allow_pickle=False load
    arrays = load_scene_npz(paths["scene_npz"])
    for key in (
        "base_heights_m",
        "heights_m",
        "edge_sdf_m",
        "wear_field",
        "slope_deg",
        "mesh_boulder_cluster_pts",
        "mesh_boulder_cluster_faces",
        "mesh_boulder_cluster_uv",
        "mesh_snow_caps_pts",
        "mesh_snow_caps_faces",
        "inst_trees_pos",
        "inst_trees_rot",
        "inst_trees_scl",
        "inst_trees_proto",
        "inst_pebbles_pos",
    ):
        assert key in arrays
        assert arrays[key].dtype != object
    np.testing.assert_allclose(arrays["heights_m"], scene.heights_m)

    # world_plan.json round-trip
    loaded_plan = WorldPlan.load(paths["world_plan_json"])
    assert loaded_plan.plan_id == scene.world_plan.plan_id
    assert loaded_plan.embodiment.footprint_width_m == pytest.approx(0.65)
    assert len(loaded_plan.routes) == 2

    # routes.json metadata check
    routes_meta = json.loads(paths["routes_json"].read_text(encoding="utf-8"))
    assert routes_meta["scene_id"] == "alpine_test_v1"
    assert routes_meta["seed"] == 20261208
    assert len(routes_meta["routes"]) == 2
    assert len(routes_meta["junctions"]) == 1
    assert routes_meta["instance_counts"]["trees"]["count"] == 3
    assert routes_meta["mesh_counts"]["snow_caps"]["collision"] is False
    assert len(routes_meta["clearance_events"]) == 2

    # report.json check
    report_data = json.loads(paths["report_json"].read_text(encoding="utf-8"))
    assert report_data["passed"] is True
    by_name = {c["name"]: c for c in report_data["checks"]}
    assert by_name["array_shapes_and_finiteness"]["status"] == "passed"
    assert by_name["mesh_integrity"]["status"] == "passed"
    assert by_name["route_continuity_and_slopes"]["status"] == "passed"
    assert by_name["corridor_clearance"]["status"] == "passed"
    assert by_name["usd_stage_audit"]["status"] == "skipped"


# ---------------------------------------------------------------------------
# 2. Explicit Negative Counterexamples for verify_scene
# ---------------------------------------------------------------------------


def test_verify_scene_fails_on_nan_elevation() -> None:
    scene = _make_synthetic_scene()
    scene.heights_m[5, 7] = np.nan

    report = verify_scene(scene)
    assert report.passed is False
    chk = _check_by_name(report, "array_shapes_and_finiteness")
    assert chk.status == "failed"
    assert "non-finite" in chk.message


def test_verify_scene_fails_on_out_of_range_mesh_face_index() -> None:
    scene = _make_synthetic_scene()
    bad_mesh = copy.deepcopy(scene.meshes["boulder_cluster"])
    bad_mesh.faces[0, 1] = 999
    scene.meshes["boulder_cluster"] = bad_mesh

    report = verify_scene(scene)
    assert report.passed is False
    chk = _check_by_name(report, "mesh_integrity")
    assert chk.status == "failed"
    assert "out of range" in chk.message


def test_verify_scene_fails_on_route_teleport_discontinuity() -> None:
    scene = _make_synthetic_scene()
    # Introduce a 10 m jump halfway through main_trail
    scene.routes[0].xy_m[20:, 0] += 10.0

    report = verify_scene(scene)
    assert report.passed is False
    chk = _check_by_name(report, "route_continuity_and_slopes")
    assert chk.status == "failed"
    assert "discontinuity" in chk.message


def test_verify_scene_fails_on_junction_elevation_jump() -> None:
    scene = _make_synthetic_scene()
    # Raise north_spur by 0.5 m to break junction continuity (> 0.15 m)
    scene.routes[1].z_m = scene.routes[1].z_m + 0.50

    report = verify_scene(scene)
    assert report.passed is False
    chk = _check_by_name(report, "route_continuity_and_slopes")
    assert chk.status == "failed"
    assert "junction" in chk.message


def test_verify_scene_fails_on_rigid_boulder_corridor_intrusion() -> None:
    scene = _make_synthetic_scene()
    scene.rock_footprints.append(
        {"id": "blocking_boulder", "center_xy": [12.0, 7.0], "radius_m": 0.45, "height_m": 0.50}
    )

    report = verify_scene(scene)
    assert report.passed is False
    chk = _check_by_name(report, "corridor_clearance")
    assert chk.status == "failed"
    assert chk.metrics["violation_count"] == 1
    assert chk.metrics["violations"][0]["obstacle_id"] == "blocking_boulder"


def test_verify_scene_usd_audit_skipped_statuses(tmp_path: Path) -> None:
    scene = _make_synthetic_scene()
    rep_none = verify_scene(scene, usd_path=None)
    usd_chk = _check_by_name(rep_none, "usd_stage_audit")
    assert usd_chk.status == "skipped"
    assert "not requested" in usd_chk.message.lower()
    assert rep_none.passed is True

    if importlib.util.find_spec("pxr") is None:
        rep_no_pxr = verify_scene(scene, usd_path=tmp_path / "dummy.usdc")
        usd_chk2 = _check_by_name(rep_no_pxr, "usd_stage_audit")
        assert usd_chk2.status == "skipped"
        assert "pxr" in usd_chk2.message.lower()


# ---------------------------------------------------------------------------
# 3. 2D Cartographic BEV & Clearance Visualizations
# ---------------------------------------------------------------------------


def test_render_2d_visualizations(tmp_path: Path) -> None:
    scene = _make_synthetic_scene()
    bev_path = render_bev_overview(scene, tmp_path / "bev_overview.png", dpi=120)
    clr_path = render_clearance_overlay(scene, tmp_path / "clearance_overlay.png", dpi=120)

    for png in (bev_path, clr_path):
        assert png.is_file()
        assert png.stat().st_size > 2000
        with Image.open(png) as img:
            assert img.format == "PNG"
            w, h = img.size
            assert w >= 400 and h >= 250


# ---------------------------------------------------------------------------
# 4. Optional OpenUSD ImportError & Real pxr Round-Trip Verification
# ---------------------------------------------------------------------------


def test_usd_import_error_when_pxr_missing(tmp_path: Path) -> None:
    if importlib.util.find_spec("pxr") is not None:
        pytest.skip("pxr is installed in current runtime")
    scene = _make_synthetic_scene()
    with pytest.raises(ImportError, match="OpenUSD \\(pxr\\) is required"):
        export_usd(scene, tmp_path / "out.usdc")
    with pytest.raises(ImportError, match="OpenUSD \\(pxr\\) is required"):
        verify_usd(tmp_path / "out.usdc")


def test_real_usd_export_and_pxr_verification(tmp_path: Path) -> None:
    """Export a real .usdc stage and verify Z-up, metersPerUnit, dual-layer isolation & 0 external refs."""
    usdc_path = tmp_path / "alpine_test.usdc"

    if importlib.util.find_spec("pxr") is not None:
        scene = _make_synthetic_scene()
        out = export_usd(scene, usdc_path)
        assert out.is_file() and out.stat().st_size > 0
        res = verify_usd(out)
        assert res.status == "passed", res.message
        assert res.metrics["up_axis"] == "Z"
        assert res.metrics["meters_per_unit"] == pytest.approx(1.0)
        assert res.metrics["default_prim"] == "/World"
        assert res.metrics["terrain_has_collision"] is True
        assert res.metrics["physics_obstacle_meshes"] == 2
        assert res.metrics["visual_collision_violations"] == []
        assert res.metrics["external_references"] == []
        full_rep = verify_scene(scene, usd_path=out)
        assert full_rep.passed is True
        assert _check_by_name(full_rep, "usd_stage_audit").status == "passed"
        return

    if BLENDER_BIN is None or not BLENDER_BIN.is_file():
        pytest.skip("Neither pxr nor Blender bundled pxr available")

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    result_json = tmp_path / "usd_audit_result.json"
    field_ir_dir = tmp_path / "ir_for_usd"
    scene = _make_synthetic_scene()
    export_field_ir(scene, field_ir_dir)

    driver_script = tmp_path / "run_usd_check.py"
    driver_script.write_text(
        f"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, {str(src_dir)!r})

from pxr import Sdf, Usd, UsdPhysics, UsdShade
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

res = verify_usd(exported)
full_rep = verify_scene(scene, usd_path=exported)

# Negative dual-layer test: inject CollisionAPI on a visual mesh and verify audit catches it
stage = Usd.Stage.Open(str(exported))
vis_mesh = stage.GetPrimAtPath("/World/Visual/Meshes/snow_caps")
assert vis_mesh and vis_mesh.IsValid()
UsdPhysics.CollisionAPI.Apply(vis_mesh)
tampered_path = usdc_path.with_name("tampered.usdc")
stage.GetRootLayer().Export(str(tampered_path))
tampered_res = verify_usd(tampered_path)

# Negative external asset reference test: inject a texture AssetPath and verify audit catches it
stage2 = Usd.Stage.Open(str(exported))
bad_sh = UsdShade.Shader.Define(stage2, "/World/Looks/BadTex")
bad_sh.CreateIdAttr("UsdUVTexture")
bad_sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("/nonexistent/private_tex.jpg"))
bad_ref_path = usdc_path.with_name("bad_ref.usdc")
stage2.GetRootLayer().Export(str(bad_ref_path))
bad_ref_res = verify_usd(bad_ref_path)

payload = {{
    "usd_check": {{
        "status": res.status,
        "message": res.message,
        "metrics": res.metrics,
    }},
    "full_report_passed": full_rep.passed,
    "full_report_usd_status": next(c.status for c in full_rep.checks if c.name == "usd_stage_audit"),
    "tampered_status": tampered_res.status,
    "tampered_message": tampered_res.message,
    "bad_ref_status": bad_ref_res.status,
    "bad_ref_message": bad_ref_res.message,
}}
Path({str(result_json)!r}).write_text(json.dumps(payload, indent=2), encoding="utf-8")
assert res.status == "passed", res.message
assert full_rep.passed is True
assert tampered_res.status == "failed", tampered_res.message
assert bad_ref_res.status == "failed", bad_ref_res.message
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [str(BLENDER_BIN), "--background", "--python-exit-code", "1", "--python", str(driver_script)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"Blender pxr check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert usdc_path.is_file() and usdc_path.stat().st_size > 0
    payload = json.loads(result_json.read_text(encoding="utf-8"))

    usd_chk = payload["usd_check"]
    assert usd_chk["status"] == "passed"
    assert usd_chk["metrics"]["up_axis"] == "Z"
    assert usd_chk["metrics"]["meters_per_unit"] == pytest.approx(1.0)
    assert usd_chk["metrics"]["default_prim"] == "/World"
    assert usd_chk["metrics"]["terrain_has_collision"] is True
    assert usd_chk["metrics"]["physics_obstacle_meshes"] == 2
    assert usd_chk["metrics"]["visual_prim_count"] >= 5
    assert usd_chk["metrics"]["visual_collision_violations"] == []
    assert usd_chk["metrics"]["external_references"] == []
    assert payload["full_report_passed"] is True
    assert payload["full_report_usd_status"] == "passed"
    assert payload["tampered_status"] == "failed"
    assert "decoupling violated" in payload["tampered_message"].lower()
    assert payload["bad_ref_status"] == "failed"
    assert "external asset" in payload["bad_ref_message"].lower()
