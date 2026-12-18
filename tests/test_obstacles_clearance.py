"""Unit tests for lumifield.obstacles (geometry, swept-corridor clearance, vegetation)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from lumifield.obstacles import (
    angular_outline_xy,
    audit_corridor_clearance,
    build_voronoi_bedrock_sheet,
    clip_polygon_halfplane,
    corridor_distance,
    generate_obstacles,
    generate_vegetation,
    inset_convex_polygon,
    make_rock_mesh,
    make_tube_mesh,
    merge_mesh_list,
    resolve_obstacle_clearance,
)
from lumifield.schema import (
    ObstacleRecipe,
    PoiZoneSpec,
    RobotEnvelope,
    RouteData,
    WorldPlan,
)


# ---------------------------------------------------------------------------
# Synthetic sloped DEM + Y-fork fixtures
# ---------------------------------------------------------------------------

def _make_sloped_dem(
    width_m: float = 48.0,
    height_m: float = 36.0,
    spacing_m: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nx = int(round(width_m / spacing_m)) + 1
    ny = int(round(height_m / spacing_m)) + 1
    xs = np.linspace(0.0, width_m, nx, dtype=np.float32)
    ys = np.linspace(0.0, height_m, ny, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    heights = (
        2.0
        + 0.14 * xx
        + 0.11 * yy
        + 0.45 * np.sin(0.18 * xx) * np.cos(0.16 * yy)
    ).astype(np.float32)
    gy, gx = np.gradient(heights.astype(np.float64), spacing_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    return heights, slope_deg, np.stack([xx, yy], axis=-1)


def _make_route_from_points(
    name: str,
    pts_xy: np.ndarray,
    heights_m: np.ndarray,
    spacing_m: float,
    half_width_m: float = 1.05,
    tier: str = "primary",
) -> RouteData:
    pts = np.asarray(pts_xy, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    s_m = np.r_[0.0, np.cumsum(seg_lens)]
    ny, nx = heights_m.shape
    ix = np.clip(np.round(pts[:, 0] / spacing_m).astype(int), 0, nx - 1)
    iy = np.clip(np.round(pts[:, 1] / spacing_m).astype(int), 0, ny - 1)
    z_m = heights_m[iy, ix].astype(np.float64)
    hw = np.full(len(pts), float(half_width_m), dtype=np.float64)
    zeros = np.zeros(len(pts), dtype=np.float64)
    total_len = float(s_m[-1])
    return RouteData(
        name=name,
        label=name,
        tier=tier,
        s_m=s_m,
        xy_m=pts,
        z_m=z_m,
        half_width_m=hw,
        grade_deg=zeros,
        cross_slope_deg=zeros,
        length_m=total_len,
        in_bounds_length_m=total_len,
    )


def _make_y_fork_scene(
    width_m: float = 48.0,
    height_m: float = 36.0,
    spacing_m: float = 0.20,
    include_snow_caps: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[RouteData], list[dict], WorldPlan]:
    heights_m, slope_deg, grid_xy = _make_sloped_dem(width_m, height_m, spacing_m)

    # Main trail from SW (4, 14) -> Fork (22, 18) -> NE (44, 22)
    t_main = np.linspace(0.0, 1.0, 81)
    main_x = 4.0 + 40.0 * t_main
    main_y = 14.0 + 8.0 * t_main + 1.4 * np.sin(math.pi * t_main)
    main_xy = np.column_stack((main_x, main_y))

    # Y-fork branch starting at main midpoint (t=0.45) heading N/NW toward (34, 32)
    j_idx = 36
    j_xy = main_xy[j_idx]
    t_fork = np.linspace(0.0, 1.0, 41)
    fork_x = j_xy[0] + 12.0 * t_fork
    fork_y = j_xy[1] + 13.5 * t_fork
    fork_xy = np.column_stack((fork_x, fork_y))

    r_main = _make_route_from_points("Main", main_xy, heights_m, spacing_m, half_width_m=1.10)
    r_fork = _make_route_from_points("ForkNorth", fork_xy, heights_m, spacing_m, half_width_m=0.95, tier="secondary")
    routes = [r_main, r_fork]
    junctions = [{"name": "J_ForkNorth", "xy": [float(j_xy[0]), float(j_xy[1])]}]

    # Exact edge_sdf_m (distance to nearest route centerline minus half-width) & wear_field
    gx = grid_xy[:, :, 0]
    gy = grid_xy[:, :, 1]
    edge_sdf = np.full(heights_m.shape, 1e6, dtype=np.float64)
    for rt in routes:
        # Subsample vertices densely enough for synthetic grid SDF
        pts = rt.xy_m
        hw = float(rt.half_width_m[0])
        dx = gx[:, :, None] - pts[None, None, :, 0]
        dy = gy[:, :, None] - pts[None, None, :, 1]
        d_min = np.sqrt(np.min(dx * dx + dy * dy, axis=2))
        edge_sdf = np.minimum(edge_sdf, d_min - hw)

    edge_sdf_m = edge_sdf.astype(np.float32)
    wear_field = np.clip(1.0 - np.maximum(edge_sdf_m + 1.0, 0.0) / 1.4, 0.0, 1.0).astype(np.float32)

    plan = WorldPlan(
        plan_id="test_y_fork",
        dem_id="synthetic_sloped",
        biome="alpine",
        width_m=width_m,
        height_m=height_m,
        spacing_m=spacing_m,
        embodiment=RobotEnvelope(
            footprint_width_m=0.65,
            footprint_length_m=0.96,
            step_over_height_m=0.15,
            clearance_margin_m=0.15,
        ),
        zones=[PoiZoneSpec(name="CampClearing", kind="clearing", center_xy=[12.0, 28.0], radius_m=3.5)],
        obstacles=ObstacleRecipe(
            rock_density=1.0,
            cluster_count=6,
            bedrock_sheets=2,
            root_complexes=4,
            fallen_logs=3,
            tree_count=60,
            shrub_count=90,
            tussock_count=240,
            pebble_count=400,
            twig_count=250,
            include_snow_caps=include_snow_caps,
        ),
    )
    return heights_m, edge_sdf_m, wear_field, slope_deg, routes, junctions, plan


def _assert_valid_mesh_arrays(pts: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> None:
    assert pts.dtype == np.float32
    assert faces.dtype == np.int32
    assert uv.dtype == np.float32
    assert pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0
    assert faces.ndim == 2 and faces.shape[1] == 3 and len(faces) > 0
    assert uv.shape == (len(faces), 3, 2)
    assert np.all(np.isfinite(pts))
    assert np.all(np.isfinite(uv))
    assert int(faces.min()) >= 0
    assert int(faces.max()) < len(pts)


# ---------------------------------------------------------------------------
# 1. Procedural geometry primitive tests
# ---------------------------------------------------------------------------

def test_rock_voronoi_and_tube_mesh_primitives() -> None:
    heights_m, _, _ = _make_sloped_dem(32.0, 24.0, spacing_m=0.20)
    rng = np.random.default_rng(42)

    # Polygon helpers
    poly = angular_outline_xy(rng, 16.0, 12.0, 1.4, 0.9, yaw=0.4, n_verts=9)
    assert poly.shape == (9, 2)
    clipped = clip_polygon_halfplane(poly, np.array([16.0, 12.0]), np.array([1.0, 0.0]))
    assert len(clipped) >= 3
    assert np.all(clipped[:, 0] <= 16.0 + 1e-9)
    square = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    inset = inset_convex_polygon(square, 0.25)
    assert len(inset) == 4
    assert np.allclose(inset.min(axis=0), [0.25, 0.25], atol=1e-6)
    assert np.allclose(inset.max(axis=0), [1.75, 1.75], atol=1e-6)

    # make_rock_mesh: finite, valid face indices, deeply embedded below terrain surface
    pts, faces, uv = make_rock_mesh(heights_m, poly, height_m=0.45, rng=rng, spacing_m=0.20, sink_m=0.20)
    _assert_valid_mesh_arrays(pts, faces, uv)
    surface_ctr = float(heights_m[int(round(12.0 / 0.20)), int(round(16.0 / 0.20))])
    assert float(pts[:, 2].min()) < surface_ctr - 0.15
    assert float(pts[:, 2].max()) > surface_ctr + 0.25

    # build_voronoi_bedrock_sheet: multiple valid interlocking shards
    shards = build_voronoi_bedrock_sheet(
        heights_m,
        cx=14.0,
        cy=10.0,
        length=3.4,
        width=2.1,
        yaw=0.3,
        dip_dir_xy=np.array([0.8, 0.6]),
        rng=rng,
        spacing_m=0.20,
        n_cells=6,
        height_m=0.28,
    )
    assert len(shards) >= 3
    for sp, sf, suv in shards:
        _assert_valid_mesh_arrays(sp, sf, suv)
    m_pts, m_faces, m_uv = merge_mesh_list(shards)
    _assert_valid_mesh_arrays(m_pts, m_faces, m_uv)
    assert len(m_pts) == sum(len(s[0]) for s in shards)
    assert len(m_faces) == sum(len(s[1]) for s in shards)

    # make_tube_mesh: valid closed tube for roots/logs
    u = np.linspace(0.0, 1.0, 18)
    tube_xy = np.column_stack((8.0 + 3.5 * u, 6.0 + 0.4 * np.sin(4.0 * u)))
    radii = 0.14 * (1.0 - 0.4 * u)
    bury = 0.04 * (1.0 + np.exp(-u * 10.0))
    t_pts, t_faces, t_uv = make_tube_mesh(
        heights_m, tube_xy, radii, bury, rng=rng, spacing_m=0.20, n_sides=8
    )
    _assert_valid_mesh_arrays(t_pts, t_faces, t_uv)


# ---------------------------------------------------------------------------
# 2. Clearance solver positive tests (relocate, downgrade, reject)
# ---------------------------------------------------------------------------

def test_corridor_distance_and_clearance_resolution() -> None:
    heights_m, _, _ = _make_sloped_dem(30.0, 20.0, spacing_m=0.20)
    xs = np.linspace(2.0, 28.0, 53)
    ys = np.full_like(xs, 10.0)
    route = _make_route_from_points("Main", np.column_stack((xs, ys)), heights_m, 0.20)
    envelope = RobotEnvelope(footprint_width_m=0.65, step_over_height_m=0.15, clearance_margin_m=0.15)

    rname, s_val, signed_off, tang, nrm = corridor_distance(np.array([12.0, 10.75]), [route])
    assert rname == "Main"
    assert s_val == pytest.approx(10.0, abs=1e-4)
    assert signed_off == pytest.approx(0.75, abs=1e-4)
    assert np.allclose(tang, [1.0, 0.0], atol=1e-6)
    assert np.allclose(nrm, [0.0, 1.0], atol=1e-6)

    rng = np.random.default_rng(123)
    boulder_poly = angular_outline_xy(rng, 10.0, 10.10, 0.90, 0.80, 0.2)
    candidates = [
        # Tall boulder encroaching near centerline -> should relocate onto shoulder
        {
            "id": "tall_boulder",
            "cx": 10.0,
            "cy": 10.10,
            "radius_m": 0.45,
            "height_m": 0.50,
            "kind": "boulder",
            "collision": True,
            "poly_xy": boulder_poly,
        },
        # Small cluster stone directly on tread -> should downgrade to step-over cobble
        {
            "id": "tread_stone",
            "cx": 15.0,
            "cy": 10.05,
            "radius_m": 0.25,
            "height_m": 0.22,
            "kind": "cluster",
            "collision": True,
        },
        # Huge boulder on narrow map edge where relocation cannot fit -> should reject
        {
            "id": "unrelocatable_outcrop",
            "cx": 20.0,
            "cy": 10.0,
            "radius_m": 9.2,
            "height_m": 1.20,
            "kind": "outcrop",
            "collision": True,
        },
        # Already safe off-trail boulder -> untouched
        {
            "id": "safe_boulder",
            "cx": 18.0,
            "cy": 15.0,
            "radius_m": 0.60,
            "height_m": 0.70,
            "kind": "boulder",
            "collision": True,
        },
    ]

    resolved, events = resolve_obstacle_clearance(
        candidates, [route], envelope, rng, width_m=30.0, height_m=20.0
    )

    actions_by_id = {ev.obstacle_id: ev.action for ev in events}
    assert actions_by_id["tall_boulder"] == "relocated"
    assert actions_by_id["tread_stone"] == "downgraded_step_over"
    assert actions_by_id["unrelocatable_outcrop"] == "rejected"
    assert "safe_boulder" not in actions_by_id

    # Verify relocated boulder moved outward and its polygon shifted with it
    reloc = next(c for c in resolved if c["id"] == "tall_boulder")
    assert abs(reloc["cy"] - 10.0) >= 0.5 * envelope.footprint_width_m + envelope.clearance_margin_m + 0.45
    assert np.allclose(reloc["poly_xy"].mean(axis=0), [reloc["cx"], reloc["cy"]], atol=0.15)

    # Verify downgraded cobble height is safely below step-over limit
    downgraded = next(c for c in resolved if c["id"] == "tread_stone")
    assert downgraded["height_m"] <= 0.85 * envelope.step_over_height_m

    # Verify rejected outcrop was dropped
    assert all(c["id"] != "unrelocatable_outcrop" for c in resolved)

    # Audit MUST pass with 0 unresolved violations after resolution
    passed, audit_violations, metrics = audit_corridor_clearance(resolved, [route], envelope)
    assert passed is True
    assert audit_violations == []
    assert metrics["violation_count"] == 0


# ---------------------------------------------------------------------------
# 3. Negative clearance audit test
# ---------------------------------------------------------------------------

def test_audit_detects_unresolved_centerline_boulder() -> None:
    heights_m, _, _ = _make_sloped_dem(30.0, 20.0, spacing_m=0.20)
    xs = np.linspace(2.0, 28.0, 53)
    ys = np.full_like(xs, 10.0)
    route = _make_route_from_points("Main", np.column_stack((xs, ys)), heights_m, 0.20)
    envelope = RobotEnvelope(footprint_width_m=0.65, step_over_height_m=0.15, clearance_margin_m=0.15)

    bad_footprints = [
        {
            "id": "injected_centerline_boulder",
            "cx": 14.0,
            "cy": 10.0,
            "radius_m": 0.45,
            "height_m": 0.50,
            "kind": "boulder",
            "collision": True,
        }
    ]

    passed, violations, metrics = audit_corridor_clearance(bad_footprints, [route], envelope)
    assert passed is False
    assert len(violations) == 1
    v = violations[0]
    assert v.obstacle_id == "injected_centerline_boulder"
    assert v.action == "unresolved"
    assert v.route_name == "Main"
    assert v.available_clearance_m < v.required_clearance_m
    assert metrics["violation_count"] == 1


# ---------------------------------------------------------------------------
# 4. End-to-end obstacles + vegetation on synthetic sloped DEM + Y-fork
# ---------------------------------------------------------------------------

def test_generate_obstacles_and_vegetation_end_to_end_and_deterministic() -> None:
    heights_m, edge_sdf_m, wear_field, slope_deg, routes, junctions, plan = _make_y_fork_scene(
        include_snow_caps=True
    )

    meshes_a, footprints_a, events_a = generate_obstacles(
        heights_m, edge_sdf_m, wear_field, routes, junctions, plan, np.random.default_rng(2026)
    )
    veg_a = generate_vegetation(
        heights_m, edge_sdf_m, slope_deg, junctions, plan, np.random.default_rng(2026)
    )

    # Validate every generated MeshData
    assert len(meshes_a) > 0
    assert "bedrock" in meshes_a
    assert "roots" in meshes_a
    assert "fallen_logs" in meshes_a
    assert "snow_caps" in meshes_a
    assert meshes_a["snow_caps"].collision is False
    for name, mesh in meshes_a.items():
        _assert_valid_mesh_arrays(mesh.points, mesh.faces, mesh.uv)
        assert isinstance(mesh.collision, bool)
        assert mesh.material_tag != ""
        assert 0.0 < mesh.dynamic_friction <= mesh.static_friction <= 1.5
        if name != "snow_caps":
            assert mesh.collision is True

    # Zero unresolved clearance violations across the entire Y-fork network
    passed, audit_violations, metrics = audit_corridor_clearance(
        footprints_a, routes, plan.embodiment
    )
    assert passed is True, f"Unexpected unresolved violations: {audit_violations}"
    assert audit_violations == []
    assert metrics["checked_rigid_obstacles"] > 0

    # Validate dual-layer visual-physics decoupling on vegetation
    expected_layers = {
        "trees": (True, "tree"),
        "snags": (True, "snag"),
        "shrubs": (False, "shrub"),
        "tussocks": (False, "tussock"),
        "pebbles": (False, "pebble"),
        "twigs": (False, "twig"),
    }
    assert set(veg_a.keys()) == set(expected_layers.keys())

    junc_xy = np.array([j["xy"] for j in junctions], dtype=np.float64)
    poi = plan.zones[0]

    for lname, (exp_col, exp_cat) in expected_layers.items():
        layer = veg_a[lname]
        assert layer.collision is exp_col
        assert layer.category == exp_cat
        assert layer.positions.dtype == np.float32
        assert layer.rotations_xyz.dtype == np.float32
        assert layer.scales.dtype == np.float32
        assert layer.proto_ids.dtype == np.int32
        n = len(layer.positions)
        assert n > 0, f"Expected non-empty layer {lname}"
        assert layer.positions.shape == (n, 3)
        assert layer.rotations_xyz.shape == (n, 3)
        assert layer.scales.shape == (n, 3)
        assert layer.proto_ids.shape == (n,)
        assert np.all(np.isfinite(layer.positions))
        assert np.all(np.isfinite(layer.rotations_xyz))
        assert np.all(np.isfinite(layer.scales))

    # Strict tree / snag corridor (> 1.2 m) & POI clearance checks
    from lumifield.obstacles.rocks import _sample_bilinear

    for lname in ("trees", "snags"):
        pos = veg_a[lname].positions
        eu_vals = np.asarray(
            _sample_bilinear(edge_sdf_m, pos[:, 0], pos[:, 1], spacing_m=plan.spacing_m),
            dtype=np.float64,
        )
        assert float(eu_vals.min()) > 1.2
        d_poi = np.hypot(pos[:, 0] - poi.center_xy[0], pos[:, 1] - poi.center_xy[1])
        assert float(d_poi.min()) >= poi.radius_m - 1e-4

    # Verify roots & fallen logs stay outside the swept robot corridor
    half_fp = 0.5 * plan.embodiment.footprint_width_m
    for lname in ("roots", "fallen_logs"):
        pts_xy = meshes_a[lname].points[:, :2]
        min_d = min(abs(corridor_distance(p, routes)[2]) for p in pts_xy[::10])
        assert min_d >= half_fp, f"{lname} intrudes into swept corridor: min_d={min_d:.3f}m"

    # Strict shrub junction clearance: zero shrubs inside 2.5 m of any junction
    shrub_xy = veg_a["shrubs"].positions[:, :2]
    for jxy in junc_xy:
        d_j = np.hypot(shrub_xy[:, 0] - jxy[0], shrub_xy[:, 1] - jxy[1])
        assert float(d_j.min()) >= 2.5

    # Pebbles scale within 3-11 cm range
    peb_sx = veg_a["pebbles"].scales[:, 0]
    assert float(peb_sx.min()) >= 0.029
    assert float(peb_sx.max()) <= 0.111

    # Determinism under fixed seed
    meshes_b, footprints_b, events_b = generate_obstacles(
        heights_m, edge_sdf_m, wear_field, routes, junctions, plan, np.random.default_rng(2026)
    )
    veg_b = generate_vegetation(
        heights_m, edge_sdf_m, slope_deg, junctions, plan, np.random.default_rng(2026)
    )

    assert set(meshes_a.keys()) == set(meshes_b.keys())
    for name in meshes_a:
        assert np.array_equal(meshes_a[name].points, meshes_b[name].points)
        assert np.array_equal(meshes_a[name].faces, meshes_b[name].faces)
        assert np.array_equal(meshes_a[name].uv, meshes_b[name].uv)
    assert len(footprints_a) == len(footprints_b)
    assert events_a == events_b

    for lname in veg_a:
        assert np.array_equal(veg_a[lname].positions, veg_b[lname].positions)
        assert np.array_equal(veg_a[lname].rotations_xyz, veg_b[lname].rotations_xyz)
        assert np.array_equal(veg_a[lname].scales, veg_b[lname].scales)
        assert np.array_equal(veg_a[lname].proto_ids, veg_b[lname].proto_ids)

    # Verify snow_caps toggle off omits visual snow caps
    _, _, _, _, _, _, plan_no_snow = _make_y_fork_scene(include_snow_caps=False)
    meshes_no_snow, _, _ = generate_obstacles(
        heights_m, edge_sdf_m, wear_field, routes, junctions, plan_no_snow, np.random.default_rng(2026)
    )
    assert "snow_caps" not in meshes_no_snow


def test_empty_routes_and_zero_recipe_counts() -> None:
    heights_m, slope_deg, _ = _make_sloped_dem(20.0, 16.0, spacing_m=0.20)
    edge_sdf_m = np.full(heights_m.shape, 5.0, dtype=np.float32)
    wear_field = np.zeros(heights_m.shape, dtype=np.float32)
    plan = WorldPlan(
        plan_id="empty_test",
        dem_id="flat",
        width_m=20.0,
        height_m=16.0,
        spacing_m=0.20,
        obstacles=ObstacleRecipe(
            rock_density=0.0,
            cluster_count=0,
            bedrock_sheets=0,
            root_complexes=0,
            fallen_logs=0,
            tree_count=0,
            shrub_count=0,
            tussock_count=0,
            pebble_count=0,
            twig_count=0,
            include_snow_caps=False,
        ),
    )
    meshes, fps, events = generate_obstacles(
        heights_m, edge_sdf_m, wear_field, [], [], plan, np.random.default_rng(7)
    )
    assert meshes == {}
    assert fps == []
    assert events == []

    veg = generate_vegetation(heights_m, edge_sdf_m, slope_deg, [], plan, np.random.default_rng(7))
    assert set(veg.keys()) == {"trees", "snags", "shrubs", "tussocks", "pebbles", "twigs"}
    for layer in veg.values():
        assert layer.positions.shape == (0, 3) and layer.positions.dtype == np.float32
        assert layer.rotations_xyz.shape == (0, 3) and layer.rotations_xyz.dtype == np.float32
        assert layer.scales.shape == (0, 3) and layer.scales.dtype == np.float32
        assert layer.proto_ids.shape == (0,) and layer.proto_ids.dtype == np.int32

