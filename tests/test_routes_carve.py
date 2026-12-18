"""Unit tests for lumifield.core (math_utils, routes, and carve)."""
from __future__ import annotations

import numpy as np
import pytest

from lumifield.core import (
    CarvedTerrain,
    Route,
    build_routes,
    carve_terrain,
    compute_vertex_normals,
    detect_junctions,
    evaluate_routes,
    fbm_grid,
    ridged_grid,
    sample_barycentric,
    sample_bilinear,
    smax,
    smin,
    smooth,
    smoother,
    terrain_slope_grad,
    triplanar_uv,
    unit_vec,
)
from lumifield.schema import PoiZoneSpec, RouteSpec, TerrainPrior, WorldPlan


def _make_prior(
    heights_m: np.ndarray,
    spacing_m: float = 0.20,
    dem_id: str = "synthetic_test",
) -> TerrainPrior:
    """Helper to construct a synthetic TerrainPrior without external DEM dependencies."""
    h32 = heights_m.astype(np.float32)
    ny, nx = h32.shape
    gx, gy, slope_deg = terrain_slope_grad(h32, spacing=spacing_m)
    return TerrainPrior(
        dem_id=dem_id,
        heights_m=h32,
        base_heights_m=h32.copy(),
        spacing_m=spacing_m,
        width_m=(nx - 1) * spacing_m,
        height_m=(ny - 1) * spacing_m,
        slope_deg=slope_deg,
        grad_x=gx,
        grad_y=gy,
    )


# ---------------------------------------------------------------------------
# 1. Math utilities
# ---------------------------------------------------------------------------

def test_smooth_and_smoother_properties() -> None:
    t = np.linspace(-0.5, 1.5, 201)
    s1 = smooth(t)
    s2 = smoother(t)
    assert np.all(s1 >= 0.0) and np.all(s1 <= 1.0)
    assert np.all(s2 >= 0.0) and np.all(s2 <= 1.0)
    assert np.isclose(smooth(0.0), 0.0)
    assert np.isclose(smooth(0.5), 0.5)
    assert np.isclose(smooth(1.0), 1.0)
    assert np.isclose(smoother(0.0), 0.0)
    assert np.isclose(smoother(0.5), 0.5)
    assert np.isclose(smoother(1.0), 1.0)
    assert np.all(np.diff(s1) >= -1e-12)
    assert np.all(np.diff(s2) >= -1e-12)


def test_smin_and_smax_bounds() -> None:
    rng = np.random.default_rng(7)
    a = rng.uniform(-5.0, 5.0, size=500)
    b = rng.uniform(-5.0, 5.0, size=500)
    sm = smin(a, b, k=0.72)
    sx = smax(a, b, k=0.45)
    assert np.all(sm <= np.minimum(a, b) + 1e-12)
    assert np.all(sx >= np.maximum(a, b) - 1e-12)
    # Exact min/max when |a - b| >= k
    assert np.isclose(smin(0.0, 2.0, k=0.72), 0.0)
    assert np.isclose(smax(0.0, 2.0, k=0.45), 2.0)
    # Smooth dip strictly below min when a == b
    assert np.isclose(smin(1.0, 1.0, k=0.8), 1.0 - 0.8 / 4.0)


def test_fbm_and_ridged_grids() -> None:
    rng = np.random.default_rng(42)
    # Include both large sigma (>= 18 cubic upsample path) and small sigma
    fbm = fbm_grid((128, 160), [24.0, 8.0, 2.5], [0.5, 0.3, 0.2], rng)
    assert fbm.shape == (128, 160)
    assert fbm.dtype == np.float32
    assert np.all(np.isfinite(fbm))
    assert abs(float(fbm.mean())) < 1e-4
    assert 0.35 < float(fbm.std()) < 1.25

    ridged = ridged_grid((96, 96), [20.0, 6.0], [0.6, 0.4], rng, power=1.7)
    assert ridged.shape == (96, 96)
    assert ridged.dtype == np.float32
    assert np.all(np.isfinite(ridged))
    assert float(ridged.min()) >= 0.0
    assert float(ridged.max()) <= 1.0 + 1e-6


def test_sample_barycentric_and_bilinear_exact_on_planar_slope() -> None:
    spacing = 0.25
    ny, nx = 41, 61
    xs = np.arange(nx, dtype=np.float64) * spacing
    ys = np.arange(ny, dtype=np.float64) * spacing
    X, Y = np.meshgrid(xs, ys)
    # Exact plane z = 1.5 + 0.18 * x - 0.27 * y
    plane = (1.5 + 0.18 * X - 0.27 * Y).astype(np.float64)

    rng = np.random.default_rng(123)
    qx = rng.uniform(0.0, (nx - 1) * spacing, size=300)
    qy = rng.uniform(0.0, (ny - 1) * spacing, size=300)
    expected = 1.5 + 0.18 * qx - 0.27 * qy

    zb = sample_barycentric(plane, qx, qy, spacing=spacing)
    zl = sample_bilinear(plane, qx, qy, spacing=spacing)
    assert np.allclose(zb, expected, atol=1e-12)
    assert np.allclose(zl, expected, atol=1e-12)

    # Check exact triangulation diagonal on a non-planar single cell:
    # diagonal connects (ix+1, iy) to (ix, iy+1).
    cell = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    # Lower-left triangle (u + v <= 1) has vertices (0,0)=0, (1,0)=0, (0,1)=0 -> z=0
    assert np.isclose(sample_barycentric(cell, 0.2, 0.2, spacing=1.0), 0.0)
    # Upper-right triangle (u + v > 1) at (0.75, 0.75) -> z = 1 - 0.25 - 0.25 = 0.5
    assert np.isclose(sample_barycentric(cell, 0.75, 0.75, spacing=1.0), 0.5)


def test_mesh_helpers_triplanar_uv_normals_and_slope() -> None:
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int32)
    uv = triplanar_uv(pts, faces, scale=0.5, offset=(0.1, 0.2))
    assert uv.shape == (4, 3, 2)
    assert uv.dtype == np.float32
    assert np.all(np.isfinite(uv))

    nrm = compute_vertex_normals(pts, faces)
    assert nrm.shape == (4, 3)
    assert nrm.dtype == np.float32
    assert np.all(np.isfinite(nrm))
    norms = np.linalg.norm(nrm, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    u = unit_vec(np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(u[0], [0.6, 0.8, 0.0])
    assert np.all(np.isfinite(u[1]))

    # Slope of 45 deg plane z = x
    spacing = 0.2
    X, _ = np.meshgrid(np.arange(20) * spacing, np.arange(15) * spacing)
    gx, gy, slope_deg = terrain_slope_grad(X, spacing=spacing)
    assert np.allclose(gx, 1.0, atol=1e-5)
    assert np.allclose(gy, 0.0, atol=1e-5)
    assert np.allclose(slope_deg, 45.0, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Route spline, arc-length, pose, width_profile, and nearest()
# ---------------------------------------------------------------------------

def test_route_arc_length_and_nearest_on_curved_path() -> None:
    # Quarter-circle arc of radius R = 20 m -> exact length = 10 * pi ≈ 31.4159 m
    R = 20.0
    angles = np.linspace(0.0, 0.5 * np.pi, 13)
    ctrl = [[float(R * np.cos(a)), float(R * np.sin(a))] for a in angles]
    spec = RouteSpec(
        name="Arc",
        label="Curved Arc",
        tier="primary",
        control_points_xy=ctrl,
        half_width_m=1.0,
        width_profile=[[0.0, 0.8], [0.5, 1.4], [1.0, 1.0]],
    )
    rt = Route(spec, ds_m=0.15)
    expected_len = 0.5 * np.pi * R
    assert abs(rt.length_m - expected_len) < 0.05

    # Width profile (normalized [0, 1] interpolation)
    assert np.isclose(rt.half_width(0.0), 0.8, atol=1e-3)
    assert np.isclose(rt.half_width(rt.length_m * 0.5), 1.4, atol=1e-2)
    assert np.isclose(rt.half_width(rt.length_m), 1.0, atol=1e-3)

    # Check pose + nearest round-trip on curved path with positive (left) & negative (right) offsets
    test_s = np.array([4.0, 12.0, 22.0, 28.0])
    test_off = np.array([1.2, -1.5, 0.75, -0.4])
    px, py = rt.pose(test_s, test_off)
    s_rec, off_rec, dist_rec = rt.nearest(px, py)
    assert np.allclose(s_rec, test_s, atol=0.05)
    assert np.allclose(off_rec, test_off, atol=0.03)
    assert np.allclose(dist_rec, np.abs(test_off), atol=0.03)

    # Verify chunking produces identical results to single-chunk query
    gx, gy = np.meshgrid(np.linspace(0.0, 25.0, 50), np.linspace(0.0, 25.0, 40))
    s1, o1, d1 = rt.nearest(gx, gy, chunk_size=10_000)
    s2, o2, d2 = rt.nearest(gx, gy, chunk_size=333)
    assert np.array_equal(s1, s2)
    assert np.array_equal(o1, o2)
    assert np.array_equal(d1, d2)


def test_route_closed_loop_periodic_spline() -> None:
    R = 10.0
    angles = np.linspace(0.0, 2.0 * np.pi, 17)
    ctrl = [[float(20.0 + R * np.cos(a)), float(20.0 + R * np.sin(a))] for a in angles]
    spec = RouteSpec(
        name="ClosedLoop",
        label="Closed Loop",
        tier="secondary",
        control_points_xy=ctrl,
        is_loop=True,
    )
    rt = Route(spec, ds_m=0.15)
    assert rt.is_closed is True
    assert abs(rt.length_m - 2.0 * np.pi * R) < 0.1
    # Periodic tangents match across seam
    assert np.allclose(rt.tangents[0], rt.tangents[-1], atol=1e-5)


def test_evaluate_routes_in_bounds_length() -> None:
    # Route runs from x = -5 to x = 25 along y = 10 on a 20 m x 20 m map
    spec = RouteSpec(
        name="Crossing",
        label="Crossing",
        tier="primary",
        control_points_xy=[[-5.0, 10.0], [10.0, 10.0], [25.0, 10.0]],
        half_width_m=1.0,
    )
    rt = Route(spec)
    heights = np.zeros((101, 101), dtype=np.float32)  # 20 m x 20 m at 0.20 m
    rd = evaluate_routes([rt], heights, width_m=20.0, height_m=20.0, spacing_m=0.20)[0]
    assert np.isclose(rd.length_m, 30.0, atol=0.05)
    assert np.isclose(rd.in_bounds_length_m, 20.0, atol=0.5)
    assert np.allclose(rd.grade_deg, 0.0, atol=1e-5)
    assert np.allclose(rd.cross_slope_deg, 0.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. 3-Branch Y-fork junction detection & step continuity after bench-cut
# ---------------------------------------------------------------------------

def test_three_branch_y_fork_junction_detection_and_step_continuity() -> None:
    spacing = 0.20
    ny, nx = 201, 251  # 40 m x 50 m
    xs = np.arange(nx, dtype=np.float64) * spacing
    ys = np.arange(ny, dtype=np.float64) * spacing
    X, Y = np.meshgrid(xs, ys)
    # Tilted hillside with strong cross-slope (0.28 -> ~15.6 deg) + gentle longitudinal slope
    z_hill = 2.0 + 0.06 * X + 0.28 * Y
    prior = _make_prior(z_hill, spacing_m=spacing)

    # 3-branch Y-fork meeting cleanly at (24.0, 20.0):
    # - Main trunk passes from west (4, 20) through (24, 20) to east (46, 20)
    # - NorthFork splits from (24, 20) heading NE to (44, 33)
    # - SouthFork splits from (24, 20) heading SE to (44, 7)
    plan = WorldPlan(
        plan_id="y_fork_test",
        dem_id=prior.dem_id,
        width_m=prior.width_m,
        height_m=prior.height_m,
        spacing_m=spacing,
        micro_relief_m=0.04,
        routes=[
            RouteSpec(
                name="Main",
                label="Main Trunk",
                tier="primary",
                control_points_xy=[[4.0, 20.0], [14.0, 20.0], [24.0, 20.0], [35.0, 20.0], [46.0, 20.0]],
                half_width_m=1.1,
                wear=0.90,
                bench_flatten=0.75,
            ),
            RouteSpec(
                name="NorthFork",
                label="North Branch",
                tier="secondary",
                control_points_xy=[[24.0, 20.0], [28.0, 21.8], [35.0, 26.5], [44.0, 33.0]],
                half_width_m=0.80,
                wear=0.70,
                bench_flatten=0.70,
            ),
            RouteSpec(
                name="SouthFork",
                label="South Branch",
                tier="secondary",
                control_points_xy=[[24.0, 20.0], [28.0, 18.2], [35.0, 13.5], [44.0, 7.0]],
                half_width_m=0.80,
                wear=0.70,
                bench_flatten=0.70,
            ),
        ],
    )

    carved = carve_terrain(prior, plan, np.random.default_rng(2026))
    assert isinstance(carved, CarvedTerrain)
    assert carved.heights_m.shape == (ny, nx)
    assert carved.heights_m.dtype == np.float32
    assert carved.edge_sdf_m.dtype == np.float32
    assert carved.wear_field.dtype == np.float32
    assert carved.slope_deg.dtype == np.float32
    assert float(carved.wear_field.min()) >= 0.0
    assert float(carved.wear_field.max()) <= 1.0

    # Junction detection finds the 3-branch Y-fork at ~(24.0, 20.0)
    assert len(carved.junctions) == 1
    junc = carved.junctions[0]
    assert set(junc["routes"]) == {"Main", "NorthFork", "SouthFork"}
    jx, jy = junc["xy"]
    assert np.hypot(jx - 24.0, jy - 20.0) < 0.35
    for rname in ("Main", "NorthFork", "SouthFork"):
        assert rname in junc["s_by_route"]

    # Junction step continuity check:
    # Sample each branch right at its junction station AND compare max adjacent
    # elevation step within 0.5 m of the junction against the underlying hill slope.
    z_at_junc = []
    for rt in carved.routes:
        s_j = junc["s_by_route"][rt.name]
        px, py = rt.pose(s_j, 0.0)
        z_at_junc.append(float(sample_barycentric(carved.heights_m, px, py, spacing=spacing)))
    max_branch_mismatch = max(z_at_junc) - min(z_at_junc)
    assert max_branch_mismatch < 0.03, f"Branch mismatch across junction: {max_branch_mismatch:.4f} m"

    # Also verify residual elevation jump (carved - base) along each branch across the junction
    # has no step discontinuity (max 0.25 m step delta < 0.03 m).
    residual = carved.heights_m.astype(np.float64) - z_hill
    for rt in carved.routes:
        s_j = junc["s_by_route"][rt.name]
        s_lo = max(0.0, s_j - 4.0)
        s_hi = min(rt.length_m, s_j + 4.0)
        s_win = np.arange(s_lo, s_hi + 1e-9, 0.25)
        wx, wy = rt.pose(s_win, 0.0)
        res_vals = sample_barycentric(residual, wx, wy, spacing=spacing)
        max_step = float(np.max(np.abs(np.diff(res_vals))))
        assert max_step < 0.03, f"Route {rt.name} residual step near junction: {max_step:.4f} m"


def test_detect_junctions_bypass_loop_two_junctions() -> None:
    main = Route(
        RouteSpec(
            name="Main",
            label="Main",
            tier="primary",
            control_points_xy=[[0.0, 20.0], [20.0, 20.0], [40.0, 20.0], [60.0, 20.0]],
        )
    )
    loop = Route(
        RouteSpec(
            name="LoopSE",
            label="Bypass Loop",
            tier="secondary",
            control_points_xy=[
                [15.0, 20.0],
                [20.0, 14.0],
                [30.0, 10.0],
                [40.0, 14.0],
                [45.0, 20.0],
            ],
            is_loop=True,
        )
    )
    juncs = detect_junctions([main, loop], tol_m=1.6)
    assert len(juncs) == 2
    assert abs(juncs[0]["xy"][0] - 15.0) < 0.5
    assert abs(juncs[1]["xy"][0] - 45.0) < 0.5


# ---------------------------------------------------------------------------
# 4. Sidehill bench-cut cross-slope reduction
# ---------------------------------------------------------------------------

def test_sidehill_bench_cut_reduces_cross_slope() -> None:
    spacing = 0.20
    ny, nx = 151, 201  # 30 m x 40 m
    xs = np.arange(nx, dtype=np.float64) * spacing
    ys = np.arange(ny, dtype=np.float64) * spacing
    X, Y = np.meshgrid(xs, ys)
    # Steep sidehill tilted in Y: tan(theta) = 0.30 -> ~16.7 deg cross-slope
    z_hill = 1.0 + 0.30 * Y
    prior = _make_prior(z_hill, spacing_m=spacing)

    spec = RouteSpec(
        name="Traverse",
        label="Sidehill Traverse",
        tier="primary",
        control_points_xy=[[4.0, 15.0], [16.0, 15.0], [28.0, 15.0], [36.0, 15.0]],
        half_width_m=1.1,
        wear=0.80,
        bench_flatten=0.70,
    )
    plan = WorldPlan(
        plan_id="bench_cut_test",
        dem_id=prior.dem_id,
        width_m=prior.width_m,
        height_m=prior.height_m,
        spacing_m=spacing,
        micro_relief_m=0.02,
        routes=[spec],
    )

    # Evaluate cross-slope BEFORE carving
    routes_pre = build_routes(plan)
    rd_before = evaluate_routes(
        routes_pre,
        prior.heights_m,
        width_m=prior.width_m,
        height_m=prior.height_m,
        spacing_m=spacing,
    )[0]
    mean_cross_before = float(rd_before.cross_slope_deg.mean())

    # Carve and evaluate cross-slope AFTER carving
    carved = carve_terrain(prior, plan, np.random.default_rng(101))
    rd_after = carved.route_data[0]
    mean_cross_after = float(rd_after.cross_slope_deg.mean())

    assert mean_cross_before > 15.0
    assert mean_cross_after < mean_cross_before * 0.45, (
        f"Expected substantial cross-slope reduction: before={mean_cross_before:.2f} deg, "
        f"after={mean_cross_after:.2f} deg"
    )

    # Verify SDF sign: negative on centerline, positive far off-trail
    cx, cy = carved.routes[0].pose(16.0, 0.0)
    sdf_center = float(sample_bilinear(carved.edge_sdf_m, cx, cy, spacing=spacing))
    sdf_far = float(sample_bilinear(carved.edge_sdf_m, 20.0, 2.0, spacing=spacing))
    assert sdf_center < -0.5
    assert sdf_far > 5.0


# ---------------------------------------------------------------------------
# 5. Determinism & POI zone flattening
# ---------------------------------------------------------------------------

def test_carve_determinism_and_poi_zone_flattening() -> None:
    spacing = 0.25
    ny, nx = 121, 161  # 30 m x 40 m
    xs = np.arange(nx, dtype=np.float64) * spacing
    ys = np.arange(ny, dtype=np.float64) * spacing
    X, Y = np.meshgrid(xs, ys)
    z_hill = 3.0 + 0.14 * X + 0.22 * Y
    prior = _make_prior(z_hill, spacing_m=spacing)
    prior_snapshot = prior.heights_m.copy()

    camp_center = [24.0, 18.0]
    camp_radius = 4.0
    plan = WorldPlan(
        plan_id="det_poi_test",
        dem_id=prior.dem_id,
        width_m=prior.width_m,
        height_m=prior.height_m,
        spacing_m=spacing,
        micro_relief_m=0.06,
        routes=[
            RouteSpec(
                name="Main",
                label="Main",
                tier="primary",
                control_points_xy=[[4.0, 10.0], [18.0, 14.0], [36.0, 22.0]],
                half_width_m=1.0,
                bench_flatten=0.60,
            ),
        ],
        zones=[
            PoiZoneSpec(
                name="CampClearing",
                kind="camp",
                center_xy=camp_center,
                radius_m=camp_radius,
                flatten_strength=0.85,
            )
        ],
    )

    res1 = carve_terrain(prior, plan, np.random.default_rng(999))
    res2 = carve_terrain(prior, plan, np.random.default_rng(999))
    res_other = carve_terrain(prior, plan, np.random.default_rng(1000))

    # Prior was not mutated
    assert np.array_equal(prior.heights_m, prior_snapshot)

    # Identical seed -> bitwise identical arrays
    assert np.array_equal(res1.heights_m, res2.heights_m)
    assert np.array_equal(res1.edge_sdf_m, res2.edge_sdf_m)
    assert np.array_equal(res1.wear_field, res2.wear_field)
    assert np.array_equal(res1.slope_deg, res2.slope_deg)

    # Different seed -> different micro-relief
    assert not np.array_equal(res1.heights_m, res_other.heights_m)

    # POI zone flattening demonstrably reduces elevation std & slope inside clearing core
    dist_camp = np.hypot(X - camp_center[0], Y - camp_center[1])
    core_mask = dist_camp <= camp_radius * 0.5
    std_before = float(np.std(prior.heights_m[core_mask]))
    std_after = float(np.std(res1.heights_m[core_mask]))
    slope_before = float(np.mean(prior.slope_deg[core_mask]))
    slope_after = float(np.mean(res1.slope_deg[core_mask]))
    assert std_after < std_before * 0.30
    assert slope_after < slope_before * 0.35


# ---------------------------------------------------------------------------
# 6. Validation & edge cases
# ---------------------------------------------------------------------------

def test_route_validation_errors() -> None:
    with pytest.raises(ValueError):
        Route(RouteSpec(name="Empty", label="Empty", tier="primary", control_points_xy=[]))

    with pytest.raises(ValueError):
        Route(RouteSpec(name="Single", label="Single", tier="primary", control_points_xy=[[1.0, 2.0]]))

    with pytest.raises(ValueError):
        Route(
            RouteSpec(
                name="NaNPts",
                label="NaN",
                tier="primary",
                control_points_xy=[[0.0, 0.0], [float("nan"), 5.0]],
            )
        )

    with pytest.raises(ValueError):
        Route(
            RouteSpec(
                name="DupPts",
                label="Dup",
                tier="primary",
                control_points_xy=[[3.0, 4.0], [3.0, 4.0]],
            )
        )


def test_empty_routes_handled_gracefully() -> None:
    spacing = 0.25
    ny, nx = 61, 81
    heights = np.full((ny, nx), 2.5, dtype=np.float32)
    prior = _make_prior(heights, spacing_m=spacing)
    plan = WorldPlan(
        plan_id="empty_routes",
        dem_id=prior.dem_id,
        width_m=prior.width_m,
        height_m=prior.height_m,
        spacing_m=spacing,
        micro_relief_m=0.05,
        routes=[],
    )

    assert build_routes(plan) == []
    assert detect_junctions([]) == []

    carved = carve_terrain(prior, plan, np.random.default_rng(12))
    assert carved.routes == []
    assert carved.route_data == []
    assert carved.junctions == []
    assert carved.heights_m.shape == (ny, nx)
    assert np.all(np.isfinite(carved.heights_m))
    assert np.all(carved.edge_sdf_m > 0.0)
    assert np.all(carved.wear_field == 0.0)
