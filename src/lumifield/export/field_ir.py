"""FieldIR serialization and static scene verification suite."""
from __future__ import annotations

from dataclasses import asdict
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..schema import (
    CheckResult,
    SceneData,
    ValidationReport,
)

_REQUIRED_GRID_FIELDS = (
    "base_heights_m",
    "heights_m",
    "edge_sdf_m",
    "wear_field",
    "slope_deg",
)


def _json_safe(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and Paths to plain JSON types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _point_to_polyline_min_dist(px: float, py: float, xy: np.ndarray) -> tuple[float, int]:
    """Compute exact minimum Euclidean distance from (px, py) to a 2D polyline."""
    if len(xy) == 0:
        return float("inf"), 0
    if len(xy) == 1:
        d = math.hypot(px - float(xy[0, 0]), py - float(xy[0, 1]))
        return d, 0

    p = np.array([px, py], dtype=np.float64)
    a = xy[:-1]
    b = xy[1:]
    ab = b - a
    ab_len_sq = np.sum(ab * ab, axis=1)
    ap = p[None, :] - a
    t = np.where(ab_len_sq > 1e-12, np.sum(ap * ab, axis=1) / np.maximum(ab_len_sq, 1e-12), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    dists = np.linalg.norm(p[None, :] - proj, axis=1)
    best_seg = int(np.argmin(dists))
    return float(dists[best_seg]), best_seg


def _extract_xy(record: dict[str, Any]) -> tuple[float, float] | None:
    """Extract (x, y) coordinates from flexible footprint or junction dicts."""
    for key in ("center_xy", "xy", "pos_xy", "position_xy"):
        val = record.get(key)
        if val is not None and len(val) >= 2:
            return float(val[0]), float(val[1])
    if "cx" in record and "cy" in record:
        return float(record["cx"]), float(record["cy"])
    if "x" in record and "y" in record:
        return float(record["x"]), float(record["y"])
    return None


def _check_array_shapes_and_finiteness(scene: SceneData) -> CheckResult:
    errors: list[str] = []
    if scene.spacing_m <= 0.0 or not math.isfinite(scene.spacing_m):
        errors.append(f"Invalid spacing_m={scene.spacing_m}")
    if scene.width_m <= 0.0 or not math.isfinite(scene.width_m):
        errors.append(f"Invalid width_m={scene.width_m}")
    if scene.height_m <= 0.0 or not math.isfinite(scene.height_m):
        errors.append(f"Invalid height_m={scene.height_m}")

    if errors:
        return CheckResult(
            name="array_shapes_and_finiteness",
            status="failed",
            message="; ".join(errors),
            metrics={"errors": errors},
        )

    expected_nx = int(round(scene.width_m / scene.spacing_m)) + 1
    expected_ny = int(round(scene.height_m / scene.spacing_m)) + 1
    expected_shape = (expected_ny, expected_nx)

    actual_shapes: dict[str, list[int]] = {}
    non_finite_counts: dict[str, int] = {}

    for field_name in _REQUIRED_GRID_FIELDS:
        arr = np.asarray(getattr(scene, field_name))
        actual_shapes[field_name] = list(arr.shape)
        if arr.ndim != 2 or arr.shape != expected_shape:
            errors.append(
                f"{field_name} shape {tuple(arr.shape)} != expected {expected_shape}"
            )
        bad = int(np.size(arr) - np.count_nonzero(np.isfinite(arr)))
        non_finite_counts[field_name] = bad
        if bad > 0:
            errors.append(f"{field_name} contains {bad} non-finite values")

    # Also verify InstanceLayer array shapes & finiteness
    for inst_name, layer in scene.instances.items():
        pos = np.asarray(layer.positions)
        rot = np.asarray(layer.rotations_xyz)
        scl = np.asarray(layer.scales)
        pids = np.asarray(layer.proto_ids)
        n = int(pos.shape[0]) if pos.ndim >= 1 else 0
        if pos.ndim != 2 or pos.shape[1] != 3:
            errors.append(f"instance '{inst_name}' positions shape {tuple(pos.shape)} != (N, 3)")
        if rot.ndim != 2 or rot.shape != (n, 3):
            errors.append(f"instance '{inst_name}' rotations_xyz shape {tuple(rot.shape)} != ({n}, 3)")
        if scl.ndim != 2 or scl.shape != (n, 3):
            errors.append(f"instance '{inst_name}' scales shape {tuple(scl.shape)} != ({n}, 3)")
        if pids.ndim != 1 or pids.shape[0] != n:
            errors.append(f"instance '{inst_name}' proto_ids shape {tuple(pids.shape)} != ({n},)")
        for label, a in (("positions", pos), ("rotations_xyz", rot), ("scales", scl), ("proto_ids", pids)):
            bad = int(np.size(a) - np.count_nonzero(np.isfinite(a)))
            if bad > 0:
                errors.append(f"instance '{inst_name}' {label} contains {bad} non-finite values")

    heights = np.asarray(scene.heights_m)
    finite_h = heights[np.isfinite(heights)]
    metrics: dict[str, Any] = {
        "expected_shape": list(expected_shape),
        "actual_shapes": actual_shapes,
        "non_finite_counts": non_finite_counts,
        "z_min_m": round(float(finite_h.min()), 4) if finite_h.size else None,
        "z_max_m": round(float(finite_h.max()), 4) if finite_h.size else None,
    }
    if errors:
        return CheckResult(
            name="array_shapes_and_finiteness",
            status="failed",
            message="; ".join(errors),
            metrics=metrics,
        )
    return CheckResult(
        name="array_shapes_and_finiteness",
        status="passed",
        message=f"All 5 terrain grids match {expected_shape} and are 100% finite",
        metrics=metrics,
    )


def _check_mesh_integrity(scene: SceneData) -> CheckResult:
    errors: list[str] = []
    mesh_stats: dict[str, dict[str, Any]] = {}
    total_verts = 0
    total_faces = 0

    for key, mesh in scene.meshes.items():
        pts = np.asarray(mesh.points)
        faces = np.asarray(mesh.faces)
        n_pts = int(pts.shape[0]) if pts.ndim >= 1 else 0
        n_faces = int(faces.shape[0]) if faces.ndim >= 1 else 0
        mesh_stats[key] = {"vertices": n_pts, "faces": n_faces, "collision": bool(mesh.collision)}

        if pts.ndim != 2 or pts.shape[1] != 3:
            errors.append(f"mesh '{key}' points shape {tuple(pts.shape)} != (N, 3)")
            continue
        if faces.ndim != 2 or faces.shape[1] != 3:
            errors.append(f"mesh '{key}' faces shape {tuple(faces.shape)} != (M, 3)")
            continue
        if not np.issubdtype(faces.dtype, np.integer):
            errors.append(f"mesh '{key}' faces dtype {faces.dtype} is not integer")
            continue
        if n_pts < 3 or n_faces < 1:
            errors.append(f"mesh '{key}' has degenerate counts (vertices={n_pts}, faces={n_faces})")
            continue
        if not np.all(np.isfinite(pts)):
            bad = int(np.size(pts) - np.count_nonzero(np.isfinite(pts)))
            errors.append(f"mesh '{key}' points contain {bad} non-finite values")
        f_min = int(faces.min())
        f_max = int(faces.max())
        if f_min < 0 or f_max >= n_pts:
            errors.append(
                f"mesh '{key}' face indices out of range [0, {n_pts - 1}] (min={f_min}, max={f_max})"
            )
        if mesh.uv is not None:
            uv = np.asarray(mesh.uv)
            if uv.ndim not in (2, 3) or uv.shape[-1] != 2:
                errors.append(f"mesh '{key}' uv shape {tuple(uv.shape)} invalid")
            elif not np.all(np.isfinite(uv)):
                errors.append(f"mesh '{key}' uv contains non-finite values")

        total_verts += n_pts
        total_faces += n_faces

    metrics: dict[str, Any] = {
        "mesh_count": len(scene.meshes),
        "total_vertices": total_verts,
        "total_faces": total_faces,
        "meshes": mesh_stats,
    }
    if errors:
        return CheckResult(
            name="mesh_integrity",
            status="failed",
            message="; ".join(errors),
            metrics=metrics,
        )
    return CheckResult(
        name="mesh_integrity",
        status="passed",
        message=f"Verified {len(scene.meshes)} meshes ({total_verts} vertices, {total_faces} triangles)",
        metrics=metrics,
    )


def _check_route_continuity_and_slopes(scene: SceneData) -> CheckResult:
    errors: list[str] = []
    emb = scene.world_plan.embodiment
    per_route: dict[str, dict[str, Any]] = {}
    max_step_all = 0.0
    max_grade_all = 0.0
    max_cross_all = 0.0

    if not scene.routes and scene.world_plan.routes:
        errors.append("world_plan defines routes but scene.routes is empty")

    for route in scene.routes:
        xy = np.asarray(route.xy_m, dtype=np.float64)
        z = np.asarray(route.z_m, dtype=np.float64)
        s = np.asarray(route.s_m, dtype=np.float64)
        hw = np.asarray(route.half_width_m, dtype=np.float64)
        grade = np.asarray(route.grade_deg, dtype=np.float64)
        cross = np.asarray(route.cross_slope_deg, dtype=np.float64)

        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
            errors.append(f"route '{route.name}' xy_m shape {tuple(xy.shape)} invalid")
            continue
        n = len(xy)
        for label, arr in (("z_m", z), ("s_m", s), ("half_width_m", hw), ("grade_deg", grade), ("cross_slope_deg", cross)):
            if arr.ndim != 1 or len(arr) != n:
                errors.append(f"route '{route.name}' {label} shape {tuple(arr.shape)} != ({n},)")
        if not (
            np.all(np.isfinite(xy))
            and np.all(np.isfinite(z))
            and np.all(np.isfinite(s))
            and np.all(np.isfinite(hw))
            and np.all(np.isfinite(grade))
            and np.all(np.isfinite(cross))
        ):
            errors.append(f"route '{route.name}' contains non-finite values")
            continue

        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        max_step = float(steps.max()) if steps.size else 0.0
        max_step_all = max(max_step_all, max_step)
        if max_step > 2.0:
            errors.append(
                f"route '{route.name}' discontinuity: max sample step {max_step:.3f} m > 2.0 m"
            )

        in_bounds = (
            (xy[:, 0] >= 0.0)
            & (xy[:, 0] <= scene.width_m)
            & (xy[:, 1] >= 0.0)
            & (xy[:, 1] <= scene.height_m)
        )
        if not np.any(in_bounds):
            in_bounds = np.ones(n, dtype=bool)

        abs_grade = np.abs(grade[in_bounds])
        abs_cross = np.abs(cross[in_bounds])
        max_g = float(abs_grade.max())
        p95_g = float(np.percentile(abs_grade, 95))
        max_c = float(abs_cross.max())
        p95_c = float(np.percentile(abs_cross, 95))
        max_grade_all = max(max_grade_all, max_g)
        max_cross_all = max(max_cross_all, max_c)

        if max_g > emb.max_grade_deg:
            errors.append(
                f"route '{route.name}' max grade {max_g:.2f} deg > limit {emb.max_grade_deg:.2f} deg"
            )
        if max_c > emb.max_cross_slope_deg:
            errors.append(
                f"route '{route.name}' max cross-slope {max_c:.2f} deg > limit {emb.max_cross_slope_deg:.2f} deg"
            )

        per_route[route.name] = {
            "samples": n,
            "in_bounds_samples": int(np.count_nonzero(in_bounds)),
            "length_m": round(float(route.length_m), 3),
            "in_bounds_length_m": round(float(route.in_bounds_length_m), 3),
            "max_step_m": round(max_step, 4),
            "max_grade_deg": round(max_g, 3),
            "p95_grade_deg": round(p95_g, 3),
            "max_cross_slope_deg": round(max_c, 3),
            "p95_cross_slope_deg": round(p95_c, 3),
        }

    # Junction vertical continuity checks (<= 0.15 m vertical jump)
    junction_metrics: list[dict[str, Any]] = []
    max_junction_jump = 0.0
    for idx, junc in enumerate(scene.junctions):
        j_id = str(junc.get("id", junc.get("name", f"junction_{idx}")))
        j_xy = _extract_xy(junc)
        if j_xy is None:
            errors.append(f"junction '{j_id}' missing XY coordinates")
            continue
        jx, jy = j_xy
        j_radius = float(junc.get("radius", junc.get("radius_m", 1.5)))
        search_tol = min(max(j_radius, 0.75), 1.5)

        branch_z: dict[str, float] = {}
        for route in scene.routes:
            xy = np.asarray(route.xy_m, dtype=np.float64)
            z = np.asarray(route.z_m, dtype=np.float64)
            if len(xy) == 0 or not (np.all(np.isfinite(xy)) and np.all(np.isfinite(z))):
                continue
            dists = np.hypot(xy[:, 0] - jx, xy[:, 1] - jy)
            best_i = int(np.argmin(dists))
            if float(dists[best_i]) <= search_tol:
                branch_z[route.name] = float(z[best_i])

        z_vals = list(branch_z.values())
        reported_z = junc.get("z", junc.get("z_m"))
        if reported_z is not None and math.isfinite(float(reported_z)):
            z_vals_with_reported = z_vals + [float(reported_z)]
        else:
            z_vals_with_reported = z_vals

        jump_m = (max(z_vals_with_reported) - min(z_vals_with_reported)) if len(z_vals_with_reported) >= 2 else 0.0
        max_junction_jump = max(max_junction_jump, jump_m)
        junction_metrics.append(
            {
                "id": j_id,
                "xy": [round(jx, 3), round(jy, 3)],
                "matched_routes": branch_z,
                "z_jump_m": round(jump_m, 4),
            }
        )
        if jump_m > 0.15:
            errors.append(
                f"junction '{j_id}' elevation discontinuity {jump_m:.3f} m > 0.15 m"
            )

    metrics: dict[str, Any] = {
        "route_count": len(scene.routes),
        "max_step_m": round(max_step_all, 4),
        "max_grade_deg": round(max_grade_all, 3),
        "max_cross_slope_deg": round(max_cross_all, 3),
        "limit_grade_deg": float(emb.max_grade_deg),
        "limit_cross_slope_deg": float(emb.max_cross_slope_deg),
        "max_junction_jump_m": round(max_junction_jump, 4),
        "routes": per_route,
        "junctions": junction_metrics,
    }
    if errors:
        return CheckResult(
            name="route_continuity_and_slopes",
            status="failed",
            message="; ".join(errors),
            metrics=metrics,
        )
    return CheckResult(
        name="route_continuity_and_slopes",
        status="passed",
        message=(
            f"Verified {len(scene.routes)} routes (max step {max_step_all:.2f} m, "
            f"max grade {max_grade_all:.1f} deg, max cross-slope {max_cross_all:.1f} deg, "
            f"max junction jump {max_junction_jump:.3f} m)"
        ),
        metrics=metrics,
    )


def _check_corridor_clearance(scene: SceneData) -> CheckResult:
    emb = scene.world_plan.embodiment
    required_half_width = 0.5 * float(emb.footprint_width_m)
    step_over_limit = float(emb.step_over_height_m)

    valid_routes: list[tuple[str, np.ndarray]] = []
    for route in scene.routes:
        xy = np.asarray(route.xy_m, dtype=np.float64)
        if xy.ndim == 2 and xy.shape[1] == 2 and len(xy) >= 2 and np.all(np.isfinite(xy)):
            valid_routes.append((route.name, xy))

    checked_rigid = 0
    step_over_count = 0
    violations: list[dict[str, Any]] = []
    min_avail_clearance = float("inf")

    for idx, fp in enumerate(scene.rock_footprints):
        xy_pt = _extract_xy(fp)
        if xy_pt is None:
            continue
        cx, cy = xy_pt
        radius_m = float(fp.get("radius_m", fp.get("radius", fp.get("r", 0.0))))
        has_height = any(k in fp for k in ("height_m", "height", "h"))
        height_m = float(fp.get("height_m", fp.get("height", fp.get("h", 0.0))))

        # Determine whether obstacle is a rigid non-step-over hazard
        if fp.get("collision") is False:
            continue
        if has_height:
            is_rigid_hazard = height_m > step_over_limit
        else:
            is_rigid_hazard = bool(fp.get("rigid", True)) and not bool(fp.get("step_over", False))

        if not is_rigid_hazard:
            step_over_count += 1
            continue

        checked_rigid += 1
        if not valid_routes:
            continue

        best_dist = float("inf")
        best_route = ""
        for rname, rxy in valid_routes:
            d, _ = _point_to_polyline_min_dist(cx, cy, rxy)
            if d < best_dist:
                best_dist = d
                best_route = rname

        avail = abs(best_dist) - radius_m
        min_avail_clearance = min(min_avail_clearance, avail)
        if avail < required_half_width:
            obs_id = str(fp.get("id", fp.get("obstacle_id", f"rock_{idx}")))
            violations.append(
                {
                    "obstacle_id": obs_id,
                    "route_name": best_route,
                    "center_xy": [round(cx, 3), round(cy, 3)],
                    "radius_m": round(radius_m, 3),
                    "height_m": round(height_m, 3),
                    "centerline_dist_m": round(best_dist, 3),
                    "available_clearance_m": round(avail, 3),
                    "required_clearance_m": round(required_half_width, 3),
                }
            )

    metrics: dict[str, Any] = {
        "total_footprints": len(scene.rock_footprints),
        "rigid_checked": checked_rigid,
        "step_over_count": step_over_count,
        "required_half_width_m": round(required_half_width, 4),
        "step_over_height_m": round(step_over_limit, 4),
        "min_available_clearance_m": (
            round(min_avail_clearance, 4) if math.isfinite(min_avail_clearance) else None
        ),
        "violation_count": len(violations),
        "violations": violations,
    }
    if violations:
        first = violations[0]
        return CheckResult(
            name="corridor_clearance",
            status="failed",
            message=(
                f"{len(violations)} rigid obstacle(s) intrude into swept corridor "
                f"(e.g. {first['obstacle_id']} on '{first['route_name']}': "
                f"clearance {first['available_clearance_m']:.3f} m < {required_half_width:.3f} m)"
            ),
            metrics=metrics,
        )
    return CheckResult(
        name="corridor_clearance",
        status="passed",
        message=(
            f"All {checked_rigid} rigid obstacles clear swept corridor "
            f"(>= {required_half_width:.3f} m half-width; {step_over_count} step-over rocks)"
        ),
        metrics=metrics,
    )


def _check_usd_stage(usd_path: str | Path | None) -> CheckResult:
    if usd_path is None:
        return CheckResult(
            name="usd_stage_audit",
            status="skipped",
            message="USD export not requested",
            metrics={},
        )
    if importlib.util.find_spec("pxr") is None:
        return CheckResult(
            name="usd_stage_audit",
            status="skipped",
            message="pxr not installed in current Python runtime",
            metrics={"usd_path": str(usd_path)},
        )
    from .usd import verify_usd

    return verify_usd(usd_path)


def verify_scene(scene: SceneData, usd_path: str | Path | None = None) -> ValidationReport:
    """Run all static FieldIR verification gates and optional OpenUSD stage audit."""
    checks = [
        _check_array_shapes_and_finiteness(scene),
        _check_mesh_integrity(scene),
        _check_route_continuity_and_slopes(scene),
        _check_corridor_clearance(scene),
        _check_usd_stage(usd_path),
    ]
    failed_count = sum(1 for c in checks if c.status == "failed")
    passed_count = sum(1 for c in checks if c.status == "passed")
    skipped_count = sum(1 for c in checks if c.status == "skipped")

    return ValidationReport(
        passed=(failed_count == 0),
        checks=checks,
        summary={
            "scene_id": scene.scene_id,
            "seed": int(scene.seed),
            "total_checks": len(checks),
            "passed_count": passed_count,
            "failed_count": failed_count,
            "skipped_count": skipped_count,
        },
    )


def export_field_ir(
    scene: SceneData,
    out_dir: str | Path,
    report: ValidationReport | None = None,
) -> dict[str, Path]:
    """Serialize SceneData to FieldIR artifacts in an explicit output directory."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pack: dict[str, np.ndarray] = {
        "base_heights_m": np.asarray(scene.base_heights_m, dtype=np.float32),
        "heights_m": np.asarray(scene.heights_m, dtype=np.float32),
        "edge_sdf_m": np.asarray(scene.edge_sdf_m, dtype=np.float32),
        "wear_field": np.asarray(scene.wear_field, dtype=np.float32),
        "slope_deg": np.asarray(scene.slope_deg, dtype=np.float32),
    }

    for name, mesh in scene.meshes.items():
        pack[f"mesh_{name}_pts"] = np.asarray(mesh.points, dtype=np.float32)
        pack[f"mesh_{name}_faces"] = np.asarray(mesh.faces, dtype=np.int32)
        if mesh.uv is not None:
            pack[f"mesh_{name}_uv"] = np.asarray(mesh.uv, dtype=np.float32)

    for name, inst in scene.instances.items():
        pack[f"inst_{name}_pos"] = np.asarray(inst.positions, dtype=np.float32)
        pack[f"inst_{name}_rot"] = np.asarray(inst.rotations_xyz, dtype=np.float32)
        pack[f"inst_{name}_scl"] = np.asarray(inst.scales, dtype=np.float32)
        pack[f"inst_{name}_proto"] = np.asarray(inst.proto_ids, dtype=np.int32)

    for gname, garr in scene.extra_grids.items():
        arr = np.asarray(garr)
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        pack[f"grid_{gname}"] = arr

    for k, arr in pack.items():
        if arr.dtype == object:
            raise ValueError(f"Refusing to serialize object-dtype array '{k}' to scene.npz")

    npz_path = out / "scene.npz"
    np.savez_compressed(npz_path, **pack)

    world_plan_path = scene.world_plan.save(out / "world_plan.json")

    routes_payload = _build_routes_metadata(scene)
    routes_path = out / "routes.json"
    routes_path.write_text(
        json.dumps(routes_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    final_report = report if report is not None else verify_scene(scene)
    report_path = final_report.save(out / "report.json")

    return {
        "scene_npz": npz_path,
        "world_plan_json": world_plan_path,
        "routes_json": routes_path,
        "report_json": report_path,
    }


def _build_routes_metadata(scene: SceneData) -> dict[str, Any]:
    heights = np.asarray(scene.heights_m, dtype=np.float64)
    finite_h = heights[np.isfinite(heights)]
    z_min = round(float(finite_h.min()), 4) if finite_h.size else None
    z_max = round(float(finite_h.max()), 4) if finite_h.size else None

    route_entries: list[dict[str, Any]] = []
    for route in scene.routes:
        grade = np.abs(np.asarray(route.grade_deg, dtype=np.float64))
        cross = np.abs(np.asarray(route.cross_slope_deg, dtype=np.float64))
        finite_g = grade[np.isfinite(grade)]
        finite_c = cross[np.isfinite(cross)]
        route_entries.append(
            {
                "name": route.name,
                "label": route.label,
                "tier": route.tier,
                "length_m": round(float(route.length_m), 4),
                "in_bounds_length_m": round(float(route.in_bounds_length_m), 4),
                "max_grade_deg": round(float(finite_g.max()), 3) if finite_g.size else None,
                "p95_grade_deg": round(float(np.percentile(finite_g, 95)), 3) if finite_g.size else None,
                "max_cross_slope_deg": round(float(finite_c.max()), 3) if finite_c.size else None,
                "p95_cross_slope_deg": round(float(np.percentile(finite_c, 95)), 3) if finite_c.size else None,
                "s_m": _json_safe(route.s_m),
                "xy_m": _json_safe(route.xy_m),
                "z_m": _json_safe(route.z_m),
                "half_width_m": _json_safe(route.half_width_m),
                "grade_deg": _json_safe(route.grade_deg),
                "cross_slope_deg": _json_safe(route.cross_slope_deg),
            }
        )

    mesh_counts = {
        name: {
            "vertices": int(len(mesh.points)),
            "faces": int(len(mesh.faces)),
            "collision": bool(mesh.collision),
            "material_tag": mesh.material_tag,
        }
        for name, mesh in scene.meshes.items()
    }
    instance_counts = {
        name: {
            "count": int(len(inst.positions)),
            "collision": bool(inst.collision),
            "category": inst.category,
        }
        for name, inst in scene.instances.items()
    }

    return {
        "scene_id": scene.scene_id,
        "seed": int(scene.seed),
        "width_m": float(scene.width_m),
        "height_m": float(scene.height_m),
        "spacing_m": float(scene.spacing_m),
        "elevation_stats": {
            "z_min_m": z_min,
            "z_max_m": z_max,
            "relief_m": round(z_max - z_min, 4) if (z_min is not None and z_max is not None) else None,
        },
        "routes": route_entries,
        "junctions": _json_safe(scene.junctions),
        "mesh_counts": mesh_counts,
        "instance_counts": instance_counts,
        "rock_footprints": _json_safe(scene.rock_footprints),
        "clearance_events": [_json_safe(asdict(ev)) for ev in scene.clearance_events],
        "metadata": _json_safe(scene.metadata),
    }


def load_scene_npz(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load a FieldIR scene.npz archive strictly without pickle deserialization."""
    with np.load(Path(npz_path), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
