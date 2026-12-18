"""Swept-corridor robot clearance resolution and static auditing."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..schema import ClearanceViolation, RobotEnvelope, RouteData


def _nearest_route_projection(
    xy: np.ndarray,
    routes: list[RouteData],
) -> tuple[str, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Find nearest point on any route polyline for ``xy``.

    Returns ``(route_name, s_m, signed_lateral_offset_m, tangent_xy, normal_xy, proj_xy)``.
    """
    pt = np.asarray(xy, dtype=np.float64).reshape(2)
    best_dist2 = float("inf")
    best_name = ""
    best_s = 0.0
    best_signed = float("inf")
    best_tang = np.array([1.0, 0.0], dtype=np.float64)
    best_nrm = np.array([0.0, 1.0], dtype=np.float64)
    best_proj = pt.copy()

    for route in routes:
        pts = np.asarray(route.xy_m, dtype=np.float64)
        n_pts = len(pts)
        if n_pts == 0:
            continue
        s_arr = np.asarray(route.s_m, dtype=np.float64)
        if n_pts == 1:
            diff = pt - pts[0]
            dist2 = float(diff[0] * diff[0] + diff[1] * diff[1])
            if dist2 < best_dist2:
                best_dist2 = dist2
                best_name = route.name
                best_s = float(s_arr[0]) if len(s_arr) > 0 else 0.0
                tang = np.array([1.0, 0.0], dtype=np.float64)
                nrm = np.array([0.0, 1.0], dtype=np.float64)
                dist = math.sqrt(dist2)
                sign = 1.0 if float(np.dot(diff, nrm)) >= 0.0 else -1.0
                best_signed = 0.0 if dist < 1e-12 else sign * dist
                best_tang = tang
                best_nrm = nrm
                best_proj = pts[0].copy()
            continue

        a = pts[:-1]
        b = pts[1:]
        ab = b - a
        ab_len2 = np.sum(ab * ab, axis=1)
        ap = pt[None, :] - a
        t = np.clip(np.sum(ap * ab, axis=1) / np.maximum(ab_len2, 1e-12), 0.0, 1.0)
        proj = a + t[:, None] * ab
        diff = pt[None, :] - proj
        dist2_arr = np.sum(diff * diff, axis=1)
        idx = int(np.argmin(dist2_arr))
        dist2 = float(dist2_arr[idx])

        if dist2 < best_dist2:
            best_dist2 = dist2
            best_name = route.name
            seg_vec = ab[idx]
            seg_len = float(np.hypot(seg_vec[0], seg_vec[1]))
            if seg_len < 1e-9:
                # Fall back to neighboring non-degenerate segment if present.
                nz = np.flatnonzero(ab_len2 > 1e-12)
                if len(nz) > 0:
                    near_nz = int(nz[np.argmin(np.abs(nz - idx))])
                    seg_vec = ab[near_nz]
                    seg_len = float(np.hypot(seg_vec[0], seg_vec[1]))
            if seg_len >= 1e-9:
                tang = seg_vec / seg_len
            else:
                tang = np.array([1.0, 0.0], dtype=np.float64)
            nrm = np.array([-tang[1], tang[0]], dtype=np.float64)

            if len(s_arr) == n_pts:
                s_val = float(s_arr[idx] + t[idx] * (s_arr[idx + 1] - s_arr[idx]))
            else:
                s_val = float(idx + t[idx])

            d_vec = diff[idx]
            dist = math.sqrt(dist2)
            dot_n = float(np.dot(d_vec, nrm))
            if dist < 1e-12:
                signed = 0.0
            else:
                sign = 1.0 if dot_n >= 0.0 else -1.0
                signed = sign * dist

            best_s = s_val
            best_signed = signed
            best_tang = tang
            best_nrm = nrm
            best_proj = proj[idx].copy()

    return best_name, best_s, best_signed, best_tang, best_nrm, best_proj


def corridor_distance(
    xy: np.ndarray,
    routes: list[RouteData],
) -> tuple[str, float, float, np.ndarray, np.ndarray]:
    """Return ``(route_name, s_m, signed_lateral_offset_m, tangent_xy, normal_xy)``."""
    route_name, s_m, signed_off, tang, nrm, _ = _nearest_route_projection(xy, routes)
    return route_name, s_m, signed_off, tang, nrm


def _in_bounds(
    xy: np.ndarray,
    radius_m: float,
    width_m: float | None,
    height_m: float | None,
    boundary_margin_m: float,
) -> bool:
    if width_m is None or height_m is None:
        return True
    pad = boundary_margin_m + max(0.0, radius_m)
    return (pad <= float(xy[0]) <= width_m - pad) and (pad <= float(xy[1]) <= height_m - pad)


def resolve_obstacle_clearance(
    candidates: list[dict[str, Any]],
    routes: list[RouteData],
    envelope: RobotEnvelope,
    rng: np.random.Generator,
    width_m: float | None = None,
    height_m: float | None = None,
    boundary_margin_m: float = 0.5,
) -> tuple[list[dict[str, Any]], list[ClearanceViolation]]:
    """Resolve rigid obstacle encroachments against the robot swept corridor.

    Encroaching rigid candidates with ``height_m > envelope.step_over_height_m`` are
    either relocated outward onto the trail shoulder, downgraded to traversable
    step-over cobbles (for small/medium trail stones), or rejected if no safe
    relocation is feasible.
    """
    req_half = 0.5 * float(envelope.footprint_width_m) + float(envelope.clearance_margin_m)
    step_over = float(envelope.step_over_height_m)
    resolved: list[dict[str, Any]] = []
    violations: list[ClearanceViolation] = []

    for idx, raw_cand in enumerate(candidates):
        cand = dict(raw_cand)
        if "poly_xy" in cand and cand["poly_xy"] is not None:
            cand["poly_xy"] = np.asarray(cand["poly_xy"], dtype=np.float64).copy()

        collision = bool(cand.get("collision", True))
        obs_height = float(cand["height_m"])
        obs_radius = float(cand["radius_m"])
        cx = float(cand["cx"])
        cy = float(cand["cy"])
        obs_id = str(cand.get("id", f"obs_{idx}"))
        kind = str(cand.get("kind", "boulder"))

        if (not collision) or (obs_height <= step_over) or (not routes):
            resolved.append(cand)
            continue

        old_xy = np.array([cx, cy], dtype=np.float64)
        route_name, s_m, signed_off, _tang, nrm, proj_xy = _nearest_route_projection(
            old_xy, routes
        )
        avail_half = abs(signed_off) - obs_radius

        if avail_half >= req_half:
            resolved.append(cand)
            continue

        # Small/medium trail stones sitting directly on the tread can be downgraded to
        # traversable step-over cobbles to preserve natural trail micro-relief.
        can_downgrade = (obs_radius <= 0.35) and (kind in ("cluster", "cobble", "boulder"))
        prefer_downgrade = (
            can_downgrade
            and kind in ("cluster", "cobble")
            and abs(signed_off) < req_half
        )

        if prefer_downgrade:
            hi_h = max(0.04, 0.85 * step_over)
            lo_h = min(0.08, 0.55 * step_over)
            new_h = float(rng.uniform(lo_h, hi_h))
            cand["height_m"] = new_h
            cand["kind"] = "cobble"
            resolved.append(cand)
            violations.append(
                ClearanceViolation(
                    route_name=route_name,
                    s_m=float(s_m),
                    obstacle_id=obs_id,
                    center_xy=[cx, cy],
                    obstacle_radius_m=obs_radius,
                    obstacle_height_m=obs_height,
                    available_clearance_m=float(avail_half),
                    required_clearance_m=float(req_half),
                    action="downgraded_step_over",
                )
            )
            continue

        # Attempt outward relocation along the route normal onto the trail shoulder.
        if signed_off > 1e-6:
            pref_side = 1.0
        elif signed_off < -1e-6:
            pref_side = -1.0
        else:
            pref_side = 1.0 if float(rng.random()) < 0.5 else -1.0

        base_target = req_half + obs_radius + 0.25 + float(rng.uniform(0.02, 0.18))
        relocated_xy: np.ndarray | None = None

        for extra in (0.0, 0.45, 0.95):
            target_off = base_target + extra
            for side in (pref_side, -pref_side):
                trial_xy = proj_xy + (side * target_off) * nrm
                if not _in_bounds(trial_xy, obs_radius, width_m, height_m, boundary_margin_m):
                    continue
                _, _, trial_signed, _, _, _ = _nearest_route_projection(trial_xy, routes)
                if abs(trial_signed) - obs_radius >= req_half:
                    relocated_xy = trial_xy
                    break
            if relocated_xy is not None:
                break

        if relocated_xy is not None:
            delta = relocated_xy - old_xy
            cand["cx"] = float(relocated_xy[0])
            cand["cy"] = float(relocated_xy[1])
            if "poly_xy" in cand and cand["poly_xy"] is not None:
                cand["poly_xy"] = cand["poly_xy"] + delta[None, :]
            resolved.append(cand)
            violations.append(
                ClearanceViolation(
                    route_name=route_name,
                    s_m=float(s_m),
                    obstacle_id=obs_id,
                    center_xy=[cx, cy],
                    obstacle_radius_m=obs_radius,
                    obstacle_height_m=obs_height,
                    available_clearance_m=float(avail_half),
                    required_clearance_m=float(req_half),
                    action="relocated",
                )
            )
            continue

        # Fallback: downgrade small trail stone if relocation was blocked by forks/bounds.
        if can_downgrade:
            hi_h = max(0.04, 0.85 * step_over)
            lo_h = min(0.08, 0.55 * step_over)
            new_h = float(rng.uniform(lo_h, hi_h))
            cand["height_m"] = new_h
            cand["kind"] = "cobble"
            resolved.append(cand)
            violations.append(
                ClearanceViolation(
                    route_name=route_name,
                    s_m=float(s_m),
                    obstacle_id=obs_id,
                    center_xy=[cx, cy],
                    obstacle_radius_m=obs_radius,
                    obstacle_height_m=obs_height,
                    available_clearance_m=float(avail_half),
                    required_clearance_m=float(req_half),
                    action="downgraded_step_over",
                )
            )
            continue

        # Relocation infeasible and obstacle too large to step over: reject.
        violations.append(
            ClearanceViolation(
                route_name=route_name,
                s_m=float(s_m),
                obstacle_id=obs_id,
                center_xy=[cx, cy],
                obstacle_radius_m=obs_radius,
                obstacle_height_m=obs_height,
                available_clearance_m=float(avail_half),
                required_clearance_m=float(req_half),
                action="rejected",
            )
        )

    return resolved, violations


def audit_corridor_clearance(
    rock_footprints: list[dict[str, Any]],
    routes: list[RouteData],
    envelope: RobotEnvelope,
) -> tuple[bool, list[ClearanceViolation], dict[str, Any]]:
    """Read-only verification gate auditing all rigid obstacles against every route."""
    half_footprint = 0.5 * float(envelope.footprint_width_m)
    req_with_margin = half_footprint + float(envelope.clearance_margin_m)
    step_over = float(envelope.step_over_height_m)

    violations: list[ClearanceViolation] = []
    checked_rigid = 0
    margin_warnings = 0
    min_avail = float("inf")

    for idx, fp in enumerate(rock_footprints):
        collision = bool(fp.get("collision", True))
        obs_height = float(fp.get("height_m", 0.0))
        if (not collision) or (obs_height <= step_over) or (not routes):
            continue

        checked_rigid += 1
        if "cx" in fp and "cy" in fp:
            cx, cy = float(fp["cx"]), float(fp["cy"])
        else:
            cxy = fp["center_xy"]
            cx, cy = float(cxy[0]), float(cxy[1])

        obs_radius = float(fp.get("radius_m", 0.0))
        obs_id = str(fp.get("id", f"footprint_{idx}"))

        route_name, s_m, signed_off, _, _ = corridor_distance(
            np.array([cx, cy], dtype=np.float64), routes
        )
        avail_half = abs(signed_off) - obs_radius
        if avail_half < min_avail:
            min_avail = avail_half

        if avail_half < half_footprint:
            violations.append(
                ClearanceViolation(
                    route_name=route_name,
                    s_m=float(s_m),
                    obstacle_id=obs_id,
                    center_xy=[cx, cy],
                    obstacle_radius_m=obs_radius,
                    obstacle_height_m=obs_height,
                    available_clearance_m=float(avail_half),
                    required_clearance_m=float(half_footprint),
                    action="unresolved",
                )
            )
        elif avail_half < req_with_margin:
            margin_warnings += 1

    passed = len(violations) == 0
    metrics: dict[str, Any] = {
        "total_footprints": len(rock_footprints),
        "checked_rigid_obstacles": checked_rigid,
        "violation_count": len(violations),
        "margin_warning_count": margin_warnings,
        "required_half_footprint_m": float(half_footprint),
        "recommended_half_clearance_m": float(req_with_margin),
        "min_clearance_m": float(min_avail) if checked_rigid > 0 else None,
    }
    return passed, violations, metrics
