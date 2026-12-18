"""Declarative multi-branch route splines, junction detection, and slope evaluation."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from lumifield.schema import RouteData, RouteSpec, WorldPlan

from .math_utils import sample_barycentric, unit_vec


class Route:
    """Arc-length parameterized cubic-spline route built from a declarative ``RouteSpec``."""

    def __init__(self, spec: RouteSpec, ds_m: float = 0.15) -> None:
        if ds_m <= 0.0:
            raise ValueError(f"ds_m must be positive, got {ds_m}")

        pts = np.asarray(spec.control_points_xy, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
            raise ValueError(
                f"Route '{spec.name}' requires at least 2 finite (x, y) control points, "
                f"got shape {pts.shape}"
            )
        if not np.all(np.isfinite(pts)):
            raise ValueError(f"Route '{spec.name}' contains non-finite control points")

        # Remove consecutive coincident points while preserving an intentional closing point.
        dedup = [pts[0]]
        for pt in pts[1:]:
            if float(np.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1])) > 1e-9:
                dedup.append(pt)
        pts = np.asarray(dedup, dtype=np.float64)
        if pts.shape[0] < 2:
            raise ValueError(
                f"Route '{spec.name}' must have at least 2 distinct control points"
            )

        self.spec = spec
        self.name = spec.name
        self.label = spec.label
        self.tier = spec.tier
        self.wear = float(spec.wear)
        self.bench_flatten = float(spec.bench_flatten)
        self.is_loop = bool(spec.is_loop)

        self.is_closed = (
            self.is_loop
            and pts.shape[0] >= 3
            and float(np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1])) <= 1e-6
        )
        if self.is_closed:
            pts[-1] = pts[0]

        seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        chord_t = np.r_[0.0, np.cumsum(seg_lens)]
        if float(chord_t[-1]) <= 1e-9:
            raise ValueError(f"Route '{spec.name}' has zero total length")

        bc_type = "periodic" if self.is_closed else "natural"
        csx = CubicSpline(chord_t, pts[:, 0], bc_type=bc_type)
        csy = CubicSpline(chord_t, pts[:, 1], bc_type=bc_type)

        n_fine = max(200, int(np.ceil(float(chord_t[-1]) * 30.0)))
        fine_t = np.linspace(0.0, float(chord_t[-1]), n_fine)
        fxy = np.column_stack((csx(fine_t), csy(fine_t)))
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(fxy, axis=0), axis=1))]
        total_len = float(arc[-1])
        if total_len <= 1e-9:
            raise ValueError(f"Route '{spec.name}' spline has zero arc length")

        n_samples = max(2, int(round(total_len / ds_m)) + 1)
        self.s = np.linspace(0.0, total_len, n_samples, dtype=np.float64)
        self.xy = np.column_stack(
            (np.interp(self.s, arc, fxy[:, 0]), np.interp(self.s, arc, fxy[:, 1]))
        )
        if self.is_closed:
            self.xy[-1] = self.xy[0]
        self.length_m = total_len

        tang = np.gradient(self.xy, self.s, axis=0)
        if self.is_closed:
            avg_t = 0.5 * (tang[0] + tang[-1])
            tang[0] = avg_t
            tang[-1] = avg_t
        self.tangents = unit_vec(tang)
        self.normals = np.column_stack((-self.tangents[:, 1], self.tangents[:, 0]))

        self._hw = self._build_half_width_lut(spec)
        self._tree = cKDTree(self.xy)

    def _build_half_width_lut(self, spec: RouteSpec) -> np.ndarray:
        if not spec.width_profile:
            return np.full(len(self.s), max(0.05, float(spec.half_width_m)), dtype=np.float64)
        wp = np.asarray(spec.width_profile, dtype=np.float64)
        if wp.ndim != 2 or wp.shape[1] != 2 or not np.all(np.isfinite(wp)):
            raise ValueError(
                f"Route '{spec.name}' width_profile must be a finite (K, 2) array"
            )
        order = np.argsort(wp[:, 0])
        wp_x = wp[order, 0]
        wp_hw = np.maximum(wp[order, 1], 0.05)
        # Treat [0, 1] profiles on routes > 2 m as normalized fractional arc length.
        if wp_x[-1] <= 1.0 + 1e-6 and wp_x[0] >= -1e-6 and self.length_m > 2.0:
            wp_s = wp_x * self.length_m
        else:
            wp_s = wp_x
        return np.interp(self.s, wp_s, wp_hw)

    def half_width(self, s: np.ndarray | float) -> np.ndarray | float:
        """Return interpolated trail half-width (meters) at station(s) ``s``."""
        return np.interp(s, self.s, self._hw)

    def tangent(self, s: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Return unit forward tangent ``(tx, ty)`` at station(s) ``s``."""
        s_arr = np.asarray(s, dtype=np.float64)
        tx = np.interp(s_arr, self.s, self.tangents[:, 0])
        ty = np.interp(s_arr, self.s, self.tangents[:, 1])
        ln = np.maximum(np.hypot(tx, ty), 1e-12)
        return tx / ln, ty / ln

    def pose(
        self,
        s: np.ndarray | float,
        offset: np.ndarray | float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return metric ``(x, y)`` at station ``s`` with positive ``offset`` to the left."""
        s_arr = np.asarray(s, dtype=np.float64)
        off_arr = np.asarray(offset, dtype=np.float64)
        x = np.interp(s_arr, self.s, self.xy[:, 0])
        y = np.interp(s_arr, self.s, self.xy[:, 1])
        tx, ty = self.tangent(s_arr)
        return x - off_arr * ty, y + off_arr * tx

    def nearest(
        self,
        x: np.ndarray | float,
        y: np.ndarray | float,
        chunk_size: int = 150_000,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project points ``(x, y)`` onto the route polyline.

        Returns ``(s, signed_offset, dist)`` matching the broadcast shape of ``(x, y)``.
        Positive ``signed_offset`` lies to the left of the forward tangent.
        """
        x_b, y_b = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
        )
        orig_shape = x_b.shape
        pts_all = np.column_stack((x_b.ravel(), y_b.ravel()))
        n_total = len(pts_all)

        s_out = np.empty(n_total, dtype=np.float64)
        off_out = np.empty(n_total, dtype=np.float64)
        dist_out = np.empty(n_total, dtype=np.float64)

        nseg = len(self.xy) - 1
        step = max(1, int(chunk_size))

        for i0 in range(0, n_total, step):
            i1 = min(n_total, i0 + step)
            pts = pts_all[i0:i1]
            _, near = self._tree.query(pts)

            best_s: np.ndarray | None = None
            best_off: np.ndarray | None = None
            best_d: np.ndarray | None = None

            for delta in (-1, 0):
                if self.is_closed:
                    idx = (near + delta) % nseg
                else:
                    idx = np.clip(near + delta, 0, nseg - 1)
                vec = self.xy[idx + 1] - self.xy[idx]
                rel = pts - self.xy[idx]
                vv = np.maximum((vec * vec).sum(axis=-1), 1e-12)
                t = np.clip((rel * vec).sum(axis=-1) / vv, 0.0, 1.0)
                dev = rel - t[:, None] * vec
                d = np.hypot(dev[:, 0], dev[:, 1])
                s = self.s[idx] + t * (self.s[idx + 1] - self.s[idx])
                off = (vec[:, 0] * dev[:, 1] - vec[:, 1] * dev[:, 0]) / np.sqrt(vv)
                if best_d is None:
                    best_s, best_off, best_d = s, off, d
                else:
                    take = d < best_d
                    best_s = np.where(take, s, best_s)
                    best_off = np.where(take, off, best_off)
                    best_d = np.where(take, d, best_d)

            assert best_s is not None and best_off is not None and best_d is not None
            s_out[i0:i1] = best_s
            off_out[i0:i1] = best_off
            dist_out[i0:i1] = best_d

        return (
            s_out.reshape(orig_shape),
            off_out.reshape(orig_shape),
            dist_out.reshape(orig_shape),
        )


def build_routes(plan: WorldPlan) -> list[Route]:
    """Instantiate all declarative ``Route`` splines defined in ``plan.routes``."""
    return [Route(spec) for spec in plan.routes]


def detect_junctions(routes: list[Route], tol_m: float = 1.6) -> list[dict[str, Any]]:
    """Detect Y-fork / branch junction points where routes meet or intersect within ``tol_m``.

    Returns a list of dicts with keys:
      - ``name``: deterministic junction identifier
      - ``xy``: ``[x, y]`` metric junction coordinates
      - ``routes``: list of participating route names
      - ``s_by_route``: mapping ``{route_name: station_s_m}``
    """
    if len(routes) < 2:
        return []

    route_index = {rt.name: i for i, rt in enumerate(routes)}
    route_by_name = {rt.name: rt for rt in routes}

    candidates: list[tuple[np.ndarray, set[str]]] = []

    for i in range(len(routes)):
        ra = routes[i]
        for j in range(i + 1, len(routes)):
            rb = routes[j]
            s_b_all, _, d_all = rb.nearest(ra.xy[:, 0], ra.xy[:, 1])
            close = d_all <= tol_m
            if not np.any(close):
                continue

            # Extract contiguous runs where ra stays within tol_m of rb.
            padded = np.r_[False, close, False]
            edges = np.diff(padded.astype(np.int8))
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0] - 1

            for k0, k1 in zip(starts, ends):
                sub_d = d_all[k0 : k1 + 1]
                min_d = float(np.min(sub_d))
                # Prefer an actual endpoint when it lies nearly at the minimum distance.
                if k0 == 0 and not ra.is_closed and float(d_all[0]) <= min_d + 0.15:
                    k_best = 0
                elif (
                    k1 == len(ra.xy) - 1
                    and not ra.is_closed
                    and float(d_all[k1]) <= min_d + 0.15
                ):
                    k_best = int(k1)
                else:
                    k_best = int(k0 + int(np.argmin(sub_d)))

                p_a = ra.xy[k_best]
                s_b = float(s_b_all[k_best])
                px_b, py_b = rb.pose(s_b, 0.0)
                p_b = np.array([float(px_b), float(py_b)], dtype=np.float64)
                best_d = float(d_all[k_best])
                xy = 0.5 * (p_a + p_b)

                # Also check rb's open endpoints in case rb terminates on ra between ra's samples.
                if not rb.is_closed:
                    for ep in (rb.xy[0], rb.xy[-1]):
                        if float(np.hypot(ep[0] - xy[0], ep[1] - xy[1])) <= tol_m * 1.5:
                            s_a_ep, _, d_ep = ra.nearest(float(ep[0]), float(ep[1]))
                            if float(d_ep) <= best_d + 0.05 and float(d_ep) <= tol_m:
                                px_a, py_a = ra.pose(float(s_a_ep), 0.0)
                                p_a_ep = np.array([float(px_a), float(py_a)], dtype=np.float64)
                                best_d = float(d_ep)
                                xy = 0.5 * (ep + p_a_ep)

                candidates.append((xy, {ra.name, rb.name}))

    if not candidates:
        return []

    # Cluster nearby pairwise detections (e.g. 3-way forks) within tol_m.
    clusters: list[tuple[list[np.ndarray], set[str]]] = []
    for xy, rnames in candidates:
        merged = False
        for c_pts, c_names in clusters:
            centroid = np.mean(c_pts, axis=0)
            if float(np.hypot(xy[0] - centroid[0], xy[1] - centroid[1])) <= tol_m:
                c_pts.append(xy)
                c_names.update(rnames)
                merged = True
                break
        if not merged:
            clusters.append(([xy], set(rnames)))

    raw_junctions: list[dict[str, Any]] = []
    for c_pts, c_names in clusters:
        centroid = np.mean(c_pts, axis=0)
        ordered_names = sorted(c_names, key=lambda n: route_index[n])
        s_by_route: dict[str, float] = {}
        snapped_pts: list[np.ndarray] = []
        for rname in ordered_names:
            rt = route_by_name[rname]
            s_val, _, _ = rt.nearest(float(centroid[0]), float(centroid[1]))
            s_f = float(s_val)
            s_by_route[rname] = round(s_f, 4)
            px, py = rt.pose(s_f, 0.0)
            snapped_pts.append(np.array([float(px), float(py)], dtype=np.float64))
        xy_final = np.mean(snapped_pts, axis=0)
        raw_junctions.append(
            {
                "xy": [round(float(xy_final[0]), 4), round(float(xy_final[1]), 4)],
                "routes": ordered_names,
                "s_by_route": s_by_route,
            }
        )

    # Sort deterministically by primary route station when present, else by (x, y).
    primary_name = next((rt.name for rt in routes if rt.tier == "primary"), routes[0].name)
    raw_junctions.sort(
        key=lambda j: (
            j["s_by_route"].get(primary_name, float("inf")),
            j["xy"][0],
            j["xy"][1],
        )
    )

    junctions: list[dict[str, Any]] = []
    for idx, j in enumerate(raw_junctions, start=1):
        suffix = "_".join(j["routes"])
        junctions.append(
            {
                "name": f"J{idx}_{suffix}",
                "xy": j["xy"],
                "routes": j["routes"],
                "s_by_route": j["s_by_route"],
            }
        )
    return junctions


def evaluate_routes(
    routes: list[Route],
    heights_m: np.ndarray,
    width_m: float,
    height_m: float,
    spacing_m: float = 0.10,
    sample_ds_m: float = 0.25,
) -> list[RouteData]:
    """Sample route centerlines on ``heights_m`` and compute grade & cross-slope metrics."""
    if sample_ds_m <= 0.0:
        raise ValueError(f"sample_ds_m must be positive, got {sample_ds_m}")

    results: list[RouteData] = []
    lateral_half_span = 0.25  # ±0.25 m -> 0.50 m total lateral span

    for rt in routes:
        n_pts = max(2, int(round(rt.length_m / sample_ds_m)) + 1)
        s_m = np.linspace(0.0, rt.length_m, n_pts, dtype=np.float64)
        cx, cy = rt.pose(s_m, 0.0)
        z_m = sample_barycentric(heights_m, cx, cy, spacing=spacing_m)
        hw = np.asarray(rt.half_width(s_m), dtype=np.float64)

        dz_ds = np.gradient(z_m, s_m)
        grade_deg = np.degrees(np.arctan(np.abs(dz_ds)))

        lx, ly = rt.pose(s_m, +lateral_half_span)
        rx, ry = rt.pose(s_m, -lateral_half_span)
        zl = sample_barycentric(heights_m, lx, ly, spacing=spacing_m)
        zr = sample_barycentric(heights_m, rx, ry, spacing=spacing_m)
        cross_slope_deg = np.degrees(
            np.arctan(np.abs(zl - zr) / (2.0 * lateral_half_span))
        )

        in_bounds = (
            (cx >= 0.0)
            & (cx <= float(width_m))
            & (cy >= 0.0)
            & (cy <= float(height_m))
        )
        seg_in = in_bounds[:-1] & in_bounds[1:]
        seg_lens = np.hypot(np.diff(cx), np.diff(cy))
        in_bounds_len = float(np.sum(seg_lens[seg_in]))

        results.append(
            RouteData(
                name=rt.name,
                label=rt.label,
                tier=rt.tier,
                s_m=s_m.astype(np.float32),
                xy_m=np.column_stack((cx, cy)).astype(np.float32),
                z_m=z_m.astype(np.float32),
                half_width_m=hw.astype(np.float32),
                grade_deg=grade_deg.astype(np.float32),
                cross_slope_deg=cross_slope_deg.astype(np.float32),
                length_m=float(rt.length_m),
                in_bounds_length_m=in_bounds_len,
            )
        )
    return results
