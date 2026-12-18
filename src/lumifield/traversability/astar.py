"""Directional 2.5D kinodynamic A* pathfinding and spline control-point synthesis."""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Any

import numpy as np

from .cost_field import TraversabilityField

_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)


@dataclass
class AStarResult:
    """Outcome of a 2.5D kinodynamic A* query between two metric coordinates."""

    reachable: bool
    start_xy: list[float]
    goal_xy: list[float]
    path_xy: np.ndarray
    length_m: float
    euclidean_m: float
    detour_ratio: float
    total_cost: float
    max_grade_deg: float
    max_cross_slope_deg: float
    expanded_nodes: int
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "reachable": self.reachable,
            "start_xy": [round(v, 3) for v in self.start_xy],
            "goal_xy": [round(v, 3) for v in self.goal_xy],
            "length_m": round(self.length_m, 3),
            "euclidean_m": round(self.euclidean_m, 3),
            "detour_ratio": round(self.detour_ratio, 3),
            "total_cost": round(self.total_cost, 3),
            "max_grade_deg": round(self.max_grade_deg, 3),
            "max_cross_slope_deg": round(self.max_cross_slope_deg, 3),
            "expanded_nodes": self.expanded_nodes,
            "reason": self.reason,
        }


def _xy_to_grid(
    xy: tuple[float, float],
    spacing: float,
    nx: int,
    ny: int,
) -> tuple[int, int]:
    ix = int(round(float(xy[0]) / spacing))
    iy = int(round(float(xy[1]) / spacing))
    return max(0, min(nx - 1, ix)), max(0, min(ny - 1, iy))


def _nearest_free_cell(
    ix: int,
    iy: int,
    lethal: np.ndarray,
    max_radius_cells: int = 4,
) -> tuple[int, int] | None:
    ny, nx = lethal.shape
    if not lethal[iy, ix]:
        return ix, iy
    for r in range(1, max_radius_cells + 1):
        best: tuple[int, int] | None = None
        best_d2 = float("inf")
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if abs(dx) != r and abs(dy) != r:
                    continue
                nx_i, ny_i = ix + dx, iy + dy
                if 0 <= nx_i < nx and 0 <= ny_i < ny and not lethal[ny_i, nx_i]:
                    d2 = dx * dx + dy * dy
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (nx_i, ny_i)
        if best is not None:
            return best
    return None


def plan_path_astar_25d(
    field: TraversabilityField,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    *,
    enforce_directional_grade: bool = True,
    grade_margin_factor: float = 1.05,
    cross_slope_margin_factor: float = 1.15,
    snap_endpoints_m: float = 1.5,
    max_expansions: int = 80_000,
) -> AStarResult:
    """Run 8-connected 2.5D kinodynamic A* respecting grade and cross-slope envelopes."""
    ny, nx = field.heights_m.shape
    sp = float(field.spacing_m)
    euc = math.hypot(float(goal_xy[0]) - float(start_xy[0]), float(goal_xy[1]) - float(start_xy[1]))

    s_raw = _xy_to_grid(start_xy, sp, nx, ny)
    g_raw = _xy_to_grid(goal_xy, sp, nx, ny)
    snap_cells = max(0, int(round(snap_endpoints_m / sp)))

    s_cell = _nearest_free_cell(s_raw[0], s_raw[1], field.lethal_mask, snap_cells)
    g_cell = _nearest_free_cell(g_raw[0], g_raw[1], field.lethal_mask, snap_cells)

    if s_cell is None or g_cell is None:
        return AStarResult(
            reachable=False,
            start_xy=[float(start_xy[0]), float(start_xy[1])],
            goal_xy=[float(goal_xy[0]), float(goal_xy[1])],
            path_xy=np.zeros((0, 2), dtype=np.float64),
            length_m=0.0,
            euclidean_m=euc,
            detour_ratio=float("inf"),
            total_cost=float("inf"),
            max_grade_deg=0.0,
            max_cross_slope_deg=0.0,
            expanded_nodes=0,
            reason="start_or_goal_in_lethal_region",
        )

    if s_cell == g_cell:
        pt = np.array([[s_cell[0] * sp, s_cell[1] * sp]], dtype=np.float64)
        return AStarResult(
            reachable=True,
            start_xy=[float(start_xy[0]), float(start_xy[1])],
            goal_xy=[float(goal_xy[0]), float(goal_xy[1])],
            path_xy=pt,
            length_m=0.0,
            euclidean_m=euc,
            detour_ratio=1.0,
            total_cost=0.0,
            max_grade_deg=0.0,
            max_cross_slope_deg=0.0,
            expanded_nodes=1,
            reason="trivial",
        )

    heights = field.heights_m
    costs = field.cost
    lethal = field.lethal_mask
    gx_arr = field.grad_x
    gy_arr = field.grad_y

    max_grade_rad = math.radians(float(field.envelope.max_grade_deg) * grade_margin_factor)
    max_grade_tan = math.tan(min(math.radians(80.0), max_grade_rad))
    max_cross_tan = math.tan(
        min(
            math.radians(80.0),
            math.radians(float(field.envelope.max_cross_slope_deg) * cross_slope_margin_factor),
        )
    )
    min_cell_cost = float(np.nanmin(np.where(np.isfinite(costs), costs, np.nan)))
    if not math.isfinite(min_cell_cost) or min_cell_cost <= 0.0:
        min_cell_cost = 0.5

    gx_i, gy_i = g_cell
    start_idx = s_cell[1] * nx + s_cell[0]
    goal_idx = gy_i * nx + gx_i

    g_score = np.full(ny * nx, np.inf, dtype=np.float64)
    parent = np.full(ny * nx, -1, dtype=np.int32)
    closed = np.zeros(ny * nx, dtype=bool)

    g_score[start_idx] = 0.0
    h0 = math.hypot((gx_i - s_cell[0]) * sp, (gy_i - s_cell[1]) * sp) * min_cell_cost
    heap: list[tuple[float, int]] = [(h0, start_idx)]

    expanded = 0
    found = False

    while heap and expanded < max_expansions:
        _f, curr = heapq.heappop(heap)
        if closed[curr]:
            continue
        closed[curr] = True
        expanded += 1

        if curr == goal_idx:
            found = True
            break

        cy, cx = divmod(curr, nx)
        z_curr = float(heights[cy, cx])
        c_curr = float(costs[cy, cx])
        g_curr = float(g_score[curr])

        for dx, dy, step_mult in _NEIGHBORS_8:
            nx_i = cx + dx
            ny_i = cy + dy
            if nx_i < 0 or nx_i >= nx or ny_i < 0 or ny_i >= ny:
                continue
            if lethal[ny_i, nx_i]:
                continue
            n_idx = ny_i * nx + nx_i
            if closed[n_idx]:
                continue

            ds = step_mult * sp
            dz = float(heights[ny_i, nx_i]) - z_curr
            grade_tan = abs(dz) / ds

            if enforce_directional_grade and grade_tan > max_grade_tan:
                continue

            # Directional cross-slope check perpendicular to heading (dx, dy)
            tx = dx / step_mult
            ty = dy / step_mult
            # Normal = (-ty, tx)
            cross_tan = abs(-ty * float(gx_arr[ny_i, nx_i]) + tx * float(gy_arr[ny_i, nx_i]))
            if enforce_directional_grade and cross_tan > max_cross_tan:
                continue

            c_next = float(costs[ny_i, nx_i])
            if not math.isfinite(c_next):
                continue

            # Edge weight combines 3D arc length, traversal cost, and directional grade/cross penalty
            arc_3d = math.hypot(ds, dz)
            dir_penalty = 1.0 + 1.5 * (grade_tan / max(max_grade_tan, 1e-4)) ** 2 + 0.8 * (
                cross_tan / max(max_cross_tan, 1e-4)
            ) ** 2
            step_cost = arc_3d * 0.5 * (c_curr + c_next) * dir_penalty
            tentative = g_curr + step_cost

            if tentative < g_score[n_idx]:
                g_score[n_idx] = tentative
                parent[n_idx] = curr
                rem = math.hypot((gx_i - nx_i) * sp, (gy_i - ny_i) * sp) * min_cell_cost
                heapq.heappush(heap, (tentative + rem, n_idx))

    if not found:
        return AStarResult(
            reachable=False,
            start_xy=[float(start_xy[0]), float(start_xy[1])],
            goal_xy=[float(goal_xy[0]), float(goal_xy[1])],
            path_xy=np.zeros((0, 2), dtype=np.float64),
            length_m=0.0,
            euclidean_m=euc,
            detour_ratio=float("inf"),
            total_cost=float("inf"),
            max_grade_deg=0.0,
            max_cross_slope_deg=0.0,
            expanded_nodes=expanded,
            reason="no_kinodynamic_path_found" if expanded < max_expansions else "expansion_budget_exceeded",
        )

    # Reconstruct metric path
    cells: list[tuple[int, int]] = []
    cur = goal_idx
    while cur != -1:
        cy, cx = divmod(cur, nx)
        cells.append((cx, cy))
        cur = int(parent[cur])
    cells.reverse()

    path_xy = np.array([[cx * sp, cy * sp] for cx, cy in cells], dtype=np.float64)
    diffs = np.diff(path_xy, axis=0)
    seg_ds = np.hypot(diffs[:, 0], diffs[:, 1])
    length_m = float(np.sum(seg_ds))

    # Evaluate peak directional grade and cross-slope along the found path
    max_g_deg = 0.0
    max_c_deg = 0.0
    for i in range(len(cells) - 1):
        cx0, cy0 = cells[i]
        cx1, cy1 = cells[i + 1]
        ds = float(seg_ds[i])
        if ds <= 1e-9:
            continue
        dz = float(heights[cy1, cx1]) - float(heights[cy0, cx0])
        g_deg = math.degrees(math.atan2(abs(dz), ds))
        tx = (cx1 - cx0) * sp / ds
        ty = (cy1 - cy0) * sp / ds
        c_tan = abs(-ty * float(gx_arr[cy1, cx1]) + tx * float(gy_arr[cy1, cx1]))
        c_deg = math.degrees(math.atan(c_tan))
        max_g_deg = max(max_g_deg, g_deg)
        max_c_deg = max(max_c_deg, c_deg)

    detour = length_m / max(euc, 1e-6)
    return AStarResult(
        reachable=True,
        start_xy=[float(start_xy[0]), float(start_xy[1])],
        goal_xy=[float(goal_xy[0]), float(goal_xy[1])],
        path_xy=path_xy,
        length_m=length_m,
        euclidean_m=euc,
        detour_ratio=detour,
        total_cost=float(g_score[goal_idx]),
        max_grade_deg=max_g_deg,
        max_cross_slope_deg=max_c_deg,
        expanded_nodes=expanded,
        reason="ok",
    )


def _rdp_simplify(pts: np.ndarray, epsilon_m: float) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification."""
    if len(pts) <= 2:
        return pts
    start = pts[0]
    end = pts[-1]
    vec = end - start
    vlen = float(np.hypot(vec[0], vec[1]))
    if vlen <= 1e-9:
        dists = np.linalg.norm(pts[1:-1] - start, axis=1)
    else:
        rel = pts[1:-1] - start
        dists = np.abs(rel[:, 0] * vec[1] - rel[:, 1] * vec[0]) / vlen

    idx = int(np.argmax(dists))
    if float(dists[idx]) > epsilon_m:
        left = _rdp_simplify(pts[: idx + 2], epsilon_m)
        right = _rdp_simplify(pts[idx + 1 :], epsilon_m)
        return np.vstack((left[:-1], right))
    return np.vstack((start, end))


def simplify_path_to_control_points(
    path_xy: np.ndarray,
    *,
    epsilon_m: float = 1.6,
    min_spacing_m: float = 6.0,
    max_points: int = 10,
) -> list[list[float]]:
    """Convert a dense A* metric polyline into smooth CubicSpline control points."""
    pts = np.asarray(path_xy, dtype=np.float64)
    if len(pts) <= 2:
        return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts]

    simp = _rdp_simplify(pts, epsilon_m=epsilon_m)

    # Enforce minimum spacing between interior knots to avoid sharp CubicSpline ringing
    kept = [simp[0]]
    for pt in simp[1:-1]:
        if float(np.hypot(pt[0] - kept[-1][0], pt[1] - kept[-1][1])) >= min_spacing_m:
            kept.append(pt)
    if float(np.hypot(simp[-1][0] - kept[-1][0], simp[-1][1] - kept[-1][1])) < 2.0 and len(kept) > 1:
        kept[-1] = simp[-1]
    else:
        kept.append(simp[-1])

    out = np.asarray(kept, dtype=np.float64)
    if len(out) > max_points:
        indices = np.linspace(0, len(out) - 1, max_points).round().astype(int)
        indices = np.unique(indices)
        out = out[indices]

    return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in out]
