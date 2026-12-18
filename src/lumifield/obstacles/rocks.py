"""Procedural rock, fractured Voronoi bedrock, root, and fallen-log geometry."""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from ..schema import ClearanceViolation, MeshData, RouteData, WorldPlan
from .clearance import corridor_distance, resolve_obstacle_clearance

# Prevailing NW alpine wind (blowing toward SE) for asymmetric leeward snow caps.
_WIND_DIR = np.array([math.sqrt(0.5), -math.sqrt(0.5)], dtype=np.float64)


# ---------------------------------------------------------------------------
# Lightweight self-contained math & sampling helpers
# ---------------------------------------------------------------------------

def _smooth(t: np.ndarray | float) -> np.ndarray | float:
    x = np.clip(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(n, 1e-8)


def _sample_bilinear(
    grid: np.ndarray,
    x: np.ndarray | float,
    y: np.ndarray | float,
    spacing_m: float = 0.10,
) -> np.ndarray | float:
    ny, nx = grid.shape
    gx = np.clip(np.asarray(x, dtype=np.float64) / spacing_m, 0.0, max(0.0, nx - 1.0001))
    gy = np.clip(np.asarray(y, dtype=np.float64) / spacing_m, 0.0, max(0.0, ny - 1.0001))
    ix = np.minimum(gx.astype(np.intp), max(0, nx - 2))
    iy = np.minimum(gy.astype(np.intp), max(0, ny - 2))
    u = gx - ix
    v = gy - iy
    z00 = grid[iy, ix]
    z10 = grid[iy, np.minimum(ix + 1, nx - 1)]
    z01 = grid[np.minimum(iy + 1, ny - 1), ix]
    z11 = grid[np.minimum(iy + 1, ny - 1), np.minimum(ix + 1, nx - 1)]
    return (
        z00 * (1.0 - u) * (1.0 - v)
        + z10 * u * (1.0 - v)
        + z01 * (1.0 - u) * v
        + z11 * u * v
    )


def _sample_barycentric(
    heights_m: np.ndarray,
    x: np.ndarray | float,
    y: np.ndarray | float,
    spacing_m: float = 0.10,
) -> np.ndarray | float:
    """Barycentric terrain height query matching triangulated grid diagonals."""
    ny, nx = heights_m.shape
    xa, ya = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
    )
    gx = np.clip(xa / spacing_m, 0.0, max(0.0, nx - 1.0))
    gy = np.clip(ya / spacing_m, 0.0, max(0.0, ny - 1.0))
    ix = np.minimum(gx.astype(np.intp), max(0, nx - 2))
    iy = np.minimum(gy.astype(np.intp), max(0, ny - 2))
    u = gx - ix
    v = gy - iy
    z00 = heights_m[iy, ix]
    z10 = heights_m[iy, np.minimum(ix + 1, nx - 1)]
    z01 = heights_m[np.minimum(iy + 1, ny - 1), ix]
    z11 = heights_m[np.minimum(iy + 1, ny - 1), np.minimum(ix + 1, nx - 1)]
    return np.where(
        u + v <= 1.0,
        z00 + u * (z10 - z00) + v * (z01 - z00),
        z11 + (1.0 - u) * (z01 - z11) + (1.0 - v) * (z10 - z11),
    )


def _triplanar_uv(
    points: np.ndarray,
    faces: np.ndarray,
    scale: float = 1.0,
    offset: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """World-space triplanar face-varying UVs of shape ``(F, 3, 2)``."""
    pts = np.asarray(points, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    if len(f) == 0:
        return np.zeros((0, 3, 2), dtype=np.float32)
    tri = pts[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    dom = np.argmax(np.abs(cross), axis=1)
    uv = np.empty((len(f), 3, 2), dtype=np.float32)
    ox, oy = float(offset[0]), float(offset[1])
    s = float(scale)
    for axis, (u_idx, v_idx) in enumerate(((1, 2), (0, 2), (0, 1))):
        m = dom == axis
        if np.any(m):
            uv[m, :, 0] = tri[m, :, u_idx] * s + ox
            uv[m, :, 1] = tri[m, :, v_idx] * s + oy
    return uv


def _ring_faces(n: int, levels: int) -> list[tuple[int, int, int]]:
    faces: list[tuple[int, int, int]] = []
    for lv in range(levels - 1):
        lo, hi = lv * n, (lv + 1) * n
        for j in range(n):
            k = (j + 1) % n
            faces.append((lo + j, lo + k, hi + k))
            faces.append((lo + j, hi + k, hi + j))
    return faces


def _extract_junction_xy(junctions: list[dict[str, Any]]) -> np.ndarray:
    pts: list[tuple[float, float]] = []
    for j in junctions:
        if "xy" in j and j["xy"] is not None:
            pts.append((float(j["xy"][0]), float(j["xy"][1])))
        elif "center_xy" in j and j["center_xy"] is not None:
            pts.append((float(j["center_xy"][0]), float(j["center_xy"][1])))
        elif "pos" in j and j["pos"] is not None:
            pts.append((float(j["pos"][0]), float(j["pos"][1])))
        elif "x" in j and "y" in j:
            pts.append((float(j["x"]), float(j["y"])))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _route_pose(
    route: RouteData,
    s_query: float,
    lateral_off: float,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Interpolate world XY, unit tangent, and unit left normal on ``route``."""
    s_arr = np.asarray(route.s_m, dtype=np.float64)
    xy_arr = np.asarray(route.xy_m, dtype=np.float64)
    s_clamped = float(np.clip(s_query, s_arr[0], s_arr[-1]))
    cx = float(np.interp(s_clamped, s_arr, xy_arr[:, 0]))
    cy = float(np.interp(s_clamped, s_arr, xy_arr[:, 1]))

    ds = min(0.25, max(0.05, 0.05 * float(s_arr[-1] - s_arr[0])))
    s0 = max(float(s_arr[0]), s_clamped - ds)
    s1 = min(float(s_arr[-1]), s_clamped + ds)
    if s1 - s0 < 1e-6:
        tang = np.array([1.0, 0.0], dtype=np.float64)
    else:
        dx = float(np.interp(s1, s_arr, xy_arr[:, 0]) - np.interp(s0, s_arr, xy_arr[:, 0]))
        dy = float(np.interp(s1, s_arr, xy_arr[:, 1]) - np.interp(s0, s_arr, xy_arr[:, 1]))
        tang = _unit_vec(np.array([dx, dy], dtype=np.float64))
    nrm = np.array([-tang[1], tang[0]], dtype=np.float64)
    px = cx + lateral_off * float(nrm[0])
    py = cy + lateral_off * float(nrm[1])
    return px, py, tang, nrm


def _route_half_width(route: RouteData, s_query: float) -> float:
    hw = np.asarray(route.half_width_m, dtype=np.float64)
    if hw.ndim == 0:
        return float(hw)
    s_arr = np.asarray(route.s_m, dtype=np.float64)
    if len(hw) == len(s_arr) and len(s_arr) > 0:
        return float(np.interp(float(np.clip(s_query, s_arr[0], s_arr[-1])), s_arr, hw))
    return float(hw[0]) if len(hw) > 0 else 1.0


# ---------------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------------

def angular_outline_xy(
    rng: np.random.Generator,
    cx: float,
    cy: float,
    length: float,
    width: float,
    yaw: float,
    n_verts: int = 9,
    clip_prob: float = 0.72,
) -> np.ndarray:
    """Irregular angular rock footprint in world XY with optional flat sheared face."""
    nv = max(3, int(n_verts))
    u_ang = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False)
    r_ang = np.sort(rng.uniform(0.0, 2.0 * math.pi, nv))
    ang = 0.68 * u_ang + 0.32 * r_ang + float(rng.uniform(0.0, 2.0 * math.pi))
    rad = rng.uniform(0.74, 1.18, nv)
    lx = 0.5 * float(length) * rad * np.cos(ang)
    ly = 0.5 * float(width) * rad * np.sin(ang)
    pts = np.column_stack((lx, ly))

    if float(rng.random()) < float(clip_prob):
        ca = float(rng.uniform(0.0, 2.0 * math.pi))
        nrm = np.array([math.cos(ca), math.sin(ca)], dtype=np.float64)
        proj = pts @ nrm
        cut = float(np.quantile(proj, float(rng.uniform(0.68, 0.84))))
        over = proj > cut
        if np.any(over) and int(np.sum(~over)) >= 3:
            pts[over] -= (proj[over] - cut)[:, None] * nrm[None, :]

    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    world = pts @ rot.T + np.array([float(cx), float(cy)], dtype=np.float64)
    # Ensure CCW winding
    area2 = float(
        np.sum(world[:, 0] * np.roll(world[:, 1], -1) - np.roll(world[:, 0], -1) * world[:, 1])
    )
    if area2 < 0.0:
        world = world[::-1].copy()
    return world


def clip_polygon_halfplane(
    poly: np.ndarray,
    p0: np.ndarray,
    nrm: np.ndarray,
) -> np.ndarray:
    """Sutherland-Hodgman clip: keep points where ``(p - p0) . nrm <= 0``."""
    arr = np.asarray(poly, dtype=np.float64)
    if len(arr) < 3:
        return np.empty((0, 2), dtype=np.float64)
    p0_v = np.asarray(p0, dtype=np.float64)
    nrm_v = np.asarray(nrm, dtype=np.float64)
    out: list[np.ndarray] = []
    n = len(arr)
    for i in range(n):
        a = arr[i]
        b = arr[(i + 1) % n]
        da = float(np.dot(a - p0_v, nrm_v))
        db = float(np.dot(b - p0_v, nrm_v))
        if da <= 0.0:
            out.append(a)
            if db > 0.0:
                t = da / (da - db)
                out.append(a + t * (b - a))
        elif db <= 0.0:
            t = da / (da - db)
            out.append(a + t * (b - a))
    return np.asarray(out, dtype=np.float64) if len(out) >= 3 else np.empty((0, 2), dtype=np.float64)


def inset_convex_polygon(poly: np.ndarray, inset_m: float) -> np.ndarray:
    """Shift each CCW convex polygon edge inward by ``inset_m`` and re-clip."""
    arr = np.asarray(poly, dtype=np.float64)
    if len(arr) < 3:
        return arr.copy()
    x, y = arr[:, 0], arr[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if area2 < 0.0:
        arr = arr[::-1].copy()
    clipped = arr.copy()
    n = len(arr)
    for i in range(n):
        a = arr[i]
        b = arr[(i + 1) % n]
        e = b - a
        ln = float(np.hypot(e[0], e[1]))
        if ln < 1e-6:
            continue
        out_nrm = np.array([e[1], -e[0]], dtype=np.float64) / ln
        clipped = clip_polygon_halfplane(clipped, a - out_nrm * float(inset_m), out_nrm)
        if len(clipped) < 3:
            return np.empty((0, 2), dtype=np.float64)
    return clipped


def make_rock_mesh(
    heights_m: np.ndarray,
    poly_xy: np.ndarray,
    height_m: float,
    rng: np.random.Generator,
    spacing_m: float = 0.10,
    sink_m: float = 0.18,
    cover_fn: Callable[[np.ndarray], float] | None = None,
    *,
    cleft: bool = False,
    flat_top: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build closed angular beveled rock mesh deeply embedded into ``heights_m``.

    Returns ``(pts_f32, faces_i32, uv_f32)``.
    """
    poly = np.asarray(poly_xy, dtype=np.float64)
    if len(poly) < 3:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3, 2), dtype=np.float32),
        )
    area2 = float(
        np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    )
    if area2 < 0.0:
        poly = poly[::-1].copy()
    n = len(poly)
    ctr = poly.mean(axis=0)
    h_m = max(0.02, float(height_m))
    s_m = max(0.02, float(sink_m))

    if cleft:
        fps = (0.94, 1.00, 0.96, 0.90)
        rises = (-s_m, 0.22 * h_m, 0.85 * h_m, h_m)
    elif flat_top:
        fps = (0.93, 1.02, 0.94, 0.84)
        rises = (-s_m, 0.25 * h_m, 0.82 * h_m, h_m)
    else:
        fps = (0.92, 1.04, 0.91, 0.72)
        rises = (-s_m, 0.22 * h_m, 0.74 * h_m, h_m)

    tilt = rng.uniform(-0.025, 0.025, 2) if cleft else rng.uniform(-0.06, 0.06, 2)
    crown_n = rng.uniform(-0.11, 0.09, n) * h_m
    shoulder_n = rng.uniform(-0.05, 0.06, n)

    pts: list[tuple[float, float, float]] = []
    for li, (fp, rz) in enumerate(zip(fps, rises)):
        frac = li / 3.0
        for j in range(n):
            scale_j = fp * (1.0 + float(shoulder_n[j]) * (0.5 if li in (1, 2) else 0.2))
            p = ctr + scale_j * (poly[j] - ctr)
            gz = float(_sample_barycentric(heights_m, p[0], p[1], spacing_m=spacing_m))
            cov = float(cover_fn(p)) if cover_fn is not None else 0.0
            dz = rz + (float(tilt @ (p - ctr)) + float(crown_n[j])) * frac
            pts.append((float(p[0]), float(p[1]), gz - cov + dz))

    gz_c = float(_sample_barycentric(heights_m, ctr[0], ctr[1], spacing_m=spacing_m))
    cov_c = float(cover_fn(ctr)) if cover_fn is not None else 0.0
    crown_peak = h_m * (1.03 if (cleft or flat_top) else float(rng.uniform(1.06, 1.18)))
    pts.append((float(ctr[0]), float(ctr[1]), gz_c - cov_c - s_m - 0.03))
    pts.append((float(ctr[0]), float(ctr[1]), gz_c - cov_c + crown_peak))

    faces = _ring_faces(n, 4)
    for j in range(n):
        k = (j + 1) % n
        faces.append((4 * n, k, j))
        faces.append((4 * n + 1, 3 * n + j, 3 * n + k))

    pts_arr = np.asarray(pts, dtype=np.float32)
    faces_arr = np.asarray(faces, dtype=np.int32)
    uv = _triplanar_uv(
        pts_arr,
        faces_arr,
        scale=float(rng.uniform(0.85, 1.38)),
        offset=(float(rng.uniform(0.0, 4.0)), float(rng.uniform(0.0, 4.0))),
    )
    return pts_arr, faces_arr, uv


def _make_rock_snow_cap(
    heights_m: np.ndarray,
    poly_xy: np.ndarray,
    rock_pts: np.ndarray,
    rng: np.random.Generator,
    spacing_m: float = 0.10,
    snow_thick: float = 0.055,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Sculpt a thin visual-only leeward snow-drift pillow hugging a rock crown."""
    poly = np.asarray(poly_xy, dtype=np.float64)
    n = len(poly)
    if n < 3 or len(rock_pts) < 4 * n + 2:
        return None
    ctr = poly.mean(axis=0)
    top_ring = rock_pts[3 * n : 4 * n].astype(np.float64)
    mid_ring = rock_pts[2 * n : 3 * n].astype(np.float64)
    apex = rock_pts[4 * n + 1].astype(np.float64)
    gz_top = np.asarray(
        _sample_barycentric(heights_m, top_ring[:, 0], top_ring[:, 1], spacing_m=spacing_m),
        dtype=np.float64,
    )
    if float(np.mean(top_ring[:, 2] - gz_top)) <= 0.08:
        return None

    m = 2 * n
    t_sub = np.empty((m, 3), dtype=np.float64)
    m_sub = np.empty((m, 3), dtype=np.float64)
    for j in range(n):
        k = (j + 1) % n
        t_sub[2 * j] = top_ring[j]
        t_sub[2 * j + 1] = 0.5 * (top_ring[j] + top_ring[k])
        m_sub[2 * j] = mid_ring[j]
        m_sub[2 * j + 1] = 0.5 * (mid_ring[j] + mid_ring[k])

    avg_r = float(np.mean(np.linalg.norm(poly - ctr, axis=1)))
    drift_ctr = (
        ctr
        + _WIND_DIR * (avg_r * float(rng.uniform(0.10, 0.24)))
        + rng.normal(0.0, avg_r * 0.06, 2)
    )
    lee_bias = (t_sub[:, :2] - ctr) @ _WIND_DIR
    lee_norm = lee_bias / max(float(np.abs(lee_bias).max()), 0.1)
    ph_s = float(rng.uniform(0.0, 2.0 * math.pi))
    ang_s = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    lobe = (
        0.16 * np.sin(3.0 * ang_s + ph_s)
        + 0.11 * np.cos(5.0 * ang_s - ph_s)
        + rng.uniform(-0.08, 0.08, m)
    )
    reach = np.clip(0.68 + 0.24 * lee_norm + lobe, 0.34, 0.96)

    cap_pts: list[tuple[float, float, float]] = []
    for j in range(m):
        rc = float(reach[j])
        pxy = drift_ctr + rc * (t_sub[j, :2] - drift_ctr)
        pz_rock = float(apex[2]) * (1.0 - rc * 0.85) + float(t_sub[j, 2]) * (rc * 0.85)
        if rc > 0.86:
            pz_rock = 0.72 * float(t_sub[j, 2]) + 0.28 * float(m_sub[j, 2])
        cap_pts.append((float(pxy[0]), float(pxy[1]), pz_rock - 0.018))
    for j in range(m):
        rc = float(reach[j]) * 0.78
        th_j = snow_thick * float(np.clip(0.45 + 0.42 * lee_norm[j] + 0.35 * lobe[j], 0.18, 1.05))
        pxy = drift_ctr + rc * (t_sub[j, :2] - drift_ctr)
        pz_rock = float(apex[2]) * (1.0 - rc * 0.85) + float(t_sub[j, 2]) * (rc * 0.85)
        cap_pts.append((float(pxy[0]), float(pxy[1]), pz_rock + th_j * 0.62))
    for j in range(m):
        rc = float(reach[j]) * 0.40
        th_j = snow_thick * float(np.clip(0.82 + 0.26 * lee_norm[j] + 0.22 * lobe[j], 0.45, 1.25))
        pxy = drift_ctr + rc * (t_sub[j, :2] - drift_ctr)
        pz_rock = float(apex[2]) * (1.0 - rc * 0.85) + float(t_sub[j, 2]) * (rc * 0.85)
        cap_pts.append((float(pxy[0]), float(pxy[1]), pz_rock + th_j))
    cap_pts.append((float(drift_ctr[0]), float(drift_ctr[1]), float(apex[2]) + snow_thick * 0.96))

    cfaces = _ring_faces(m, 3)
    for j in range(m):
        k = (j + 1) % m
        cfaces.append((3 * m, 2 * m + j, 2 * m + k))
    cpts = np.asarray(cap_pts, dtype=np.float32)
    cf = np.asarray(cfaces, dtype=np.int32)
    return cpts, cf, _triplanar_uv(cpts, cf, scale=0.75)


def build_voronoi_bedrock_sheet(
    heights_m: np.ndarray,
    cx: float,
    cy: float,
    length: float,
    width: float,
    yaw: float,
    dip_dir_xy: np.ndarray | tuple[float, float],
    rng: np.random.Generator,
    spacing_m: float = 0.10,
    n_cells: int = 6,
    height_m: float = 0.28,
    *,
    drop_prob: float = 0.15,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Clipped-Voronoi fractured bedrock sheet with interlocking kinked seams.

    Returns a list of ``(pts_f32, faces_i32, uv_f32)`` shard meshes sharing one
    parent bedrock sheet geometry family.
    """
    n_cells = max(3, int(n_cells))
    outer = angular_outline_xy(rng, cx, cy, length, width, yaw, n_verts=14, clip_prob=0.55)
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)

    sites: list[np.ndarray] = []
    min_d = 0.52 * math.sqrt((float(length) * float(width)) / max(n_cells, 3))
    for _ in range(n_cells * 35):
        if len(sites) >= n_cells:
            break
        u = float(rng.uniform(-0.44, 0.44)) * float(length)
        v = float(rng.uniform(-0.42, 0.42)) * float(width)
        if (u / max(0.48 * length, 1e-4)) ** 2 + (v / max(0.48 * width, 1e-4)) ** 2 > 1.05:
            continue
        cand = np.array([cx, cy], dtype=np.float64) + rot @ np.array([u, v], dtype=np.float64)
        if all(float(np.linalg.norm(cand - s0)) >= min_d for s0 in sites):
            sites.append(cand)

    if len(sites) < 3:
        for k in range(n_cells):
            ang_k = k * 2.0 * math.pi / n_cells + float(rng.uniform(-0.3, 0.3))
            offset = np.array(
                [math.cos(ang_k) * length * 0.28, math.sin(ang_k) * width * 0.28],
                dtype=np.float64,
            )
            sites.append(np.array([cx, cy], dtype=np.float64) + rot @ offset)
    sites_arr = np.asarray(sites, dtype=np.float64)

    kink_cache: dict[tuple[tuple[float, float], tuple[float, float]], list[np.ndarray]] = {}

    def kinked_polygon(poly_raw: np.ndarray) -> np.ndarray:
        out_pts: list[np.ndarray] = []
        m = len(poly_raw)
        for i in range(m):
            a = poly_raw[i]
            b = poly_raw[(i + 1) % m]
            out_pts.append(a)
            ln = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            if ln > 0.36:
                ka = (round(float(a[0]), 3), round(float(a[1]), 3))
                kb = (round(float(b[0]), 3), round(float(b[1]), 3))
                rev = ka > kb
                key = (kb, ka) if rev else (ka, kb)
                if key not in kink_cache:
                    n_sub = 2 if ln > 0.78 else 1
                    p_start, p_end = (b, a) if rev else (a, b)
                    ev = p_end - p_start
                    perp = np.array([-ev[1], ev[0]], dtype=np.float64) / max(ln, 1e-6)
                    mids: list[np.ndarray] = []
                    for si in range(1, n_sub + 1):
                        t = si / (n_sub + 1) + float(rng.uniform(-0.07, 0.07))
                        amp = float(rng.uniform(-0.046, 0.046)) * min(1.0, ln / 0.55)
                        mids.append(p_start + t * ev + amp * perp)
                    kink_cache[key] = mids
                mids = kink_cache[key]
                out_pts.extend(mids[::-1] if rev else mids)
        return np.asarray(out_pts, dtype=np.float64)

    dip_dir = _unit_vec(np.asarray(dip_dir_xy, dtype=np.float64))
    dip_perp = np.array([-dip_dir[1], dip_dir[0]], dtype=np.float64)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    ctr_arr = np.array([float(cx), float(cy)], dtype=np.float64)

    def shared_cover(p: np.ndarray) -> float:
        rel = p - ctr_arr
        along = float(rel @ dip_dir) / max(float(length) * 0.5, 0.4)
        across = float(rel @ dip_perp) / max(float(width) * 0.5, 0.4)
        ripple = 0.09 * math.sin(4.2 * across + phase)
        return float(height_m) * float(
            np.clip(0.32 + 0.65 * along + 0.16 * across + ripple, 0.0, 1.15)
        )

    shards: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    dropped = 0
    max_drops = max(0, len(sites_arr) - max(2, n_cells // 2))

    for i, si in enumerate(sites_arr):
        cell = outer.copy()
        for j, sj in enumerate(sites_arr):
            if i == j:
                continue
            mid = 0.5 * (si + sj)
            nrm = sj - si
            cell = clip_polygon_halfplane(cell, mid, nrm)
            if len(cell) < 3:
                break
        if len(cell) < 3:
            continue

        cell_ctr = cell.mean(axis=0)
        rad_frac = float(
            np.hypot(
                (cell_ctr[0] - cx) / max(length * 0.5, 1e-4),
                (cell_ctr[1] - cy) / max(width * 0.5, 1e-4),
            )
        )
        if rad_frac > 0.62 and dropped < max_drops and float(rng.random()) < float(drop_prob):
            dropped += 1
            continue

        kpoly = kinked_polygon(cell)
        gap_half = float(rng.uniform(0.006, 0.013))
        vecs = kpoly - cell_ctr
        lens = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-4)
        ipoly = cell_ctr + vecs * np.maximum(0.70, (lens - gap_half) / lens)
        area = 0.5 * abs(
            float(
                np.sum(
                    ipoly[:, 0] * np.roll(ipoly[:, 1], -1)
                    - np.roll(ipoly[:, 0], -1) * ipoly[:, 1]
                )
            )
        )
        if area < 0.03:
            continue
        sh_h = float(height_m) * float(rng.uniform(0.92, 1.08))
        pts, faces, uv = make_rock_mesh(
            heights_m,
            ipoly,
            sh_h,
            rng,
            spacing_m=spacing_m,
            sink_m=0.18,
            cover_fn=shared_cover,
            cleft=True,
        )
        if len(pts) > 0 and len(faces) > 0:
            shards.append((pts, faces, uv))

    return shards


def make_tube_mesh(
    heights_m: np.ndarray,
    xy: np.ndarray,
    radii: np.ndarray | float,
    bury: np.ndarray | float,
    rng: np.random.Generator,
    spacing_m: float = 0.10,
    n_sides: int = 8,
    *,
    lift_frac: float = 0.22,
    oblate: tuple[float, float] = (1.18, 0.92),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build tapered sinuous tube mesh for exposed roots and fallen deadwood logs."""
    xy_arr = np.asarray(xy, dtype=np.float64)
    m = len(xy_arr)
    ns = max(3, int(n_sides))
    if m < 2:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3, 2), dtype=np.float32),
        )

    radii_arr = np.broadcast_to(np.asarray(radii, dtype=np.float64), (m,)).copy()
    bury_arr = np.broadcast_to(np.asarray(bury, dtype=np.float64), (m,)).copy()
    surf = np.asarray(
        _sample_barycentric(heights_m, xy_arr[:, 0], xy_arr[:, 1], spacing_m=spacing_m),
        dtype=np.float64,
    )
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy_arr, axis=0), axis=1))]
    tang = _unit_vec(np.gradient(xy_arr, axis=0))
    lat = np.column_stack((-tang[:, 1], tang[:, 0]))
    a = np.linspace(0.0, 2.0 * math.pi, ns, endpoint=False)
    ph = float(rng.uniform(0.0, 2.0 * math.pi))
    grain = 1.0 + 0.07 * np.cos(3.0 * a + ph) + 0.035 * np.sin(5.0 * a)
    cz = surf + float(lift_frac) * radii_arr - bury_arr

    pts: list[tuple[float, float, float]] = []
    for j in range(m):
        r = float(radii_arr[j])
        tw = a + 0.07 * np.sin(2.6 * float(along[j]) + ph)
        for k, ang in enumerate(tw):
            v = lat[j] * math.cos(float(ang))
            p = xy_arr[j] + v * r * float(grain[k]) * float(oblate[0])
            z_val = float(cz[j]) + math.sin(float(ang)) * r * float(grain[k]) * float(oblate[1])
            pts.append((float(p[0]), float(p[1]), z_val))

    faces = _ring_faces(ns, m)
    for i in range(1, ns - 1):
        faces.append((0, i + 1, i))
        base = (m - 1) * ns
        faces.append((base, base + i, base + i + 1))

    ids = np.asarray(faces, dtype=np.int32)
    uv = np.stack(
        (along[ids // ns] * 0.72, (ids % ns) / float(ns)),
        axis=2,
    ).astype(np.float32)
    seams = np.ptp(uv[:, :, 1], axis=1) > 0.5
    uv[seams, :, 1] += (uv[seams, :, 1] < 0.5).astype(np.float32)
    pts_arr = np.asarray(pts, dtype=np.float32)
    return pts_arr, ids, uv


def _make_log_snow_ridge(
    heights_m: np.ndarray,
    xy: np.ndarray,
    radii: np.ndarray,
    bury: np.ndarray,
    rng: np.random.Generator,
    spacing_m: float = 0.10,
    lift_frac: float = 0.42,
    oblate: tuple[float, float] = (1.04, 0.98),
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Visual-only snow stripe draped along the upper spine of a fallen log."""
    m = len(xy)
    if m < 4:
        return None
    surf = np.asarray(
        _sample_barycentric(heights_m, xy[:, 0], xy[:, 1], spacing_m=spacing_m),
        dtype=np.float64,
    )
    tang = _unit_vec(np.gradient(xy, axis=0))
    lat = np.column_stack((-tang[:, 1], tang[:, 0]))
    cz = surf + float(lift_frac) * radii - bury
    ph = float(rng.uniform(0.0, 2.0 * math.pi))
    ang_s = np.linspace(0.18 * math.pi, 0.82 * math.pi, 6)
    spts: list[tuple[float, float, float]] = []
    for j in range(1, m - 1):
        r = float(radii[j])
        u_j = (j - 1) / max(1, m - 3)
        thick = (0.040 + 0.022 * math.sin(u_j * math.pi * 2.5 + ph)) * (
            math.sin(u_j * math.pi) ** 0.35
        )
        for k, ang in enumerate(ang_s):
            crest = math.sin((k / 5.0) * math.pi)
            v = lat[j] * math.cos(float(ang))
            p = xy[j] + v * r * (float(oblate[0]) * 0.96)
            z_s = (
                float(cz[j])
                + math.sin(float(ang)) * r * float(oblate[1])
                + thick * crest
                - 0.006 * (1.0 - crest)
            )
            spts.append((float(p[0]), float(p[1]), z_s))

    sfaces: list[tuple[int, int, int]] = []
    nm = m - 2
    for j in range(nm - 1):
        for k in range(5):
            a0 = j * 6 + k
            sfaces.append((a0, a0 + 1, a0 + 7))
            sfaces.append((a0, a0 + 7, a0 + 6))
    spts_a = np.asarray(spts, dtype=np.float32)
    sfaces_a = np.asarray(sfaces, dtype=np.int32)
    return spts_a, sfaces_a, _triplanar_uv(spts_a, sfaces_a, scale=0.6)


def merge_mesh_list(
    items: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge list of ``(pts, faces, uv)`` tuples into one compact mesh."""
    pts_l: list[np.ndarray] = []
    f_l: list[np.ndarray] = []
    uv_l: list[np.ndarray] = []
    off = 0
    for p, f, u in items:
        pa = np.asarray(p, dtype=np.float32)
        fa = np.asarray(f, dtype=np.int32)
        ua = np.asarray(u, dtype=np.float32)
        if len(pa) == 0 or len(fa) == 0:
            continue
        pts_l.append(pa)
        f_l.append(fa + off)
        uv_l.append(ua)
        off += len(pa)
    if not pts_l:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3, 2), dtype=np.float32),
        )
    return np.vstack(pts_l), np.vstack(f_l), np.vstack(uv_l)


# ---------------------------------------------------------------------------
# High-level scene obstacle population
# ---------------------------------------------------------------------------

def generate_obstacles(
    heights_m: np.ndarray,
    edge_sdf_m: np.ndarray,
    wear_field: np.ndarray,
    routes: list[RouteData],
    junctions: list[dict[str, Any]],
    plan: WorldPlan,
    rng: np.random.Generator,
) -> tuple[dict[str, MeshData], list[dict[str, Any]], list[ClearanceViolation]]:
    """Populate procedural rocks, fractured bedrock, cobbles, roots, logs, and snow caps.

    All rigid obstacles are passed through ``resolve_obstacle_clearance`` against
    ``plan.embodiment`` and ``routes`` so zero non-step-over obstacles block the
    swept robot corridor.
    """
    spacing_m = float(plan.spacing_m)
    ny, nx = heights_m.shape
    map_w = (nx - 1) * spacing_m
    map_h = (ny - 1) * spacing_m
    recipe = plan.obstacles
    envelope = plan.embodiment
    req_half = 0.5 * float(envelope.footprint_width_m) + float(envelope.clearance_margin_m)
    step_over_cap = min(0.13, 0.88 * float(envelope.step_over_height_m))
    step_over_lo = min(0.06, 0.45 * float(envelope.step_over_height_m))

    gy, gx = np.gradient(heights_m.astype(np.float64), spacing_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    z_min = float(np.min(heights_m))
    z_span = max(float(np.max(heights_m)) - z_min, 1.0)
    junc_xy = _extract_junction_xy(junctions)

    def in_bounds(x: float, y: float, margin: float = 0.8) -> bool:
        return margin < x < map_w - margin and margin < y < map_h - margin

    def near_junction(x: float, y: float, min_dist: float = 2.0) -> bool:
        if len(junc_xy) == 0:
            return False
        d = np.hypot(junc_xy[:, 0] - x, junc_xy[:, 1] - y)
        return bool(np.any(d < min_dist))

    def in_poi_zone(x: float, y: float, scale: float = 1.0) -> bool:
        for z in plan.zones:
            if math.hypot(x - float(z.center_xy[0]), y - float(z.center_xy[1])) < float(z.radius_m) * scale:
                return True
        return False

    rock_mats = ("rocks_cool", "rocks_slate", "rocks_buff")
    rock_mat_probs = [0.42, 0.34, 0.24]
    candidates: list[dict[str, Any]] = []
    cand_counter = 0

    def _next_id(prefix: str) -> str:
        nonlocal cand_counter
        cand_counter += 1
        return f"{prefix}_{cand_counter:04d}"

    # 1. Trail-shoulder Neyman-Scott rock clusters + companion cobbles
    cluster_target = max(0, int(round(recipe.cluster_count * max(0.0, recipe.rock_density))))
    valid_routes = [r for r in routes if len(r.xy_m) >= 2 and float(r.s_m[-1] - r.s_m[0]) > 2.0]
    if valid_routes and cluster_target > 0:
        for ci in range(cluster_target):
            rt = valid_routes[ci % len(valid_routes)]
            s_lo = float(rt.s_m[0]) + 1.5
            s_hi = float(rt.s_m[-1]) - 1.5
            if s_hi <= s_lo:
                continue
            frac = (ci + 0.5) / max(1, cluster_target)
            cs = s_lo + (s_hi - s_lo) * float(np.clip(frac + rng.uniform(-0.08, 0.08), 0.05, 0.95))
            hw = _route_half_width(rt, cs)
            side = -1.0 if float(rng.random()) < 0.5 else 1.0
            base_off = side * float(rng.uniform(max(0.28, 0.35 * hw), max(0.90, 1.15 * hw)))

            # 1-2 cluster anchor rocks (deliberately near shoulder/edge so solver vets them)
            n_anchors = int(rng.integers(1, 3))
            for _ in range(n_anchors):
                s_a = float(np.clip(cs + rng.uniform(-0.7, 0.7), s_lo, s_hi))
                t_a = base_off + float(rng.uniform(-0.28, 0.28))
                cx, cy, _, _ = _route_pose(rt, s_a, t_a)
                if not in_bounds(cx, cy, 0.9) or near_junction(cx, cy, 2.0):
                    continue
                ln = float(rng.uniform(0.36, 0.72))
                wd = float(rng.uniform(0.28, 0.56))
                ht = float(rng.uniform(0.12, 0.25))
                yaw = float(rng.uniform(0.0, 2.0 * math.pi))
                poly = angular_outline_xy(rng, cx, cy, ln, wd, yaw, n_verts=int(rng.integers(7, 10)))
                rad = float(np.linalg.norm(poly - np.array([cx, cy]), axis=1).max())
                candidates.append(
                    {
                        "id": _next_id("cluster"),
                        "cx": cx,
                        "cy": cy,
                        "radius_m": rad,
                        "height_m": ht,
                        "kind": "cluster",
                        "collision": True,
                        "poly_xy": poly,
                        "sink_m": max(0.15, 0.45 * ht),
                        "flat_top": False,
                        "mat_group": str(rng.choice(rock_mats, p=rock_mat_probs)),
                        "snow_cap": bool(recipe.include_snow_caps and ht > 0.16),
                    }
                )

            # 3-5 companion step-over cobbles around cluster anchor
            for _ in range(int(rng.integers(3, 6))):
                s_c = float(np.clip(cs + rng.uniform(-1.3, 1.3), s_lo, s_hi))
                t_c = base_off + float(rng.uniform(-0.65, 0.65))
                cx, cy, _, _ = _route_pose(rt, s_c, t_c)
                if not in_bounds(cx, cy, 0.6) or near_junction(cx, cy, 1.6):
                    continue
                # Slightly avoid high wear centerline for cobbles
                wear_v = float(_sample_bilinear(wear_field, cx, cy, spacing_m=spacing_m))
                if wear_v > 0.85 and float(rng.random()) < 0.55:
                    continue
                ln = float(rng.uniform(0.13, 0.30))
                wd = float(rng.uniform(0.10, 0.24))
                ht = float(rng.uniform(step_over_lo, step_over_cap))
                poly = angular_outline_xy(
                    rng, cx, cy, ln, wd, float(rng.uniform(0.0, 2.0 * math.pi)), n_verts=7
                )
                rad = float(np.linalg.norm(poly - np.array([cx, cy]), axis=1).max())
                candidates.append(
                    {
                        "id": _next_id("cobble"),
                        "cx": cx,
                        "cy": cy,
                        "radius_m": rad,
                        "height_m": ht,
                        "kind": "cobble",
                        "collision": True,
                        "poly_xy": poly,
                        "sink_m": 0.12,
                        "flat_top": True,
                        "mat_group": "step_over_cobbles",
                        "snow_cap": False,
                    }
                )

    # 2. Additional sparse traversable step-over cobbles along trail stretches
    if valid_routes and recipe.rock_density > 0.0:
        for rt in valid_routes:
            s_lo = float(rt.s_m[0]) + 1.5
            s_hi = float(rt.s_m[-1]) - 1.5
            if s_hi <= s_lo:
                continue
            step_m = max(2.2, 3.6 / max(recipe.rock_density, 0.25))
            for ss in np.arange(s_lo, s_hi, step_m):
                if float(rng.random()) > 0.65:
                    continue
                hw = _route_half_width(rt, float(ss))
                side = -1.0 if float(rng.random()) < 0.5 else 1.0
                tt = side * float(rng.uniform(0.20 * hw, 1.15 * hw))
                cx, cy, _, _ = _route_pose(rt, float(ss) + float(rng.uniform(-0.5, 0.5)), tt)
                if not in_bounds(cx, cy, 0.6) or near_junction(cx, cy, 1.8):
                    continue
                ln = float(rng.uniform(0.14, 0.32))
                wd = float(rng.uniform(0.11, 0.26))
                ht = float(rng.uniform(step_over_lo, step_over_cap))
                poly = angular_outline_xy(
                    rng, cx, cy, ln, wd, float(rng.uniform(0.0, 2.0 * math.pi)), n_verts=7
                )
                rad = float(np.linalg.norm(poly - np.array([cx, cy]), axis=1).max())
                candidates.append(
                    {
                        "id": _next_id("cobble"),
                        "cx": cx,
                        "cy": cy,
                        "radius_m": rad,
                        "height_m": ht,
                        "kind": "cobble",
                        "collision": True,
                        "poly_xy": poly,
                        "sink_m": 0.12,
                        "flat_top": True,
                        "mat_group": "step_over_cobbles",
                        "snow_cap": False,
                    }
                )

    # 3. Off-trail slope-biased boulders (and talus satellites)
    area_scale = (map_w * map_h) / (96.0 * 64.0)
    boulder_target = (
        0
        if recipe.rock_density <= 0.0
        else max(10, int(round(125.0 * float(recipe.rock_density) * area_scale)))
    )
    placed_big: list[tuple[float, float]] = []
    boulder_count = 0
    max_boulder_att = max(400, boulder_target * 25)
    for _ in range(max_boulder_att):
        if boulder_count >= boulder_target:
            break
        cx = float(rng.uniform(1.2, max(1.3, map_w - 1.2)))
        cy = float(rng.uniform(1.2, max(1.3, map_h - 1.2)))
        if in_poi_zone(cx, cy, scale=0.95):
            continue
        eu = float(_sample_bilinear(edge_sdf_m, cx, cy, spacing_m=spacing_m))
        if eu < 0.25:
            continue
        sl = float(_sample_bilinear(slope_deg, cx, cy, spacing_m=spacing_m))
        elv = float(_sample_barycentric(heights_m, cx, cy, spacing_m=spacing_m))
        elv_rel = (elv - z_min) / z_span
        keep_p = 0.22 + 0.48 * float(_smooth((sl - 8.0) / 18.0)) + 0.30 * float(_smooth(elv_rel))
        if float(rng.random()) > keep_p:
            continue

        is_big = float(rng.random()) < 0.24
        ln = float(rng.uniform(0.95, 2.05) if is_big else rng.uniform(0.32, 0.90))
        wd = ln * float(rng.uniform(0.60, 0.92))
        ht = ln * float(rng.uniform(0.32, 0.58))
        if is_big and (eu < 1.35 or any(math.hypot(cx - ox, cy - oy) < 1.4 for ox, oy in placed_big)):
            continue
        poly = angular_outline_xy(
            rng, cx, cy, ln, wd, float(rng.uniform(0.0, 2.0 * math.pi)), n_verts=int(rng.integers(7, 11))
        )
        rad = float(np.linalg.norm(poly - np.array([cx, cy]), axis=1).max())
        mat_g = str(rng.choice(rock_mats, p=rock_mat_probs))
        candidates.append(
            {
                "id": _next_id("boulder"),
                "cx": cx,
                "cy": cy,
                "radius_m": rad,
                "height_m": ht,
                "kind": "boulder",
                "collision": True,
                "poly_xy": poly,
                "sink_m": max(0.18, 0.36 * ht),
                "flat_top": False,
                "mat_group": mat_g,
                "snow_cap": bool(recipe.include_snow_caps and ht > 0.20 and float(rng.random()) < 0.65),
            }
        )
        boulder_count += 1

        if is_big:
            placed_big.append((cx, cy))
            for _ in range(int(rng.integers(1, 4))):
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dist = 0.55 * ln + float(rng.uniform(0.15, 0.95))
                sx, sy = cx + math.cos(ang) * dist, cy + math.sin(ang) * dist
                if not in_bounds(sx, sy, 0.8):
                    continue
                if float(_sample_bilinear(edge_sdf_m, sx, sy, spacing_m=spacing_m)) < 0.35:
                    continue
                sln = float(rng.uniform(0.18, 0.42))
                swd = sln * float(rng.uniform(0.62, 0.90))
                sht = sln * float(rng.uniform(0.30, 0.50))
                spoly = angular_outline_xy(
                    rng, sx, sy, sln, swd, float(rng.uniform(0.0, 2.0 * math.pi)), n_verts=7
                )
                srad = float(np.linalg.norm(spoly - np.array([sx, sy]), axis=1).max())
                candidates.append(
                    {
                        "id": _next_id("boulder"),
                        "cx": sx,
                        "cy": sy,
                        "radius_m": srad,
                        "height_m": sht,
                        "kind": "boulder",
                        "collision": True,
                        "poly_xy": spoly,
                        "sink_m": 0.14,
                        "flat_top": False,
                        "mat_group": mat_g,
                        "snow_cap": bool(recipe.include_snow_caps and sht > 0.16),
                    }
                )

    # 4. Resolve swept-corridor clearance for ALL rock/cluster/cobble/boulder candidates
    resolved_rocks, clearance_events = resolve_obstacle_clearance(
        candidates,
        routes,
        envelope,
        rng,
        width_m=map_w,
        height_m=map_h,
    )

    # Build rock meshes & footprints
    mesh_buckets: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        "rocks_cool": [],
        "rocks_slate": [],
        "rocks_buff": [],
        "bedrock": [],
        "step_over_cobbles": [],
        "roots": [],
        "fallen_logs": [],
        "snow_caps": [],
    }
    rock_footprints: list[dict[str, Any]] = []

    for cand in resolved_rocks:
        poly = np.asarray(cand["poly_xy"], dtype=np.float64)
        ht = float(cand["height_m"])
        pts, faces, uv = make_rock_mesh(
            heights_m,
            poly,
            ht,
            rng,
            spacing_m=spacing_m,
            sink_m=float(cand.get("sink_m", 0.18)),
            flat_top=bool(cand.get("flat_top", False) or cand["kind"] == "cobble"),
        )
        if len(pts) == 0 or len(faces) == 0:
            continue
        group_name = (
            "step_over_cobbles"
            if (cand["kind"] == "cobble" or ht <= float(envelope.step_over_height_m))
            else str(cand.get("mat_group", "rocks_cool"))
        )
        mesh_buckets[group_name].append((pts, faces, uv))

        if recipe.include_snow_caps and cand.get("snow_cap", False) and ht > 0.16:
            cap = _make_rock_snow_cap(
                heights_m,
                poly,
                pts,
                rng,
                spacing_m=spacing_m,
                snow_thick=float(np.clip(0.035 + 0.045 * ht, 0.035, 0.090)),
            )
            if cap is not None:
                mesh_buckets["snow_caps"].append(cap)

        rock_footprints.append(
            {
                "id": str(cand["id"]),
                "cx": float(cand["cx"]),
                "cy": float(cand["cy"]),
                "radius_m": float(cand["radius_m"]),
                "height_m": ht,
                "kind": str(cand["kind"]),
                "collision": True,
                "material_tag": group_name,
            }
        )

    # 5. Clipped-Voronoi fractured bedrock sheets along safe shoulder / off-trail sites
    sheet_target = max(0, int(recipe.bedrock_sheets))
    sheet_cands: list[dict[str, Any]] = []
    sheet_attempts = 0
    while len(sheet_cands) < sheet_target and sheet_attempts < max(120, sheet_target * 60):
        sheet_attempts += 1
        ln = float(rng.uniform(2.2, 3.6))
        wd = float(rng.uniform(1.4, 2.2))
        rad = 0.60 * max(ln, wd)
        if valid_routes and sheet_attempts <= sheet_target * 25:
            rt = valid_routes[len(sheet_cands) % len(valid_routes)]
            s_lo = float(rt.s_m[0]) + 2.0
            s_hi = float(rt.s_m[-1]) - 2.0
            if s_hi <= s_lo:
                continue
            ss = float(rng.uniform(s_lo, s_hi))
            hw = _route_half_width(rt, ss)
            side = -1.0 if float(rng.random()) < 0.5 else 1.0
            lat_off = side * (max(hw, req_half) + rad + float(rng.uniform(0.35, 1.4)))
            cx, cy, tang, _ = _route_pose(rt, ss, lat_off)
            yaw = math.atan2(float(tang[1]), float(tang[0])) + float(rng.uniform(-0.45, 0.45))
        else:
            margin = max(2.2, rad + 0.6)
            if map_w <= 2.0 * margin or map_h <= 2.0 * margin:
                break
            cx = float(rng.uniform(margin, map_w - margin))
            cy = float(rng.uniform(margin, map_h - margin))
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))

        if not in_bounds(cx, cy, max(1.2, rad)) or near_junction(cx, cy, 2.5) or in_poi_zone(cx, cy, 1.0):
            continue
        if any(math.hypot(cx - sc["cx"], cy - sc["cy"]) < 3.5 for sc in sheet_cands):
            continue
        sheet_cands.append(
            {
                "id": _next_id("bedrock"),
                "cx": cx,
                "cy": cy,
                "radius_m": rad,
                "height_m": float(rng.uniform(0.20, 0.30)),
                "kind": "bedrock",
                "collision": True,
                "length_m": ln,
                "width_m": wd,
                "yaw": yaw,
                "n_cells": int(rng.integers(5, 9)),
            }
        )

    if sheet_cands:
        resolved_sheets, sheet_events = resolve_obstacle_clearance(
            sheet_cands,
            routes,
            envelope,
            rng,
            width_m=map_w,
            height_m=map_h,
        )
        clearance_events.extend(sheet_events)
        for sh in resolved_sheets:
            cx, cy = float(sh["cx"]), float(sh["cy"])
            yaw = float(sh["yaw"])
            dip_dir = np.array([math.cos(yaw + 0.25), math.sin(yaw + 0.25)], dtype=np.float64)
            shards = build_voronoi_bedrock_sheet(
                heights_m,
                cx,
                cy,
                float(sh["length_m"]),
                float(sh["width_m"]),
                yaw,
                dip_dir,
                rng,
                spacing_m=spacing_m,
                n_cells=int(sh["n_cells"]),
                height_m=float(sh["height_m"]),
            )
            for si, (spts, sfaces, suv) in enumerate(shards):
                shard_ctr = spts[:, :2].mean(axis=0)
                shard_rad = float(np.linalg.norm(spts[:, :2] - shard_ctr[None, :], axis=1).max())
                # Guard individual shard against encroaching any route corridor
                if routes:
                    _, _, soff, _, _ = corridor_distance(shard_ctr, routes)
                    if abs(soff) - shard_rad < req_half:
                        continue
                mesh_buckets["bedrock"].append((spts, sfaces, suv))
                rock_footprints.append(
                    {
                        "id": f"{sh['id']}_s{si}",
                        "cx": float(shard_ctr[0]),
                        "cy": float(shard_ctr[1]),
                        "radius_m": shard_rad,
                        "height_m": float(sh["height_m"]),
                        "kind": "bedrock",
                        "collision": True,
                        "material_tag": "bedrock",
                    }
                )

    # 6. Multi-branch exposed root complexes (safely outside swept corridor)
    root_target = max(0, int(recipe.root_complexes))
    if valid_routes and root_target > 0:
        for ri in range(root_target):
            rt = valid_routes[ri % len(valid_routes)]
            s_lo = float(rt.s_m[0]) + 1.8
            s_hi = float(rt.s_m[-1]) - 1.8
            if s_hi <= s_lo:
                continue
            frac = (ri + 0.5) / max(1, root_target)
            st0 = s_lo + (s_hi - s_lo) * float(np.clip(frac + rng.uniform(-0.06, 0.06), 0.06, 0.94))
            hw = _route_half_width(rt, st0)
            side = -1.0 if (ri % 2 == 0) else 1.0
            # Keep every root vertex strictly outside the robot swept corridor + margin
            t_inner = side * (max(req_half + 0.22, hw * 0.85))
            t_outer = side * (max(req_half + 0.22, hw * 0.85) + float(rng.uniform(0.85, 1.55)))
            base_rad = float(rng.uniform(0.040, 0.056))
            n_strands = int(rng.integers(2, 4))

            for k in range(n_strands):
                u = np.linspace(0.0, 1.0, 26)
                tt = t_outer + (t_inner - t_outer) * u
                spread = (k - 0.5 * (n_strands - 1)) * 0.42 + float(rng.uniform(-0.10, 0.10))
                ph = float(rng.uniform(0.0, 2.0 * math.pi))
                ss = (
                    st0
                    + spread * (0.25 + 0.75 * u)
                    + 0.12 * np.sin(3.4 * u + ph)
                    + 0.04 * np.cos(7.5 * u)
                )
                xy_pts = np.array(
                    [_route_pose(rt, float(s_v), float(t_v))[:2] for s_v, t_v in zip(ss, tt)],
                    dtype=np.float64,
                )
                if not np.all(
                    (xy_pts[:, 0] > 0.5)
                    & (xy_pts[:, 0] < map_w - 0.5)
                    & (xy_pts[:, 1] > 0.5)
                    & (xy_pts[:, 1] < map_h - 0.5)
                ):
                    continue
                # Verify all vertices clear every route (including nearby Y-forks)
                if routes:
                    min_clear = min(
                        abs(corridor_distance(p, routes)[2]) - base_rad for p in xy_pts[::4]
                    )
                    if min_clear < req_half:
                        continue

                radii = base_rad * (1.10 - 0.70 * u) * (1.0 + 0.10 * np.sin(6.0 * u + ph))
                dip = np.maximum(0.0, np.sin(2.4 * math.pi * u + ph) - 0.30) * base_rad * 1.1
                ends = base_rad * 1.35 * (np.exp(-u * 14.0) + np.exp(-(1.0 - u) * 12.0))
                rpts, rfaces, ruv = make_tube_mesh(
                    heights_m, xy_pts, radii, dip + ends, rng, spacing_m=spacing_m, n_sides=8
                )
                if len(rpts) > 0:
                    mesh_buckets["roots"].append((rpts, rfaces, ruv))

                # Secondary forked branch extending away from corridor
                idx_f = int(float(rng.uniform(0.25, 0.65)) * (len(u) - 1))
                q = np.linspace(0.0, 1.0, 12)
                fs = ss[idx_f] + float(rng.choice([-1.0, 1.0])) * 0.45 * q + 0.04 * np.sin(5.0 * q)
                ft = tt[idx_f] + side * 0.38 * q
                fxy = np.array(
                    [_route_pose(rt, float(s_v), float(t_v))[:2] for s_v, t_v in zip(fs, ft)],
                    dtype=np.float64,
                )
                if np.all(
                    (fxy[:, 0] > 0.5)
                    & (fxy[:, 0] < map_w - 0.5)
                    & (fxy[:, 1] > 0.5)
                    & (fxy[:, 1] < map_h - 0.5)
                ):
                    frad = radii[idx_f] * (0.68 - 0.42 * q)
                    fbury = frad * 1.25 * (q**3)
                    fpts, ffaces, fuv = make_tube_mesh(
                        heights_m, fxy, frad, fbury, rng, spacing_m=spacing_m, n_sides=6
                    )
                    if len(fpts) > 0:
                        mesh_buckets["roots"].append((fpts, ffaces, fuv))

    # 7. Weathered fallen deadwood logs (safely outside swept corridor)
    log_target = max(0, int(recipe.fallen_logs))
    log_centers: list[tuple[float, float]] = []
    log_att = 0
    max_log_att = max(250, log_target * 90)
    while len(log_centers) < log_target and log_att < max_log_att:
        log_att += 1
        margin = 2.0
        if map_w <= 2.0 * margin or map_h <= 2.0 * margin:
            break
        cx = float(rng.uniform(margin, map_w - margin))
        cy = float(rng.uniform(margin, map_h - margin))
        if any(math.hypot(cx - ox, cy - oy) < 4.5 for ox, oy in log_centers):
            continue
        if in_poi_zone(cx, cy, 1.0) or near_junction(cx, cy, 3.0):
            continue
        sl = float(_sample_bilinear(slope_deg, cx, cy, spacing_m=spacing_m))
        eu = float(_sample_bilinear(edge_sdf_m, cx, cy, spacing_m=spacing_m))
        if sl > 27.0 or eu < 1.6:
            continue

        length_l = float(rng.uniform(2.6, 5.2))
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        u = np.linspace(-0.5, 0.5, 20)
        dir_v = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
        prp_v = np.array([-dir_v[1], dir_v[0]], dtype=np.float64)
        curve = float(rng.uniform(-0.24, 0.24)) * (u * u - 0.12)
        xy_log = (
            np.array([cx, cy], dtype=np.float64)[None, :]
            + (u * length_l)[:, None] * dir_v[None, :]
            + curve[:, None] * prp_v[None, :]
        )
        if not np.all(
            (xy_log[:, 0] > 1.0)
            & (xy_log[:, 0] < map_w - 1.0)
            & (xy_log[:, 1] > 1.0)
            & (xy_log[:, 1] < map_h - 1.0)
        ):
            continue
        eu_log = np.asarray(
            _sample_bilinear(edge_sdf_m, xy_log[:, 0], xy_log[:, 1], spacing_m=spacing_m),
            dtype=np.float64,
        )
        if float(eu_log.min()) < 1.1:
            continue
        r0 = float(rng.uniform(0.13, 0.21))
        if routes:
            min_log_clear = min(
                abs(corridor_distance(p, routes)[2]) - r0 for p in xy_log[::3]
            )
            if min_log_clear < req_half + 0.35:
                continue

        rad = r0 * (1.0 - 0.35 * (u + 0.5))
        bury = r0 * (
            0.28
            + 0.45 * np.exp(-((u + 0.5) * 9.0))
            + 0.35 * np.exp(-((0.5 - u) * 9.0))
        )
        lpts, lfaces, luv = make_tube_mesh(
            heights_m,
            xy_log,
            rad,
            bury,
            rng,
            spacing_m=spacing_m,
            n_sides=10,
            lift_frac=0.42,
            oblate=(1.04, 0.98),
        )
        if len(lpts) == 0:
            continue
        mesh_buckets["fallen_logs"].append((lpts, lfaces, luv))
        log_centers.append((cx, cy))
        if recipe.include_snow_caps:
            sridge = _make_log_snow_ridge(
                heights_m, xy_log, rad, bury, rng, spacing_m=spacing_m
            )
            if sridge is not None:
                mesh_buckets["snow_caps"].append(sridge)

    # Assemble MeshData dictionary with explicit physics/visual tags
    mesh_specs: dict[str, tuple[bool, str, float, float]] = {
        "rocks_cool": (True, "rock_gneiss_cool", 0.78, 0.68),
        "rocks_slate": (True, "rock_gneiss_slate", 0.76, 0.66),
        "rocks_buff": (True, "rock_gneiss_buff", 0.75, 0.65),
        "bedrock": (True, "rock_bedrock", 0.80, 0.70),
        "step_over_cobbles": (True, "rock_cobble", 0.74, 0.64),
        "roots": (True, "wood_root", 0.68, 0.58),
        "fallen_logs": (True, "wood_log", 0.65, 0.55),
        "snow_caps": (False, "snow_cap", 0.35, 0.25),
    }

    meshes_dict: dict[str, MeshData] = {}
    for name, (is_col, mat_tag, s_fric, d_fric) in mesh_specs.items():
        if name == "snow_caps" and not recipe.include_snow_caps:
            continue
        pts_m, faces_m, uv_m = merge_mesh_list(mesh_buckets[name])
        if len(pts_m) == 0 or len(faces_m) == 0:
            continue
        meshes_dict[name] = MeshData(
            name=name,
            points=pts_m,
            faces=faces_m,
            uv=uv_m,
            collision=is_col,
            material_tag=mat_tag,
            static_friction=s_fric,
            dynamic_friction=d_fric,
        )

    return meshes_dict, rock_footprints, clearance_events
