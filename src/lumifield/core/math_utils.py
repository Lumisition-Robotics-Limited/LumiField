"""Pure NumPy/SciPy math, noise, interpolation, and mesh geometry helpers."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def smooth(t: np.ndarray | float) -> np.ndarray | float:
    """Cubic Hermite smoothstep mapping ``[0, 1] -> [0, 1]`` with zero endpoint derivatives."""
    t_c = np.clip(t, 0.0, 1.0)
    return t_c * t_c * (3.0 - 2.0 * t_c)


def smoother(t: np.ndarray | float) -> np.ndarray | float:
    """Quintic smootherstep mapping ``[0, 1] -> [0, 1]`` with zero 1st & 2nd derivatives."""
    t_c = np.clip(t, 0.0, 1.0)
    return t_c * t_c * t_c * (t_c * (t_c * 6.0 - 15.0) + 10.0)


def smin(a: np.ndarray | float, b: np.ndarray | float, k: float = 0.72) -> np.ndarray | float:
    """Polynomial smooth-min for organic junction flares (always ``<= min(a, b)``)."""
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smax(a: np.ndarray | float, b: np.ndarray | float, k: float = 0.45) -> np.ndarray | float:
    """Polynomial smooth-max (always ``>= max(a, b)``)."""
    return -smin(-a, -b, k=k)


def fbm_grid(
    shape: tuple[int, int],
    sigmas: Sequence[float | tuple[float, float]],
    weights: Sequence[float],
    rng: np.random.Generator,
    mode: str = "reflect",
) -> np.ndarray:
    """Continuous multi-octave Gaussian-filtered fBm noise as ``float32``.

    Large sigmas (``>= 18`` cells) are filtered on a downsampled lattice and
    upsampled with cubic splines (``order=3``) to stay fast while avoiding
    bilinear grid striations.
    """
    if len(sigmas) != len(weights):
        raise ValueError("sigmas and weights must have the same length")
    ny, nx = int(shape[0]), int(shape[1])
    acc = np.zeros((ny, nx), dtype=np.float32)
    wsum = 0.0
    for sig, w in zip(sigmas, weights):
        if isinstance(sig, (tuple, list)):
            sy, sx = float(sig[0]), float(sig[1])
        else:
            sy = sx = float(sig)
        if min(sy, sx) >= 18.0:
            ds = max(2, int(min(sy, sx) // 8))
            sh = (max(8, ny // ds + 2), max(8, nx // ds + 2))
            base = rng.standard_normal(sh).astype(np.float32)
            blur = gaussian_filter(base, (sy / ds, sx / ds), mode=mode)
            yy = np.linspace(0.0, sh[0] - 1.0, ny, dtype=np.float32)
            xx = np.linspace(0.0, sh[1] - 1.0, nx, dtype=np.float32)
            gy, gx = np.meshgrid(yy, xx, indexing="ij")
            layer = map_coordinates(blur, (gy, gx), order=3, mode="nearest").astype(np.float32)
        else:
            base = rng.standard_normal((ny, nx)).astype(np.float32)
            layer = gaussian_filter(base, (sy, sx), mode=mode).astype(np.float32)
        layer -= np.float32(layer.mean())
        std = float(layer.std())
        if std > 1e-6:
            layer /= np.float32(std)
        acc += np.float32(w) * layer
        wsum += float(w)
    if wsum <= 1e-6:
        return acc
    return (acc / np.float32(wsum)).astype(np.float32)


def ridged_grid(
    shape: tuple[int, int],
    sigmas: Sequence[float | tuple[float, float]],
    weights: Sequence[float],
    rng: np.random.Generator,
    power: float = 1.7,
) -> np.ndarray:
    """Ridged multifractal noise as ``float32`` for sharp ridges and craggy relief."""
    if len(sigmas) != len(weights):
        raise ValueError("sigmas and weights must have the same length")
    ny, nx = int(shape[0]), int(shape[1])
    acc = np.zeros((ny, nx), dtype=np.float32)
    wsum = 0.0
    prev = np.ones((ny, nx), dtype=np.float32)
    for sig, w in zip(sigmas, weights):
        n = fbm_grid((ny, nx), [sig], [1.0], rng)
        r = np.power(np.clip(1.0 - np.abs(n) * 0.58, 0.0, 1.0), power).astype(np.float32)
        r *= np.float32(0.45) + np.float32(0.55) * prev
        acc += np.float32(w) * r
        prev = r
        wsum += float(w)
    if wsum <= 1e-6:
        return acc
    return (acc / np.float32(wsum)).astype(np.float32)


def sample_bilinear(
    grid: np.ndarray,
    x: np.ndarray | float,
    y: np.ndarray | float,
    x0: float = 0.0,
    y0: float = 0.0,
    spacing: float = 0.10,
) -> np.ndarray:
    """Bilinearly sample a ``(ny, nx)`` grid at local metric coordinates ``(x, y)``."""
    x_arr, y_arr = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
    )
    gx = np.clip((x_arr - x0) / spacing, 0.0, grid.shape[1] - 1.0)
    gy = np.clip((y_arr - y0) / spacing, 0.0, grid.shape[0] - 1.0)
    ix = np.minimum(gx.astype(np.intp), grid.shape[1] - 2)
    iy = np.minimum(gy.astype(np.intp), grid.shape[0] - 2)
    u = gx - ix
    v = gy - iy
    z00 = grid[iy, ix]
    z10 = grid[iy, ix + 1]
    z01 = grid[iy + 1, ix]
    z11 = grid[iy + 1, ix + 1]
    return (
        z00 * (1.0 - u) * (1.0 - v)
        + z10 * u * (1.0 - v)
        + z01 * (1.0 - u) * v
        + z11 * u * v
    )


def sample_barycentric(
    heights: np.ndarray,
    x: np.ndarray | float,
    y: np.ndarray | float,
    spacing: float = 0.10,
) -> np.ndarray:
    """Barycentric elevation matching the triangulated terrain mesh diagonal ``(i+1, j)-(i, j+1)``."""
    x_arr, y_arr = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
    )
    gx = np.clip(x_arr / spacing, 0.0, heights.shape[1] - 1.0)
    gy = np.clip(y_arr / spacing, 0.0, heights.shape[0] - 1.0)
    ix = np.minimum(gx.astype(np.intp), heights.shape[1] - 2)
    iy = np.minimum(gy.astype(np.intp), heights.shape[0] - 2)
    u = gx - ix
    v = gy - iy
    z00 = heights[iy, ix]
    z10 = heights[iy, ix + 1]
    z01 = heights[iy + 1, ix]
    z11 = heights[iy + 1, ix + 1]
    return np.where(
        u + v <= 1.0,
        z00 + u * (z10 - z00) + v * (z01 - z00),
        z11 + (1.0 - u) * (z01 - z11) + (1.0 - v) * (z10 - z11),
    )


def unit_vec(v: np.ndarray) -> np.ndarray:
    """Normalize vector(s) along the last axis safely."""
    arr = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(n, 1e-8)


def triplanar_uv(
    points: np.ndarray,
    faces: np.ndarray,
    scale: float = 1.0,
    offset: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """World-space triplanar face-varying UVs with shape ``(F, 3, 2)`` (``float32``)."""
    pts = np.asarray(points, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    if len(f) == 0:
        return np.empty((0, 3, 2), dtype=np.float32)
    tri = pts[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    dom = np.argmax(np.abs(cross), axis=1)
    uv = np.empty((len(f), 3, 2), dtype=np.float32)
    ox, oy = float(offset[0]), float(offset[1])
    sc = float(scale)
    for axis, (u_idx, v_idx) in enumerate(((1, 2), (0, 2), (0, 1))):
        mask = dom == axis
        if np.any(mask):
            uv[mask, :, 0] = tri[mask, :, u_idx] * sc + ox
            uv[mask, :, 1] = tri[mask, :, v_idx] * sc + oy
    return uv


def terrain_slope_grad(
    heights: np.ndarray,
    spacing: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute central-difference gradients and slope angle in degrees.

    Returns ``(grad_x, grad_y, slope_deg)``, each ``float32`` with shape ``heights.shape``.
    """
    gy, gx = np.gradient(np.asarray(heights, dtype=np.float64), float(spacing))
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    return gx.astype(np.float32), gy.astype(np.float32), slope_deg.astype(np.float32)


def compute_vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals with shape ``(V, 3)`` (``float32``)."""
    pts = np.asarray(points, dtype=np.float64)
    f = np.asarray(faces, dtype=np.intp)
    nrm = np.zeros_like(pts, dtype=np.float64)
    if len(f) > 0:
        v0 = pts[f[:, 0]]
        v1 = pts[f[:, 1]]
        v2 = pts[f[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        np.add.at(nrm, f[:, 0], fn)
        np.add.at(nrm, f[:, 1], fn)
        np.add.at(nrm, f[:, 2], fn)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    return (nrm / np.maximum(ln, 1e-9)).astype(np.float32)
