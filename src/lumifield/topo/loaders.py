"""DEM loaders (NPZ, PNG, optional GeoTIFF) and procedural fallback source."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from ..schema import DemPatch


def compute_dem_stats(heights_m: np.ndarray, spacing_m: float) -> dict[str, float]:
    """Compute elevation relief and terrain slope percentile metrics."""
    arr = np.asarray(heights_m, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D DEM grid with shape >= (2, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("DEM grid contains non-finite values")
    if spacing_m <= 0.0:
        raise ValueError(f"spacing_m must be positive, got {spacing_m}")

    grad_y, grad_x = np.gradient(arr, float(spacing_m))
    slope_deg = np.degrees(np.arctan(np.hypot(grad_x, grad_y)))
    z_min = float(np.min(arr))
    z_max = float(np.max(arr))
    return {
        "z_min_m": round(z_min, 4),
        "z_max_m": round(z_max, 4),
        "relief_m": round(z_max - z_min, 4),
        "slope_p50_deg": round(float(np.percentile(slope_deg, 50)), 4),
        "slope_p90_deg": round(float(np.percentile(slope_deg, 90)), 4),
        "slope_max_deg": round(float(np.max(slope_deg)), 4),
    }


def _normalize_heights(arr: np.ndarray, normalize_z: bool) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim != 2 or out.shape[0] < 2 or out.shape[1] < 2:
        raise ValueError(f"Expected 2D DEM grid with shape >= (2, 2), got {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError("DEM grid contains NaN or infinite values")
    if normalize_z:
        out = (out - np.float32(np.min(out))).astype(np.float32)
        out = np.maximum(out, np.float32(0.0)).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)


def load_dem_npz(
    path: str | Path,
    dem_id: str | None = None,
    normalize_z: bool = True,
) -> DemPatch:
    """Load a metric DEM from an ``.npz`` archive with ``allow_pickle=False``.

    Supports both LumiField's ``heights_m`` layout and external elevation plan
    ``elevation_m`` / ``x_m`` / ``y_m`` archives. Any extraneous keys are
    intentionally discarded so only local metric grid data is retained.
    """
    src_path = Path(path)
    with np.load(src_path, allow_pickle=False) as archive:
        keys = set(archive.files)
        if "heights_m" in keys:
            raw_heights = archive["heights_m"]
        elif "elevation_m" in keys:
            raw_heights = archive["elevation_m"]
        elif "heights" in keys:
            raw_heights = archive["heights"]
        else:
            raise KeyError(
                f"NPZ archive {src_path} must contain 'heights_m' or 'elevation_m' "
                f"(found keys: {sorted(keys)})"
            )

        heights_m = _normalize_heights(raw_heights, normalize_z=normalize_z)
        ny, nx = heights_m.shape

        spacing_m: float | None = None
        width_m: float | None = None
        height_m: float | None = None

        if "spacing_m" in keys:
            spacing_m = float(np.asarray(archive["spacing_m"]).item())
        if "width_m" in keys:
            width_m = float(np.asarray(archive["width_m"]).item())
        if "height_m" in keys:
            height_m = float(np.asarray(archive["height_m"]).item())

        if (spacing_m is None or width_m is None or height_m is None) and {
            "x_m",
            "y_m",
        }.issubset(keys):
            x_arr = np.asarray(archive["x_m"], dtype=np.float64).ravel()
            y_arr = np.asarray(archive["y_m"], dtype=np.float64).ravel()
            if x_arr.size >= 2 and y_arr.size >= 2:
                dx = float(np.median(np.abs(np.diff(x_arr))))
                dy = float(np.median(np.abs(np.diff(y_arr))))
                if spacing_m is None and dx > 0.0 and dy > 0.0:
                    spacing_m = 0.5 * (dx + dy)
                if width_m is None:
                    width_m = float(abs(x_arr[-1] - x_arr[0]))
                if height_m is None:
                    height_m = float(abs(y_arr[-1] - y_arr[0]))

    if spacing_m is None:
        if width_m is not None and height_m is not None:
            spacing_m = 0.5 * (width_m / (nx - 1) + height_m / (ny - 1))
        else:
            spacing_m = 1.0
    if width_m is None:
        width_m = float((nx - 1) * spacing_m)
    if height_m is None:
        height_m = float((ny - 1) * spacing_m)

    stats = compute_dem_stats(heights_m, spacing_m)
    return DemPatch(
        dem_id=dem_id or src_path.stem,
        heights_m=heights_m,
        spacing_m=float(spacing_m),
        width_m=float(width_m),
        height_m=float(height_m),
        stats=stats,
        metadata={"source_format": "npz"},
    )


def load_dem_png(
    path: str | Path,
    width_m: float = 96.0,
    height_m: float = 64.0,
    z_min_m: float = 0.0,
    z_max_m: float = 20.0,
    dem_id: str | None = None,
    flip_y: bool = False,
) -> DemPatch:
    """Load an 8-bit or 16-bit grayscale heightmap PNG into a metric ``DemPatch``."""
    src_path = Path(path)
    with Image.open(src_path) as im:
        mode = im.mode
        if mode in {"I;16", "I;16B", "I;16L", "I;16N", "I"}:
            raw = np.asarray(im, dtype=np.float64)
            norm = np.clip(raw / 65535.0, 0.0, 1.0)
            bit_depth = 16
        elif mode == "F":
            raw = np.asarray(im, dtype=np.float64)
            lo, hi = float(np.min(raw)), float(np.max(raw))
            norm = (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)
            bit_depth = 32
        else:
            gray = im.convert("L")
            raw = np.asarray(gray, dtype=np.float64)
            norm = raw / 255.0
            bit_depth = 8

    if flip_y:
        norm = np.flipud(norm)

    heights_m = (float(z_min_m) + norm * (float(z_max_m) - float(z_min_m))).astype(
        np.float32
    )
    heights_m = np.ascontiguousarray(heights_m, dtype=np.float32)
    ny, nx = heights_m.shape
    spacing_m = 0.5 * (float(width_m) / (nx - 1) + float(height_m) / (ny - 1))
    stats = compute_dem_stats(heights_m, spacing_m)
    return DemPatch(
        dem_id=dem_id or src_path.stem,
        heights_m=heights_m,
        spacing_m=float(spacing_m),
        width_m=float(width_m),
        height_m=float(height_m),
        stats=stats,
        metadata={"source_format": "png", "bit_depth": bit_depth},
    )


def load_dem_geotiff(
    path: str | Path,
    dem_id: str | None = None,
    width_m: float | None = None,
    height_m: float | None = None,
    normalize_z: bool = True,
) -> DemPatch:
    """Load band 1 of a GeoTIFF DEM via optional ``rasterio``, stripping all spatial headers."""
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "Install lumifield[geotiff] (rasterio) to load GeoTIFF DEMs."
        ) from exc

    src_path = Path(path)
    with rasterio.open(src_path) as dataset:
        band = dataset.read(1, masked=True)
        arr = np.ma.filled(band, np.nan).astype(np.float32)
        pixel_res = dataset.res

    # Convert raster top-down rows to south-up local metric convention (row 0 = south).
    arr = np.flipud(arr).copy()
    heights_m = _normalize_heights(arr, normalize_z=normalize_z)
    ny, nx = heights_m.shape

    res_x = abs(float(pixel_res[0])) if pixel_res and pixel_res[0] else 1.0
    res_y = abs(float(pixel_res[1])) if pixel_res and pixel_res[1] else res_x

    resolved_width = float(width_m) if width_m is not None else float((nx - 1) * res_x)
    resolved_height = (
        float(height_m) if height_m is not None else float((ny - 1) * res_y)
    )
    spacing_m = 0.5 * (resolved_width / (nx - 1) + resolved_height / (ny - 1))
    stats = compute_dem_stats(heights_m, spacing_m)

    return DemPatch(
        dem_id=dem_id or src_path.stem,
        heights_m=heights_m,
        spacing_m=float(spacing_m),
        width_m=resolved_width,
        height_m=resolved_height,
        stats=stats,
        metadata={"source_format": "geotiff"},
    )


def load_dem(path: str | Path, **kwargs: Any) -> DemPatch:
    """Dispatch DEM loading by file extension (``.npz``, ``.png``, ``.tif``/``.tiff``)."""
    src_path = Path(path)
    suffix = src_path.suffix.lower()
    if suffix == ".npz":
        return load_dem_npz(src_path, **kwargs)
    if suffix == ".png":
        return load_dem_png(src_path, **kwargs)
    if suffix in {".tif", ".tiff"}:
        return load_dem_geotiff(src_path, **kwargs)
    raise ValueError(
        f"Unsupported DEM file format {suffix!r} for {src_path}; "
        "expected .npz, .png, .tif, or .tiff."
    )


class ProceduralDemSource:
    """Deterministic analytical alpine valley + multi-scale fBm fallback synthesizer."""

    SOURCE_LICENSE = "Procedural (MIT/Apache fallback)"

    @staticmethod
    def generate(
        width_m: float = 96.0,
        height_m: float = 64.0,
        spacing_m: float = 0.5,
        seed: int = 20261208,
        dem_id: str = "procedural_alpine",
    ) -> DemPatch:
        """Synthesize a smooth analytical alpine ridge/valley DEM with deterministic fBm."""
        if width_m <= 0.0 or height_m <= 0.0 or spacing_m <= 0.0:
            raise ValueError("width_m, height_m, and spacing_m must be positive")

        nx = int(round(width_m / spacing_m)) + 1
        ny = int(round(height_m / spacing_m)) + 1
        x = np.linspace(0.0, width_m, nx, dtype=np.float64)
        y = np.linspace(0.0, height_m, ny, dtype=np.float64)
        xx, yy = np.meshgrid(x, y)

        u = xx / width_m
        v = yy / height_m

        # Macro alpine valley with gentle cross-ridge undulation
        ridge_trend = 9.5 * (0.65 * u + 0.35 * v)
        valley_center = 0.48 + 0.14 * np.sin(2.0 * np.pi * u * 1.15 - 0.4)
        valley_trough = 3.2 * np.exp(-((v - valley_center) / 0.22) ** 2)
        saddle_wave = 1.6 * np.sin(np.pi * u * 1.5) * np.cos(np.pi * v * 1.2)
        macro = ridge_trend - valley_trough + saddle_wave

        # Multi-scale Gaussian-filtered fBm undulation
        rng = np.random.default_rng(int(seed))
        fbm = np.zeros((ny, nx), dtype=np.float64)
        for wavelength_m, amp_m in ((18.0, 1.35), (8.0, 0.55), (3.5, 0.20)):
            sigma_px = max(0.75, (wavelength_m / spacing_m) / 2.5)
            raw = rng.standard_normal((ny, nx))
            layer = gaussian_filter(raw, sigma=sigma_px, mode="reflect")
            std = float(np.std(layer))
            if std > 1e-8:
                fbm += (layer / std) * amp_m

        heights_m = _normalize_heights(macro + fbm, normalize_z=True)
        stats = compute_dem_stats(heights_m, spacing_m)
        return DemPatch(
            dem_id=dem_id,
            heights_m=heights_m,
            spacing_m=float(spacing_m),
            width_m=float(width_m),
            height_m=float(height_m),
            biome_tags=("alpine", "mountain", "ridge", "procedural"),
            stats=stats,
            source_license=ProceduralDemSource.SOURCE_LICENSE,
            metadata={"source_format": "procedural", "seed": int(seed)},
        )
