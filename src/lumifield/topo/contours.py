"""Cartographic 2D hillshade and elevation contour map renderer."""
from __future__ import annotations

import math
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, LightSource
from matplotlib.figure import Figure
import numpy as np
from scipy.ndimage import gaussian_filter


_TOPO_CMAP = LinearSegmentedColormap.from_list(
    "lumifield_atlas_topo",
    ["#DFECE7", "#E9EFE9", "#F4F1E7", "#ECE3D2", "#DFCDB8", "#D0B79F"],
)


def render_contour_map(
    heights_m: np.ndarray,
    out_path: str | Path,
    width_m: float = 96.0,
    height_m: float = 64.0,
    accent: str = "#1E5142",
    title: str | None = None,
    routes_xy: list[np.ndarray] | None = None,
    dpi: int = 160,
) -> Path:
    """Render a hillshaded topographic contour map (and optional routes) to PNG."""
    arr = np.asarray(heights_m, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D elevation array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Elevation array contains non-finite values")

    ny, nx = arr.shape
    smooth_sigma = 1.0 if max(ny, nx) >= 200 else 0.45
    shaded_grid = gaussian_filter(arr, sigma=smooth_sigma, mode="nearest")

    z_min = float(np.min(shaded_grid))
    z_max = float(np.max(shaded_grid))
    z_span = max(z_max - z_min, 1.0)
    norm = (shaded_grid - z_min) / z_span

    ls = LightSource(azdeg=315, altdeg=42)
    rgb = ls.shade(norm, cmap=_TOPO_CMAP, vert_exag=1.8, blend_mode="soft")

    aspect = float(width_m) / max(float(height_m), 1e-6)
    fig_w = 7.2
    fig_h = max(3.6, fig_w / aspect) + (0.45 if title else 0.25)

    fig = Figure(figsize=(fig_w, fig_h), dpi=int(dpi), facecolor="#F8F7F3")
    FigureCanvasAgg(fig)
    top_margin = 0.89 if title else 0.96
    ax = fig.add_axes([0.07, 0.09, 0.89, top_margin - 0.09])

    ax.imshow(
        rgb,
        origin="lower",
        extent=[0.0, float(width_m), 0.0, float(height_m)],
        aspect="equal",
        interpolation="bicubic",
    )

    gx = np.linspace(0.0, float(width_m), nx)
    gy = np.linspace(0.0, float(height_m), ny)

    minor_step = max(0.25, round(z_span / 16.0, 1))
    major_step = minor_step * 4.0
    minor_levels = np.arange(
        math.floor(z_min / minor_step) * minor_step,
        math.ceil(z_max / minor_step) * minor_step + minor_step * 0.5,
        minor_step,
    )
    major_levels = np.arange(
        math.floor(z_min / major_step) * major_step,
        math.ceil(z_max / major_step) * major_step + major_step * 0.5,
        major_step,
    )

    if minor_levels.size > 1:
        ax.contour(
            gx,
            gy,
            shaded_grid,
            levels=minor_levels,
            colors="#161D1A",
            linewidths=0.55,
            alpha=0.28,
        )
    if major_levels.size > 1:
        major_cs = ax.contour(
            gx,
            gy,
            shaded_grid,
            levels=major_levels,
            colors=accent,
            linewidths=1.35,
            alpha=0.84,
        )
        ax.clabel(major_cs, fmt="%g m", fontsize=6.5, inline=True, inline_spacing=3)

    # Subtle cartographic survey crosses
    tick_arm = min(float(width_m), float(height_m)) * 0.015
    for sx in np.linspace(width_m * 0.25, width_m * 0.75, 3):
        for sy in np.linspace(height_m * 0.25, height_m * 0.75, 2):
            ax.plot(
                [sx - tick_arm, sx + tick_arm],
                [sy, sy],
                color="#161D1A",
                lw=0.65,
                alpha=0.25,
            )
            ax.plot(
                [sx, sx],
                [sy - tick_arm, sy + tick_arm],
                color="#161D1A",
                lw=0.65,
                alpha=0.25,
            )

    # Optional route overlays
    if routes_xy:
        for idx, route in enumerate(routes_xy):
            pts = np.asarray(route, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] < 2 or pts.shape[0] < 2:
                continue
            ls_style = "-" if idx == 0 else "--"
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                color="#FFFFFF",
                lw=3.4,
                alpha=0.85,
                solid_capstyle="round",
                zorder=5,
            )
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                color=accent,
                lw=1.9,
                ls=ls_style,
                alpha=0.95,
                solid_capstyle="round",
                zorder=6,
            )

    # Scale bar in lower-left corner
    bar_len = 10.0 if width_m >= 40.0 else max(2.0, round(width_m * 0.15))
    bx0 = width_m * 0.04
    by0 = height_m * 0.06
    ax.plot([bx0, bx0 + bar_len], [by0, by0], color="#161D1A", lw=2.6, zorder=7)
    ax.text(
        bx0 + bar_len * 0.5,
        by0 + height_m * 0.022,
        f"{bar_len:g} m",
        color="#161D1A",
        fontsize=7.5,
        ha="center",
        va="bottom",
        fontweight="semibold",
        zorder=7,
    )

    ax.set_xlim(0.0, float(width_m))
    ax.set_ylim(0.0, float(height_m))
    ax.set_xlabel("X (m)", fontsize=8, color="#2C3531")
    ax.set_ylabel("Y (m)", fontsize=8, color="#2C3531")
    ax.tick_params(labelsize=7.5, colors="#2C3531", length=3)
    for spine in ax.spines.values():
        spine.set_edgecolor("#4D5954")
        spine.set_linewidth(0.8)

    if title:
        ax.set_title(title, fontsize=10, fontweight="semibold", color="#161D1A", pad=8)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=int(dpi))
    return out
