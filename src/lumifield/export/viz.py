"""2D cartographic BEV overview and robot corridor clearance visualizations."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ..schema import SceneData

_ROUTE_COLORS = [
    "#0F6A7B",  # primary teal
    "#D97706",  # warm amber loop
    "#2A7B56",  # alpine spruce fork
    "#9333EA",  # ridge spur purple
    "#C2410C",  # burnt sienna
    "#2563EB",  # cobalt
]

_ACTION_STYLES: dict[str, dict[str, Any]] = {
    "relocated": {"color": "#0284C7", "marker": "^", "size": 58, "label": "Relocated"},
    "downgraded": {"color": "#D97706", "marker": "D", "size": 52, "label": "Downgraded (step-over)"},
    "rejected": {"color": "#7C3AED", "marker": "X", "size": 62, "label": "Rejected"},
    "unresolved": {"color": "#DC2626", "marker": "o", "size": 70, "label": "Unresolved"},
}


def _import_mpl() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LightSource
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch, Polygon as MplPolygon

    return plt, LinearSegmentedColormap, LightSource, Line2D, Circle, Patch, MplPolygon


def _extract_xy(record: dict[str, Any]) -> tuple[float, float] | None:
    for key in ("center_xy", "xy", "pos_xy", "position_xy"):
        val = record.get(key)
        if val is not None and len(val) >= 2:
            return float(val[0]), float(val[1])
    if "cx" in record and "cy" in record:
        return float(record["cx"]), float(record["cy"])
    if "x" in record and "y" in record:
        return float(record["x"]), float(record["y"])
    return None


def _hillshade_rgb(heights: np.ndarray, colors: list[str], vert_exag: float = 1.6) -> np.ndarray:
    _plt, LinearSegmentedColormap, LightSource, *_ = _import_mpl()
    cmap = LinearSegmentedColormap.from_list("lumifield_cmap", colors)
    h = np.asarray(heights, dtype=np.float32)
    zmin = float(np.nanmin(h))
    zmax = float(np.nanmax(h))
    zspan = zmax - zmin
    norm = (h - zmin) / zspan if zspan > 1e-6 else np.full_like(h, 0.5)
    ls = LightSource(azdeg=315, altdeg=42)
    return ls.shade(norm, cmap=cmap, vert_exag=vert_exag, blend_mode="soft")


def _contour_levels(heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zmin = float(np.nanmin(heights))
    zmax = float(np.nanmax(heights))
    zspan = zmax - zmin
    if zspan <= 1e-4:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    minor_step = max(0.25, round(zspan / 18.0, 2))
    major_step = minor_step * 4.0
    minor = np.arange(math.floor(zmin / minor_step) * minor_step, zmax + minor_step, minor_step)
    major = np.arange(math.floor(zmin / major_step) * major_step, zmax + major_step, major_step)
    return minor, major


def _corridor_ribbon_polygon(xy: np.ndarray, half_width_m: float) -> np.ndarray | None:
    """Build a closed metric ribbon polygon offset by +/- half_width_m around a polyline."""
    if len(xy) < 2 or half_width_m <= 0.0:
        return None
    pts = np.asarray(xy, dtype=np.float64)
    tangents = np.zeros_like(pts)
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(norms, 1e-9)
    left_normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    left = pts + left_normals * half_width_m
    right = pts - left_normals * half_width_m
    return np.vstack((left, right[::-1]))


def _draw_rock_footprint(
    ax: Any,
    fp: dict[str, Any],
    facecolor: str,
    edgecolor: str,
    alpha: float = 0.85,
    lw: float = 0.8,
    zorder: int = 5,
) -> None:
    _plt, _lsc, _ls, _l2d, Circle, _Patch, MplPolygon = _import_mpl()
    poly = fp.get("poly") or fp.get("polygon")
    if poly is not None and len(poly) >= 3:
        arr = np.asarray(poly, dtype=np.float64)
        ax.add_patch(
            MplPolygon(arr, closed=True, facecolor=facecolor, edgecolor=edgecolor, lw=lw, alpha=alpha, zorder=zorder)
        )
        return
    xy_pt = _extract_xy(fp)
    if xy_pt is None:
        return
    rad = max(float(fp.get("radius_m", fp.get("radius", fp.get("r", 0.2)))), 0.12)
    ax.add_patch(
        Circle(xy_pt, radius=rad, facecolor=facecolor, edgecolor=edgecolor, lw=lw, alpha=alpha, zorder=zorder)
    )


def render_bev_overview(
    scene: SceneData,
    out_path: str | Path,
    dpi: int = 160,
) -> Path:
    """Render hillshaded cartographic BEV overview with routes, junctions, zones, rocks, and trees."""
    plt, _lsc, _ls, Line2D, Circle, Patch, _MplPolygon = _import_mpl()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    heights = np.asarray(scene.heights_m, dtype=np.float32)
    edge_sdf = np.asarray(scene.edge_sdf_m, dtype=np.float32)
    ny, nx = heights.shape
    xs = np.linspace(0.0, scene.width_m, nx)
    ys = np.linspace(0.0, scene.height_m, ny)

    aspect = scene.width_m / max(scene.height_m, 1e-6)
    fig_w = 10.0
    fig_h = max(4.8, min(9.0, fig_w / max(aspect, 0.5) * 0.92 + 0.8))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)

    rgb = _hillshade_rgb(
        heights,
        ["#DCEBE5", "#E8EFE9", "#F3F0E6", "#EAE0CE", "#DDCAAD", "#CCAFA0"],
        vert_exag=1.6,
    )
    ax.imshow(
        rgb,
        origin="lower",
        extent=[0.0, scene.width_m, 0.0, scene.height_m],
        aspect="equal",
        interpolation="bilinear",
        zorder=1,
    )

    minor_lv, major_lv = _contour_levels(heights)
    if minor_lv.size:
        ax.contour(xs, ys, heights, levels=minor_lv, colors="#283631", linewidths=0.45, alpha=0.25, zorder=2)
    if major_lv.size:
        ax.contour(xs, ys, heights, levels=major_lv, colors="#1B4D3E", linewidths=0.95, alpha=0.52, zorder=2)

    # Shaded trail corridor where edge_sdf_m < 0
    if float(np.nanmin(edge_sdf)) < 0.0:
        min_edge = float(np.nanmin(edge_sdf)) - 1.0
        ax.contourf(xs, ys, edge_sdf, levels=[min_edge, 0.0], colors=["#1F7A8C"], alpha=0.22, zorder=3)
        ax.contour(xs, ys, edge_sdf, levels=[0.0], colors=["#0F4C5C"], linewidths=1.0, alpha=0.65, zorder=3)

    legend_handles: list[Any] = [
        Patch(facecolor="#1F7A8C", edgecolor="#0F4C5C", alpha=0.35, label="Carved trail corridor"),
    ]

    # POI zones
    if scene.world_plan.zones:
        for zspec in scene.world_plan.zones:
            cx, cy = float(zspec.center_xy[0]), float(zspec.center_xy[1])
            ax.add_patch(
                Circle(
                    (cx, cy),
                    radius=float(zspec.radius_m),
                    facecolor="#F59E0B",
                    edgecolor="#B45309",
                    lw=1.3,
                    ls="--",
                    alpha=0.18,
                    zorder=4,
                )
            )
            ax.add_patch(
                Circle(
                    (cx, cy),
                    radius=float(zspec.radius_m),
                    facecolor="none",
                    edgecolor="#B45309",
                    lw=1.2,
                    ls="--",
                    alpha=0.85,
                    zorder=4,
                )
            )
            ax.text(
                cx,
                cy + float(zspec.radius_m) + 0.4,
                zspec.name,
                fontsize=7.5,
                color="#78350F",
                ha="center",
                va="bottom",
                fontweight="semibold",
                zorder=9,
            )
        legend_handles.append(
            Patch(facecolor="#F59E0B", edgecolor="#B45309", ls="--", alpha=0.35, label="POI zone")
        )

    # Rock footprints
    if scene.rock_footprints:
        step_lim = float(scene.world_plan.embodiment.step_over_height_m)
        for fp in scene.rock_footprints:
            h_m = float(fp.get("height_m", fp.get("height", fp.get("h", 0.3))))
            is_step = h_m <= step_lim
            _draw_rock_footprint(
                ax,
                fp,
                facecolor="#D99B43" if is_step else "#6B7280",
                edgecolor="#78350F" if is_step else "#1F2937",
                alpha=0.82,
                lw=0.7,
                zorder=5,
            )
        legend_handles.append(
            Patch(facecolor="#6B7280", edgecolor="#1F2937", alpha=0.82, label="Rock footprints")
        )

    # Tree dots from rigid/tree instance layers
    tree_pts: list[np.ndarray] = []
    for name, layer in scene.instances.items():
        lname = name.lower()
        lcat = layer.category.lower()
        if (layer.collision or "tree" in lname or "snag" in lname or "tree" in lcat) and len(layer.positions) > 0:
            tree_pts.append(np.asarray(layer.positions[:, :2], dtype=np.float64))
    if tree_pts:
        all_trees = np.vstack(tree_pts)
        ax.scatter(
            all_trees[:, 0],
            all_trees[:, 1],
            s=18,
            c="#1B5E3A",
            edgecolors="#0F2E1D",
            linewidths=0.5,
            alpha=0.80,
            zorder=6,
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#1B5E3A",
                markeredgecolor="#0F2E1D",
                markersize=5.5,
                label=f"Trees / trunks ({len(all_trees)})",
            )
        )

    # Multi-branch route centerlines
    for idx, route in enumerate(scene.routes):
        xy = np.asarray(route.xy_m, dtype=np.float64)
        if len(xy) < 2:
            continue
        col = _ROUTE_COLORS[idx % len(_ROUTE_COLORS)]
        lw = 2.4 if route.tier == "primary" else 1.8
        ls = "-" if route.tier == "primary" else "--"
        ax.plot(xy[:, 0], xy[:, 1], color="#FFFFFF", lw=lw + 1.4, alpha=0.65, zorder=7)
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=lw, ls=ls, alpha=0.95, zorder=8)
        legend_handles.append(
            Line2D([0], [0], color=col, lw=lw, ls=ls, label=f"{route.label} ({route.in_bounds_length_m:.1f} m)")
        )

    # Junction markers
    if scene.junctions:
        jxs, jys = [], []
        for idx, junc in enumerate(scene.junctions):
            jxy = _extract_xy(junc)
            if jxy is None:
                continue
            jx, jy = jxy
            jxs.append(jx)
            jys.append(jy)
            label = str(junc.get("id", junc.get("name", f"J{idx + 1}")))
            ax.text(
                jx + 0.6,
                jy + 0.6,
                label,
                fontsize=7.5,
                color="#111827",
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "#374151", "alpha": 0.85, "lw": 0.6},
                zorder=10,
            )
        if jxs:
            ax.scatter(
                jxs,
                jys,
                s=52,
                marker="D",
                c="#FBBF24",
                edgecolors="#111827",
                linewidths=1.1,
                zorder=9,
            )
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="D",
                    color="none",
                    markerfacecolor="#FBBF24",
                    markeredgecolor="#111827",
                    markersize=6.0,
                    label=f"Junctions ({len(jxs)})",
                )
            )

    ax.set_xlim(0.0, scene.width_m)
    ax.set_ylim(0.0, scene.height_m)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(
        f"LumiField BEV Overview — {scene.scene_id} ({scene.world_plan.biome}, "
        f"{scene.width_m:.0f} m × {scene.height_m:.0f} m)",
        fontsize=11,
        fontweight="semibold",
    )
    ax.grid(True, linestyle=":", linewidth=0.5, color="#374151", alpha=0.28)
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=7.8,
        framealpha=0.90,
        edgecolor="#CBD5E1",
    )

    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def render_clearance_overlay(
    scene: SceneData,
    out_path: str | Path,
    dpi: int = 160,
) -> Path:
    """Render top-down contour map with swept robot corridor, rock classification, and clearance events."""
    plt, _lsc, _ls, Line2D, Circle, Patch, MplPolygon = _import_mpl()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    heights = np.asarray(scene.heights_m, dtype=np.float32)
    edge_sdf = np.asarray(scene.edge_sdf_m, dtype=np.float32)
    ny, nx = heights.shape
    xs = np.linspace(0.0, scene.width_m, nx)
    ys = np.linspace(0.0, scene.height_m, ny)
    emb = scene.world_plan.embodiment

    aspect = scene.width_m / max(scene.height_m, 1e-6)
    fig_w = 10.0
    fig_h = max(4.8, min(9.0, fig_w / max(aspect, 0.5) * 0.92 + 0.8))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)

    rgb = _hillshade_rgb(
        heights,
        ["#F2EFE8", "#E9E4D8", "#DDD6C7", "#CFC6B4"],
        vert_exag=1.3,
    )
    ax.imshow(
        rgb,
        origin="lower",
        extent=[0.0, scene.width_m, 0.0, scene.height_m],
        aspect="equal",
        interpolation="bilinear",
        zorder=1,
    )

    minor_lv, major_lv = _contour_levels(heights)
    if minor_lv.size:
        ax.contour(xs, ys, heights, levels=minor_lv, colors="#4B5563", linewidths=0.45, alpha=0.25, zorder=2)
    if major_lv.size:
        ax.contour(xs, ys, heights, levels=major_lv, colors="#374151", linewidths=0.85, alpha=0.48, zorder=2)

    if float(np.nanmin(edge_sdf)) < 0.0:
        min_edge = float(np.nanmin(edge_sdf)) - 1.0
        ax.contourf(xs, ys, edge_sdf, levels=[min_edge, 0.0], colors=["#94A3B8"], alpha=0.16, zorder=3)
        ax.contour(xs, ys, edge_sdf, levels=[0.0], colors=["#64748B"], linewidths=0.8, linestyles=":", alpha=0.6, zorder=3)

    half_fp = 0.5 * float(emb.footprint_width_m)
    outer_hw = half_fp + float(emb.clearance_margin_m)

    for route in scene.routes:
        xy = np.asarray(route.xy_m, dtype=np.float64)
        if len(xy) < 2:
            continue
        outer_poly = _corridor_ribbon_polygon(xy, outer_hw)
        if outer_poly is not None:
            ax.add_patch(
                MplPolygon(
                    outer_poly,
                    closed=True,
                    facecolor="#0EA5E9",
                    edgecolor="#0284C7",
                    lw=0.8,
                    ls="--",
                    alpha=0.12,
                    zorder=4,
                )
            )
        swept_poly = _corridor_ribbon_polygon(xy, half_fp)
        if swept_poly is not None:
            ax.add_patch(
                MplPolygon(
                    swept_poly,
                    closed=True,
                    facecolor="#10B981",
                    edgecolor="#047857",
                    lw=1.1,
                    alpha=0.28,
                    zorder=4,
                )
            )
        ax.plot(xy[:, 0], xy[:, 1], color="#065F46", lw=1.6, ls="--", alpha=0.9, zorder=5)

    # Rock footprints colored by rigid vs step-over
    step_lim = float(emb.step_over_height_m)
    rigid_count = 0
    step_count = 0
    for fp in scene.rock_footprints:
        h_m = float(fp.get("height_m", fp.get("height", fp.get("h", 0.3))))
        is_step = h_m <= step_lim or fp.get("collision") is False
        if is_step:
            step_count += 1
            _draw_rock_footprint(
                ax,
                fp,
                facecolor="#F59E0B",
                edgecolor="#92400E",
                alpha=0.86,
                lw=0.9,
                zorder=6,
            )
        else:
            rigid_count += 1
            _draw_rock_footprint(
                ax,
                fp,
                facecolor="#475569",
                edgecolor="#0F172A",
                alpha=0.90,
                lw=1.0,
                zorder=6,
            )

    legend_handles: list[Any] = [
        Patch(
            facecolor="#10B981",
            edgecolor="#047857",
            alpha=0.35,
            label=f"Swept footprint (±{half_fp:.2f} m)",
        ),
        Patch(
            facecolor="#0EA5E9",
            edgecolor="#0284C7",
            ls="--",
            alpha=0.20,
            label=f"Margin envelope (±{outer_hw:.2f} m)",
        ),
        Patch(
            facecolor="#475569",
            edgecolor="#0F172A",
            alpha=0.90,
            label=f"Rigid rock > {step_lim:.2f} m ({rigid_count})",
        ),
        Patch(
            facecolor="#F59E0B",
            edgecolor="#92400E",
            alpha=0.86,
            label=f"Step-over rock <= {step_lim:.2f} m ({step_count})",
        ),
    ]

    # Highlight clearance_events markers
    events_by_action: dict[str, list[tuple[float, float, float]]] = {}
    for ev in scene.clearance_events:
        if len(ev.center_xy) < 2:
            continue
        act = str(ev.action).lower()
        events_by_action.setdefault(act, []).append(
            (float(ev.center_xy[0]), float(ev.center_xy[1]), float(ev.obstacle_radius_m))
        )

    for act, pts in events_by_action.items():
        style = _ACTION_STYLES.get(
            act,
            {"color": "#334155", "marker": "s", "size": 52, "label": act.capitalize()},
        )
        ex = [p[0] for p in pts]
        ey = [p[1] for p in pts]
        if act == "unresolved":
            for px, py, rad in pts:
                ax.add_patch(
                    Circle(
                        (px, py),
                        radius=max(rad + 0.35, 0.55),
                        facecolor="#DC2626",
                        edgecolor="#991B1B",
                        lw=1.4,
                        ls="--",
                        alpha=0.22,
                        zorder=7,
                    )
                )
        ax.scatter(
            ex,
            ey,
            s=style["size"],
            marker=style["marker"],
            c=style["color"],
            edgecolors="#FFFFFF",
            linewidths=0.9,
            zorder=9,
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker=style["marker"],
                color="none",
                markerfacecolor=style["color"],
                markeredgecolor="#FFFFFF",
                markersize=7.0,
                label=f"{style['label']} ({len(pts)})",
            )
        )

    ax.set_xlim(0.0, scene.width_m)
    ax.set_ylim(0.0, scene.height_m)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(
        f"Corridor Clearance Overlay — {scene.scene_id} "
        f"(footprint={emb.footprint_width_m:.2f} m, step-over={emb.step_over_height_m:.2f} m, "
        f"events={len(scene.clearance_events)})",
        fontsize=10.5,
        fontweight="semibold",
    )
    ax.grid(True, linestyle=":", linewidth=0.5, color="#374151", alpha=0.28)
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=7.8,
        framealpha=0.92,
        edgecolor="#CBD5E1",
    )

    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out
