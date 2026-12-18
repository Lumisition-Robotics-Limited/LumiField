"""2.5D kinodynamic traversability cost field and spatially varying friction proxy."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from ..core.math_utils import terrain_slope_grad
from ..schema import DemPatch, RobotEnvelope, SceneData


@dataclass
class TraversabilityField:
    """2.5D traversability cost, lethal mask, friction proxy, and height grid."""

    heights_m: np.ndarray
    slope_deg: np.ndarray
    grad_x: np.ndarray
    grad_y: np.ndarray
    cost: np.ndarray
    lethal_mask: np.ndarray
    friction_mu: np.ndarray
    spacing_m: float
    width_m: float
    height_m: float
    envelope: RobotEnvelope
    stats: dict[str, Any]


def _resample_to_planning_grid(
    arr: np.ndarray,
    src_spacing: float,
    target_spacing: float,
) -> np.ndarray:
    if abs(src_spacing - target_spacing) <= 1e-6:
        return arr.astype(np.float32, copy=True)
    ny, nx = arr.shape
    width_m = (nx - 1) * src_spacing
    height_m = (ny - 1) * src_spacing
    out_nx = max(4, int(round(width_m / target_spacing)) + 1)
    out_ny = max(4, int(round(height_m / target_spacing)) + 1)
    zy = out_ny / float(ny)
    zx = out_nx / float(nx)
    return zoom(arr.astype(np.float32), (zy, zx), order=1).astype(np.float32)


def _rasterize_circles(
    shape: tuple[int, int],
    spacing: float,
    circles: list[tuple[float, float, float]],
) -> np.ndarray:
    """Rasterize (cx, cy, radius_m) circles onto a boolean grid mask."""
    ny, nx = shape
    mask = np.zeros((ny, nx), dtype=bool)
    for cx, cy, rad in circles:
        if rad <= 0.0:
            continue
        ix0 = max(0, int(np.floor((cx - rad) / spacing)))
        ix1 = min(nx - 1, int(np.ceil((cx + rad) / spacing)))
        iy0 = max(0, int(np.floor((cy - rad) / spacing)))
        iy1 = min(ny - 1, int(np.ceil((cy + rad) / spacing)))
        if ix0 > ix1 or iy0 > iy1:
            continue
        xs = np.arange(ix0, ix1 + 1, dtype=np.float64) * spacing
        ys = np.arange(iy0, iy1 + 1, dtype=np.float64) * spacing
        gx, gy = np.meshgrid(xs, ys)
        sub = (gx - cx) ** 2 + (gy - cy) ** 2 <= rad * rad
        mask[iy0 : iy1 + 1, ix0 : ix1 + 1] |= sub
    return mask


def compute_cost_field_from_heights(
    heights_m: np.ndarray,
    *,
    spacing_m: float,
    envelope: RobotEnvelope,
    plan_spacing_m: float = 0.50,
    wear_field: np.ndarray | None = None,
    rock_footprints: list[dict[str, Any]] | None = None,
    tree_positions: np.ndarray | None = None,
    extra_blockages: list[tuple[float, float, float]] | None = None,
    biome: str = "alpine",
    prefer_trails: bool = True,
) -> TraversabilityField:
    """Compute a 2.5D kinodynamic traversability cost field at planning resolution.

    Cost semantics:
      - ``1.0``: flat compacted trail surface (ideal nominal traversal cost per meter).
      - ``1.0 .. 12.0``: escalating penalty for grade, roughness, step-over cobbles,
        and off-trail ground.
      - ``np.inf`` (and ``lethal_mask=True``): impassable cells exceeding severe slope
        limits or occupied by rigid non-step-over obstacles inflated by robot half-width.
    """
    h_plan = _resample_to_planning_grid(heights_m, float(spacing_m), float(plan_spacing_m))
    ny, nx = h_plan.shape
    eff_spacing = float(plan_spacing_m)
    width_m = (nx - 1) * eff_spacing
    height_m = (ny - 1) * eff_spacing

    gx, gy, slope_deg = terrain_slope_grad(h_plan, spacing=eff_spacing)

    # Local terrain roughness: high-pass deviation from 1.5 m Gaussian surface
    smooth_h = gaussian_filter(h_plan.astype(np.float64), sigma=max(0.8, 1.5 / eff_spacing))
    roughness_m = np.abs(h_plan.astype(np.float64) - smooth_h).astype(np.float32)

    # Slope ratio relative to robot longitudinal grade limit
    max_grade = max(5.0, float(envelope.max_grade_deg))
    slope_ratio = slope_deg / max_grade

    # Base traversal cost: smooth quadratic ramp with slope + roughness
    cost = 1.0 + 2.8 * np.square(np.clip(slope_ratio, 0.0, 2.0)) + 4.5 * np.clip(roughness_m / 0.25, 0.0, 3.0)

    # Off-trail preference when a carved trail wear field is provided
    wear_plan: np.ndarray | None = None
    if wear_field is not None:
        wear_plan = np.clip(
            _resample_to_planning_grid(wear_field, float(spacing_m), eff_spacing),
            0.0,
            1.0,
        )
        if prefer_trails:
            # Carved trail gets 0.65x nominal cost; off-trail gets +0.65 surcharge
            cost = cost * (1.35 - 0.55 * wear_plan)

    # Severe slope lethal wall (allow slight headroom above max_grade_deg for edge-level directional check)
    slope_lethal = slope_deg > (max_grade * 1.28)

    # Inflate rigid non-step-over obstacles by robot half-width
    robot_half = 0.5 * float(envelope.footprint_width_m)
    step_over = float(envelope.step_over_height_m)

    rigid_circles: list[tuple[float, float, float]] = []
    cobble_circles: list[tuple[float, float, float]] = []
    if rock_footprints:
        for fp in rock_footprints:
            if fp.get("collision") is False:
                continue
            if "cx" in fp and "cy" in fp:
                cx, cy = float(fp["cx"]), float(fp["cy"])
            elif "center_xy" in fp:
                cx, cy = float(fp["center_xy"][0]), float(fp["center_xy"][1])
            else:
                continue
            rad = float(fp.get("radius_m", fp.get("radius", 0.2)))
            h_obs = float(fp.get("height_m", fp.get("height", 0.0)))
            if h_obs > step_over:
                rigid_circles.append((cx, cy, rad + robot_half))
            elif h_obs > 0.04:
                cobble_circles.append((cx, cy, rad + 0.15))

    if tree_positions is not None and len(tree_positions) > 0:
        pts = np.asarray(tree_positions, dtype=np.float64)
        for pt in pts:
            rigid_circles.append((float(pt[0]), float(pt[1]), 0.22 + robot_half))

    if extra_blockages:
        for cx, cy, rad in extra_blockages:
            rigid_circles.append((float(cx), float(cy), float(rad) + robot_half))

    obs_lethal = _rasterize_circles((ny, nx), eff_spacing, rigid_circles)
    cobble_mask = _rasterize_circles((ny, nx), eff_spacing, cobble_circles)
    cost = np.where(cobble_mask, cost + 1.4, cost)

    lethal_mask = slope_lethal | obs_lethal
    cost_out = np.where(lethal_mask, np.inf, cost).astype(np.float32)

    # Spatially varying static friction proxy mu(x, y) in [0.18, 0.80]
    biome_base_mu = {
        "alpine": 0.64,
        "woodland": 0.68,
        "glacial": 0.42,
        "river": 0.46,
        "wetland": 0.36,
        "scree": 0.52,
    }.get(biome.lower(), 0.62)
    mu = np.full((ny, nx), biome_base_mu, dtype=np.float32)
    if wear_plan is not None:
        mu += 0.10 * wear_plan
    # Steeper slopes and rougher talus reduce effective traction
    mu -= 0.16 * np.clip(slope_deg / 40.0, 0.0, 1.0)
    mu -= 0.10 * np.clip(roughness_m / 0.30, 0.0, 1.0)
    mu = np.clip(mu, 0.18, 0.80).astype(np.float32)

    finite_costs = cost_out[np.isfinite(cost_out)]
    traversable_ratio = float(np.mean(~lethal_mask))
    stats = {
        "grid_shape": [ny, nx],
        "plan_spacing_m": eff_spacing,
        "traversable_ratio": round(traversable_ratio, 4),
        "slope_lethal_ratio": round(float(np.mean(slope_lethal)), 4),
        "obstacle_lethal_ratio": round(float(np.mean(obs_lethal)), 4),
        "cost_p50": round(float(np.percentile(finite_costs, 50)), 3) if finite_costs.size else None,
        "cost_p90": round(float(np.percentile(finite_costs, 90)), 3) if finite_costs.size else None,
        "friction_mu_min": round(float(mu.min()), 3),
        "friction_mu_max": round(float(mu.max()), 3),
        "friction_mu_mean": round(float(mu.mean()), 3),
    }

    return TraversabilityField(
        heights_m=h_plan,
        slope_deg=slope_deg.astype(np.float32),
        grad_x=gx.astype(np.float32),
        grad_y=gy.astype(np.float32),
        cost=cost_out,
        lethal_mask=lethal_mask,
        friction_mu=mu,
        spacing_m=eff_spacing,
        width_m=width_m,
        height_m=height_m,
        envelope=envelope,
        stats=stats,
    )


def compute_cost_field_for_patch(
    patch: DemPatch,
    envelope: RobotEnvelope,
    *,
    plan_spacing_m: float = 0.50,
    biome: str = "alpine",
) -> TraversabilityField:
    """Compute a pre-carving 2.5D kinodynamic cost field directly from a DemPatch."""
    return compute_cost_field_from_heights(
        patch.heights_m,
        spacing_m=patch.spacing_m,
        envelope=envelope,
        plan_spacing_m=plan_spacing_m,
        biome=biome,
        prefer_trails=False,
    )


def compute_cost_field_for_scene(
    scene: SceneData,
    *,
    plan_spacing_m: float = 0.50,
    prefer_trails: bool = True,
    extra_blockages: list[tuple[float, float, float]] | None = None,
) -> TraversabilityField:
    """Compute a post-carving 2.5D traversability cost field from a built SceneData."""
    trees = scene.instances.get("trees")
    tree_pos = trees.positions if (trees is not None and trees.collision) else None
    return compute_cost_field_from_heights(
        scene.heights_m,
        spacing_m=scene.spacing_m,
        envelope=scene.world_plan.embodiment,
        plan_spacing_m=plan_spacing_m,
        wear_field=scene.wear_field,
        rock_footprints=scene.rock_footprints,
        tree_positions=tree_pos,
        extra_blockages=extra_blockages,
        biome=scene.world_plan.biome,
        prefer_trails=prefer_trails,
    )


def render_cost_field_map(
    field: TraversabilityField,
    out_path: str | Path,
    *,
    paths_xy: list[tuple[str, np.ndarray]] | None = None,
    title: str = "2.5D Kinodynamic Traversability Cost Field",
) -> Path:
    """Render a diagnostic PNG of the 2.5D traversability cost field and A* paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.6, 6.4), dpi=130)
    extent = [0.0, field.width_m, 0.0, field.height_m]

    vis_cost = np.where(np.isfinite(field.cost), np.clip(field.cost, 0.5, 10.0), np.nan)
    cmap = plt.cm.viridis_r.copy()
    cmap.set_bad(color="#B91C1C")  # Lethal cells rendered crimson

    im = ax.imshow(vis_cost, origin="lower", extent=extent, cmap=cmap, vmin=0.6, vmax=8.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Kinodynamic traversal cost (crimson = lethal)")

    if paths_xy:
        palette = ["#FFFFFF", "#38BDF8", "#FACC15", "#F472B6", "#A3E635"]
        for idx, (label, xy) in enumerate(paths_xy):
            arr = np.asarray(xy, dtype=np.float64)
            if len(arr) >= 2:
                ax.plot(
                    arr[:, 0],
                    arr[:, 1],
                    color=palette[idx % len(palette)],
                    linewidth=2.0,
                    label=label,
                )
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
