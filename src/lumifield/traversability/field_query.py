"""Runtime FieldIR query API for downstream robotics planners and simulators."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..core.math_utils import sample_bilinear, terrain_slope_grad
from ..export.field_ir import load_scene_npz
from ..schema import WorldPlan
from .astar import AStarResult, plan_path_astar_25d
from .cost_field import TraversabilityField, compute_cost_field_from_heights


class FieldIR:
    """Loaded, queryable runtime interface over an exported FieldIR directory.

    Provides O(1) bilinear terrain/normal/wear/SDF/cost queries and on-demand 2.5D A*
    pathfinding so downstream robot simulators and planners can consume exported worlds
    directly without re-running generation.
    """

    def __init__(
        self,
        *,
        out_dir: Path,
        world_plan: WorldPlan,
        arrays: dict[str, np.ndarray],
        routes_meta: dict[str, Any],
        report: dict[str, Any],
    ) -> None:
        self.out_dir = out_dir
        self.world_plan = world_plan
        self.arrays = arrays
        self.routes_meta = routes_meta
        self.report = report

        self.heights_m = np.asarray(arrays["heights_m"], dtype=np.float32)
        self.base_heights_m = np.asarray(arrays["base_heights_m"], dtype=np.float32)
        self.edge_sdf_m = np.asarray(arrays["edge_sdf_m"], dtype=np.float32)
        self.wear_field = np.asarray(arrays["wear_field"], dtype=np.float32)
        self.slope_deg = np.asarray(arrays["slope_deg"], dtype=np.float32)

        self.spacing_m = float(routes_meta.get("spacing_m", world_plan.spacing_m))
        ny, nx = self.heights_m.shape
        self.width_m = float(routes_meta.get("width_m", (nx - 1) * self.spacing_m))
        self.height_m = float(routes_meta.get("height_m", (ny - 1) * self.spacing_m))

        self._grad_x, self._grad_y, _ = terrain_slope_grad(self.heights_m, spacing=self.spacing_m)
        self._cost_field_cache: dict[float, TraversabilityField] = {}

    @classmethod
    def load(cls, out_dir: str | Path) -> "FieldIR":
        """Load an exported FieldIR scene directory cleanly (allow_pickle=False)."""
        root = Path(out_dir)
        world_plan = WorldPlan.load(root / "world_plan.json")
        arrays = load_scene_npz(root / "scene.npz")
        routes_meta = json.loads((root / "routes.json").read_text(encoding="utf-8"))
        report_path = root / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        return cls(
            out_dir=root,
            world_plan=world_plan,
            arrays=arrays,
            routes_meta=routes_meta,
            report=report,
        )

    def in_bounds(self, x: float, y: float) -> bool:
        return 0.0 <= float(x) <= self.width_m and 0.0 <= float(y) <= self.height_m

    def height_at(self, x: float, y: float) -> float:
        """Bilinearly interpolated metric elevation Z (meters) at (x, y)."""
        return float(sample_bilinear(self.heights_m, float(x), float(y), spacing=self.spacing_m))

    def base_height_at(self, x: float, y: float) -> float:
        """Bilinearly interpolated uncarved base DEM elevation Z (meters) at (x, y)."""
        return float(sample_bilinear(self.base_heights_m, float(x), float(y), spacing=self.spacing_m))

    def normal_at(self, x: float, y: float) -> tuple[float, float, float]:
        """Unit surface normal ``(nx, ny, nz)`` with positive Z-up at ``(x, y)``."""
        gx = float(sample_bilinear(self._grad_x, float(x), float(y), spacing=self.spacing_m))
        gy = float(sample_bilinear(self._grad_y, float(x), float(y), spacing=self.spacing_m))
        inv = 1.0 / math.sqrt(gx * gx + gy * gy + 1.0)
        return (-gx * inv, -gy * inv, inv)

    def slope_at(self, x: float, y: float) -> float:
        """Terrain slope angle in degrees at ``(x, y)``."""
        return float(sample_bilinear(self.slope_deg, float(x), float(y), spacing=self.spacing_m))

    def wear_at(self, x: float, y: float) -> float:
        """Trail wear factor in [0, 1] at ``(x, y)``."""
        return float(sample_bilinear(self.wear_field, float(x), float(y), spacing=self.spacing_m))

    def edge_sdf_at(self, x: float, y: float) -> float:
        """Signed distance (m) to nearest trail edge (< 0 on trail tread, > 0 off-trail)."""
        return float(sample_bilinear(self.edge_sdf_m, float(x), float(y), spacing=self.spacing_m))

    def traversability_field(self, plan_spacing_m: float = 0.50) -> TraversabilityField:
        """Lazily build and cache the 2.5D kinodynamic traversability cost field."""
        key = round(float(plan_spacing_m), 4)
        if key not in self._cost_field_cache:
            tree_pos = self.arrays.get("inst_trees_pos")
            self._cost_field_cache[key] = compute_cost_field_from_heights(
                self.heights_m,
                spacing_m=self.spacing_m,
                envelope=self.world_plan.embodiment,
                plan_spacing_m=key,
                wear_field=self.wear_field,
                rock_footprints=self.routes_meta.get("rock_footprints", []),
                tree_positions=tree_pos,
                biome=self.world_plan.biome,
                prefer_trails=True,
            )
        return self._cost_field_cache[key]

    def cost_at(self, x: float, y: float, *, plan_spacing_m: float = 0.50) -> float:
        """Return kinodynamic traversal cost at ``(x, y)`` (``inf`` if lethal/out-of-bounds)."""
        if not self.in_bounds(x, y):
            return float("inf")
        tf = self.traversability_field(plan_spacing_m=plan_spacing_m)
        ix = int(np.clip(round(float(x) / tf.spacing_m), 0, tf.cost.shape[1] - 1))
        iy = int(np.clip(round(float(y) / tf.spacing_m), 0, tf.cost.shape[0] - 1))
        return float(tf.cost[iy, ix])

    def friction_at(self, x: float, y: float, *, plan_spacing_m: float = 0.50) -> float:
        """Return spatially varying static friction coefficient proxy mu(x, y)."""
        tf = self.traversability_field(plan_spacing_m=plan_spacing_m)
        return float(sample_bilinear(tf.friction_mu, float(x), float(y), spacing=tf.spacing_m))

    def is_traversable(self, x: float, y: float, *, plan_spacing_m: float = 0.50) -> bool:
        """Return True iff ``(x, y)`` is in-bounds and non-lethal under RobotEnvelope."""
        return math.isfinite(self.cost_at(x, y, plan_spacing_m=plan_spacing_m))

    def nearest_route(self, x: float, y: float) -> dict[str, Any] | None:
        """Return closest route name, station ``s_m``, and distance (m) to ``(x, y)``."""
        best: dict[str, Any] | None = None
        best_dist = float("inf")
        px, py = float(x), float(y)
        for rt in self.routes_meta.get("routes", []):
            xy = np.asarray(rt.get("xy_m", []), dtype=np.float64)
            s = np.asarray(rt.get("s_m", []), dtype=np.float64)
            if len(xy) == 0:
                continue
            dists = np.hypot(xy[:, 0] - px, xy[:, 1] - py)
            idx = int(np.argmin(dists))
            d = float(dists[idx])
            if d < best_dist:
                best_dist = d
                best = {
                    "route_name": rt["name"],
                    "distance_m": round(d, 4),
                    "s_m": round(float(s[idx]), 3) if len(s) > idx else 0.0,
                    "nearest_xy": [round(float(xy[idx, 0]), 3), round(float(xy[idx, 1]), 3)],
                }
        return best

    def query_point(self, x: float, y: float) -> dict[str, Any]:
        """Return a unified diagnostic snapshot of all terrain & cost fields at ``(x, y)``."""
        n = self.normal_at(x, y)
        cost = self.cost_at(x, y)
        return {
            "xy": [round(float(x), 3), round(float(y), 3)],
            "in_bounds": self.in_bounds(x, y),
            "height_m": round(self.height_at(x, y), 4),
            "base_height_m": round(self.base_height_at(x, y), 4),
            "normal": [round(n[0], 4), round(n[1], 4), round(n[2], 4)],
            "slope_deg": round(self.slope_at(x, y), 3),
            "edge_sdf_m": round(self.edge_sdf_at(x, y), 4),
            "wear": round(self.wear_at(x, y), 4),
            "friction_mu": round(self.friction_at(x, y), 4),
            "traversability_cost": round(cost, 4) if math.isfinite(cost) else None,
            "is_traversable": math.isfinite(cost),
            "nearest_route": self.nearest_route(x, y),
        }

    def plan_path(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        *,
        plan_spacing_m: float = 0.50,
    ) -> AStarResult:
        """Run 2.5D kinodynamic A* directly on this loaded scene."""
        return plan_path_astar_25d(
            self.traversability_field(plan_spacing_m=plan_spacing_m),
            start_xy,
            goal_xy,
        )
