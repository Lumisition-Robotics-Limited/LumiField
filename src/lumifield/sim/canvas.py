"""Interactive square-block world canvas & surgical region/prop editing for Sim-in-the-Loop Agents.

Maintains an event-sourced ``WorldCanvas`` (default 64 m x 64 m square metric block) backed
by LumiField's deterministic geometry, hydrology, hazard, structure, and 5-layer PBR pipeline.
Every agent edit is appended to ``edit_log.jsonl`` and recompiled into a verified ``scene.usdc``
that hot-reloads directly inside the live Isaac Sim daemon.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from ..core.math_utils import sample_bilinear, terrain_slope_grad
from ..export.field_ir import export_field_ir
from ..interop import EXPORTER_REGISTRY
from ..pipeline import build_scene
from ..schema import (
    DemPatch,
    InstanceLayer,
    MeshData,
    ObstacleRecipe,
    PoiZoneSpec,
    RobotEnvelope,
    RouteSpec,
    SceneData,
    WorldPlan,
)
from ..topo.bank import OpenDemBank
from ..variation import apply_difficulty, apply_embodiment
from ..world import bake_pbr_terrain_surface, compute_hydrology_terramechanics
from .greybox import LayoutAnchor, build_greybox_scene, generate_default_anchors


def _make_square_dem_patch(
    size_m: float,
    *,
    dem_id: str | None = None,
    seed: int = 20261208,
    relief_scale: float = 1.0,
) -> DemPatch:
    """Create a square metric DemPatch (either cropped from a real USGS DEM or a clean flat-gentle canvas)."""
    sz = float(max(24.0, min(128.0, size_m)))
    if dem_id is not None:
        bank = OpenDemBank()
        src = bank.load(dem_id)
        # Extract centered square window (or pad/resample cleanly to exact size_m x size_m at 1.0m)
        ny_s, nx_s = src.heights_m.shape
        n_side = int(round(sz)) + 1
        y_coords = np.linspace(0.0, float(ny_s - 1), n_side)
        # Prefer centered square crop horizontally when src is 96x64 and target is 64x64
        if sz <= src.height_m + 1e-3 and src.width_m > sz:
            x0 = 0.5 * (src.width_m - sz) / src.spacing_m
            x1 = x0 + sz / src.spacing_m
            x_coords = np.linspace(x0, min(float(nx_s - 1), x1), n_side)
        else:
            x_coords = np.linspace(0.0, float(nx_s - 1), n_side)
        from scipy.ndimage import map_coordinates

        yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
        cropped = map_coordinates(src.heights_m.astype(np.float64), [yy, xx], order=3, mode="nearest")
        cropped = (cropped - float(cropped.min())) * float(relief_scale)
        return DemPatch(
            dem_id=f"{dem_id}_sq{int(round(sz))}",
            heights_m=cropped.astype(np.float32),
            spacing_m=1.0,
            width_m=sz,
            height_m=sz,
            biome_tags=src.biome_tags,
            source_license=src.source_license,
        )

    # Blank square sandbox canvas: clean gently rolling natural earth ready for active sculpting
    n_side = int(round(sz)) + 1
    rng = np.random.default_rng(int(seed))
    raw = rng.standard_normal((n_side, n_side))
    smooth_base = gaussian_filter(raw, sigma=max(4.0, sz * 0.14), mode="reflect")
    smooth_base -= float(smooth_base.min())
    ptp = float(smooth_base.max())
    if ptp > 1e-6:
        smooth_base = (smooth_base / ptp) * (1.2 * float(relief_scale))
    return DemPatch(
        dem_id=f"square_sandbox_{int(round(sz))}m",
        heights_m=smooth_base.astype(np.float32),
        spacing_m=1.0,
        width_m=sz,
        height_m=sz,
        biome_tags=("alpine", "sandbox"),
        source_license="Procedural LumiField square sandbox",
    )


def _build_default_square_plan(
    size_m: float,
    *,
    dem_id: str,
    biome: str = "alpine",
    blank: bool = True,
    embodiment: str | None = None,
    difficulty: str | float | None = None,
) -> WorldPlan:
    """Construct a clean declarative WorldPlan tailored to a square size_m x size_m block."""
    sz = float(size_m)
    if blank:
        routes: list[RouteSpec] = [
            RouteSpec(
                name="main_trail",
                label="Main Traverse",
                tier="primary",
                control_points_xy=[
                    [sz * 0.05, sz * 0.48],
                    [sz * 0.35, sz * 0.44],
                    [sz * 0.68, sz * 0.54],
                    [sz * 0.95, sz * 0.50],
                ],
                half_width_m=1.20,
                wear=0.72,
                bench_flatten=0.72,
            ),
            RouteSpec(
                name="north_spur",
                label="North Spur",
                tier="secondary",
                control_points_xy=[
                    [sz * 0.46, sz * 0.47],
                    [sz * 0.56, sz * 0.72],
                    [sz * 0.78, sz * 0.88],
                ],
                half_width_m=0.90,
                wear=0.58,
                bench_flatten=0.65,
            ),
        ]
        zones = [
            PoiZoneSpec(
                name="CampClearing",
                kind="camp",
                center_xy=[sz * 0.28, sz * 0.74],
                radius_m=min(5.0, sz * 0.08),
                flatten_strength=0.65,
            )
        ]
        obstacles = ObstacleRecipe(
            rock_density=0.25,
            cluster_count=4,
            bedrock_sheets=2,
            root_complexes=5,
            fallen_logs=2,
            tree_count=max(20, int((sz * sz) / 140.0)),
            shrub_count=max(28, int((sz * sz) / 110.0)),
            tussock_count=140,
            pebble_count=200,
            twig_count=120,
        )
    else:
        routes = [
            RouteSpec(
                name="main_trail",
                label="Main Ridge Trail",
                tier="primary",
                control_points_xy=[
                    [sz * 0.04, sz * 0.46],
                    [sz * 0.30, sz * 0.52],
                    [sz * 0.62, sz * 0.44],
                    [sz * 0.96, sz * 0.56],
                ],
                half_width_m=1.15,
                wear=0.80,
                bench_flatten=0.82,
            ),
            RouteSpec(
                name="south_branch",
                label="South Detour Loop",
                tier="secondary",
                control_points_xy=[
                    [sz * 0.38, sz * 0.50],
                    [sz * 0.50, sz * 0.24],
                    [sz * 0.74, sz * 0.22],
                    [sz * 0.80, sz * 0.49],
                ],
                half_width_m=0.88,
                wear=0.62,
                bench_flatten=0.74,
            ),
            RouteSpec(
                name="north_overlook",
                label="North Overlook Spur",
                tier="secondary",
                control_points_xy=[
                    [sz * 0.60, sz * 0.45],
                    [sz * 0.66, sz * 0.72],
                    [sz * 0.86, sz * 0.88],
                ],
                half_width_m=0.85,
                wear=0.55,
                bench_flatten=0.70,
            ),
        ]
        zones = [
            PoiZoneSpec(
                name="CampClearing",
                kind="camp",
                center_xy=[sz * 0.24, sz * 0.76],
                radius_m=min(5.2, sz * 0.085),
                flatten_strength=0.68,
            )
        ]
        obstacles = ObstacleRecipe(
            rock_density=0.65,
            cluster_count=6,
            bedrock_sheets=3,
            root_complexes=8,
            fallen_logs=4,
            tree_count=max(36, int((sz * sz) / 95.0)),
            shrub_count=max(50, int((sz * sz) / 80.0)),
            tussock_count=260,
            pebble_count=420,
            twig_count=220,
        )

    plan = WorldPlan(
        plan_id=f"{dem_id}_plan",
        dem_id=dem_id,
        biome=biome,
        width_m=sz,
        height_m=sz,
        spacing_m=0.10,
        micro_relief_m=0.07,
        embodiment=RobotEnvelope(),
        routes=routes,
        zones=zones,
        obstacles=obstacles,
    )
    if embodiment is not None:
        plan = apply_embodiment(plan, embodiment)
    if difficulty is not None:
        plan = apply_difficulty(plan, difficulty)
    return plan


def _append_mesh(scene: SceneData, key: str, verts: np.ndarray, faces: np.ndarray, *, collision: bool, material: str, category: str = "") -> None:
    if len(verts) == 0 or len(faces) == 0:
        return
    if key in scene.meshes:
        old = scene.meshes[key]
        off = len(old.points)
        new_v = np.vstack([old.points, verts.astype(np.float32)])
        new_f = np.vstack([old.faces, faces.astype(np.int32) + off])
        scene.meshes[key] = MeshData(
            name=key,
            points=new_v,
            faces=new_f,
            collision=old.collision,
            material_tag=old.material_tag,
            static_friction=old.static_friction,
            dynamic_friction=old.dynamic_friction,
        )
    else:
        scene.meshes[key] = MeshData(
            name=key,
            points=verts.astype(np.float32),
            faces=faces.astype(np.int32),
            collision=collision,
            material_tag=material,
        )


def _make_box_mesh(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, yaw: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    local = np.array(
        [
            [-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0],
            [-hx, -hy, sz], [hx, -hy, sz], [hx, hy, sz], [-hx, hy, sz],
        ],
        dtype=np.float32,
    )
    ca, sa = math.cos(yaw), math.sin(yaw)
    rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    pts = local @ rot.T + np.array([cx, cy, cz], dtype=np.float32)
    faces = np.array(
        [
            [0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return pts, faces


@dataclass
class WorldCanvas:
    """Live editable square-block world state with event-sourced edit history."""

    work_dir: Path
    size_m: float = 64.0
    dem_id: str | None = None
    biome: str = "alpine"
    seed: int = 20261208
    mode: str = "blank_square"
    plan: WorldPlan | None = None
    dem_patch: DemPatch | None = None
    scene: SceneData | None = None
    phase: str = "empty"  # empty | greybox | highpoly
    anchors: dict[str, LayoutAnchor] = field(default_factory=dict)
    edit_log: list[dict[str, Any]] = field(default_factory=list)
    version: int = 0

    def init_greybox(
        self,
        *,
        size_m: float = 64.0,
        dem_id: str | None = None,
        biome: str = "alpine",
        seed: int = 20261208,
        mode: str = "dem",
        embodiment: str | None = None,
        difficulty: str | float | None = None,
    ) -> SceneData:
        """Phase 1: Fast (< 0.15 s) coarse Greybox blockout with adjustable semantic LayoutAnchors."""
        self.size_m = float(size_m)
        self.dem_id = dem_id
        self.biome = biome
        self.seed = int(seed)
        self.mode = mode if dem_id is None else "dem"
        self.phase = "greybox"
        self.edit_log = []
        self.version = 0

        self.dem_patch = _make_square_dem_patch(self.size_m, dem_id=dem_id, seed=self.seed)
        self.plan = _build_default_square_plan(
            self.size_m,
            dem_id=self.dem_patch.dem_id,
            biome=self.biome,
            blank=(self.mode == "blank_square"),
            embodiment=embodiment,
            difficulty=difficulty,
        )
        # First pass greybox without anchors to extract carved route geometry & junctions
        base_gb = build_greybox_scene(self.plan, self.dem_patch, [], seed=self.seed)
        default_ancs = generate_default_anchors(self.plan, base_gb.routes, base_gb.junctions)
        self.anchors = {a.anchor_id: a for a in default_ancs}
        self.scene = build_greybox_scene(self.plan, self.dem_patch, list(self.anchors.values()), seed=self.seed)
        self._record_edit(
            "init_greybox",
            {
                "size_m": self.size_m,
                "dem_id": self.dem_patch.dem_id,
                "biome": self.biome,
                "seed": self.seed,
                "anchor_count": len(self.anchors),
            },
        )
        return self.scene

    def _rebuild_greybox(self) -> SceneData:
        assert self.plan is not None and self.dem_patch is not None
        # Keep WorldPlan POI zones synced with any moved/added camp anchors
        camp_zones = [
            PoiZoneSpec(
                name=a.label or a.anchor_id,
                kind="camp",
                center_xy=[float(a.xy[0]), float(a.xy[1])],
                radius_m=float(a.radius_m),
                flatten_strength=0.68,
            )
            for a in self.anchors.values()
            if a.kind == "camp"
        ]
        if camp_zones:
            self.plan.zones = camp_zones
        self.scene = build_greybox_scene(self.plan, self.dem_patch, list(self.anchors.values()), seed=self.seed)
        return self.scene

    def list_anchors(self) -> list[dict[str, Any]]:
        """List all layout anchors enriched with exact terrain elevation and local slope."""
        out: list[dict[str, Any]] = []
        sc = self.scene
        for a in self.anchors.values():
            rec = a.to_dict()
            if sc is not None:
                ax, ay = float(a.xy[0]), float(a.xy[1])
                rec["z_m"] = round(float(sample_bilinear(sc.heights_m, ax, ay, spacing=sc.spacing_m)), 2)
                rec["slope_deg"] = round(float(sample_bilinear(sc.slope_deg, ax, ay, spacing=sc.spacing_m)), 1)
                rec["edge_sdf_m"] = round(float(sample_bilinear(sc.edge_sdf_m, ax, ay, spacing=sc.spacing_m)), 2)
            out.append(rec)
        return out

    def upsert_anchor(
        self,
        *,
        anchor_id: str,
        kind: str,
        xy: list[float],
        radius_m: float = 2.5,
        yaw_deg: float = 0.0,
        count: int = 5,
        label: str = "",
    ) -> dict[str, Any]:
        """Add or move/update a Greybox layout anchor and fast-rebuild the blockout."""
        anc = LayoutAnchor(
            anchor_id=str(anchor_id),
            kind=str(kind).strip().lower(),
            xy=[round(float(xy[0]), 2), round(float(xy[1]), 2)],
            radius_m=float(radius_m),
            yaw_deg=float(yaw_deg),
            count=int(count),
            label=str(label or anchor_id),
        )
        self.anchors[anc.anchor_id] = anc
        if self.phase == "greybox":
            self._rebuild_greybox()
        self._record_edit("upsert_anchor", anc.to_dict())
        return anc.to_dict()

    def remove_anchor(self, anchor_id: str) -> dict[str, Any]:
        removed = self.anchors.pop(str(anchor_id), None)
        if removed is None:
            raise KeyError(f"Unknown anchor_id '{anchor_id}'. Available: {sorted(self.anchors)}")
        if self.phase == "greybox":
            self._rebuild_greybox()
        self._record_edit("remove_anchor", {"anchor_id": anchor_id})
        return {"removed": anchor_id, "remaining_anchors": len(self.anchors)}

    def update_route(
        self,
        *,
        route_name: str,
        control_points_xy: list[list[float]],
        half_width_m: float | None = None,
        bench_flatten: float | None = None,
    ) -> dict[str, Any]:
        """Adjust a route spline in the Greybox layout and fast-rebuild."""
        if self.plan is None:
            raise RuntimeError("WorldCanvas is not initialized")
        target_rt = next((r for r in self.plan.routes if r.name == route_name), None)
        if target_rt is None:
            raise KeyError(f"Unknown route '{route_name}'. Available: {[r.name for r in self.plan.routes]}")
        target_rt.control_points_xy = [[float(p[0]), float(p[1])] for p in control_points_xy]
        if half_width_m is not None:
            target_rt.half_width_m = float(half_width_m)
        if bench_flatten is not None:
            target_rt.bench_flatten = float(bench_flatten)
        if self.phase == "greybox":
            self._rebuild_greybox()
        info = {"route_name": route_name, "control_points_count": len(target_rt.control_points_xy)}
        self._record_edit("update_route", info)
        return info

    def lift_to_highpoly(self) -> SceneData:
        """Phase 2: Lift approved Greybox routes & LayoutAnchors into full 0.10 m high-poly assets + PBR."""
        if self.plan is None or self.dem_patch is None:
            raise RuntimeError("Cannot lift to high-poly before initializing a Greybox or square world")
        # Sync POI camp zones from approved anchors
        camp_zones = [
            PoiZoneSpec(
                name=a.label or a.anchor_id,
                kind="camp",
                center_xy=[float(a.xy[0]), float(a.xy[1])],
                radius_m=float(a.radius_m),
                flatten_strength=0.68,
            )
            for a in self.anchors.values()
            if a.kind == "camp"
        ]
        if camp_zones:
            self.plan.zones = camp_zones

        self.phase = "highpoly"
        self.scene = build_scene(self.plan, dem_patch=self.dem_patch, seed=self.seed)

        # Explicitly lift every approved Greybox LayoutAnchor into grounded high-poly geometry!
        lifted_counts: dict[str, int] = {}
        for anc in self.anchors.values():
            k = anc.kind
            if k == "camp":
                continue
            elif k in ("puddle", "mud"):
                self.edit_region(center_xy=(anc.xy[0], anc.xy[1]), radius_m=anc.radius_m, action=f"add_{k}")
            elif k == "boulder_cluster":
                self.edit_region(center_xy=(anc.xy[0], anc.xy[1]), radius_m=anc.radius_m, action="add_boulders", count=anc.count)
            elif k == "tree_grove":
                self.edit_region(center_xy=(anc.xy[0], anc.xy[1]), radius_m=anc.radius_m, action="add_trees", count=anc.count)
            elif k in ("boardwalk", "signpost", "cairn", "supply_box", "fallen_log"):
                self.place_prop(kind=k, xy=(anc.xy[0], anc.xy[1]), yaw_deg=anc.yaw_deg)
            lifted_counts[k] = lifted_counts.get(k, 0) + 1

        self.scene.metadata["phase"] = "highpoly"
        self.scene.metadata["lifted_anchors"] = lifted_counts
        self._record_edit("lift_to_highpoly", {"lifted_anchors": lifted_counts})
        return self.scene

    def initialize(
        self,
        *,
        size_m: float = 64.0,
        dem_id: str | None = None,
        biome: str = "alpine",
        seed: int = 20261208,
        mode: str = "blank_square",
        embodiment: str | None = None,
        difficulty: str | float | None = None,
    ) -> SceneData:
        self.size_m = float(size_m)
        self.dem_id = dem_id
        self.biome = biome
        self.seed = int(seed)
        self.mode = mode if dem_id is None else "dem"
        self.edit_log = []
        self.version = 0

        self.dem_patch = _make_square_dem_patch(self.size_m, dem_id=dem_id, seed=self.seed)
        self.plan = _build_default_square_plan(
            self.size_m,
            dem_id=self.dem_patch.dem_id,
            biome=self.biome,
            blank=(self.mode == "blank_square"),
            embodiment=embodiment,
            difficulty=difficulty,
        )
        self.scene = build_scene(self.plan, dem_patch=self.dem_patch, seed=self.seed)
        self.phase = "highpoly"
        self.anchors = {}
        self._record_edit(
            "init_world",
            {
                "size_m": self.size_m,
                "dem_id": self.dem_patch.dem_id,
                "biome": self.biome,
                "seed": self.seed,
                "mode": self.mode,
            },
        )
        return self.scene

    def load_existing_scene(self, scene: SceneData) -> SceneData:
        """Adopt an already-built SceneData (e.g., from preset or agent loop) into the live canvas."""
        self.scene = scene
        self.plan = scene.world_plan
        self.size_m = float(max(scene.width_m, scene.height_m))
        self.biome = scene.world_plan.biome
        self.seed = int(scene.seed)
        self.dem_id = scene.world_plan.dem_id
        self.mode = "loaded_scene"
        self._record_edit("load_existing_scene", {"scene_id": scene.scene_id})
        return self.scene

    def _record_edit(self, op: str, params: dict[str, Any]) -> None:
        self.version += 1
        rec = {"version": self.version, "op": op, "params": params}
        self.edit_log.append(rec)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        with (self.work_dir / "edit_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _rebake_surface(self) -> None:
        assert self.scene is not None
        sc = self.scene
        _, _, slope_deg = terrain_slope_grad(sc.heights_m, spacing=sc.spacing_m)
        sc.slope_deg = slope_deg.astype(np.float32)
        hydro = compute_hydrology_terramechanics(
            sc.heights_m,
            sc.edge_sdf_m,
            sc.wear_field,
            sc.slope_deg,
            spacing_m=sc.spacing_m,
            biome=sc.world_plan.biome,
            rng=np.random.default_rng(int(sc.seed) + self.version * 17),
        )
        # Preserve any manually painted mud/water extra overrides if present
        old_mu = sc.extra_grids.get("friction_mu")
        old_sink = sc.extra_grids.get("sinkage_depth_m")
        old_cls = sc.extra_grids.get("surface_class")
        if old_cls is not None and old_cls.shape == hydro.surface_class.shape:
            manual_wet = (old_cls == 2) | (old_cls == 3)
            hydro.surface_class[manual_wet] = old_cls[manual_wet]
            if old_mu is not None:
                hydro.friction_mu[manual_wet] = np.minimum(hydro.friction_mu[manual_wet], old_mu[manual_wet])
            if old_sink is not None:
                hydro.sinkage_depth_m[manual_wet] = np.maximum(hydro.sinkage_depth_m[manual_wet], old_sink[manual_wet])

        tree_pos = sc.instances["trees"].positions if "trees" in sc.instances else None
        pbr = bake_pbr_terrain_surface(
            sc.heights_m,
            sc.edge_sdf_m,
            sc.wear_field,
            sc.slope_deg,
            hydro,
            spacing_m=sc.spacing_m,
            biome=sc.world_plan.biome,
            rock_footprints=sc.rock_footprints,
            tree_positions=tree_pos,
            rng=np.random.default_rng(int(sc.seed) + self.version * 31),
        )
        sc.extra_grids["wetness"] = hydro.wetness
        sc.extra_grids["flow_accum"] = hydro.flow_accum
        sc.extra_grids["friction_mu"] = hydro.friction_mu
        sc.extra_grids["sinkage_depth_m"] = hydro.sinkage_depth_m
        sc.extra_grids["surface_class"] = hydro.surface_class
        sc.extra_grids["terrain_colors"] = pbr.albedo_rgb
        sc.extra_grids["terrain_roughness"] = pbr.roughness
        sc.extra_grids["terrain_ao"] = pbr.ao_factor

    def edit_region(
        self,
        *,
        center_xy: tuple[float, float],
        radius_m: float,
        action: str,
        delta_z_m: float = 1.5,
        count: int = 6,
    ) -> dict[str, Any]:
        """Apply a surgical spatial edit to the live scene and rebake surface PBR/hydrology."""
        if self.scene is None:
            raise RuntimeError("WorldCanvas is not initialized")
        sc = self.scene
        cx, cy = float(center_xy[0]), float(center_xy[1])
        rad = float(max(0.8, min(28.0, radius_m)))
        act = action.strip().lower()
        sp = float(sc.spacing_m)
        ny, nx = sc.heights_m.shape
        xs = np.arange(nx, dtype=np.float32) * sp
        ys = np.arange(ny, dtype=np.float32) * sp
        X, Y = np.meshgrid(xs, ys)
        dist = np.hypot(X - cx, Y - cy)
        summary: dict[str, Any] = {"action": act, "center_xy": [cx, cy], "radius_m": rad}

        if act in ("sculpt_hill", "sculpt_gully", "flatten"):
            if act == "flatten":
                w = np.clip(1.0 - (dist / rad) ** 2, 0.0, 1.0) ** 2
                mask = dist <= rad * 0.5
                z_tgt = float(np.mean(sc.heights_m[mask])) if np.any(mask) else float(sample_bilinear(sc.heights_m, cx, cy, spacing=sp))
                sc.heights_m = (sc.heights_m + w * (z_tgt - sc.heights_m)).astype(np.float32)
                summary["target_z_m"] = round(z_tgt, 2)
            else:
                sign = 1.0 if act == "sculpt_hill" else -1.0
                dz = sign * abs(float(delta_z_m))
                sigma = max(0.8, rad * 0.48)
                bump = dz * np.exp(-0.5 * (dist / sigma) ** 2)
                sc.heights_m = (sc.heights_m + bump).astype(np.float32)
                summary["delta_z_m"] = round(dz, 2)
            # Re-snap instance Z coordinates to updated terrain surface
            for lname, layer in sc.instances.items():
                if len(layer.positions) > 0:
                    pos = layer.positions.copy()
                    for i in range(len(pos)):
                        px, py = float(pos[i, 0]), float(pos[i, 1])
                        if math.hypot(px - cx, py - cy) <= rad * 1.4:
                            pos[i, 2] = float(sample_bilinear(sc.heights_m, px, py, spacing=sp))
                    layer.positions = pos
            self._rebake_surface()

        elif act == "clear_obstacles":
            removed_inst = 0
            for lname, layer in list(sc.instances.items()):
                if len(layer.positions) == 0:
                    continue
                d_i = np.hypot(layer.positions[:, 0] - cx, layer.positions[:, 1] - cy)
                keep = d_i > rad
                removed_inst += int(np.sum(~keep))
                if int(np.sum(~keep)) > 0:
                    sc.instances[lname] = InstanceLayer(
                        name=layer.name,
                        positions=layer.positions[keep],
                        rotations_xyz=layer.rotations_xyz[keep],
                        scales=layer.scales[keep],
                        proto_ids=layer.proto_ids[keep],
                        collision=layer.collision,
                        category=layer.category,
                    )
            # Filter rock_footprints & drop mesh triangles inside the cleared circle
            old_fp_n = len(sc.rock_footprints)
            sc.rock_footprints = [
                fp for fp in sc.rock_footprints
                if math.hypot(float(fp.get("cx", 0.0)) - cx, float(fp.get("cy", 0.0)) - cy) > rad
            ]
            removed_tris = 0
            for mkey in list(sc.meshes.keys()):
                if mkey in ("timber_boardwalk", "camp_stone_pad", "supply_box", "water_puddles"):
                    continue
                md = sc.meshes[mkey]
                if len(md.faces) == 0:
                    continue
                v = md.points
                tri_c = (v[md.faces[:, 0]] + v[md.faces[:, 1]] + v[md.faces[:, 2]]) / 3.0
                keep_f = np.hypot(tri_c[:, 0] - cx, tri_c[:, 1] - cy) > rad
                dropped = int(np.sum(~keep_f))
                if dropped > 0:
                    removed_tris += dropped
                    sc.meshes[mkey] = MeshData(
                        name=md.name,
                        points=md.points,
                        faces=md.faces[keep_f],
                        collision=md.collision,
                        material_tag=md.material_tag,
                        static_friction=md.static_friction,
                        dynamic_friction=md.dynamic_friction,
                    )
            self._rebake_surface()
            summary.update(
                {
                    "removed_instances": removed_inst,
                    "removed_rock_footprints": old_fp_n - len(sc.rock_footprints),
                    "removed_mesh_triangles": removed_tris,
                }
            )

        elif act == "add_puddle":
            basin = np.clip(1.0 - (dist / rad) ** 2, 0.0, 1.0) ** 1.4
            # First level rim gently around local minimum so the water disc never cantilevers out of a steep slope
            rim_mask = (dist >= rad * 0.65) & (dist <= rad * 1.05)
            z_rim = float(np.percentile(sc.heights_m[rim_mask], 15)) if np.any(rim_mask) else float(sample_bilinear(sc.heights_m, cx, cy, spacing=sp))
            level_w = np.clip(1.0 - (dist / (rad * 1.35)) ** 2, 0.0, 1.0) ** 2
            sc.heights_m = (sc.heights_m + level_w * (z_rim - sc.heights_m) - 0.16 * basin).astype(np.float32)
            z_water = z_rim - 0.04
            # Build flat reflective water disc tucked neatly inside the basin
            n_seg = 20
            ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
            w_rad = rad * 0.80
            verts = [[cx, cy, z_water]] + [[cx + w_rad * math.cos(a), cy + w_rad * math.sin(a), z_water] for a in ang]
            faces = [[0, 1 + i, 1 + ((i + 1) % n_seg)] for i in range(n_seg)]
            _append_mesh(
                sc,
                "water_puddles",
                np.asarray(verts, dtype=np.float32),
                np.asarray(faces, dtype=np.int32),
                collision=False,
                material="water",
                category="water",
            )
            cls = sc.extra_grids.get("surface_class")
            mu = sc.extra_grids.get("friction_mu")
            sink = sc.extra_grids.get("sinkage_depth_m")
            if cls is not None:
                cls[dist <= rad * 0.95] = 3
            if mu is not None:
                mu[dist <= rad * 1.1] = np.minimum(mu[dist <= rad * 1.1], 0.24)
            if sink is not None:
                sink[dist <= rad * 1.1] = np.maximum(sink[dist <= rad * 1.1], 0.055)
            self._rebake_surface()
            summary["water_surface_z_m"] = round(z_water, 2)

        elif act == "add_mud":
            cls = sc.extra_grids.get("surface_class")
            mu = sc.extra_grids.get("friction_mu")
            sink = sc.extra_grids.get("sinkage_depth_m")
            m_mask = dist <= rad
            if cls is not None:
                cls[m_mask] = 2
            if mu is not None:
                mu[m_mask] = np.minimum(mu[m_mask], 0.22)
            if sink is not None:
                sink[m_mask] = np.maximum(sink[m_mask], 0.085)
            # Subtle depressed mud tracks
            sc.heights_m[m_mask] -= (0.04 * (1.0 - dist[m_mask] / rad)).astype(np.float32)
            self._rebake_surface()

        elif act == "add_boulders":
            rng = np.random.default_rng(int(sc.seed) + self.version * 97)
            n_b = max(1, min(18, int(count)))
            all_v: list[np.ndarray] = []
            all_f: list[np.ndarray] = []
            v_off = 0
            for _ in range(n_b):
                a = float(rng.uniform(0.0, 2.0 * math.pi))
                r = float(rng.uniform(0.0, rad * 0.85))
                bx = float(np.clip(cx + r * math.cos(a), 1.0, sc.width_m - 1.0))
                by = float(np.clip(cy + r * math.sin(a), 1.0, sc.height_m - 1.0))
                bz = float(sample_bilinear(sc.heights_m, bx, by, spacing=sp))
                br = float(rng.uniform(0.28, 0.72))
                bh = float(br * rng.uniform(0.55, 0.95))
                # Faceted icosahedron-like displaced rock
                phi = np.linspace(0.18 * math.pi, 0.88 * math.pi, 4)
                th = np.linspace(0.0, 2.0 * math.pi, 7, endpoint=False)
                pts = [[bx, by, bz + bh]]
                for p in phi:
                    for t in th:
                        jit = float(rng.uniform(0.78, 1.18))
                        pts.append([
                            bx + br * math.sin(p) * math.cos(t) * jit,
                            by + br * math.sin(p) * math.sin(t) * jit,
                            bz + bh * (0.5 + 0.5 * math.cos(p)) * jit - 0.14 * bh,
                        ])
                pts.append([bx, by, bz - 0.18 * bh])
                pts_a = np.asarray(pts, dtype=np.float32)
                fs: list[list[int]] = []
                n_th = len(th)
                for j in range(n_th):
                    fs.append([0, 1 + j, 1 + (j + 1) % n_th])
                for ri in range(len(phi) - 1):
                    r0, r1 = 1 + ri * n_th, 1 + (ri + 1) * n_th
                    for j in range(n_th):
                        jn = (j + 1) % n_th
                        fs.append([r0 + j, r1 + j, r1 + jn])
                        fs.append([r0 + j, r1 + jn, r0 + jn])
                bot = len(pts) - 1
                r_last = 1 + (len(phi) - 1) * n_th
                for j in range(n_th):
                    fs.append([bot, r_last + (j + 1) % n_th, r_last + j])
                all_v.append(pts_a)
                all_f.append(np.asarray(fs, dtype=np.int32) + v_off)
                v_off += len(pts_a)
                sc.rock_footprints.append({"cx": bx, "cy": by, "radius_m": br, "height_m": bh, "tier": "rigid"})
            _append_mesh(
                sc,
                "rocks_buff",
                np.vstack(all_v),
                np.vstack(all_f),
                collision=True,
                material="rocks_buff",
                category="rock",
            )
            self._rebake_surface()
            summary["added_boulders"] = n_b

        elif act in ("add_trees", "add_shrubs"):
            rng = np.random.default_rng(int(sc.seed) + self.version * 131)
            layer_key = "trees" if act == "add_trees" else "shrubs"
            n_add = max(1, min(25, int(count)))
            pos_l, rot_l, scl_l, pid_l = [], [], [], []
            for _ in range(n_add):
                a = float(rng.uniform(0.0, 2.0 * math.pi))
                r = float(rng.uniform(0.0, rad))
                px = float(np.clip(cx + r * math.cos(a), 1.0, sc.width_m - 1.0))
                py = float(np.clip(cy + r * math.sin(a), 1.0, sc.height_m - 1.0))
                pz = float(sample_bilinear(sc.heights_m, px, py, spacing=sp))
                if act == "add_trees":
                    # Never drop trees onto the carved trail corridor
                    eu = float(sample_bilinear(sc.edge_sdf_m, px, py, spacing=sp))
                    if eu < 1.35:
                        continue
                    base_scl = float(rng.uniform(0.72, 1.24))
                    pos_l.append([px, py, pz - 0.12])
                    rot_l.append([0.0, 0.0, float(rng.uniform(0.0, 2.0 * math.pi))])
                    scl_l.append([base_scl, base_scl, base_scl * float(rng.uniform(0.92, 1.08))])
                    pid_l.append(int(rng.integers(0, 5)))
                else:
                    s = float(rng.uniform(0.55, 1.15))
                    pos_l.append([px, py, pz - 0.04])
                    rot_l.append([0.0, 0.0, float(rng.uniform(0.0, 2.0 * math.pi))])
                    scl_l.append([s, s, s * float(rng.uniform(0.75, 1.15))])
                    pid_l.append(int(rng.integers(0, 3)))
            if layer_key in sc.instances and pos_l:
                old = sc.instances[layer_key]
                sc.instances[layer_key] = InstanceLayer(
                    name=old.name,
                    positions=np.vstack([old.positions, np.asarray(pos_l, dtype=np.float32)]) if len(old.positions) else np.asarray(pos_l, dtype=np.float32),
                    rotations_xyz=np.vstack([old.rotations_xyz, np.asarray(rot_l, dtype=np.float32)]) if len(old.rotations_xyz) else np.asarray(rot_l, dtype=np.float32),
                    scales=np.vstack([old.scales, np.asarray(scl_l, dtype=np.float32)]) if len(old.scales) else np.asarray(scl_l, dtype=np.float32),
                    proto_ids=np.concatenate([old.proto_ids, np.asarray(pid_l, dtype=np.int32)]) if len(old.proto_ids) else np.asarray(pid_l, dtype=np.int32),
                    collision=old.collision,
                    category=old.category,
                )
            self._rebake_surface()
            summary[f"added_{layer_key}"] = n_add
        else:
            raise ValueError(
                f"Unsupported action '{action}'. Use one of: clear_obstacles, sculpt_hill, sculpt_gully, "
                "flatten, add_puddle, add_mud, add_boulders, add_trees, add_shrubs"
            )

        self._record_edit("edit_region", summary)
        return summary

    def place_prop(self, *, kind: str, xy: tuple[float, float], yaw_deg: float = 0.0) -> dict[str, Any]:
        """Place a semantic prop flush on the live terrain surface."""
        if self.scene is None:
            raise RuntimeError("WorldCanvas is not initialized")
        sc = self.scene
        x, y = float(xy[0]), float(xy[1])
        sp = float(sc.spacing_m)
        z = float(sample_bilinear(sc.heights_m, x, y, spacing=sp))
        yaw = math.radians(float(yaw_deg))
        k = kind.strip().lower()

        if k == "supply_box":
            # Deep skirted stone plinth so pad stays grounded even on sidehills
            pv, pf = _make_box_mesh(x, y, z - 0.34, 1.30, 1.30, 0.42, yaw)
            _append_mesh(sc, "camp_stone_pad", pv, pf, collision=True, material="stone_pad", category="structure")
            bv, bf = _make_box_mesh(x, y, z + 0.08, 0.38, 0.28, 0.24, yaw + 0.15)
            _append_mesh(sc, "supply_box", bv, bf, collision=True, material="supply_box_red", category="task_prop")
        elif k == "signpost":
            pv, pf = _make_box_mesh(x, y, z - 0.35, 0.11, 0.11, 1.75, yaw)
            _append_mesh(sc, "trail_signposts", pv, pf, collision=True, material="wood", category="landmark")
            av, af = _make_box_mesh(x + 0.26 * math.cos(yaw), y + 0.26 * math.sin(yaw), z + 1.12, 0.68, 0.05, 0.16, yaw)
            _append_mesh(sc, "trail_signposts", av, af, collision=True, material="wood", category="landmark")
        elif k == "cairn":
            cur_z = z - 0.12
            for i, (sz_w, sz_h) in enumerate([(0.44, 0.20), (0.34, 0.13), (0.25, 0.11), (0.16, 0.09)]):
                cv, cf = _make_box_mesh(x, y, cur_z, sz_w, sz_w * 0.92, sz_h, yaw + i * 0.45)
                _append_mesh(sc, "trail_cairns", cv, cf, collision=True, material="rocks_cool", category="landmark")
                cur_z += sz_h * 0.90
        elif k == "boardwalk":
            ca, sa = math.cos(yaw), math.sin(yaw)
            for i in range(14):
                off = (i - 6.5) * 0.24
                px, py = x + off * ca, y + off * sa
                pz = float(sample_bilinear(sc.heights_m, px, py, spacing=sp))
                pv, pf = _make_box_mesh(px, py, pz - 0.06, 0.19, 1.55, 0.12, yaw)
                _append_mesh(sc, "timber_boardwalk", pv, pf, collision=True, material="wood", category="structure")
        elif k == "fallen_log":
            # Slope-aligned segmented fallen timber log grounded cleanly along the hillside!
            ca, sa = math.cos(yaw), math.sin(yaw)
            n_seg = 7
            seg_len = 3.4 / n_seg
            for i in range(n_seg):
                off = (i - 0.5 * (n_seg - 1)) * seg_len
                lx, ly = x + off * ca, y + off * sa
                lz = float(sample_bilinear(sc.heights_m, lx, ly, spacing=sp))
                lv, lf = _make_box_mesh(lx, ly, lz - 0.12, seg_len * 1.12, 0.34, 0.36, yaw)
                _append_mesh(sc, "fallen_logs", lv, lf, collision=True, material="bark", category="log")
        else:
            raise ValueError(f"Unknown prop kind '{kind}'. Supported: supply_box, signpost, cairn, boardwalk, fallen_log")

        info = {"kind": k, "xy": [round(x, 2), round(y, 2)], "z_m": round(z, 2), "yaw_deg": float(yaw_deg)}
        self._record_edit("place_prop", info)
        return info

    def compile_usd(self) -> Path:
        """Export current live FieldIR + self-contained scene.usdc for hot reload into Isaac Sim."""
        if self.scene is None:
            raise RuntimeError("WorldCanvas is not initialized")
        live_dir = self.work_dir / "live_stage"
        export_field_ir(self.scene, live_dir)
        usd_exp = EXPORTER_REGISTRY.get("usd")
        # Write unique versioned usdc filename so Isaac Sim never returns a stale cached USD layer
        usdc_name = f"scene_v{self.version:04d}.usdc"
        res = usd_exp.export(self.scene, live_dir, field_ir_dir=live_dir)
        if not res.passed:
            raise RuntimeError(f"Failed to compile live OpenUSD stage: {res.checks}")
        src_usdc = live_dir / "scene.usdc"
        ver_usdc = live_dir / usdc_name
        if src_usdc.is_file():
            ver_usdc.write_bytes(src_usdc.read_bytes())
            return ver_usdc
        raise RuntimeError("USD exporter succeeded but scene.usdc was not written")
