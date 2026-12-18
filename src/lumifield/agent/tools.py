"""L1 Agent Tool Suite: JSON-Schema-validated, non-throwing wrappers over LumiField core."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import threading
from typing import Any, Callable

from ..export.field_ir import export_field_ir
from ..export.render_cycles import render_usd_views
from ..interop import EXPORTER_REGISTRY
from ..pipeline import generate_and_export
from ..presets import list_presets, load_preset
from ..schema import RobotEnvelope, SceneData, WorldPlan
from ..sim import SimSession
from ..tasks import generate_embodied_task_pack
from ..topo.bank import OpenDemBank
from ..traversability import compute_cost_field_for_scene, render_cost_field_map
from ..variation import (
    apply_difficulty,
    apply_embodiment,
    get_embodiment_envelope,
    list_embodiment_presets,
    validate_world_plan_dict,
)
from .diagnostics import CriticReport, critique_scene, render_scene_card_png
from .mutator import mutate_scene_t1
from .patcher import apply_plan_patch
from .protocol import ToolResponse
from .router import synthesize_network_for_dem, synthesize_route_astar


class LumiFieldToolbox:
    """Stateful tool registry shared identically by the in-process Agent Loop and MCP Server."""

    def __init__(
        self,
        work_dir: str | Path,
        *,
        sim_backend: str = "auto",
        auto_sim: bool = False,
        default_square_m: float = 64.0,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.scenes: dict[str, SceneData] = {}
        self.critics: dict[str, CriticReport] = {}
        self.scene_dirs: dict[str, Path] = {}
        self.call_count: int = 0
        self._bank = OpenDemBank()
        self.sim = SimSession(
            self.work_dir / "live_sim",
            backend=sim_backend,
            default_size_m=float(default_square_m),
        )
        self._sim_lock = threading.Lock()
        self._sim_boot_thread: threading.Thread | None = None
        if auto_sim:
            self._start_sim_background(default_square_m)

        self._handlers: dict[str, Callable[..., ToolResponse]] = {
            "list_dems": self.tool_list_dems,
            "retrieve_dem": self.tool_retrieve_dem,
            "list_presets": self.tool_list_presets,
            "load_preset": self.tool_load_preset,
            "plan_route_astar": self.tool_plan_route_astar,
            "synthesize_network": self.tool_synthesize_network,
            "validate_plan": self.tool_validate_plan,
            "apply_plan_patch": self.tool_apply_plan_patch,
            "build_scene": self.tool_build_scene,
            "critique_scene": self.tool_critique_scene,
            "mutate_scene_t1": self.tool_mutate_scene_t1,
            "export_scene_target": self.tool_export_scene_target,
            "render_scene_views": self.tool_render_scene_views,
            "generate_embodied_tasks": self.tool_generate_embodied_tasks,
            # Live Persistent Sim + Greybox-to-Highpoly + Active RGBD/Semantic Camera Tools
            "sim_init_greybox": self.tool_sim_init_greybox,
            "sim_capture_multiview": self.tool_sim_capture_multiview,
            "layout_list_anchors": self.tool_layout_list_anchors,
            "layout_upsert_anchor": self.tool_layout_upsert_anchor,
            "layout_remove_anchor": self.tool_layout_remove_anchor,
            "layout_update_route": self.tool_layout_update_route,
            "sim_lift_to_highpoly": self.tool_sim_lift_to_highpoly,
            "sim_init_world": self.tool_sim_init_world,
            "sim_status": self.tool_sim_status,
            "camera_set_pose": self.tool_camera_set_pose,
            "camera_move": self.tool_camera_move,
            "camera_snap_view": self.tool_camera_snap_view,
            "camera_capture": self.tool_camera_capture,
            "world_edit_region": self.tool_world_edit_region,
            "world_place_prop": self.tool_world_place_prop,
            "world_set_lighting": self.tool_world_set_lighting,
        }

    def _start_sim_background(self, size_m: float) -> None:
        def _boot() -> None:
            with self._sim_lock:
                try:
                    self.sim.init_world(size_m=float(size_m), mode="blank_square")
                    self._sync_live_scene_key()
                except Exception:
                    pass

        self._sim_boot_thread = threading.Thread(target=_boot, daemon=True)
        self._sim_boot_thread.start()

    def _sync_live_scene_key(self) -> None:
        if self.sim.canvas.scene is not None:
            self.scenes["live"] = self.sim.canvas.scene
            self.scene_dirs["live"] = self.sim.work_dir / "live_stage"

    def close(self) -> None:
        self.sim.close()

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return JSON Schema tool specifications compatible with MCP and LLM function calling."""
        return [
            {
                "name": "list_dems",
                "description": "List all bundled geo-anonymized 1 m LiDAR DEM patches with relief, slope p90, and biome tags.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "retrieve_dem",
                "description": "Select the best matching bundled DEM patch by biome, relief bounds, and max 90th-percentile slope.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "biome": {"type": "string"},
                        "min_relief_m": {"type": "number"},
                        "max_relief_m": {"type": "number"},
                        "max_slope_p90_deg": {"type": "number"},
                        "strict": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "list_presets",
                "description": "List curated WorldPlan presets and robot embodiment profiles.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "load_preset",
                "description": "Load a curated WorldPlan preset, optionally adapting robot embodiment and difficulty level.",
                "inputSchema": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "embodiment": {"type": "string"},
                        "difficulty": {"type": ["number", "string"]},
                    },
                },
            },
            {
                "name": "plan_route_astar",
                "description": "Synthesize a grade- and cross-slope-feasible RouteSpec on a DEM using 2.5D kinodynamic A*.",
                "inputSchema": {
                    "type": "object",
                    "required": ["dem_id", "start_xy", "goal_xy"],
                    "properties": {
                        "dem_id": {"type": "string"},
                        "start_xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "goal_xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "embodiment": {"type": ["string", "object"]},
                        "name": {"type": "string", "default": "Main"},
                        "tier": {"type": "string", "default": "primary"},
                        "half_width_m": {"type": "number", "default": 1.05},
                        "bench_flatten": {"type": "number", "default": 0.78},
                        "biome": {"type": "string", "default": "alpine"},
                    },
                },
            },
            {
                "name": "synthesize_network",
                "description": "Synthesize a complete staggered-Y multi-branch trail network on a DEM via 2.5D kinodynamic A*.",
                "inputSchema": {
                    "type": "object",
                    "required": ["dem_id"],
                    "properties": {
                        "dem_id": {"type": "string"},
                        "embodiment": {"type": ["string", "object"]},
                        "num_branches": {"type": "integer", "minimum": 1, "maximum": 4, "default": 3},
                        "biome": {"type": "string", "default": "alpine"},
                    },
                },
            },
            {
                "name": "validate_plan",
                "description": "Validate a WorldPlan dictionary against JSON Schema and semantic bounds without throwing.",
                "inputSchema": {
                    "type": "object",
                    "required": ["plan"],
                    "properties": {"plan": {"type": "object"}},
                },
            },
            {
                "name": "apply_plan_patch",
                "description": "Apply whitelisted JSON Patch ops (replace/add/remove) to a WorldPlan safely.",
                "inputSchema": {
                    "type": "object",
                    "required": ["plan", "ops"],
                    "properties": {
                        "plan": {"type": "object"},
                        "ops": {"type": "array", "items": {"type": "object"}},
                        "allow_embodiment_edit": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "build_scene",
                "description": "Deterministically build and export a FieldIR scene into a draft/output subdirectory.",
                "inputSchema": {
                    "type": "object",
                    "required": ["plan"],
                    "properties": {
                        "plan": {"type": "object"},
                        "seed": {"type": "integer", "default": 20261208},
                        "out_subdir": {"type": "string", "default": "draft"},
                        "render_maps": {"type": "boolean", "default": False},
                        "export_usd": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "critique_scene",
                "description": "Run the 3-Gate Critic (2.5D A* reachability, Realism Anti-Patterns, Geometry/Clearance) on a built scene.",
                "inputSchema": {
                    "type": "object",
                    "required": ["scene_key"],
                    "properties": {
                        "scene_key": {"type": "string"},
                        "strict_craft": {"type": "boolean", "default": False},
                        "render_card": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "mutate_scene_t1",
                "description": "Fork a built T0 scene into a mutated T1 scenario (fallen_log_blockage, rockfall_cluster, obstacle_reseed, difficulty_escalation).",
                "inputSchema": {
                    "type": "object",
                    "required": ["scene_key"],
                    "properties": {
                        "scene_key": {"type": "string"},
                        "kind": {"type": "string", "default": "fallen_log_blockage"},
                        "route_name": {"type": "string"},
                        "station_frac": {"type": "number", "default": 0.50},
                        "mutation_seed": {"type": "integer", "default": 99173},
                        "out_subdir": {"type": "string", "default": "t1_mutated"},
                    },
                },
            },
            {
                "name": "export_scene_target",
                "description": "Export a built scene to a simulator target (nav2, mujoco, heightmap16, obj, usd, isaacsim) with round-trip verification.",
                "inputSchema": {
                    "type": "object",
                    "required": ["scene_key", "target"],
                    "properties": {
                        "scene_key": {"type": "string"},
                        "target": {"type": "string"},
                        "out_subdir": {"type": "string"},
                    },
                },
            },
            {
                "name": "render_scene_views",
                "description": "Render 5 canonical Cycles views (BEV full, physics-only, 3D diorama, junction close-up, robot eye-level) from scene.usdc and run Gate 4 visual audit.",
                "inputSchema": {
                    "type": "object",
                    "required": ["scene_key"],
                    "properties": {
                        "scene_key": {"type": "string"},
                        "weather": {"type": "string", "enum": ["clear_alpine", "golden_raking", "overcast_mist", "alpine_blizzard"], "default": "clear_alpine"},
                        "samples": {"type": "integer", "minimum": 16, "maximum": 128, "default": 48},
                    },
                },
            },
            {
                "name": "generate_embodied_tasks",
                "description": "Synthesize Task 01 (All-Terrain), Task 02 (Dynamic Wild VLN T0->T1), and Task 03 (Mobile Manipulation) with 6-DoF trajectories and closed-loop terramechanics slip rollouts.",
                "inputSchema": {
                    "type": "object",
                    "required": ["scene_key"],
                    "properties": {
                        "scene_key": {"type": "string"},
                        "run_rollouts": {"type": "boolean", "default": True},
                    },
                },
            },
            {
                "name": "sim_init_greybox",
                "description": "Phase 1 (Design): Initialize a fast low-poly Greybox blockout (0.40 m terrain + contour rings + bright route ribbons + color-coded semantic proxy anchors) in live Isaac Sim for rapid multi-view layout design before high-poly lifting.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "size_m": {"type": "number", "default": 64.0, "minimum": 24.0, "maximum": 128.0},
                        "dem_id": {"type": "string", "description": "Bundled DEM ID (prefer dem_03_glacial_basin or dem_05_scree_gully for dramatic relief)."},
                        "biome": {"type": "string", "default": "alpine"},
                        "seed": {"type": "integer", "default": 20261208},
                        "mode": {"type": "string", "enum": ["dem", "blank_square"], "default": "dem"},
                        "embodiment": {"type": "string"},
                        "difficulty": {"type": ["string", "number"]},
                    },
                },
            },
            {
                "name": "sim_capture_multiview",
                "description": "Capture a labeled 2x2 Multi-View Contact Sheet (Top-Down BEV, Uphill 3D Overview, Opposite 3D Angle, Trail Eye-Level) directly from live Isaac Sim and return it as a native MCP image block for rapid layout audit.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "modality": {"type": "string", "enum": ["rgb", "semantic"], "default": "rgb"},
                        "width": {"type": "integer", "default": 560, "minimum": 320, "maximum": 960},
                        "height": {"type": "integer", "default": 340, "minimum": 200, "maximum": 600},
                    },
                },
            },
            {
                "name": "layout_list_anchors",
                "description": "List all current Greybox routes (with length & max grade/cross-slope) and semantic LayoutAnchors (with x, y, z, local slope, and edge_sdf_m).",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "layout_upsert_anchor",
                "description": "Add, move, resize, or rotate a semantic LayoutAnchor in the Greybox layout and hot-reload Isaac Sim (< 0.5 s). Kinds: camp, puddle, mud, boulder_cluster, tree_grove, boardwalk, signpost, cairn, supply_box, fallen_log.",
                "inputSchema": {
                    "type": "object",
                    "required": ["anchor_id", "kind", "xy"],
                    "properties": {
                        "anchor_id": {"type": "string"},
                        "kind": {
                            "type": "string",
                            "enum": ["camp", "puddle", "mud", "boulder_cluster", "tree_grove", "boardwalk", "signpost", "cairn", "supply_box", "fallen_log"],
                        },
                        "xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "radius_m": {"type": "number", "default": 2.5},
                        "yaw_deg": {"type": "number", "default": 0.0},
                        "count": {"type": "integer", "default": 5},
                        "label": {"type": "string"},
                    },
                },
            },
            {
                "name": "layout_remove_anchor",
                "description": "Remove a LayoutAnchor by anchor_id from the Greybox layout and hot-reload Isaac Sim.",
                "inputSchema": {
                    "type": "object",
                    "required": ["anchor_id"],
                    "properties": {"anchor_id": {"type": "string"}},
                },
            },
            {
                "name": "layout_update_route",
                "description": "Update a route's control points or half-width in the Greybox layout and fast-rebuild the blockout in Isaac Sim.",
                "inputSchema": {
                    "type": "object",
                    "required": ["route_name", "control_points_xy"],
                    "properties": {
                        "route_name": {"type": "string"},
                        "control_points_xy": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, "minItems": 2},
                        "half_width_m": {"type": "number"},
                        "bench_flatten": {"type": "number"},
                    },
                },
            },
            {
                "name": "sim_lift_to_highpoly",
                "description": "Phase 2 (Asset Lift): Replace all approved low-poly Greybox proxies and routes with full 0.10 m high-poly procedural geometry, D8 hydrology, 5-layer PBR + Contact-AO, geological skirt, and Clearance Solver, hot-reloading into live Isaac Sim for Phase 3 Active-Vision Polish.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "sim_init_world",
                "description": "Initialize or reset the persistent background Isaac Sim world with a square metric block (default 64x64 m) from either a blank sandbox or a real USGS DEM (or load an existing scene_key). Automatically registers scene_key='live'.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "size_m": {"type": "number", "default": 64.0, "minimum": 24.0, "maximum": 128.0},
                        "dem_id": {"type": "string", "description": "Optional bundled DEM ID (e.g. dem_03_glacial_basin, dem_05_scree_gully). Omit for a clean blank square sandbox."},
                        "biome": {"type": "string", "default": "alpine"},
                        "seed": {"type": "integer", "default": 20261208},
                        "mode": {"type": "string", "enum": ["blank_square", "dem"], "default": "blank_square"},
                        "embodiment": {"type": "string"},
                        "difficulty": {"type": ["string", "number"]},
                        "from_scene_key": {"type": "string", "description": "Optional existing scene_key from build_scene to push straight into live Isaac Sim."},
                    },
                },
            },
            {
                "name": "sim_status",
                "description": "Inspect live background Isaac Sim status, world dimensions, relief, edit version, and current 6-DoF observer camera pose.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "camera_set_pose",
                "description": "Set the live Isaac Sim observer camera position (eye_xyz) and orientation via look_at_xyz or yaw_deg/pitch_deg and fov_deg.",
                "inputSchema": {
                    "type": "object",
                    "required": ["eye_xyz"],
                    "properties": {
                        "eye_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "look_at_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "yaw_deg": {"type": "number"},
                        "pitch_deg": {"type": "number"},
                        "fov_deg": {"type": "number", "default": 60.0},
                    },
                },
            },
            {
                "name": "camera_move",
                "description": "Move and rotate the live Isaac Sim observer camera relative to its current heading (forward, right, up in meters; d_yaw, d_pitch in degrees).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "forward_m": {"type": "number", "default": 0.0},
                        "right_m": {"type": "number", "default": 0.0},
                        "up_m": {"type": "number", "default": 0.0},
                        "d_yaw_deg": {"type": "number", "default": 0.0},
                        "d_pitch_deg": {"type": "number", "default": 0.0},
                        "keep_above_ground": {"type": "boolean", "default": True},
                    },
                },
            },
            {
                "name": "camera_snap_view",
                "description": "Snap the live observer camera to a semantic viewpoint: overview (uphill 3D), topdown, route_eye (robot eye-level along trail), junction, or orbit around target_xy.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["overview", "topdown", "route_eye", "junction", "orbit"], "default": "overview"},
                        "route_name": {"type": "string"},
                        "station_frac": {"type": "number", "default": 0.30},
                        "eye_height_m": {"type": "number", "default": 0.65},
                        "target_xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "azimuth_deg": {"type": "number", "default": 225.0},
                        "elevation_deg": {"type": "number", "default": 32.0},
                        "distance_m": {"type": "number", "default": 16.0},
                    },
                },
            },
            {
                "name": "camera_capture",
                "description": "Capture live RGB, metric Depth (meters + colorized preview), and per-pixel Semantic Segmentation (with class legend & center-ROI percentages) from the active Isaac Sim observer camera.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "modalities": {
                            "type": "array",
                            "items": {"type": "string", "enum": ["rgb", "depth", "semantic"]},
                            "default": ["rgb", "depth", "semantic"],
                        },
                        "width": {"type": "integer", "default": 800, "minimum": 320, "maximum": 1920},
                        "height": {"type": "integer", "default": 480, "minimum": 240, "maximum": 1080},
                        "return_images": {"type": "boolean", "default": True},
                    },
                },
            },
            {
                "name": "world_edit_region",
                "description": "Surgically edit a circular region of the live square world and hot-reload Isaac Sim immediately (clear_obstacles, sculpt_hill, sculpt_gully, flatten, add_puddle, add_mud, add_boulders, add_trees, add_shrubs).",
                "inputSchema": {
                    "type": "object",
                    "required": ["center_xy", "radius_m", "action"],
                    "properties": {
                        "center_xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "radius_m": {"type": "number", "minimum": 0.8, "maximum": 28.0},
                        "action": {
                            "type": "string",
                            "enum": [
                                "clear_obstacles",
                                "sculpt_hill",
                                "sculpt_gully",
                                "flatten",
                                "add_puddle",
                                "add_mud",
                                "add_boulders",
                                "add_trees",
                                "add_shrubs",
                            ],
                        },
                        "delta_z_m": {"type": "number", "default": 1.8},
                        "count": {"type": "integer", "default": 6},
                    },
                },
            },
            {
                "name": "world_place_prop",
                "description": "Place a semantic field structure or task prop flush onto the live terrain and hot-reload Isaac Sim (boardwalk, signpost, cairn, supply_box, fallen_log).",
                "inputSchema": {
                    "type": "object",
                    "required": ["kind", "xy"],
                    "properties": {
                        "kind": {"type": "string", "enum": ["boardwalk", "signpost", "cairn", "supply_box", "fallen_log"]},
                        "xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "yaw_deg": {"type": "number", "default": 0.0},
                    },
                },
            },
            {
                "name": "world_set_lighting",
                "description": "Adjust live Isaac Sim UsdLux sun azimuth/elevation/intensity and sky dome fill in real time without rebuilding geometry. Note UsdLux physical units: sun_intensity defaults to 3400 (recommended 2000-6000), sky_intensity defaults to 620 (recommended 350-1200).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sun_azimuth_deg": {"type": "number", "default": 315.0, "description": "Sun compass azimuth in degrees [0..360]."},
                        "sun_elevation_deg": {"type": "number", "default": 36.0, "minimum": 8.0, "maximum": 80.0, "description": "Sun altitude angle above horizon in degrees (20-30 for raking shadows)."},
                        "sun_intensity": {"type": "number", "default": 3400.0, "minimum": 800.0, "maximum": 10000.0, "description": "UsdLux DistantLight intensity (default 3400; do not use Blender 1-5 scale)."},
                        "sky_intensity": {"type": "number", "default": 620.0, "minimum": 150.0, "maximum": 2500.0, "description": "UsdLux DomeLight sky fill intensity (default 620)."},
                    },
                },
            },
        ]

    def invoke(self, tool_name: str, arguments: dict[str, Any] | None = None) -> ToolResponse:
        """Dispatch any registered tool safely, catching all exceptions into ToolResponse."""
        self.call_count += 1
        handler = self._handlers.get(tool_name)
        if handler is None:
            return ToolResponse(
                ok=False,
                tool=tool_name,
                error=f"Unknown tool '{tool_name}'. Available: {sorted(self._handlers)}",
            )
        try:
            return handler(**(arguments or {}))
        except Exception as exc:
            return ToolResponse(ok=False, tool=tool_name, error=f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Concrete Tool Implementations
    # ------------------------------------------------------------------

    def tool_list_dems(self) -> ToolResponse:
        patches = self._bank.list_patches()
        return ToolResponse(ok=True, tool="list_dems", data={"dems": patches, "count": len(patches)})

    def tool_retrieve_dem(
        self,
        *,
        biome: str | None = None,
        min_relief_m: float | None = None,
        max_relief_m: float | None = None,
        max_slope_p90_deg: float | None = None,
        strict: bool = False,
    ) -> ToolResponse:
        patch = self._bank.retrieve(
            biome=biome,
            min_relief_m=min_relief_m,
            max_relief_m=max_relief_m,
            max_slope_p90_deg=max_slope_p90_deg,
            strict=strict,
        )
        return ToolResponse(
            ok=True,
            tool="retrieve_dem",
            data={
                "dem_id": patch.dem_id,
                "width_m": patch.width_m,
                "height_m": patch.height_m,
                "spacing_m": patch.spacing_m,
                "biome_tags": list(patch.biome_tags),
                "stats": dict(patch.stats),
            },
        )

    def tool_list_presets(self) -> ToolResponse:
        return ToolResponse(
            ok=True,
            tool="list_presets",
            data={
                "world_presets": list_presets(),
                "embodiments": list_embodiment_presets(),
                "exporters": EXPORTER_REGISTRY.list_exporters(),
            },
        )

    def tool_load_preset(
        self,
        *,
        name: str,
        embodiment: str | None = None,
        difficulty: float | str | None = None,
    ) -> ToolResponse:
        plan = load_preset(name)
        if embodiment is not None:
            plan = apply_embodiment(plan, embodiment)
        if difficulty is not None:
            plan = apply_difficulty(plan, difficulty)
        return ToolResponse(ok=True, tool="load_preset", data={"plan": plan.to_dict()})

    def _resolve_envelope(self, embodiment: str | dict[str, Any] | None) -> RobotEnvelope:
        if embodiment is None:
            return RobotEnvelope()
        if isinstance(embodiment, str):
            return get_embodiment_envelope(embodiment)
        return RobotEnvelope.from_dict(embodiment)

    def tool_plan_route_astar(
        self,
        *,
        dem_id: str,
        start_xy: list[float],
        goal_xy: list[float],
        embodiment: str | dict[str, Any] | None = None,
        name: str = "Main",
        tier: str = "primary",
        half_width_m: float = 1.05,
        bench_flatten: float = 0.78,
        biome: str = "alpine",
    ) -> ToolResponse:
        env = self._resolve_envelope(embodiment)
        spec, res = synthesize_route_astar(
            dem_id,
            env,
            (float(start_xy[0]), float(start_xy[1])),
            (float(goal_xy[0]), float(goal_xy[1])),
            name=name,
            tier=tier,
            half_width_m=float(half_width_m),
            bench_flatten=float(bench_flatten),
            biome=biome,
        )
        if spec is None:
            return ToolResponse(
                ok=False,
                tool="plan_route_astar",
                data={"astar": res.to_summary_dict()},
                error=f"No kinodynamic path found on {dem_id}: {res.reason}",
            )
        return ToolResponse(
            ok=True,
            tool="plan_route_astar",
            data={"route": asdict(spec), "astar": res.to_summary_dict()},
        )

    def tool_synthesize_network(
        self,
        *,
        dem_id: str,
        embodiment: str | dict[str, Any] | None = None,
        num_branches: int = 3,
        biome: str = "alpine",
    ) -> ToolResponse:
        env = self._resolve_envelope(embodiment)
        routes, summaries = synthesize_network_for_dem(
            dem_id,
            env,
            num_branches=int(num_branches),
            biome=biome,
        )
        if not routes:
            return ToolResponse(
                ok=False,
                tool="synthesize_network",
                data={"summaries": summaries},
                error=f"Could not synthesize kinodynamic network on {dem_id}",
            )
        return ToolResponse(
            ok=True,
            tool="synthesize_network",
            data={"routes": [asdict(r) for r in routes], "summaries": summaries},
        )

    def tool_validate_plan(self, *, plan: dict[str, Any]) -> ToolResponse:
        issues = validate_world_plan_dict(plan)
        has_err = any(it.get("severity") == "error" for it in issues)
        return ToolResponse(
            ok=not has_err,
            tool="validate_plan",
            data={"valid": not has_err, "issue_count": len(issues)},
            issues=issues,
        )

    def tool_apply_plan_patch(
        self,
        *,
        plan: dict[str, Any],
        ops: list[dict[str, Any]],
        allow_embodiment_edit: bool = False,
    ) -> ToolResponse:
        patched, issues = apply_plan_patch(
            plan,
            ops,
            allow_embodiment_edit=allow_embodiment_edit,
            validate=True,
        )
        if patched is None:
            return ToolResponse(
                ok=False,
                tool="apply_plan_patch",
                data={"applied": False},
                issues=issues,
                error="One or more patch operations were rejected or produced an invalid WorldPlan",
            )
        return ToolResponse(
            ok=True,
            tool="apply_plan_patch",
            data={"applied": True, "plan": patched.to_dict()},
        )

    def tool_build_scene(
        self,
        *,
        plan: dict[str, Any],
        seed: int = 20261208,
        out_subdir: str = "draft",
        render_maps: bool = False,
        export_usd: bool = False,
    ) -> ToolResponse:
        val_issues = validate_world_plan_dict(plan)
        if any(it.get("severity") == "error" for it in val_issues):
            return ToolResponse(
                ok=False,
                tool="build_scene",
                issues=val_issues,
                error="WorldPlan failed pre-build schema validation",
            )
        wp = WorldPlan.from_dict(plan)
        out_dir = self.work_dir / Path(out_subdir).name
        res = generate_and_export(
            wp,
            out_dir,
            seed=int(seed),
            render_maps=bool(render_maps),
            export_usd_file=bool(export_usd),
        )
        scene: SceneData = res["scene"]
        scene_key = f"{scene.scene_id}:{out_dir.name}"
        self.scenes[scene_key] = scene
        self.scene_dirs[scene_key] = out_dir

        return ToolResponse(
            ok=True,
            tool="build_scene",
            data={
                "scene_key": scene_key,
                "scene_id": scene.scene_id,
                "out_subdir": out_dir.name,
                "static_passed": res["report"].passed,
                "timings_ms": res["timings_ms"],
                "files": {k: Path(v).name for k, v in res["files"].items()},
            },
        )

    def tool_critique_scene(
        self,
        *,
        scene_key: str,
        strict_craft: bool = False,
        render_card: bool = False,
    ) -> ToolResponse:
        scene = self.scenes.get(scene_key)
        if scene is None:
            return ToolResponse(ok=False, tool="critique_scene", error=f"Unknown scene_key '{scene_key}'")

        report = critique_scene(scene, strict_craft=bool(strict_craft))
        self.critics[scene_key] = report

        out_dir = self.scene_dirs[scene_key]
        card_json = out_dir / "scene_card.json"
        card_json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

        extra_files: dict[str, str] = {"scene_card_json": card_json.name}
        if render_card:
            card_png = render_scene_card_png(scene, report, out_dir / "scene_card.png")
            tf = compute_cost_field_for_scene(scene, plan_spacing_m=0.50)
            cost_png = render_cost_field_map(
                tf,
                out_dir / "traversability_cost.png",
                paths_xy=[(r.name, r.xy_m) for r in scene.routes],
                title=f"{scene.scene_id} — 2.5D Kinodynamic Cost Field",
            )
            extra_files["scene_card_png"] = card_png.name
            extra_files["traversability_cost_png"] = cost_png.name

        return ToolResponse(
            ok=True,
            tool="critique_scene",
            data={
                "scene_key": scene_key,
                "passed": report.passed,
                "gate_status": report.gate_status,
                "error_count": report.error_count,
                "warning_count": report.warning_count,
                "scene_card": report.scene_card,
                "astar_routes": report.astar_routes,
                "files": extra_files,
            },
            issues=[i.to_dict() for i in report.issues],
        )

    def tool_mutate_scene_t1(
        self,
        *,
        scene_key: str,
        kind: str = "fallen_log_blockage",
        route_name: str | None = None,
        station_frac: float = 0.50,
        mutation_seed: int = 99173,
        out_subdir: str = "t1_mutated",
    ) -> ToolResponse:
        t0_scene = self.scenes.get(scene_key)
        if t0_scene is None:
            return ToolResponse(ok=False, tool="mutate_scene_t1", error=f"Unknown scene_key '{scene_key}'")

        t1_scene, mut_rep = mutate_scene_t1(
            t0_scene,
            kind=kind,
            route_name=route_name,
            station_frac=float(station_frac),
            mutation_seed=int(mutation_seed),
        )
        out_dir = self.work_dir / Path(out_subdir).name
        export_field_ir(t1_scene, out_dir)
        mut_json = out_dir / "mutation_report.json"
        mut_json.write_text(json.dumps(mut_rep.to_dict(), indent=2) + "\n", encoding="utf-8")

        t1_key = f"{t1_scene.scene_id}:{out_dir.name}"
        self.scenes[t1_key] = t1_scene
        self.scene_dirs[t1_key] = out_dir

        return ToolResponse(
            ok=True,
            tool="mutate_scene_t1",
            data={
                "t1_scene_key": t1_key,
                "out_subdir": out_dir.name,
                "mutation": mut_rep.to_dict(),
            },
        )

    def tool_export_scene_target(
        self,
        *,
        scene_key: str,
        target: str,
        out_subdir: str | None = None,
    ) -> ToolResponse:
        scene = self.scenes.get(scene_key)
        if scene is None:
            return ToolResponse(ok=False, tool="export_scene_target", error=f"Unknown scene_key '{scene_key}'")
        exp = EXPORTER_REGISTRY.get(target)
        base_dir = self.scene_dirs[scene_key]
        out_dir = base_dir / f"export_{exp.name}" if out_subdir is None else (self.work_dir / Path(out_subdir).name)
        extra_opts: dict[str, Any] = {}
        if exp.name == "usd":
            extra_opts["field_ir_dir"] = base_dir
        res = exp.export(scene, out_dir, **extra_opts)
        return ToolResponse(
            ok=res.passed,
            tool="export_scene_target",
            data={
                "exporter": exp.name,
                "passed": res.passed,
                "files": {k: Path(v).name for k, v in res.files.items()},
                "metrics": res.metrics,
                "checks": [asdict(c) for c in res.checks],
            },
        )

    def tool_render_scene_views(
        self,
        *,
        scene_key: str,
        weather: str = "clear_alpine",
        samples: int = 48,
    ) -> ToolResponse:
        scene = self.scenes.get(scene_key)
        if scene is None:
            return ToolResponse(ok=False, tool="render_scene_views", error=f"Unknown scene_key '{scene_key}'")
        base_dir = self.scene_dirs[scene_key]
        usd_path = base_dir / "scene.usdc"
        if not usd_path.is_file():
            # Automatically compile USD stage first if not yet exported
            usd_exp = EXPORTER_REGISTRY.get("usd")
            ex = usd_exp.export(scene, base_dir, field_ir_dir=base_dir)
            if not ex.passed or not usd_path.is_file():
                return ToolResponse(
                    ok=False,
                    tool="render_scene_views",
                    error="Could not compile scene.usdc prior to Cycles rendering",
                )
        res = render_usd_views(base_dir, weather=weather, samples=int(samples))
        return ToolResponse(
            ok=res.ok,
            tool="render_scene_views",
            data=res.to_dict(),
            error=res.error,
        )

    def tool_generate_embodied_tasks(
        self,
        *,
        scene_key: str,
        run_rollouts: bool = True,
    ) -> ToolResponse:
        scene = self.scenes.get(scene_key)
        if scene is None:
            return ToolResponse(ok=False, tool="generate_embodied_tasks", error=f"Unknown scene_key '{scene_key}'")
        base_dir = self.scene_dirs[scene_key]
        tasks_dir = base_dir / "tasks"
        pack = generate_embodied_task_pack(scene, out_dir=tasks_dir, run_rollouts=bool(run_rollouts))
        return ToolResponse(
            ok=True,
            tool="generate_embodied_tasks",
            data={
                "scene_key": scene_key,
                "out_subdir": "tasks",
                "files": {"tasks_json": "tasks.json", "trajectories_npz": "trajectories.npz"},
                "pack": pack,
            },
        )

    # ------------------------------------------------------------------
    # Live Persistent Isaac Sim + Greybox-to-Highpoly + Active Camera Tools
    # ------------------------------------------------------------------

    def tool_sim_init_greybox(
        self,
        *,
        size_m: float = 64.0,
        dem_id: str | None = None,
        biome: str = "alpine",
        seed: int = 20261208,
        mode: str = "dem",
        embodiment: str | None = None,
        difficulty: str | float | None = None,
    ) -> ToolResponse:
        with self._sim_lock:
            info = self.sim.init_greybox(
                size_m=float(size_m),
                dem_id=dem_id,
                biome=biome,
                seed=int(seed),
                mode=mode,
                embodiment=embodiment,
                difficulty=difficulty,
            )
            self._sync_live_scene_key()
        info["scene_key"] = "live"
        return ToolResponse(ok=True, tool="sim_init_greybox", data=info)

    def tool_sim_capture_multiview(
        self,
        *,
        modality: str = "rgb",
        width: int = 560,
        height: int = 340,
    ) -> ToolResponse:
        with self._sim_lock:
            res = self.sim.capture_multiview(modality=modality, width=int(width), height=int(height))
            self._sync_live_scene_key()
        sheet = res["sheet_path"]
        return ToolResponse(
            ok=True,
            tool="sim_capture_multiview",
            data={
                "phase": res["phase"],
                "modality": res["modality"],
                "sheet_file": Path(sheet).name,
                "views": res["views"],
                "_mcp_images": [sheet],
            },
        )

    def tool_layout_list_anchors(self) -> ToolResponse:
        with self._sim_lock:
            info = self.sim.layout_list_anchors()
        return ToolResponse(ok=True, tool="layout_list_anchors", data=info)

    def tool_layout_upsert_anchor(
        self,
        *,
        anchor_id: str,
        kind: str,
        xy: list[float],
        radius_m: float = 2.5,
        yaw_deg: float = 0.0,
        count: int = 5,
        label: str = "",
    ) -> ToolResponse:
        with self._sim_lock:
            info = self.sim.layout_upsert_anchor(
                anchor_id=anchor_id,
                kind=kind,
                xy=xy,
                radius_m=float(radius_m),
                yaw_deg=float(yaw_deg),
                count=int(count),
                label=label,
            )
            self._sync_live_scene_key()
        return ToolResponse(ok=True, tool="layout_upsert_anchor", data=info)

    def tool_layout_remove_anchor(self, *, anchor_id: str) -> ToolResponse:
        with self._sim_lock:
            info = self.sim.layout_remove_anchor(anchor_id)
            self._sync_live_scene_key()
        return ToolResponse(ok=True, tool="layout_remove_anchor", data=info)

    def tool_layout_update_route(
        self,
        *,
        route_name: str,
        control_points_xy: list[list[float]],
        half_width_m: float | None = None,
        bench_flatten: float | None = None,
    ) -> ToolResponse:
        with self._sim_lock:
            info = self.sim.layout_update_route(
                route_name=route_name,
                control_points_xy=control_points_xy,
                half_width_m=half_width_m,
                bench_flatten=bench_flatten,
            )
            self._sync_live_scene_key()
        return ToolResponse(ok=True, tool="layout_update_route", data=info)

    def tool_sim_lift_to_highpoly(self) -> ToolResponse:
        with self._sim_lock:
            info = self.sim.lift_to_highpoly()
            self._sync_live_scene_key()
        info["scene_key"] = "live"
        return ToolResponse(ok=True, tool="sim_lift_to_highpoly", data=info)

    def tool_sim_init_world(
        self,
        *,
        size_m: float = 64.0,
        dem_id: str | None = None,
        biome: str = "alpine",
        seed: int = 20261208,
        mode: str = "blank_square",
        embodiment: str | None = None,
        difficulty: str | float | None = None,
        from_scene_key: str | None = None,
    ) -> ToolResponse:
        with self._sim_lock:
            if from_scene_key is not None:
                sc = self.scenes.get(from_scene_key)
                if sc is None:
                    return ToolResponse(ok=False, tool="sim_init_world", error=f"Unknown scene_key '{from_scene_key}'")
                info = self.sim.load_scene_into_sim(sc)
            else:
                info = self.sim.init_world(
                    size_m=float(size_m),
                    dem_id=dem_id,
                    biome=biome,
                    seed=int(seed),
                    mode=mode,
                    embodiment=embodiment,
                    difficulty=difficulty,
                )
            self._sync_live_scene_key()
        info["scene_key"] = "live"
        return ToolResponse(ok=True, tool="sim_init_world", data=info)

    def tool_sim_status(self) -> ToolResponse:
        with self._sim_lock:
            st = self.sim.status()
            self._sync_live_scene_key()
        st["scene_key"] = "live" if self.sim.initialized else None
        return ToolResponse(ok=True, tool="sim_status", data=st)

    def tool_camera_set_pose(
        self,
        *,
        eye_xyz: list[float],
        look_at_xyz: list[float] | None = None,
        yaw_deg: float | None = None,
        pitch_deg: float | None = None,
        fov_deg: float | None = None,
    ) -> ToolResponse:
        with self._sim_lock:
            pose = self.sim.camera_set_pose(
                eye_xyz=eye_xyz,
                look_at_xyz=look_at_xyz,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                fov_deg=fov_deg,
            )
            self._sync_live_scene_key()
        return ToolResponse(ok=True, tool="camera_set_pose", data={"camera": pose})

    def tool_camera_move(
        self,
        *,
        forward_m: float = 0.0,
        right_m: float = 0.0,
        up_m: float = 0.0,
        d_yaw_deg: float = 0.0,
        d_pitch_deg: float = 0.0,
        keep_above_ground: bool = True,
    ) -> ToolResponse:
        with self._sim_lock:
            pose = self.sim.camera_move(
                forward_m=float(forward_m),
                right_m=float(right_m),
                up_m=float(up_m),
                d_yaw_deg=float(d_yaw_deg),
                d_pitch_deg=float(d_pitch_deg),
                keep_above_ground=bool(keep_above_ground),
            )
            self._sync_live_scene_key()
        return ToolResponse(ok=True, tool="camera_move", data={"camera": pose})

    def tool_camera_snap_view(
        self,
        *,
        mode: str = "overview",
        route_name: str | None = None,
        station_frac: float = 0.30,
        eye_height_m: float = 0.65,
        target_xy: list[float] | None = None,
        azimuth_deg: float = 225.0,
        elevation_deg: float = 32.0,
        distance_m: float = 16.0,
    ) -> ToolResponse:
        with self._sim_lock:
            pose = self.sim.camera_snap_view(
                mode=mode,
                route_name=route_name,
                station_frac=float(station_frac),
                eye_height_m=float(eye_height_m),
                target_xy=target_xy,
                azimuth_deg=float(azimuth_deg),
                elevation_deg=float(elevation_deg),
                distance_m=float(distance_m),
            )
            self._sync_live_scene_key()
        return ToolResponse(ok=True, tool="camera_snap_view", data={"mode": mode, "camera": pose})

    def tool_camera_capture(
        self,
        *,
        modalities: list[str] | None = None,
        width: int = 800,
        height: int = 480,
        return_images: bool = True,
    ) -> ToolResponse:
        with self._sim_lock:
            res = self.sim.camera_capture(
                modalities=modalities,
                width=int(width),
                height=int(height),
            )
            self._sync_live_scene_key()
        files = res.get("files", {})
        img_paths: list[str] = []
        if return_images:
            for key in ("rgb", "depth_vis", "semantic_vis"):
                if key in files:
                    img_paths.append(files[key])
        payload: dict[str, Any] = {
            "telemetry": res.get("telemetry", {}),
            "files": {k: Path(v).name for k, v in files.items()},
        }
        if img_paths:
            payload["_mcp_images"] = img_paths
        return ToolResponse(ok=True, tool="camera_capture", data=payload)

    def tool_world_edit_region(
        self,
        *,
        center_xy: list[float],
        radius_m: float,
        action: str,
        delta_z_m: float = 1.8,
        count: int = 6,
    ) -> ToolResponse:
        with self._sim_lock:
            res = self.sim.edit_region(
                center_xy=(float(center_xy[0]), float(center_xy[1])),
                radius_m=float(radius_m),
                action=action,
                delta_z_m=float(delta_z_m),
                count=int(count),
            )
            self._sync_live_scene_key()
        res["scene_key"] = "live"
        return ToolResponse(ok=True, tool="world_edit_region", data=res)

    def tool_world_place_prop(
        self,
        *,
        kind: str,
        xy: list[float],
        yaw_deg: float = 0.0,
    ) -> ToolResponse:
        with self._sim_lock:
            res = self.sim.place_prop(
                kind=kind,
                xy=(float(xy[0]), float(xy[1])),
                yaw_deg=float(yaw_deg),
            )
            self._sync_live_scene_key()
        res["scene_key"] = "live"
        return ToolResponse(ok=True, tool="world_place_prop", data=res)

    def tool_world_set_lighting(
        self,
        *,
        sun_azimuth_deg: float | None = None,
        sun_elevation_deg: float | None = None,
        sun_intensity: float | None = None,
        sky_intensity: float | None = None,
    ) -> ToolResponse:
        with self._sim_lock:
            res = self.sim.set_lighting(
                sun_azimuth_deg=sun_azimuth_deg,
                sun_elevation_deg=sun_elevation_deg,
                sun_intensity=sun_intensity,
                sky_intensity=sky_intensity,
            )
        return ToolResponse(ok=True, tool="world_set_lighting", data=res)
