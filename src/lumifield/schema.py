"""Shared data contracts for LumiField (Z-up, metric metersPerUnit = 1.0)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np


@dataclass
class DemPatch:
    """A geo-anonymized metric DEM tile (zero lat/lon, CRS, or place names).

    Grid convention:
      - ``heights_m`` has shape ``(ny, nx)`` with dtype ``float32``.
      - Row 0 corresponds to ``y = 0.0`` (south); col 0 corresponds to ``x = 0.0`` (west).
      - All coordinates and elevations are local metric Z-up.
    """

    dem_id: str
    heights_m: np.ndarray
    spacing_m: float
    width_m: float
    height_m: float
    biome_tags: tuple[str, ...] = ()
    stats: dict[str, float] = field(default_factory=dict)
    source_license: str = "Public Domain"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TerrainPrior:
    """Resampled (typically 0.10 m cubic-spline) metric topography ready for carving."""

    dem_id: str
    heights_m: np.ndarray
    base_heights_m: np.ndarray
    spacing_m: float
    width_m: float
    height_m: float
    slope_deg: np.ndarray
    grad_x: np.ndarray
    grad_y: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RobotEnvelope:
    """Embodiment clearance and traversability limits used for static verification."""

    footprint_width_m: float = 0.65
    footprint_length_m: float = 0.96
    max_grade_deg: float = 22.0
    max_cross_slope_deg: float = 15.0
    step_over_height_m: float = 0.15
    clearance_margin_m: float = 0.15

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RobotEnvelope":
        return cls(
            footprint_width_m=float(data.get("footprint_width_m", 0.65)),
            footprint_length_m=float(data.get("footprint_length_m", 0.96)),
            max_grade_deg=float(data.get("max_grade_deg", 22.0)),
            max_cross_slope_deg=float(data.get("max_cross_slope_deg", 15.0)),
            step_over_height_m=float(data.get("step_over_height_m", 0.15)),
            clearance_margin_m=float(data.get("clearance_margin_m", 0.15)),
        )


@dataclass
class RouteSpec:
    """Declarative specification for one trail branch in local metric coordinates."""

    name: str
    label: str
    tier: str
    control_points_xy: list[list[float]]
    half_width_m: float = 1.05
    width_profile: list[list[float]] | None = None
    wear: float = 0.80
    bench_flatten: float = 0.65
    is_loop: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RouteSpec":
        wp = data.get("width_profile")
        return cls(
            name=str(data["name"]),
            label=str(data.get("label", data["name"])),
            tier=str(data.get("tier", "primary")),
            control_points_xy=[[float(p[0]), float(p[1])] for p in data["control_points_xy"]],
            half_width_m=float(data.get("half_width_m", 1.05)),
            width_profile=[[float(a), float(b)] for a, b in wp] if wp is not None else None,
            wear=float(data.get("wear", 0.80)),
            bench_flatten=float(data.get("bench_flatten", 0.65)),
            is_loop=bool(data.get("is_loop", False)),
        )


@dataclass
class PoiZoneSpec:
    """Semantic functional zone on the DEM (camp clearing, fork area, pass, etc.)."""

    name: str
    kind: str
    center_xy: list[float]
    radius_m: float
    flatten_strength: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PoiZoneSpec":
        return cls(
            name=str(data["name"]),
            kind=str(data.get("kind", "clearing")),
            center_xy=[float(data["center_xy"][0]), float(data["center_xy"][1])],
            radius_m=float(data.get("radius_m", 3.0)),
            flatten_strength=float(data.get("flatten_strength", 0.0)),
        )


@dataclass
class ObstacleRecipe:
    """Declarative counts and toggles for rocks, roots, logs, and vegetation scatter."""

    rock_density: float = 1.0
    cluster_count: int = 8
    bedrock_sheets: int = 2
    root_complexes: int = 8
    fallen_logs: int = 6
    tree_count: int = 120
    shrub_count: int = 180
    tussock_count: int = 600
    pebble_count: int = 1200
    twig_count: int = 800
    include_snow_caps: bool = True
    include_ice_patches: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ObstacleRecipe":
        return cls(
            rock_density=float(data.get("rock_density", 1.0)),
            cluster_count=int(data.get("cluster_count", 8)),
            bedrock_sheets=int(data.get("bedrock_sheets", 2)),
            root_complexes=int(data.get("root_complexes", 8)),
            fallen_logs=int(data.get("fallen_logs", 6)),
            tree_count=int(data.get("tree_count", 120)),
            shrub_count=int(data.get("shrub_count", 180)),
            tussock_count=int(data.get("tussock_count", 600)),
            pebble_count=int(data.get("pebble_count", 1200)),
            twig_count=int(data.get("twig_count", 800)),
            include_snow_caps=bool(data.get("include_snow_caps", True)),
            include_ice_patches=bool(data.get("include_ice_patches", False)),
        )


@dataclass
class WorldPlan:
    """Declarative scene specification binding a DEM patch, routes, zones, and obstacles.

    External planners or manual authoring produce this contract; LumiField v0.1
    executes it deterministically without bundling automatic cost-field pathfinding.
    """

    plan_id: str
    dem_id: str
    biome: str = "alpine"
    width_m: float = 96.0
    height_m: float = 64.0
    spacing_m: float = 0.10
    micro_relief_m: float = 0.08
    embodiment: RobotEnvelope = field(default_factory=RobotEnvelope)
    routes: list[RouteSpec] = field(default_factory=list)
    zones: list[PoiZoneSpec] = field(default_factory=list)
    obstacles: ObstacleRecipe = field(default_factory=ObstacleRecipe)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json() + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorldPlan":
        return cls(
            plan_id=str(data["plan_id"]),
            dem_id=str(data["dem_id"]),
            biome=str(data.get("biome", "alpine")),
            width_m=float(data.get("width_m", 96.0)),
            height_m=float(data.get("height_m", 64.0)),
            spacing_m=float(data.get("spacing_m", 0.10)),
            micro_relief_m=float(data.get("micro_relief_m", 0.08)),
            embodiment=RobotEnvelope.from_dict(data.get("embodiment", {})),
            routes=[RouteSpec.from_dict(r) for r in data.get("routes", [])],
            zones=[PoiZoneSpec.from_dict(z) for z in data.get("zones", [])],
            obstacles=ObstacleRecipe.from_dict(data.get("obstacles", {})),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "WorldPlan":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class MeshData:
    """Triangulated 3D mesh with explicit collision and physics material metadata."""

    name: str
    points: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None = None
    collision: bool = True
    material_tag: str = "rock"
    static_friction: float = 0.72
    dynamic_friction: float = 0.62


@dataclass
class InstanceLayer:
    """Instanced props separated into rigid collider layers vs zero-collision visual layers."""

    name: str
    positions: np.ndarray
    rotations_xyz: np.ndarray
    scales: np.ndarray
    proto_ids: np.ndarray
    collision: bool = False
    category: str = "visual"


@dataclass
class RouteData:
    """Evaluated route curve and slope metrics sampled on the carved DEM."""

    name: str
    label: str
    tier: str
    s_m: np.ndarray
    xy_m: np.ndarray
    z_m: np.ndarray
    half_width_m: np.ndarray
    grade_deg: np.ndarray
    cross_slope_deg: np.ndarray
    length_m: float
    in_bounds_length_m: float


@dataclass
class ClearanceViolation:
    """Record of a swept-corridor clearance conflict and solver action."""

    route_name: str
    s_m: float
    obstacle_id: str
    center_xy: list[float]
    obstacle_radius_m: float
    obstacle_height_m: float
    available_clearance_m: float
    required_clearance_m: float
    action: str


@dataclass
class SceneData:
    """Unified FieldIR intermediate representation in memory (metric Z-up)."""

    scene_id: str
    seed: int
    world_plan: WorldPlan
    width_m: float
    height_m: float
    spacing_m: float
    base_heights_m: np.ndarray
    heights_m: np.ndarray
    edge_sdf_m: np.ndarray
    wear_field: np.ndarray
    slope_deg: np.ndarray
    routes: list[RouteData] = field(default_factory=list)
    junctions: list[dict[str, Any]] = field(default_factory=list)
    meshes: dict[str, MeshData] = field(default_factory=dict)
    instances: dict[str, InstanceLayer] = field(default_factory=dict)
    rock_footprints: list[dict[str, Any]] = field(default_factory=list)
    clearance_events: list[ClearanceViolation] = field(default_factory=list)
    extra_grids: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckResult:
    """Single verification gate outcome distinguishing passed, failed, and skipped."""

    name: str
    status: Literal["passed", "failed", "skipped"]
    message: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Structured verification report written to report.json."""

    passed: bool
    checks: list[CheckResult] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "summary": self.summary,
            "checks": [asdict(c) for c in self.checks],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json() + "\n", encoding="utf-8")
        return out
