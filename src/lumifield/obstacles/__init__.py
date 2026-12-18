"""Procedural obstacles, dual-layer vegetation scatter, and swept-corridor clearance."""
from __future__ import annotations

from .clearance import (
    audit_corridor_clearance,
    corridor_distance,
    resolve_obstacle_clearance,
)
from .rocks import (
    angular_outline_xy,
    build_voronoi_bedrock_sheet,
    clip_polygon_halfplane,
    generate_obstacles,
    inset_convex_polygon,
    make_rock_mesh,
    make_tube_mesh,
    merge_mesh_list,
)
from .vegetation import generate_vegetation

__all__ = [
    "angular_outline_xy",
    "audit_corridor_clearance",
    "build_voronoi_bedrock_sheet",
    "clip_polygon_halfplane",
    "corridor_distance",
    "generate_obstacles",
    "generate_vegetation",
    "inset_convex_polygon",
    "make_rock_mesh",
    "make_tube_mesh",
    "merge_mesh_list",
    "resolve_obstacle_clearance",
]
