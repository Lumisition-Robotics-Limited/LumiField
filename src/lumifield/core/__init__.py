"""Core math, route network evaluation, and terrain carving primitives for LumiField."""
from __future__ import annotations

from .carve import CarvedTerrain, carve_terrain
from .math_utils import (
    compute_vertex_normals,
    fbm_grid,
    ridged_grid,
    sample_barycentric,
    sample_bilinear,
    smax,
    smin,
    smooth,
    smoother,
    terrain_slope_grad,
    triplanar_uv,
    unit_vec,
)
from .routes import Route, build_routes, detect_junctions, evaluate_routes

__all__ = [
    # math_utils
    "compute_vertex_normals",
    "fbm_grid",
    "ridged_grid",
    "sample_barycentric",
    "sample_bilinear",
    "smax",
    "smin",
    "smooth",
    "smoother",
    "terrain_slope_grad",
    "triplanar_uv",
    "unit_vec",
    # routes
    "Route",
    "build_routes",
    "detect_junctions",
    "evaluate_routes",
    # carve
    "CarvedTerrain",
    "carve_terrain",
]
