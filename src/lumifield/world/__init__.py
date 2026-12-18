"""World complexity layers: D8 hydrology, terramechanics, hazards, field structures & PBR baking."""
from __future__ import annotations

from .hazards import HazardLayerResult, synthesize_environmental_hazards
from .hydrology import SURFACE_CLASS_LABELS, HydrologyTerramechanics, compute_hydrology_terramechanics
from .pbr_surface import PbrSurfaceBake, bake_pbr_terrain_surface
from .structures import StructuresResult, synthesize_field_structures

__all__ = [
    "SURFACE_CLASS_LABELS",
    "HazardLayerResult",
    "HydrologyTerramechanics",
    "PbrSurfaceBake",
    "StructuresResult",
    "bake_pbr_terrain_surface",
    "compute_hydrology_terramechanics",
    "synthesize_environmental_hazards",
    "synthesize_field_structures",
]
