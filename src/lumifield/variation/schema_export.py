"""JSON Schema definition and non-throwing validator for WorldPlan contracts."""
from __future__ import annotations

from typing import Any

from ..topo.bank import OpenDemBank

WORLD_PLAN_SCHEMA_VERSION = "0.2.0"


def world_plan_json_schema() -> dict[str, Any]:
    """Return a JSON Schema (Draft 2020-12) describing ``WorldPlan.json``."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://lumisition-robotics-limited.github.io/LumiField/schemas/world_plan.v0.2.json",
        "title": "LumiField WorldPlan",
        "description": "Declarative metric Z-up outdoor world contract for LumiField.",
        "type": "object",
        "required": ["plan_id", "dem_id", "routes"],
        "additionalProperties": True,
        "properties": {
            "schema_version": {"type": "string", "default": WORLD_PLAN_SCHEMA_VERSION},
            "plan_id": {"type": "string", "minLength": 1},
            "dem_id": {"type": "string", "minLength": 1},
            "biome": {"type": "string", "minLength": 1, "default": "alpine"},
            "width_m": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1000.0},
            "height_m": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1000.0},
            "spacing_m": {"type": "number", "minimum": 0.05, "maximum": 2.0},
            "micro_relief_m": {"type": "number", "minimum": 0.0, "maximum": 0.5},
            "embodiment": {
                "type": "object",
                "properties": {
                    "footprint_width_m": {"type": "number", "minimum": 0.1, "maximum": 4.0},
                    "footprint_length_m": {"type": "number", "minimum": 0.1, "maximum": 6.0},
                    "max_grade_deg": {"type": "number", "minimum": 2.0, "maximum": 60.0},
                    "max_cross_slope_deg": {"type": "number", "minimum": 2.0, "maximum": 45.0},
                    "step_over_height_m": {"type": "number", "minimum": 0.01, "maximum": 1.0},
                    "clearance_margin_m": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                },
            },
            "routes": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["name", "control_points_xy"],
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "label": {"type": "string"},
                        "tier": {"type": "string", "enum": ["primary", "secondary", "spur", "bypass"]},
                        "control_points_xy": {
                            "type": "array",
                            "minItems": 2,
                            "items": {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 2,
                                "items": {"type": "number"},
                            },
                        },
                        "half_width_m": {"type": "number", "minimum": 0.35, "maximum": 6.0},
                        "width_profile": {
                            "type": ["array", "null"],
                            "items": {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 2,
                                "items": {"type": "number"},
                            },
                        },
                        "wear": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "bench_flatten": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "is_loop": {"type": "boolean"},
                    },
                },
            },
            "zones": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["name", "center_xy", "radius_m"],
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "kind": {"type": "string"},
                        "center_xy": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "number"},
                        },
                        "radius_m": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 30.0},
                        "flatten_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    },
                },
            },
            "obstacles": {
                "type": "object",
                "properties": {
                    "rock_density": {"type": "number", "minimum": 0.0, "maximum": 5.0},
                    "cluster_count": {"type": "integer", "minimum": 0, "maximum": 200},
                    "bedrock_sheets": {"type": "integer", "minimum": 0, "maximum": 40},
                    "root_complexes": {"type": "integer", "minimum": 0, "maximum": 100},
                    "fallen_logs": {"type": "integer", "minimum": 0, "maximum": 100},
                    "tree_count": {"type": "integer", "minimum": 0, "maximum": 2000},
                    "shrub_count": {"type": "integer", "minimum": 0, "maximum": 3000},
                    "tussock_count": {"type": "integer", "minimum": 0, "maximum": 10000},
                    "pebble_count": {"type": "integer", "minimum": 0, "maximum": 20000},
                    "twig_count": {"type": "integer", "minimum": 0, "maximum": 20000},
                    "include_snow_caps": {"type": "boolean"},
                    "include_ice_patches": {"type": "boolean"},
                },
            },
            "metadata": {"type": "object"},
        },
    }


def validate_world_plan_dict(
    data: dict[str, Any],
    *,
    check_dem_bank: bool = True,
) -> list[dict[str, Any]]:
    """Validate a raw WorldPlan dictionary against JSON Schema + semantic invariants.

    Never raises on invalid plans; returns a list of structured issue dictionaries.
    """
    issues: list[dict[str, Any]] = []
    if not isinstance(data, dict):
        return [
            {
                "code": "PLAN_NOT_OBJECT",
                "severity": "error",
                "path": "/",
                "message": f"WorldPlan must be a JSON object, got {type(data).__name__}",
            }
        ]

    # 1. JSON Schema validation (uses jsonschema if available, else manual checks)
    try:
        import jsonschema  # type: ignore[import-untyped]

        validator = jsonschema.Draft202012Validator(world_plan_json_schema())
        for err in sorted(validator.iter_errors(data), key=lambda e: list(e.path)):
            ptr = "/" + "/".join(str(p) for p in err.path) if err.path else "/"
            issues.append(
                {
                    "code": "PLAN_SCHEMA_ERROR",
                    "severity": "error",
                    "path": ptr,
                    "message": err.message,
                }
            )
    except ImportError:
        for req in ("plan_id", "dem_id", "routes"):
            if req not in data:
                issues.append(
                    {
                        "code": "PLAN_SCHEMA_ERROR",
                        "severity": "error",
                        "path": f"/{req}",
                        "message": f"Missing required field '{req}'",
                    }
                )

    # 2. Semantic bounds & DEM bank consistency
    width_m = float(data.get("width_m", 96.0))
    height_m = float(data.get("height_m", 64.0))

    if check_dem_bank and isinstance(data.get("dem_id"), str):
        bank = OpenDemBank()
        known_ids = {p["dem_id"] for p in bank.list_patches()}
        if data["dem_id"] not in known_ids and not data.get("metadata", {}).get("custom_dem"):
            issues.append(
                {
                    "code": "UNKNOWN_DEM_ID",
                    "severity": "error",
                    "path": "/dem_id",
                    "message": f"Unknown dem_id '{data['dem_id']}'. Available: {sorted(known_ids)}",
                    "allowed_values": sorted(known_ids),
                }
            )

    emb = data.get("embodiment", {}) if isinstance(data.get("embodiment"), dict) else {}
    foot_w = float(emb.get("footprint_width_m", 0.65))
    margin = float(emb.get("clearance_margin_m", 0.15))
    min_req_hw = 0.5 * foot_w + margin

    routes = data.get("routes", [])
    if isinstance(routes, list):
        seen_names: set[str] = set()
        for idx, rt in enumerate(routes):
            if not isinstance(rt, dict):
                continue
            rname = str(rt.get("name", f"route_{idx}"))
            if rname in seen_names:
                issues.append(
                    {
                        "code": "DUPLICATE_ROUTE_NAME",
                        "severity": "error",
                        "path": f"/routes/{idx}/name",
                        "message": f"Duplicate route name '{rname}'",
                    }
                )
            seen_names.add(rname)

            hw = float(rt.get("half_width_m", 1.05))
            if hw < min_req_hw:
                issues.append(
                    {
                        "code": "ROUTE_TOO_NARROW_FOR_ROBOT",
                        "severity": "error",
                        "path": f"/routes/{idx}/half_width_m",
                        "message": (
                            f"Route '{rname}' half_width_m ({hw:.2f} m) < required "
                            f"0.5*footprint+margin ({min_req_hw:.2f} m)"
                        ),
                        "measured": round(hw, 3),
                        "limit": round(min_req_hw, 3),
                    }
                )

            pts = rt.get("control_points_xy", [])
            if isinstance(pts, list):
                in_bounds_pts = 0
                for p_idx, pt in enumerate(pts):
                    if not isinstance(pt, list) or len(pt) != 2:
                        continue
                    px, py = float(pt[0]), float(pt[1])
                    if 0.0 <= px <= width_m and 0.0 <= py <= height_m:
                        in_bounds_pts += 1
                    elif px < -10.0 or px > width_m + 10.0 or py < -10.0 or py > height_m + 10.0:
                        issues.append(
                            {
                                "code": "CONTROL_POINT_FAR_OUT_OF_BOUNDS",
                                "severity": "error",
                                "path": f"/routes/{idx}/control_points_xy/{p_idx}",
                                "message": (
                                    f"Route '{rname}' control point [{px:.1f}, {py:.1f}] is far outside "
                                    f"tile [0..{width_m:.0f}] x [0..{height_m:.0f}]"
                                ),
                            }
                        )
                if len(pts) >= 2 and in_bounds_pts < 2:
                    issues.append(
                        {
                            "code": "ROUTE_OUTSIDE_TILE",
                            "severity": "error",
                            "path": f"/routes/{idx}/control_points_xy",
                            "message": f"Route '{rname}' must have at least 2 control points within tile bounds",
                        }
                    )

    zones = data.get("zones", [])
    if isinstance(zones, list):
        for idx, zone in enumerate(zones):
            if not isinstance(zone, dict):
                continue
            cxy = zone.get("center_xy")
            if isinstance(cxy, list) and len(cxy) == 2:
                zx, zy = float(cxy[0]), float(cxy[1])
                if zx < 0.0 or zx > width_m or zy < 0.0 or zy > height_m:
                    issues.append(
                        {
                            "code": "ZONE_OUT_OF_BOUNDS",
                            "severity": "error",
                            "path": f"/zones/{idx}/center_xy",
                            "message": f"Zone '{zone.get('name', idx)}' center [{zx:.1f}, {zy:.1f}] is outside tile",
                        }
                    )

    return issues
