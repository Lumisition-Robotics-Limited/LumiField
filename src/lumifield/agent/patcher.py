"""Whitelisted JSON-Patch engine for safe, constrained WorldPlan edits."""
from __future__ import annotations

import copy
import re
from typing import Any

from ..schema import WorldPlan
from ..variation.schema_export import validate_world_plan_dict
from .protocol import PatchOp

# Paths the Repair Agent is permitted to modify without altering the robot task contract.
_DEFAULT_ALLOWED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^/plan_id$"),
    re.compile(r"^/dem_id$"),
    re.compile(r"^/biome$"),
    re.compile(r"^/micro_relief_m$"),
    re.compile(r"^/routes(?:/(?:\d+|-)(?:/(?:name|label|tier|control_points_xy(?:/(?:\d+|-))?|half_width_m|width_profile|wear|bench_flatten|is_loop))?)?$"),
    re.compile(r"^/zones(?:/(?:\d+|-)(?:/(?:name|kind|center_xy|radius_m|flatten_strength))?)?$"),
    re.compile(r"^/obstacles(?:/(?:rock_density|cluster_count|bedrock_sheets|root_complexes|fallen_logs|tree_count|shrub_count|tussock_count|pebble_count|twig_count|include_snow_caps|include_ice_patches))?$"),
    re.compile(r"^/metadata(?:/[A-Za-z0-9_.-]+)?$"),
)

_EMBODIMENT_PATTERN = re.compile(
    r"^/embodiment(?:/(?:footprint_width_m|footprint_length_m|max_grade_deg|max_cross_slope_deg|step_over_height_m|clearance_margin_m))?$"
)


def is_path_allowed(path: str, *, allow_embodiment_edit: bool = False) -> bool:
    """Return True iff ``path`` is inside the safe WorldPlan patch whitelist."""
    if not isinstance(path, str) or not path.startswith("/"):
        return False
    for pat in _DEFAULT_ALLOWED_PATTERNS:
        if pat.match(path):
            return True
    if allow_embodiment_edit and _EMBODIMENT_PATTERN.match(path):
        return True
    return False


def _resolve_parent(doc: Any, tokens: list[str]) -> tuple[Any, str | int]:
    curr = doc
    for tok in tokens[:-1]:
        if isinstance(curr, list):
            idx = int(tok)
            curr = curr[idx]
        elif isinstance(curr, dict):
            curr = curr[tok]
        else:
            raise KeyError(f"Cannot traverse non-container at token '{tok}'")
    last = tokens[-1]
    if isinstance(curr, list):
        if last == "-":
            return curr, "-"
        return curr, int(last)
    if isinstance(curr, dict):
        return curr, last
    raise KeyError(f"Cannot resolve leaf '{last}' on {type(curr).__name__}")


def _apply_single_op(doc: dict[str, Any], op: PatchOp) -> None:
    tokens = [t.replace("~1", "/").replace("~0", "~") for t in op.path.lstrip("/").split("/")]
    if not tokens or tokens == [""]:
        raise ValueError("Refusing root-level patch overwrite")
    parent, key = _resolve_parent(doc, tokens)

    if op.op == "replace":
        if isinstance(parent, list):
            if not isinstance(key, int) or key < 0 or key >= len(parent):
                raise IndexError(f"List index out of range for replace: {op.path}")
            parent[key] = copy.deepcopy(op.value)
        else:
            parent[str(key)] = copy.deepcopy(op.value)
    elif op.op == "add":
        if isinstance(parent, list):
            if key == "-":
                parent.append(copy.deepcopy(op.value))
            else:
                parent.insert(int(key), copy.deepcopy(op.value))
        else:
            parent[str(key)] = copy.deepcopy(op.value)
    elif op.op == "remove":
        if isinstance(parent, list):
            if not isinstance(key, int) or key < 0 or key >= len(parent):
                raise IndexError(f"List index out of range for remove: {op.path}")
            parent.pop(key)
        else:
            if str(key) not in parent:
                raise KeyError(f"Key not found for remove: {op.path}")
            del parent[str(key)]
    else:
        raise ValueError(f"Unsupported patch op: {op.op!r}")


def apply_plan_patch(
    plan: WorldPlan | dict[str, Any],
    ops: list[PatchOp | dict[str, Any]],
    *,
    allow_embodiment_edit: bool = False,
    validate: bool = True,
) -> tuple[WorldPlan | None, list[dict[str, Any]]]:
    """Apply whitelisted JSON Patch operations to a WorldPlan without mutating input.

    Returns ``(patched_plan, issues)``. If any patch violates the whitelist, fails to
    apply, or produces a schema-invalid plan, returns ``(None, issues)``.
    """
    raw = copy.deepcopy(plan.to_dict() if isinstance(plan, WorldPlan) else plan)
    parsed_ops = [op if isinstance(op, PatchOp) else PatchOp.from_dict(op) for op in ops]

    errors: list[dict[str, Any]] = []
    for idx, op in enumerate(parsed_ops):
        if not is_path_allowed(op.path, allow_embodiment_edit=allow_embodiment_edit):
            errors.append(
                {
                    "code": "PATCH_PATH_FORBIDDEN",
                    "severity": "error",
                    "path": op.path,
                    "message": (
                        f"Patch op[{idx}] targets forbidden path '{op.path}' "
                        f"(allow_embodiment_edit={allow_embodiment_edit})"
                    ),
                }
            )
            continue
        try:
            _apply_single_op(raw, op)
        except Exception as exc:
            errors.append(
                {
                    "code": "PATCH_APPLY_ERROR",
                    "severity": "error",
                    "path": op.path,
                    "message": f"Patch op[{idx}] ({op.op} {op.path}) failed: {exc}",
                }
            )

    if errors:
        return None, errors

    if validate:
        val_issues = validate_world_plan_dict(raw)
        if any(it.get("severity") == "error" for it in val_issues):
            return None, val_issues

    try:
        new_plan = WorldPlan.from_dict(raw)
    except Exception as exc:
        return None, [
            {
                "code": "PLAN_DESERIALIZE_ERROR",
                "severity": "error",
                "path": "/",
                "message": f"Patched dict could not be parsed into WorldPlan: {exc}",
            }
        ]
    return new_plan, []
