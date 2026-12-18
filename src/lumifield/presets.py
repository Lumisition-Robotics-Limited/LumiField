"""Curated terrain-aligned WorldPlan presets for bundled real DEM patches."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .schema import WorldPlan

PRESET_ALIASES: dict[str, str] = {
    "alpine_ridge": "dem_01_alpine_ridge",
    "alpine": "dem_01_alpine_ridge",
    "valley_slope": "dem_02_valley_slope",
    "valley": "dem_02_valley_slope",
    "glacial_basin": "dem_03_glacial_basin",
    "glacial": "dem_03_glacial_basin",
    "river_bench": "dem_04_river_bench",
    "river": "dem_04_river_bench",
    "scree_gully": "dem_05_scree_gully",
    "scree": "dem_05_scree_gully",
}


def _presets_dir() -> Path:
    return Path(__file__).resolve().parent / "data" / "presets"


def _available_preset_ids() -> list[str]:
    pdir = _presets_dir()
    if not pdir.is_dir():
        return []
    return sorted(p.stem for p in pdir.glob("*.json") if p.is_file())


def get_preset_path(name: str) -> Path:
    """Resolve a preset ID or friendly alias to its bundled JSON file path."""
    raw = str(name).strip()
    if raw.lower().endswith(".json"):
        raw = raw[:-5]
    key = raw.lower()
    canonical = PRESET_ALIASES.get(key, key)
    candidate = _presets_dir() / f"{canonical}.json"
    if candidate.is_file():
        return candidate

    available = _available_preset_ids()
    aliases = sorted(PRESET_ALIASES)
    raise KeyError(
        f"Unknown preset {name!r}. Available presets: {', '.join(available)} "
        f"(aliases: {', '.join(aliases)})"
    )


def load_preset(name: str) -> WorldPlan:
    """Load a curated ``WorldPlan`` preset by canonical ID or alias."""
    return WorldPlan.load(get_preset_path(name))


def list_presets() -> list[dict[str, Any]]:
    """Return deterministic metadata summaries for all bundled presets."""
    pdir = _presets_dir()
    if not pdir.is_dir():
        return []

    entries: list[dict[str, Any]] = []
    for path in sorted(pdir.glob("*.json")):
        if not path.is_file():
            continue
        plan = WorldPlan.load(path)
        entries.append(
            {
                "plan_id": plan.plan_id,
                "dem_id": plan.dem_id,
                "biome": plan.biome,
                "route_count": len(plan.routes),
                "zone_count": len(plan.zones),
                "file": path.name,
            }
        )
    return entries


__all__ = [
    "PRESET_ALIASES",
    "get_preset_path",
    "list_presets",
    "load_preset",
]
