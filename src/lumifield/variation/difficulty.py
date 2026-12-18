"""Parametric difficulty scaling and multi-embodiment robot envelope presets."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

from ..schema import ObstacleRecipe, RobotEnvelope, WorldPlan

DIFFICULTY_TIERS: dict[str, float] = {
    "easy": 0.20,
    "moderate": 0.50,
    "medium": 0.50,
    "hard": 0.80,
    "extreme": 1.00,
}

EMBODIMENT_PRESETS: dict[str, dict[str, Any]] = {
    "quadruped_go2": {
        "label": "Compact Quadruped (Go2-class)",
        "envelope": RobotEnvelope(
            footprint_width_m=0.45,
            footprint_length_m=0.72,
            max_grade_deg=24.0,
            max_cross_slope_deg=17.0,
            step_over_height_m=0.14,
            clearance_margin_m=0.14,
        ),
    },
    "quadruped_medium": {
        "label": "Medium Field Quadruped (Default)",
        "envelope": RobotEnvelope(
            footprint_width_m=0.65,
            footprint_length_m=0.96,
            max_grade_deg=22.0,
            max_cross_slope_deg=15.0,
            step_over_height_m=0.15,
            clearance_margin_m=0.15,
        ),
    },
    "wheeled_legged": {
        "label": "Wheeled-Legged All-Terrain Platform",
        "envelope": RobotEnvelope(
            footprint_width_m=0.68,
            footprint_length_m=1.02,
            max_grade_deg=25.0,
            max_cross_slope_deg=18.0,
            step_over_height_m=0.18,
            clearance_margin_m=0.16,
        ),
    },
    "heavy_ugv_m20": {
        "label": "Heavy Industrial Quadruped / UGV (M20-class)",
        "envelope": RobotEnvelope(
            footprint_width_m=0.78,
            footprint_length_m=1.18,
            max_grade_deg=26.0,
            max_cross_slope_deg=18.0,
            step_over_height_m=0.20,
            clearance_margin_m=0.18,
        ),
    },
    "humanoid_g1": {
        "label": "Bipedal Humanoid (G1-class)",
        "envelope": RobotEnvelope(
            footprint_width_m=0.52,
            footprint_length_m=0.46,
            max_grade_deg=16.0,
            max_cross_slope_deg=11.0,
            step_over_height_m=0.12,
            clearance_margin_m=0.18,
        ),
    },
    "mobile_manipulator": {
        "label": "Wheeled Mobile Manipulator",
        "envelope": RobotEnvelope(
            footprint_width_m=0.74,
            footprint_length_m=1.05,
            max_grade_deg=15.0,
            max_cross_slope_deg=10.0,
            step_over_height_m=0.09,
            clearance_margin_m=0.20,
        ),
    },
}


@dataclass(frozen=True)
class DifficultyProfile:
    """Continuous [0.0, 1.0] difficulty profile mapping to WorldPlan recipe knobs."""

    level: float
    tier: str
    rock_density_scale: float
    cluster_scale: float
    deadwood_scale: float
    micro_relief_scale: float
    wear_scale: float
    bench_flatten_scale: float
    corridor_width_scale: float

    @classmethod
    def from_level(cls, level: float | str) -> "DifficultyProfile":
        if isinstance(level, str):
            key = level.strip().lower()
            if key in DIFFICULTY_TIERS:
                val = DIFFICULTY_TIERS[key]
            else:
                val = float(key)
        else:
            val = float(level)
        lvl = max(0.0, min(1.0, val))

        if lvl < 0.32:
            tier = "easy"
        elif lvl < 0.65:
            tier = "medium"
        elif lvl < 0.88:
            tier = "hard"
        else:
            tier = "extreme"

        # Monotonic interpolation anchored around level=0.50 -> 1.0x nominal preset.
        return cls(
            level=round(lvl, 3),
            tier=tier,
            rock_density_scale=round(0.45 + 1.25 * lvl, 3),
            cluster_scale=round(0.50 + 1.10 * lvl, 3),
            deadwood_scale=round(0.50 + 1.15 * lvl, 3),
            micro_relief_scale=round(0.60 + 0.85 * lvl, 3),
            wear_scale=round(1.12 - 0.30 * lvl, 3),
            bench_flatten_scale=round(1.12 - 0.28 * lvl, 3),
            corridor_width_scale=round(1.14 - 0.26 * lvl, 3),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def list_embodiment_presets() -> list[dict[str, Any]]:
    """Return metadata and envelope limits for all bundled embodiment presets."""
    out: list[dict[str, Any]] = []
    for name in sorted(EMBODIMENT_PRESETS):
        entry = EMBODIMENT_PRESETS[name]
        out.append(
            {
                "name": name,
                "label": entry["label"],
                "envelope": asdict(entry["envelope"]),
            }
        )
    return out


def get_embodiment_envelope(name: str) -> RobotEnvelope:
    """Resolve an embodiment preset name (or alias) to a RobotEnvelope."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "go2": "quadruped_go2",
        "quadruped": "quadruped_medium",
        "m20": "heavy_ugv_m20",
        "g1": "humanoid_g1",
        "humanoid": "humanoid_g1",
        "manipulator": "mobile_manipulator",
        "wheeled": "wheeled_legged",
    }
    canonical = aliases.get(key, key)
    if canonical not in EMBODIMENT_PRESETS:
        avail = ", ".join(sorted(EMBODIMENT_PRESETS))
        raise KeyError(f"Unknown embodiment preset {name!r}. Available: {avail}")
    return copy.deepcopy(EMBODIMENT_PRESETS[canonical]["envelope"])


def apply_embodiment(plan: WorldPlan, embodiment_name: str) -> WorldPlan:
    """Return a copy of ``plan`` configured for a named robot embodiment preset."""
    new_plan = WorldPlan.from_dict(plan.to_dict())
    new_plan.embodiment = get_embodiment_envelope(embodiment_name)
    new_plan.metadata["embodiment_preset"] = embodiment_name
    return new_plan


def apply_difficulty(plan: WorldPlan, level: float | str) -> WorldPlan:
    """Return a copy of ``plan`` modulated monotonically by a ``DifficultyProfile``."""
    prof = DifficultyProfile.from_level(level)
    new_plan = WorldPlan.from_dict(plan.to_dict())

    new_plan.micro_relief_m = round(
        max(0.01, min(0.24, new_plan.micro_relief_m * prof.micro_relief_scale)), 4
    )

    obs: ObstacleRecipe = new_plan.obstacles
    obs.rock_density = round(max(0.15, min(2.4, obs.rock_density * prof.rock_density_scale)), 3)
    obs.cluster_count = max(1, int(round(obs.cluster_count * prof.cluster_scale)))
    obs.bedrock_sheets = max(1, int(round(obs.bedrock_sheets * (0.65 + 0.75 * prof.level))))
    obs.root_complexes = max(1, int(round(obs.root_complexes * prof.deadwood_scale)))
    obs.fallen_logs = max(1, int(round(obs.fallen_logs * prof.deadwood_scale)))
    obs.pebble_count = max(150, int(round(obs.pebble_count * (0.60 + 0.90 * prof.level))))

    min_half_width = max(
        0.55,
        0.5 * new_plan.embodiment.footprint_width_m + new_plan.embodiment.clearance_margin_m + 0.25,
    )
    for rt in new_plan.routes:
        rt.half_width_m = round(max(min_half_width, rt.half_width_m * prof.corridor_width_scale), 3)
        if rt.width_profile is not None:
            rt.width_profile = [
                [float(s), round(max(min_half_width, float(w) * prof.corridor_width_scale), 3)]
                for s, w in rt.width_profile
            ]
        rt.wear = round(max(0.25, min(1.0, rt.wear * prof.wear_scale)), 3)
        rt.bench_flatten = round(max(0.25, min(0.95, rt.bench_flatten * prof.bench_flatten_scale)), 3)

    new_plan.metadata["difficulty_profile"] = prof.to_dict()
    return new_plan
