"""LumiField: DEM-first procedural outdoor world builder for embodied robotics."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.2.0"

from .export.field_ir import verify_scene
from .presets import list_presets, load_preset
from .schema import (
    CheckResult,
    ClearanceViolation,
    DemPatch,
    InstanceLayer,
    MeshData,
    ObstacleRecipe,
    PoiZoneSpec,
    RobotEnvelope,
    RouteData,
    RouteSpec,
    SceneData,
    TerrainPrior,
    ValidationReport,
    WorldPlan,
)

if TYPE_CHECKING:
    from .agent import AgentBudget, critique_scene, mutate_scene_t1, run_agent_workflow
    from .export.render_cycles import audit_rendered_views, render_usd_views
    from .interop import EXPORTER_REGISTRY, run_doctor
    from .pipeline import build_scene, generate_and_export
    from .sim import SimSession
    from .tasks import generate_embodied_task_pack, run_closed_loop_rollout
    from .topo import OpenDemBank
    from .traversability import FieldIR, compute_cost_field_for_scene, plan_path_astar_25d
    from .variation import DifficultyProfile, SeedSpec, apply_difficulty, apply_embodiment
    from .workflow import run_workflow_file, run_workflow_spec

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AgentBudget": (".agent.protocol", "AgentBudget"),
    "DifficultyProfile": (".variation.difficulty", "DifficultyProfile"),
    "EXPORTER_REGISTRY": (".interop.base", "EXPORTER_REGISTRY"),
    "FieldIR": (".traversability.field_query", "FieldIR"),
    "OpenDemBank": (".topo.bank", "OpenDemBank"),
    "SeedSpec": (".variation.seeds", "SeedSpec"),
    "SimSession": (".sim.session", "SimSession"),
    "apply_difficulty": (".variation.difficulty", "apply_difficulty"),
    "apply_embodiment": (".variation.difficulty", "apply_embodiment"),
    "audit_rendered_views": (".export.render_cycles", "audit_rendered_views"),
    "build_scene": (".pipeline", "build_scene"),
    "compute_cost_field_for_scene": (".traversability.cost_field", "compute_cost_field_for_scene"),
    "critique_scene": (".agent.diagnostics", "critique_scene"),
    "generate_and_export": (".pipeline", "generate_and_export"),
    "generate_embodied_task_pack": (".tasks.missions", "generate_embodied_task_pack"),
    "mutate_scene_t1": (".agent.mutator", "mutate_scene_t1"),
    "plan_path_astar_25d": (".traversability.astar", "plan_path_astar_25d"),
    "render_usd_views": (".export.render_cycles", "render_usd_views"),
    "run_agent_workflow": (".agent.loop", "run_agent_workflow"),
    "run_closed_loop_rollout": (".tasks.rollout", "run_closed_loop_rollout"),
    "run_doctor": (".interop.doctor", "run_doctor"),
    "run_workflow_file": (".workflow.runner", "run_workflow_file"),
    "run_workflow_spec": (".workflow.runner", "run_workflow_spec"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve scipy/PIL-dependent exports so minimal OpenUSD runtimes can import lumifield.export."""
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(mod_name, __name__)
        val = getattr(module, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "AgentBudget",
    "CheckResult",
    "ClearanceViolation",
    "DemPatch",
    "DifficultyProfile",
    "EXPORTER_REGISTRY",
    "FieldIR",
    "InstanceLayer",
    "MeshData",
    "ObstacleRecipe",
    "OpenDemBank",
    "PoiZoneSpec",
    "RobotEnvelope",
    "RouteData",
    "RouteSpec",
    "SceneData",
    "SeedSpec",
    "SimSession",
    "TerrainPrior",
    "ValidationReport",
    "WorldPlan",
    "apply_difficulty",
    "apply_embodiment",
    "audit_rendered_views",
    "build_scene",
    "compute_cost_field_for_scene",
    "critique_scene",
    "generate_and_export",
    "generate_embodied_task_pack",
    "list_presets",
    "load_preset",
    "mutate_scene_t1",
    "plan_path_astar_25d",
    "render_usd_views",
    "run_agent_workflow",
    "run_closed_loop_rollout",
    "run_doctor",
    "run_workflow_file",
    "run_workflow_spec",
    "verify_scene",
]
