"""LumiField Agentic Scene Compiler: 3-Gate Critic, 2.5D A* Router, L1 Tools, Loop & MCP."""
from __future__ import annotations

from .diagnostics import CriticReport, compute_scene_card, critique_scene, render_scene_card_png
from .llm import (
    AgentBackend,
    HeuristicAgentBackend,
    OpenAICompatibleBackend,
    ScriptedMockBackend,
    create_backend,
    load_skill_knowledge,
)
from .loop import run_agent_workflow
from .mcp_server import LumiFieldMCPServer
from .mutator import MutationReport, mutate_scene_t1
from .patcher import apply_plan_patch, is_path_allowed
from .protocol import AgentBudget, AgentRunResult, FixHint, Issue, PatchOp, ToolResponse, TraceEvent
from .router import synthesize_network_for_dem, synthesize_route_astar
from .tools import LumiFieldToolbox
from .trace import TraceRecorder

__all__ = [
    "AgentBackend",
    "AgentBudget",
    "AgentRunResult",
    "CriticReport",
    "FixHint",
    "HeuristicAgentBackend",
    "Issue",
    "LumiFieldMCPServer",
    "LumiFieldToolbox",
    "MutationReport",
    "OpenAICompatibleBackend",
    "PatchOp",
    "ScriptedMockBackend",
    "ToolResponse",
    "TraceEvent",
    "TraceRecorder",
    "apply_plan_patch",
    "compute_scene_card",
    "create_backend",
    "critique_scene",
    "is_path_allowed",
    "load_skill_knowledge",
    "mutate_scene_t1",
    "render_scene_card_png",
    "run_agent_workflow",
    "synthesize_network_for_dem",
    "synthesize_route_astar",
]
