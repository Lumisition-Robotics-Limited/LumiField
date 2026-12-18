"""L2 Budgeted Agentic Compiler Loop: Plan -> Validate -> Build -> 3-Gate Critique -> Patch Repair."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any

from .llm import AgentBackend, create_backend, load_skill_knowledge
from .protocol import AgentBudget, AgentRunResult
from .tools import LumiFieldToolbox
from .trace import TraceRecorder


def run_agent_workflow(
    task: str,
    out_dir: str | Path,
    *,
    backend: AgentBackend | str = "heuristic",
    seed: int = 20261208,
    budget: AgentBudget | None = None,
    feedback_mode: str = "structured",
    render_final_maps: bool = True,
    export_targets: list[str] | None = None,
    mutate_t1_kind: str | None = None,
    initial_plan_override: dict[str, Any] | None = None,
) -> AgentRunResult:
    """Execute the full preview-first Agentic Scene Compiler loop with JSONL trace provenance.

    State machine:
      1. ``PLAN``: Produce initial declarative WorldPlan (grounded in skill + L1 tools).
      2. ``VALIDATE``: Pre-build Draft 2020-12 JSON Schema & bounds validation.
      3. ``BUILD``: Deterministic FieldIR synthesis into isolated ``draft_r{k}/`` dir.
      4. ``CRITIQUE``: 3-Gate Critic (2.5D A*, Craft Anti-Patterns, Geometry/Clearance).
      5. ``REPAIR``: Issue-driven whitelisted JSON Patch -> loop up to ``budget.max_rounds``.
      6. ``PROMOTE``: Copy verified draft to ``accepted/``, render SceneCard & cost map,
         optionally fork T0 -> T1 mutation and export simulator targets.
    """
    t_start = time.perf_counter()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    trace = TraceRecorder(root / "trace.jsonl")
    toolbox = LumiFieldToolbox(root / "workspace")
    cfg = budget if budget is not None else AgentBudget()
    agent = create_backend(backend) if isinstance(backend, str) else backend
    skill_prompt = load_skill_knowledge()

    trace.record(
        "init",
        "session_start",
        {
            "task": task,
            "backend": agent.name,
            "seed": int(seed),
            "feedback_mode": feedback_mode,
            "budget": {
                "max_rounds": cfg.max_rounds,
                "max_tool_calls": cfg.max_tool_calls,
                "strict_craft": cfg.strict_craft,
                "allow_embodiment_relaxation": cfg.allow_embodiment_relaxation,
            },
        },
    )

    # --- Phase 1: PLAN ---
    tp0 = time.perf_counter()
    if initial_plan_override is not None:
        plan = dict(initial_plan_override)
        usage = {"tokens_in": 0, "tokens_out": 0}
        reasoning = "Using caller-provided initial WorldPlan."
    else:
        plan, usage, reasoning = agent.plan_initial(task, toolbox, skill_prompt)
    trace.record(
        "plan",
        "initial_plan",
        {
            "plan_id": plan.get("plan_id"),
            "dem_id": plan.get("dem_id"),
            "biome": plan.get("biome"),
            "route_count": len(plan.get("routes", [])),
            "reasoning": reasoning,
        },
        latency_ms=(time.perf_counter() - tp0) * 1000.0,
        tokens_in=usage.get("tokens_in", 0),
        tokens_out=usage.get("tokens_out", 0),
    )

    last_issues: list[dict[str, Any]] = []
    last_card: dict[str, Any] = {}
    last_scene_key: str | None = None
    accepted = False
    rounds_used = 0
    reason = "max_rounds_exhausted"

    for r_idx in range(1, cfg.max_rounds + 1):
        elapsed = time.perf_counter() - t_start
        if elapsed > cfg.max_wall_seconds:
            reason = "wall_time_budget_exceeded"
            break
        if toolbox.call_count >= cfg.max_tool_calls:
            reason = "tool_call_budget_exceeded"
            break

        rounds_used = r_idx

        # --- Phase 2: VALIDATE ---
        tv0 = time.perf_counter()
        v_resp = toolbox.invoke("validate_plan", {"plan": plan})
        trace.record(
            "validate",
            "tool_result",
            {
                "round": r_idx,
                "valid": v_resp.ok,
                "issue_count": len(v_resp.issues),
                "issue_codes": [it.get("code") for it in v_resp.issues],
            },
            latency_ms=(time.perf_counter() - tv0) * 1000.0,
        )

        if not v_resp.ok:
            last_issues = v_resp.issues
            if feedback_mode == "none" or r_idx == cfg.max_rounds:
                reason = "schema_validation_failed"
                break
            tr0 = time.perf_counter()
            ops, r_usage, r_note = agent.propose_repair(
                task,
                plan,
                last_issues,
                toolbox,
                skill_prompt,
                feedback_mode=feedback_mode,
                round_idx=r_idx,
            )
            p_resp = toolbox.invoke(
                "apply_plan_patch",
                {
                    "plan": plan,
                    "ops": [op.to_dict() for op in ops],
                    "allow_embodiment_edit": cfg.allow_embodiment_relaxation,
                },
            )
            trace.record(
                "repair",
                "schema_patch",
                {
                    "round": r_idx,
                    "ops": [op.to_dict() for op in ops],
                    "applied": p_resp.ok,
                    "note": r_note,
                    "error": p_resp.error,
                },
                latency_ms=(time.perf_counter() - tr0) * 1000.0,
                tokens_in=r_usage.get("tokens_in", 0),
                tokens_out=r_usage.get("tokens_out", 0),
            )
            if p_resp.ok:
                plan = p_resp.data["plan"]
            continue

        # --- Phase 3: BUILD (preview-first isolated draft) ---
        tb0 = time.perf_counter()
        b_resp = toolbox.invoke(
            "build_scene",
            {
                "plan": plan,
                "seed": int(seed),
                "out_subdir": f"draft_r{r_idx}",
                "render_maps": False,
                "export_usd": False,
            },
        )
        trace.record(
            "build",
            "tool_result",
            {
                "round": r_idx,
                "ok": b_resp.ok,
                "scene_id": b_resp.data.get("scene_id"),
                "static_passed": b_resp.data.get("static_passed"),
                "timings_ms": b_resp.data.get("timings_ms"),
                "error": b_resp.error,
            },
            latency_ms=(time.perf_counter() - tb0) * 1000.0,
        )
        if not b_resp.ok:
            last_issues = b_resp.issues or [{"code": "BUILD_ERROR", "severity": "error", "message": b_resp.error or "build failed"}]
            reason = "build_failed"
            break

        last_scene_key = b_resp.data["scene_key"]

        # --- Phase 4: 3-GATE CRITIQUE ---
        tc0 = time.perf_counter()
        c_resp = toolbox.invoke(
            "critique_scene",
            {
                "scene_key": last_scene_key,
                "strict_craft": cfg.strict_craft,
                "render_card": False,
            },
        )
        last_issues = c_resp.issues
        last_card = c_resp.data.get("scene_card", {})
        trace.record(
            "critique",
            "three_gate_report",
            {
                "round": r_idx,
                "passed": c_resp.data.get("passed"),
                "gate_status": c_resp.data.get("gate_status"),
                "error_count": c_resp.data.get("error_count"),
                "warning_count": c_resp.data.get("warning_count"),
                "quality_score": last_card.get("quality_score"),
                "issue_codes": [it.get("code") for it in last_issues],
            },
            latency_ms=(time.perf_counter() - tc0) * 1000.0,
        )

        if c_resp.ok and c_resp.data.get("passed"):
            accepted = True
            reason = "accepted_all_gates"
            break

        if feedback_mode == "none" or r_idx == cfg.max_rounds:
            reason = "critic_gates_failed"
            break

        # --- Phase 5: ISSUE-DRIVEN REPAIR ---
        tr0 = time.perf_counter()
        ops, r_usage, r_note = agent.propose_repair(
            task,
            plan,
            last_issues,
            toolbox,
            skill_prompt,
            feedback_mode=feedback_mode,
            round_idx=r_idx,
        )
        if not ops:
            trace.record("repair", "no_ops", {"round": r_idx, "note": r_note})
            reason = "repair_proposed_no_ops"
            break

        p_resp = toolbox.invoke(
            "apply_plan_patch",
            {
                "plan": plan,
                "ops": [op.to_dict() for op in ops],
                "allow_embodiment_edit": cfg.allow_embodiment_relaxation,
            },
        )
        trace.record(
            "repair",
            "plan_patch",
            {
                "round": r_idx,
                "ops": [op.to_dict() for op in ops],
                "applied": p_resp.ok,
                "note": r_note,
                "error": p_resp.error,
                "patch_issues": p_resp.issues,
            },
            latency_ms=(time.perf_counter() - tr0) * 1000.0,
            tokens_in=r_usage.get("tokens_in", 0),
            tokens_out=r_usage.get("tokens_out", 0),
        )
        if p_resp.ok:
            plan = p_resp.data["plan"]

    # --- Phase 6: PROMOTE (only verified scene gets promoted + rendered/exported) ---
    final_plan_path: str | None = None
    final_scene_id: str | None = None
    final_dir = root / ("accepted" if accepted else "rejected_last")

    if last_scene_key is not None:
        if accepted and render_final_maps:
            # Re-export promoted final scene cleanly with full maps & SceneCard PNG
            b_final = toolbox.invoke(
                "build_scene",
                {
                    "plan": plan,
                    "seed": int(seed),
                    "out_subdir": "promoted",
                    "render_maps": True,
                    "export_usd": False,
                },
            )
            if b_final.ok:
                last_scene_key = b_final.data["scene_key"]
                c_final = toolbox.invoke(
                    "critique_scene",
                    {
                        "scene_key": last_scene_key,
                        "strict_craft": cfg.strict_craft,
                        "render_card": True,
                    },
                )
                last_card = c_final.data.get("scene_card", last_card)

        src_dir = toolbox.scene_dirs[last_scene_key]
        if final_dir.exists():
            shutil.rmtree(final_dir)
        shutil.copytree(src_dir, final_dir)
        final_plan_path = str(final_dir / "world_plan.json")
        final_scene_id = toolbox.scenes[last_scene_key].scene_id

        if accepted and export_targets:
            export_results: dict[str, Any] = {}
            for tgt in export_targets:
                ex_resp = toolbox.invoke(
                    "export_scene_target",
                    {"scene_key": last_scene_key, "target": tgt},
                )
                export_results[tgt] = ex_resp.data
                # Copy exported subdir alongside promoted artifacts
                ex_src = toolbox.scene_dirs[last_scene_key] / f"export_{tgt}"
                if ex_src.is_dir():
                    ex_dst = final_dir / f"export_{tgt}"
                    if ex_dst.exists():
                        shutil.rmtree(ex_dst)
                    shutil.copytree(ex_src, ex_dst)
            trace.record("export", "interop_targets", {"targets": export_results})

        if accepted and mutate_t1_kind:
            mut_resp = toolbox.invoke(
                "mutate_scene_t1",
                {
                    "scene_key": last_scene_key,
                    "kind": mutate_t1_kind,
                    "out_subdir": "t1_mutated",
                },
            )
            trace.record("mutate", "t0_to_t1", mut_resp.data)
            t1_src = toolbox.work_dir / "t1_mutated"
            if t1_src.is_dir():
                t1_dst = root / "t1_mutated"
                if t1_dst.exists():
                    shutil.rmtree(t1_dst)
                shutil.copytree(t1_src, t1_dst)

    wall_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    result = AgentRunResult(
        accepted=accepted,
        task=task,
        backend=agent.name,
        rounds_used=rounds_used,
        tool_calls_used=toolbox.call_count,
        seed=int(seed),
        scene_id=final_scene_id,
        out_dir=final_dir.name,
        trace_path="trace.jsonl",
        plan_path=Path(final_plan_path).name if final_plan_path else None,
        final_issues=last_issues,
        scene_card=last_card,
        tokens_in_total=trace.total_tokens_in,
        tokens_out_total=trace.total_tokens_out,
        wall_ms=wall_ms,
        reason=reason,
    )
    trace.record(
        "finish",
        "session_end",
        {
            "accepted": accepted,
            "reason": reason,
            "rounds_used": rounds_used,
            "tool_calls_used": toolbox.call_count,
            "wall_ms": wall_ms,
        },
    )
    (root / "agent_summary.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result
