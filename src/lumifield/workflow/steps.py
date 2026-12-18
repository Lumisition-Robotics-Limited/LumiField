"""Built-in declarative workflow steps connecting Agent, Traversability, Interop & Dataset Curation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..agent import (
    AgentBudget,
    critique_scene,
    mutate_scene_t1,
    render_scene_card_png,
    run_agent_workflow,
)
from ..export.field_ir import export_field_ir, load_scene_npz
from ..interop import EXPORTER_REGISTRY
from ..pipeline import generate_and_export
from ..traversability import compute_cost_field_for_scene, render_cost_field_map
from ..variation import npz_content_sha256
from .registry import WorkflowContext, register_step


@register_step("agent_compile", description="Run the autonomous Agentic Scene Compiler loop from natural language.")
def step_agent_compile(ctx: WorkflowContext, params: dict[str, Any]) -> dict[str, Any]:
    task = str(params["task"])
    backend = str(params.get("backend", "heuristic"))
    seed = int(params.get("seed", ctx.master_seed))
    name = str(params.get("name", "agent_scene"))
    budget = AgentBudget(
        max_rounds=int(params.get("max_rounds", 5)),
        strict_craft=bool(params.get("strict_craft", False)),
    )
    run_dir = ctx.out_dir / name
    res = run_agent_workflow(
        task,
        run_dir,
        backend=backend,
        seed=seed,
        budget=budget,
        render_final_maps=bool(params.get("render_maps", True)),
        export_targets=list(params.get("export_targets", [])),
        mutate_t1_kind=params.get("mutate_t1_kind"),
    )
    scene_dir = run_dir / res.out_dir
    if scene_dir.is_dir():
        ctx.scene_dirs[name] = scene_dir
    return res.to_dict()


@register_step("build_batch", description="Build a deterministic preset x difficulty x seed scene batch.")
def step_build_batch(ctx: WorkflowContext, params: dict[str, Any]) -> dict[str, Any]:
    presets = list(params.get("presets", ["alpine_ridge"]))
    difficulties = list(params.get("difficulties", ["medium"]))
    seeds = [int(s) for s in params.get("seeds", [ctx.master_seed])]
    embodiment = params.get("embodiment")
    render_maps = bool(params.get("render_maps", False))

    built: list[dict[str, Any]] = []
    for preset in presets:
        for diff in difficulties:
            for seed in seeds:
                key = f"{preset}_{diff}_s{seed}"
                out_dir = ctx.out_dir / "scenes" / key
                res = generate_and_export(
                    preset,
                    out_dir,
                    seed=seed,
                    difficulty=diff,
                    embodiment=embodiment,
                    render_maps=render_maps,
                )
                ctx.scenes[key] = res["scene"]
                ctx.scene_dirs[key] = out_dir
                built.append(
                    {
                        "key": key,
                        "scene_id": res["scene"].scene_id,
                        "passed": res["report"].passed,
                        "timings_ms": res["timings_ms"],
                    }
                )
    return {"built_count": len(built), "scenes": built}


@register_step("critique", description="Run the 3-Gate Critic and generate SceneCard metrics & PNGs.")
def step_critique(ctx: WorkflowContext, params: dict[str, Any]) -> dict[str, Any]:
    strict_craft = bool(params.get("strict_craft", False))
    render_cards = bool(params.get("render_cards", False))
    summaries: dict[str, Any] = {}
    pass_cnt = 0

    for key, scene in ctx.scenes.items():
        rep = critique_scene(scene, strict_craft=strict_craft)
        ctx.critics[key] = rep
        if rep.passed:
            pass_cnt += 1
        sdir = ctx.scene_dirs[key]
        (sdir / "scene_card.json").write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")
        if render_cards:
            render_scene_card_png(scene, rep, sdir / "scene_card.png")
            tf = compute_cost_field_for_scene(scene, plan_spacing_m=0.50)
            render_cost_field_map(tf, sdir / "traversability_cost.png", paths_xy=[(r.name, r.xy_m) for r in scene.routes])
        summaries[key] = {
            "passed": rep.passed,
            "gate_status": rep.gate_status,
            "quality_score": rep.scene_card.get("quality_score"),
            "error_count": rep.error_count,
            "warning_count": rep.warning_count,
        }
    return {
        "total_scenes": len(ctx.scenes),
        "passed_scenes": pass_cnt,
        "results": summaries,
    }


@register_step("mutate_t1", description="Fork verified T0 scenes into mutated T1 scenarios.")
def step_mutate_t1(ctx: WorkflowContext, params: dict[str, Any]) -> dict[str, Any]:
    kind = str(params.get("kind", "fallen_log_blockage"))
    station_frac = float(params.get("station_frac", 0.50))
    mut_seed = int(params.get("mutation_seed", 99173))
    out: dict[str, Any] = {}

    for key, scene in list(ctx.scenes.items()):
        t1_scene, rep = mutate_scene_t1(
            scene,
            kind=kind,
            station_frac=station_frac,
            mutation_seed=mut_seed,
        )
        t1_dir = ctx.out_dir / "t1_mutated" / f"{key}_{kind}"
        export_field_ir(t1_scene, t1_dir)
        (t1_dir / "mutation_report.json").write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")
        out[key] = rep.to_dict()
    return {"mutated_count": len(out), "mutations": out}


@register_step("export", description="Export built scenes to simulator interop targets with round-trip verification.")
def step_export(ctx: WorkflowContext, params: dict[str, Any]) -> dict[str, Any]:
    targets = list(params.get("targets", ["nav2", "heightmap16"]))
    results: dict[str, dict[str, Any]] = {}
    for key, scene in ctx.scenes.items():
        results[key] = {}
        base_dir = ctx.scene_dirs[key]
        for tgt in targets:
            exp = EXPORTER_REGISTRY.get(tgt)
            res = exp.export(scene, base_dir / f"export_{exp.name}")
            results[key][tgt] = {
                "passed": res.passed,
                "metrics": res.metrics,
                "checks": [c.status for c in res.checks],
            }
    return {"targets": targets, "results": results}


def _assign_split(seed_str: str) -> str:
    bucket = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


@register_step("dataset_index", description="Curate built scenes into an index.jsonl dataset manifest with train/val/test splits.")
def step_dataset_index(ctx: WorkflowContext, params: dict[str, Any]) -> dict[str, Any]:
    index_name = str(params.get("filename", "index.jsonl"))
    index_path = ctx.out_dir / index_name
    rows: list[dict[str, Any]] = []
    split_counts = {"train": 0, "val": 0, "test": 0}

    for key in sorted(ctx.scene_dirs):
        sdir = ctx.scene_dirs[key]
        npz_path = sdir / "scene.npz"
        wp_path = sdir / "world_plan.json"
        if not npz_path.is_file() or not wp_path.is_file():
            continue
        wp = json.loads(wp_path.read_text(encoding="utf-8"))
        arrays = load_scene_npz(npz_path)
        content_hash = npz_content_sha256(arrays)
        split = _assign_split(f"{key}:{content_hash[:12]}")
        split_counts[split] += 1

        card_path = sdir / "scene_card.json"
        card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.is_file() else {}
        critic_passed = card.get("passed", True)
        sc = card.get("scene_card", {})

        row = {
            "key": key,
            "rel_dir": str(sdir.relative_to(ctx.out_dir)),
            "split": split,
            "plan_id": wp.get("plan_id"),
            "dem_id": wp.get("dem_id"),
            "biome": wp.get("biome"),
            "critic_passed": critic_passed,
            "quality_score": sc.get("quality_score"),
            "scene_npz_sha256": content_hash,
            "terrain": sc.get("terrain", {}),
            "routes": sc.get("routes", {}),
            "traversability": sc.get("traversability", {}),
        }
        rows.append(row)

    index_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return {
        "index_file": index_path.name,
        "record_count": len(rows),
        "split_counts": split_counts,
    }
