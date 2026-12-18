"""Command-line interface for LumiField (`lumifield`)."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .agent import (
    AgentBudget,
    LumiFieldMCPServer,
    critique_scene,
    mutate_scene_t1,
    render_scene_card_png,
    run_agent_workflow,
)
from .export import export_field_ir, load_scene_npz, verify_usd
from .export.render_cycles import render_usd_views
from .interop import EXPORTER_REGISTRY, run_doctor
from .pipeline import build_scene, generate_and_export
from .presets import list_presets
from .schema import WorldPlan
from .tasks import generate_embodied_task_pack
from .topo import OpenDemBank, load_dem, render_contour_map
from .traversability import FieldIR, compute_cost_field_for_scene, render_cost_field_map
from .variation import world_plan_json_schema
from .workflow import STEP_REGISTRY, run_workflow_file

_REQUIRED_IR_FILES = (
    "world_plan.json",
    "routes.json",
    "scene.npz",
    "report.json",
)
_REQUIRED_NPZ_GRIDS = (
    "base_heights_m",
    "heights_m",
    "edge_sdf_m",
    "wear_field",
    "slope_deg",
)


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _cmd_dem_list(args: argparse.Namespace) -> int:
    bank = OpenDemBank()
    patches = bank.list_patches()
    if args.json:
        _print_json(patches)
        return 0

    print(f"{'DEM ID':<24} {'SIZE (m)':<11} {'RELIEF':>8} {'SLOPE P90':>10}  BIOME TAGS")
    for p in patches:
        st = p.get("stats", {})
        size_s = f"{p['width_m']:.0f}x{p['height_m']:.0f}"
        tags = ", ".join(p.get("biome_tags", ()))
        print(
            f"{p['dem_id']:<24} {size_s:<11} {st['relief_m']:>7.2f}m "
            f"{st['slope_p90_deg']:>9.2f}°  {tags}"
        )
    return 0


def _cmd_dem_retrieve(args: argparse.Namespace) -> int:
    bank = OpenDemBank()
    patch = bank.retrieve(
        biome=args.biome,
        min_relief_m=args.min_relief,
        max_relief_m=args.max_relief,
        max_slope_p90_deg=args.max_slope_p90,
    )
    payload = {
        "dem_id": patch.dem_id,
        "width_m": patch.width_m,
        "height_m": patch.height_m,
        "spacing_m": patch.spacing_m,
        "biome_tags": list(patch.biome_tags),
        "stats": dict(patch.stats),
        "source_license": patch.source_license,
    }
    if args.json:
        _print_json(payload)
        return 0

    print(
        f"{patch.dem_id} ({patch.width_m:.0f}x{patch.height_m:.0f} m, "
        f"relief={patch.stats['relief_m']:.2f} m, "
        f"slope_p90={patch.stats['slope_p90_deg']:.2f} deg, "
        f"tags={', '.join(patch.biome_tags)})"
    )
    return 0


def _cmd_dem_contour(args: argparse.Namespace) -> int:
    src = Path(args.dem)
    if src.is_file():
        patch = load_dem(src)
    else:
        patch = OpenDemBank().load(args.dem)
    out = render_contour_map(
        patch.heights_m,
        args.out,
        width_m=patch.width_m,
        height_m=patch.height_m,
        accent=args.accent,
        title=patch.dem_id,
    )
    print(f"Wrote contour map: {out}")
    return 0


def _cmd_preset_list(args: argparse.Namespace) -> int:
    presets = list_presets()
    if args.json:
        _print_json(presets)
        return 0

    print(f"{'PRESET ID':<24} {'BIOME':<10} {'ROUTES':>6} {'ZONES':>5}  FILE")
    for item in presets:
        print(
            f"{item['plan_id']:<24} {item['biome']:<10} {item['route_count']:>6} "
            f"{item['zone_count']:>5}  {item['file']}"
        )
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    target = args.preset if args.preset is not None else Path(args.plan)
    result = generate_and_export(
        target,
        out_dir=args.out,
        dem_path=args.dem,
        seed=args.seed,
        difficulty=args.difficulty,
        embodiment=args.embodiment,
        use_procedural_fallback=bool(args.procedural_dem),
        export_usd_file=bool(args.usd),
        render_maps=not bool(args.no_maps),
    )
    scene = result["scene"]
    report = result["report"]
    files = result["files"]

    extra_exports: dict[str, Any] = {}
    if args.export:
        for tgt in [t.strip() for t in args.export.split(",") if t.strip()]:
            exp = EXPORTER_REGISTRY.get(tgt)
            ex_res = exp.export(scene, Path(args.out) / f"export_{exp.name}")
            extra_exports[exp.name] = ex_res.to_dict()

    summary_payload = {
        "scene_id": scene.scene_id,
        "seed": scene.seed,
        "dem_id": scene.metadata.get("dem_id", scene.world_plan.dem_id),
        "biome": scene.world_plan.biome,
        "passed": report.passed,
        "summary": report.summary,
        "timings_ms": result.get("timings_ms", {}),
        "route_count": len(scene.routes),
        "junction_count": len(scene.junctions),
        "mesh_count": len(scene.meshes),
        "rock_footprint_count": len(scene.rock_footprints),
        "clearance_event_count": len(scene.clearance_events),
        "files": {k: str(v) for k, v in files.items()},
        "exports": extra_exports,
        "checks": [
            {"name": c.name, "status": c.status, "message": c.message}
            for c in report.checks
        ],
    }

    if args.json:
        _print_json(summary_payload)
    else:
        status_str = "PASSED" if report.passed else "FAILED"
        print(
            f"[{status_str}] {scene.scene_id} -> {Path(args.out)} "
            f"(routes={len(scene.routes)}, junctions={len(scene.junctions)}, "
            f"rocks={len(scene.rock_footprints)}, clearance_events={len(scene.clearance_events)})"
        )
        for chk in report.checks:
            print(f"  - {chk.name}: {chk.status} — {chk.message}")
        for name, ex in extra_exports.items():
            tag = "passed" if ex["passed"] else "failed"
            print(f"  - export[{name}]: {tag}")

    return 0 if report.passed else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    errors: list[str] = []
    checks: list[dict[str, Any]] = []

    # 1. Check required files exist and are non-empty
    missing_or_empty: list[str] = []
    for fname in _REQUIRED_IR_FILES:
        fpath = out_dir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            missing_or_empty.append(fname)
    if missing_or_empty:
        msg = f"Missing or empty FieldIR files in {out_dir}: {', '.join(missing_or_empty)}"
        errors.append(msg)
        checks.append({"name": "required_files", "status": "failed", "message": msg})
    else:
        checks.append(
            {
                "name": "required_files",
                "status": "passed",
                "message": f"All {len(_REQUIRED_IR_FILES)} required FieldIR files present",
            }
        )

    # 2. Parse world_plan.json
    wp_path = out_dir / "world_plan.json"
    if wp_path.is_file() and wp_path.stat().st_size > 0:
        try:
            plan = WorldPlan.load(wp_path)
            checks.append(
                {
                    "name": "world_plan_json",
                    "status": "passed",
                    "message": f"Loaded WorldPlan '{plan.plan_id}' ({len(plan.routes)} routes)",
                }
            )
        except Exception as exc:
            msg = f"Failed to parse world_plan.json: {exc}"
            errors.append(msg)
            checks.append({"name": "world_plan_json", "status": "failed", "message": msg})

    # 3. Parse routes.json
    routes_path = out_dir / "routes.json"
    if routes_path.is_file() and routes_path.stat().st_size > 0:
        try:
            routes_data = json.loads(routes_path.read_text(encoding="utf-8"))
            if not isinstance(routes_data, dict) or "routes" not in routes_data:
                raise ValueError("routes.json missing top-level 'routes' key")
            checks.append(
                {
                    "name": "routes_json",
                    "status": "passed",
                    "message": f"Loaded routes.json ({len(routes_data['routes'])} routes)",
                }
            )
        except Exception as exc:
            msg = f"Failed to parse routes.json: {exc}"
            errors.append(msg)
            checks.append({"name": "routes_json", "status": "failed", "message": msg})

    # 4. Load scene.npz strictly with allow_pickle=False & verify finiteness
    npz_path = out_dir / "scene.npz"
    if npz_path.is_file() and npz_path.stat().st_size > 0:
        try:
            arrays = load_scene_npz(npz_path)
            missing_grids = [k for k in _REQUIRED_NPZ_GRIDS if k not in arrays]
            non_finite = [
                k for k, arr in arrays.items() if not np.all(np.isfinite(arr))
            ]
            if missing_grids or non_finite:
                parts: list[str] = []
                if missing_grids:
                    parts.append(f"missing grids: {', '.join(missing_grids)}")
                if non_finite:
                    parts.append(f"non-finite arrays: {', '.join(non_finite)}")
                msg = "; ".join(parts)
                errors.append(msg)
                checks.append({"name": "scene_npz", "status": "failed", "message": msg})
            else:
                checks.append(
                    {
                        "name": "scene_npz",
                        "status": "passed",
                        "message": f"Loaded {len(arrays)} finite arrays (allow_pickle=False)",
                    }
                )
        except Exception as exc:
            msg = f"Failed to load scene.npz (allow_pickle=False): {exc}"
            errors.append(msg)
            checks.append({"name": "scene_npz", "status": "failed", "message": msg})

    # 5. Parse report.json and assert passed
    report_path = out_dir / "report.json"
    if report_path.is_file() and report_path.stat().st_size > 0:
        try:
            rep_data = json.loads(report_path.read_text(encoding="utf-8"))
            rep_passed = bool(rep_data.get("passed", False))
            failed_checks = [
                c["name"]
                for c in rep_data.get("checks", [])
                if c.get("status") == "failed"
            ]
            if not rep_passed or failed_checks:
                msg = (
                    f"report.json did not pass (passed={rep_passed}, "
                    f"failed_checks={failed_checks})"
                )
                errors.append(msg)
                checks.append({"name": "report_json", "status": "failed", "message": msg})
            else:
                checks.append(
                    {
                        "name": "report_json",
                        "status": "passed",
                        "message": "report.json reports passed=True with 0 failed checks",
                    }
                )
        except Exception as exc:
            msg = f"Failed to parse report.json: {exc}"
            errors.append(msg)
            checks.append({"name": "report_json", "status": "failed", "message": msg})

    # 6. Optional USD stage verification (in-process pxr or headless Blender pxr bridge)
    explicit_usd = Path(args.usd) if args.usd is not None else None
    default_usd = out_dir / "scene.usdc"
    from .interop.usd_adapter import _run_blender_usd_verify, detect_pxr_runtime

    pxr_mode, pxr_ref = detect_pxr_runtime()

    def _audit_usd(target: Path) -> Any:
        if pxr_mode == "inprocess":
            return verify_usd(target)
        assert pxr_ref is not None
        return _run_blender_usd_verify(target, Path(pxr_ref))

    if explicit_usd is not None:
        if not explicit_usd.is_file():
            msg = f"USD file not found: {explicit_usd}"
            errors.append(msg)
            checks.append({"name": "usd_stage_audit", "status": "failed", "message": msg})
        elif pxr_mode == "none":
            checks.append(
                {
                    "name": "usd_stage_audit",
                    "status": "skipped",
                    "message": "Neither pxr nor Blender OpenUSD runtime available",
                }
            )
        else:
            usd_res = _audit_usd(explicit_usd)
            checks.append(
                {
                    "name": usd_res.name,
                    "status": usd_res.status,
                    "message": usd_res.message,
                }
            )
            if usd_res.status == "failed":
                errors.append(usd_res.message)
    elif default_usd.is_file() and pxr_mode != "none":
        usd_res = _audit_usd(default_usd)
        checks.append(
            {
                "name": usd_res.name,
                "status": usd_res.status,
                "message": usd_res.message,
            }
        )
        if usd_res.status == "failed":
            errors.append(usd_res.message)
    elif default_usd.is_file():
        checks.append(
            {
                "name": "usd_stage_audit",
                "status": "skipped",
                "message": "scene.usdc present but neither pxr nor Blender OpenUSD runtime available",
            }
        )

    passed = len(errors) == 0
    payload = {
        "out_dir": str(out_dir),
        "passed": passed,
        "checks": checks,
        "errors": errors,
    }
    if args.json:
        _print_json(payload)
    else:
        tag = "PASSED" if passed else "FAILED"
        print(f"[{tag}] Verify {out_dir}")
        for chk in checks:
            print(f"  - {chk['name']}: {chk['status']} — {chk['message']}")

    return 0 if passed else 1


def _cmd_agent(args: argparse.Namespace) -> int:
    targets = [t.strip() for t in args.export.split(",") if t.strip()] if args.export else []
    budget = AgentBudget(
        max_rounds=int(args.max_rounds),
        strict_craft=bool(args.strict_craft),
    )
    res = run_agent_workflow(
        args.task,
        args.out,
        backend=args.backend,
        seed=int(args.seed),
        budget=budget,
        feedback_mode=args.feedback_mode,
        render_final_maps=not bool(args.no_maps),
        export_targets=targets,
        mutate_t1_kind=args.mutate_t1,
    )
    if args.json:
        _print_json(res.to_dict())
    else:
        tag = "ACCEPTED" if res.accepted else "REJECTED"
        score = res.scene_card.get("quality_score", "-")
        print(
            f"[{tag}] {res.scene_id or 'none'} (backend={res.backend}, rounds={res.rounds_used}, "
            f"tools={res.tool_calls_used}, score={score}/100, {res.wall_ms:.0f} ms) -> {Path(args.out)}"
        )
        if res.final_issues:
            for it in res.final_issues[:6]:
                print(f"  - [{it.get('severity', 'info')}] {it.get('code')}: {it.get('message')}")
    return 0 if res.accepted else 1


def _cmd_mcp(args: argparse.Namespace) -> int:
    server = LumiFieldMCPServer(
        work_dir=args.work_dir,
        sim_backend=args.sim_backend,
        auto_sim=bool(args.auto_sim),
        default_square_m=float(args.square_size),
    )
    return server.serve_stdio()


def _cmd_workflow_run(args: argparse.Namespace) -> int:
    report = run_workflow_file(args.workflow, args.out)
    if args.json:
        _print_json(report.to_dict())
    else:
        tag = "PASSED" if report.passed else "FAILED"
        print(
            f"[{tag}] Workflow '{report.workflow_name}' "
            f"({len(report.steps)} steps, {report.total_ms:.0f} ms) -> {Path(args.out)}"
        )
        for st in report.steps:
            print(f"  - {st.step_id} ({st.uses}): {st.status} [{st.latency_ms:.0f} ms]")
            if st.error:
                print(f"      error: {st.error}")
    return 0 if report.passed else 1


def _cmd_workflow_steps(args: argparse.Namespace) -> int:
    steps = STEP_REGISTRY.list_steps()
    if args.json:
        _print_json(steps)
        return 0
    for st in steps:
        print(f"{st['name']:<18}  {st['description']}")
    return 0


def _cmd_critique(args: argparse.Namespace) -> int:
    target = args.preset if args.preset is not None else Path(args.plan)
    scene = build_scene(target, seed=int(args.seed), difficulty=args.difficulty, embodiment=args.embodiment)
    rep = critique_scene(scene, strict_craft=bool(args.strict_craft))
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scene_card.json").write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")
        if args.render_card:
            render_scene_card_png(scene, rep, out_dir / "scene_card.png")
            tf = compute_cost_field_for_scene(scene, plan_spacing_m=0.50)
            render_cost_field_map(
                tf,
                out_dir / "traversability_cost.png",
                paths_xy=[(r.name, r.xy_m) for r in scene.routes],
            )
    if args.json:
        _print_json(rep.to_dict())
    else:
        tag = "PASSED" if rep.passed else "FAILED"
        print(
            f"[{tag}] 3-Gate Critic {scene.scene_id} (score={rep.scene_card['quality_score']}/100, "
            f"G1={rep.gate_status['gate1_kinodynamic']}, "
            f"G2={rep.gate_status['gate2_realism_craft']}, "
            f"G3={rep.gate_status['gate3_geometry_clearance']})"
        )
        for iss in rep.issues:
            print(f"  - [{iss.severity}] {iss.code}: {iss.message}")
    return 0 if rep.passed else 1


def _cmd_mutate(args: argparse.Namespace) -> int:
    target = args.preset if args.preset is not None else Path(args.plan)
    t0_scene = build_scene(target, seed=int(args.seed))
    t1_scene, rep = mutate_scene_t1(
        t0_scene,
        kind=args.kind,
        route_name=args.route,
        station_frac=float(args.station_frac),
        mutation_seed=int(args.mutation_seed),
    )
    out_dir = Path(args.out)
    export_field_ir(t1_scene, out_dir)
    (out_dir / "mutation_report.json").write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")
    if args.json:
        _print_json(rep.to_dict())
    else:
        print(
            f"[T0->T1] {rep.t1_scene_id} (kind={rep.mutation_kind}, "
            f"terrain_preserved={rep.terrain_preserved}) -> {out_dir}"
        )
        for rname, delta in rep.route_detour_deltas.items():
            print(
                f"  - route '{rname}': T0={delta['t0_length_m']} m -> "
                f"T1={delta['t1_length_m']} m (delta={delta['detour_delta_m']} m)"
            )
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    ir = FieldIR.load(args.scene_dir)
    payload: dict[str, Any] = {"point": ir.query_point(args.x, args.y)}
    if args.goal_x is not None and args.goal_y is not None:
        astar = ir.plan_path((args.x, args.y), (args.goal_x, args.goal_y))
        payload["astar_plan"] = astar.to_summary_dict()
    if args.json:
        _print_json(payload)
    else:
        pt = payload["point"]
        print(
            f"FieldIR({args.scene_dir}) @ ({args.x:.2f}, {args.y:.2f}): "
            f"z={pt['height_m']:.3f} m, slope={pt['slope_deg']:.2f} deg, "
            f"traversable={pt['is_traversable']}, cost={pt['traversability_cost']}, mu={pt['friction_mu']}"
        )
        if "astar_plan" in payload:
            ap = payload["astar_plan"]
            print(
                f"  2.5D A* -> ({args.goal_x:.2f}, {args.goal_y:.2f}): "
                f"reachable={ap['reachable']}, length={ap['length_m']} m, "
                f"max_grade={ap['max_grade_deg']} deg"
            )
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    schema = world_plan_json_schema()
    text = json.dumps(schema, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Wrote WorldPlan JSON Schema: {out}")
    else:
        print(text, end="")
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    res = render_usd_views(
        args.scene_dir,
        out_dir=args.out,
        weather=args.weather,
        samples=int(args.samples),
        width=int(args.width),
    )
    if args.json:
        _print_json(res.to_dict())
    else:
        tag = "PASSED" if res.ok else "FAILED"
        print(f"[{tag}] Cycles Render ({res.weather}) -> {args.out or (Path(args.scene_dir) / 'renders')}")
        for k, fname in res.views.items():
            print(f"  - {k}: {fname}")
        if res.visual_audit:
            print(f"  - {res.visual_audit.name}: {res.visual_audit.status} — {res.visual_audit.message}")
        if res.error:
            print(f"  error: {res.error}")
    return 0 if res.ok else 1


def _cmd_tasks(args: argparse.Namespace) -> int:
    target = args.preset if args.preset is not None else Path(args.plan)
    scene = build_scene(
        target,
        seed=int(args.seed),
        difficulty=args.difficulty,
        embodiment=args.embodiment,
    )
    pack = generate_embodied_task_pack(
        scene,
        out_dir=args.out,
        run_rollouts=not bool(args.no_rollouts),
    )
    if args.json:
        _print_json(pack)
    else:
        print(f"[TASKS] {pack['scene_id']} ({pack['biome']}) -> {Path(args.out)}")
        for t in pack["tasks"]:
            tid = t["task_id"]
            if tid == "task01_all_terrain_locomotion":
                r0 = t.get("rollout_t0", {})
                print(
                    f"  - Task 01 All-Terrain: ref={t['reference_length_m']} m, "
                    f"hazards={t['hazard_count']}, rollout_ok={r0.get('success', '-')}, "
                    f"peak_torque={r0.get('peak_torque_multiplier', '-')}x, "
                    f"slip={r0.get('slip_energy_index', '-')}"
                )
            elif tid == "task02_dynamic_wild_vln":
                r1 = t.get("rollout_t1", {})
                print(
                    f"  - Task 02 Dynamic VLN (T0->T1): T0={t['t0_length_m']} m -> T1={t['t1_length_m']} m "
                    f"(detour={t['detour_delta_m']:+.2f} m, rollout_ok={r1.get('success', '-')}, "
                    f"collisions={r1.get('collision_count', '-')})"
                )
            elif tid == "task03_mobile_manipulation":
                print(
                    f"  - Task 03 Mobile Manip: available={t.get('available')}, "
                    f"approach_ok={t.get('approach_reachable', False)}, length={t.get('approach_length_m', '-')} m"
                )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    diag = run_doctor()
    if args.json:
        _print_json(diag)
        return 0 if diag["healthy"] else 1

    print(f"LumiField Doctor — Python {diag['python']['version']} ({'HEALTHY' if diag['healthy'] else 'UNHEALTHY'})")
    print("Core dependencies:")
    for pkg, info in diag["core_dependencies"].items():
        mark = "OK" if info["installed"] else "MISSING"
        print(f"  [{mark:<7}] {pkg:<14} {info['version'] or ''}")
    print("Optional backends:")
    for pkg, info in diag["optional_backends"].items():
        mark = "OK" if info["installed"] else "absent"
        print(f"  [{mark:<7}] {pkg:<14} {(info['version'] or '-'):<10} {info['purpose']}")
    print(f"DEM Bank: {diag['dem_bank']['patch_count']} patches | Presets: {diag['presets']['preset_count']}")
    print("Registered Exporters:")
    for exp in diag["exporters"]:
        avail = "ready" if exp["available"] else f"needs {','.join(exp['requires'])}"
        print(f"  - {exp['name']:<12} [{exp['status']:<12}] ({avail}) — {exp['description']}")
    return 0 if diag["healthy"] else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lumifield",
        description="LumiField: DEM-first procedural outdoor world builder for embodied robotics.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- dem ---
    dem_p = sub.add_parser("dem", help="Inspect, retrieve, and render bundled DEM patches.")
    dem_sub = dem_p.add_subparsers(dest="dem_command", required=True)

    dem_list = dem_sub.add_parser("list", help="List bundled geo-anonymized DEM patches.")
    dem_list.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    dem_list.set_defaults(func=_cmd_dem_list)

    dem_ret = dem_sub.add_parser("retrieve", help="Retrieve best matching DEM patch.")
    dem_ret.add_argument("--biome", type=str, default=None, help="Filter by biome tag.")
    dem_ret.add_argument("--min-relief", type=float, default=None, help="Minimum relief (m).")
    dem_ret.add_argument("--max-relief", type=float, default=None, help="Maximum relief (m).")
    dem_ret.add_argument(
        "--max-slope-p90", type=float, default=None, help="Maximum 90th-percentile slope (deg)."
    )
    dem_ret.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    dem_ret.set_defaults(func=_cmd_dem_retrieve)

    dem_cnt = dem_sub.add_parser("contour", help="Render 2D hillshaded contour map for a DEM.")
    dem_cnt.add_argument("dem", help="Bundled DEM ID or path to .npz/.png/.tif DEM file.")
    dem_cnt.add_argument("-o", "--out", required=True, help="Output PNG path.")
    dem_cnt.add_argument("--accent", default="#1E5142", help="Contour accent hex color.")
    dem_cnt.set_defaults(func=_cmd_dem_contour)

    # --- preset ---
    preset_p = sub.add_parser("preset", help="Inspect curated WorldPlan presets.")
    preset_sub = preset_p.add_subparsers(dest="preset_command", required=True)

    preset_list = preset_sub.add_parser("list", help="List bundled WorldPlan presets.")
    preset_list.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    preset_list.set_defaults(func=_cmd_preset_list)

    # --- build ---
    build_p = sub.add_parser("build", help="Build, verify, and export a LumiField scene.")
    src_grp = build_p.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--preset", type=str, default=None, help="Curated preset ID or alias.")
    src_grp.add_argument("--plan", type=str, default=None, help="Path to a WorldPlan JSON file.")
    build_p.add_argument("-o", "--out", required=True, help="Output directory.")
    build_p.add_argument("--dem", type=str, default=None, help="Optional custom DEM file path.")
    build_p.add_argument("--seed", type=int, default=20261208, help="Deterministic integer seed.")
    build_p.add_argument(
        "--difficulty",
        type=str,
        default=None,
        help="Optional difficulty tier (easy/medium/hard/extreme) or scalar [0.0..1.0].",
    )
    build_p.add_argument(
        "--embodiment",
        type=str,
        default=None,
        help="Optional robot embodiment preset (quadruped_go2, quadruped_medium, wheeled_legged, humanoid_g1, heavy_ugv_m20, mobile_manipulator).",
    )
    build_p.add_argument(
        "--export",
        type=str,
        default=None,
        help="Comma-separated interop export targets (nav2,mujoco,heightmap16,obj,usd).",
    )
    build_p.add_argument(
        "--procedural-dem",
        action="store_true",
        help="Synthesize procedural fallback DEM instead of loading from DEM bank.",
    )
    build_p.add_argument(
        "--usd",
        action="store_true",
        help="Also export self-contained OpenUSD scene.usdc (uses pxr or auto headless Blender bridge).",
    )
    build_p.add_argument(
        "--no-maps",
        action="store_true",
        help="Skip rendering 2D contour/BEV/clearance PNG visualizations.",
    )
    build_p.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    build_p.set_defaults(func=_cmd_build)

    # --- verify ---
    verify_p = sub.add_parser("verify", help="Verify an exported FieldIR output directory.")
    verify_p.add_argument("out_dir", help="Exported FieldIR output directory.")
    verify_p.add_argument("--usd", type=str, default=None, help="Optional USD file to audit.")
    verify_p.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    verify_p.set_defaults(func=_cmd_verify)

    # --- agent ---
    agent_p = sub.add_parser("agent", help="Run the autonomous Agentic Scene Compiler loop from a natural-language task.")
    agent_p.add_argument("task", help="Natural-language scene requirement.")
    agent_p.add_argument("-o", "--out", required=True, help="Output directory for trace, drafts, and accepted scene.")
    agent_p.add_argument("--backend", type=str, default="heuristic", help="Backend: heuristic | openai-compat | c0_blind | c1_tool_oneshot | c2_binary_loop | c3_structured.")
    agent_p.add_argument("--seed", type=int, default=20261208, help="Deterministic master seed.")
    agent_p.add_argument("--max-rounds", type=int, default=5, help="Max plan/verify/repair iterations.")
    agent_p.add_argument("--feedback-mode", type=str, default="structured", choices=("structured", "binary", "none"))
    agent_p.add_argument("--strict-craft", action="store_true", help="Promote Gate 2 realism anti-patterns to hard errors.")
    agent_p.add_argument("--export", type=str, default=None, help="Comma-separated simulator export targets.")
    agent_p.add_argument("--mutate-t1", type=str, default=None, help="Optional T0->T1 mutation kind after acceptance.")
    agent_p.add_argument("--no-maps", action="store_true", help="Skip final 2D map & SceneCard rendering.")
    agent_p.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    agent_p.set_defaults(func=_cmd_agent)

    # --- mcp ---
    mcp_p = sub.add_parser("mcp", help="Start the zero-dependency JSON-RPC 2.0 stdio MCP tool server (with optional live Isaac Sim backend).")
    mcp_p.add_argument("--work-dir", type=str, default="./out/mcp_session", help="Working directory for MCP tool outputs.")
    mcp_p.add_argument("--sim-backend", type=str, default="auto", choices=("auto", "isaacsim", "cpu_preview"), help="Live simulation backend.")
    mcp_p.add_argument("--auto-sim", action="store_true", help="Warm-boot the live background simulator with a default square block on startup.")
    mcp_p.add_argument("--square-size", type=float, default=64.0, help="Default square block side length in meters (default: 64.0).")
    mcp_p.set_defaults(func=_cmd_mcp)

    # --- workflow ---
    wf_p = sub.add_parser("workflow", help="Run declarative YAML/JSON DAG scene production workflows.")
    wf_sub = wf_p.add_subparsers(dest="workflow_command", required=True)
    wf_run = wf_sub.add_parser("run", help="Execute a declarative workflow YAML/JSON file.")
    wf_run.add_argument("workflow", help="Path to workflow YAML or JSON file.")
    wf_run.add_argument("-o", "--out", required=True, help="Output directory.")
    wf_run.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    wf_run.set_defaults(func=_cmd_workflow_run)
    wf_steps = wf_sub.add_parser("steps", help="List registered workflow steps.")
    wf_steps.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    wf_steps.set_defaults(func=_cmd_workflow_steps)

    # --- critique ---
    crit_p = sub.add_parser("critique", help="Run the 3-Gate Critic (2.5D A*, Craft Anti-Patterns, Geometry/Clearance).")
    crit_src = crit_p.add_mutually_exclusive_group(required=True)
    crit_src.add_argument("--preset", type=str, default=None, help="Curated preset ID or alias.")
    crit_src.add_argument("--plan", type=str, default=None, help="Path to a WorldPlan JSON file.")
    crit_p.add_argument("--seed", type=int, default=20261208)
    crit_p.add_argument("--difficulty", type=str, default=None)
    crit_p.add_argument("--embodiment", type=str, default=None)
    crit_p.add_argument("--strict-craft", action="store_true")
    crit_p.add_argument("-o", "--out", type=str, default=None, help="Optional directory to write scene_card.json/.png.")
    crit_p.add_argument("--render-card", action="store_true", help="Render scene_card.png and traversability_cost.png.")
    crit_p.add_argument("--json", action="store_true")
    crit_p.set_defaults(func=_cmd_critique)

    # --- mutate ---
    mut_p = sub.add_parser("mutate", help="Fork a nominal T0 scene into a mutated T1 scenario.")
    mut_src = mut_p.add_mutually_exclusive_group(required=True)
    mut_src.add_argument("--preset", type=str, default=None)
    mut_src.add_argument("--plan", type=str, default=None)
    mut_p.add_argument("-o", "--out", required=True, help="Output directory for mutated T1 FieldIR.")
    mut_p.add_argument("--kind", type=str, default="fallen_log_blockage", help="fallen_log_blockage | rockfall_cluster | obstacle_reseed | difficulty_escalation.")
    mut_p.add_argument("--route", type=str, default=None, help="Target route name.")
    mut_p.add_argument("--station-frac", type=float, default=0.50, help="Fractional station along route [0.15..0.85].")
    mut_p.add_argument("--seed", type=int, default=20261208)
    mut_p.add_argument("--mutation-seed", type=int, default=99173)
    mut_p.add_argument("--json", action="store_true")
    mut_p.set_defaults(func=_cmd_mutate)

    # --- query ---
    qry_p = sub.add_parser("query", help="Query height, normal, slope, cost, and 2.5D A* path on an exported FieldIR directory.")
    qry_p.add_argument("scene_dir", help="Exported FieldIR directory.")
    qry_p.add_argument("--x", type=float, required=True, help="Query X coordinate (m).")
    qry_p.add_argument("--y", type=float, required=True, help="Query Y coordinate (m).")
    qry_p.add_argument("--goal-x", type=float, default=None, help="Optional 2.5D A* goal X (m).")
    qry_p.add_argument("--goal-y", type=float, default=None, help="Optional 2.5D A* goal Y (m).")
    qry_p.add_argument("--json", action="store_true")
    qry_p.set_defaults(func=_cmd_query)

    # --- schema ---
    sch_p = sub.add_parser("schema", help="Export Draft 2020-12 JSON Schema for WorldPlan.json.")
    sch_p.add_argument("-o", "--out", type=str, default=None, help="Optional output file path (prints to stdout if omitted).")
    sch_p.set_defaults(func=_cmd_schema)

    # --- render ---
    rnd_p = sub.add_parser("render", help="Render 5 Cycles multi-views from scene.usdc and run Gate 4 visual audit.")
    rnd_p.add_argument("scene_dir", help="Exported FieldIR + scene.usdc directory.")
    rnd_p.add_argument("-o", "--out", type=str, default=None, help="Output directory for renders (default: <scene_dir>/renders).")
    rnd_p.add_argument("--weather", type=str, default="clear_alpine", choices=("clear_alpine", "golden_raking", "overcast_mist", "alpine_blizzard"))
    rnd_p.add_argument("--samples", type=int, default=48, help="Cycles samples per view.")
    rnd_p.add_argument("--width", type=int, default=1280, help="Horizontal resolution in pixels.")
    rnd_p.add_argument("--json", action="store_true")
    rnd_p.set_defaults(func=_cmd_render)

    # --- tasks ---
    tsk_p = sub.add_parser("tasks", help="Generate embodied Task 01-03 benchmarks, 6-DoF trajectories & closed-loop slip rollouts.")
    tsk_src = tsk_p.add_mutually_exclusive_group(required=True)
    tsk_src.add_argument("--preset", type=str, default=None, help="Curated preset ID or alias.")
    tsk_src.add_argument("--plan", type=str, default=None, help="Path to a WorldPlan JSON file.")
    tsk_p.add_argument("-o", "--out", required=True, help="Output directory for tasks.json and trajectories.npz.")
    tsk_p.add_argument("--seed", type=int, default=20261208)
    tsk_p.add_argument("--difficulty", type=str, default=None)
    tsk_p.add_argument("--embodiment", type=str, default=None)
    tsk_p.add_argument("--no-rollouts", action="store_true", help="Skip closed-loop kinematic/slip rollout execution.")
    tsk_p.add_argument("--json", action="store_true")
    tsk_p.set_defaults(func=_cmd_tasks)

    # --- doctor ---
    doc_p = sub.add_parser("doctor", help="Inspect Python runtime, DEM bank, presets, and simulator export backends.")
    doc_p.add_argument("--json", action="store_true")
    doc_p.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 on success or 1 on failure."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
