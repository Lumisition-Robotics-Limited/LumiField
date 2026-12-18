"""Tests for 3-Gate Critic, JSON Patch whitelist, T0->T1 mutator, MCP server, Agent loop & DAG workflow."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from lumifield import build_scene, load_preset
from lumifield.agent import (
    AgentBudget,
    LumiFieldMCPServer,
    LumiFieldToolbox,
    PatchOp,
    ScriptedMockBackend,
    TraceRecorder,
    apply_plan_patch,
    critique_scene,
    is_path_allowed,
    mutate_scene_t1,
    run_agent_workflow,
)
from lumifield.cli import main as cli_main
from lumifield.workflow import run_workflow_spec


def test_patcher_whitelist_blocks_embodiment_cheating() -> None:
    """Whitelisted patcher accepts valid route/obstacle edits and blocks /embodiment/* relaxation."""
    plan = load_preset("alpine_ridge")
    assert is_path_allowed("/routes/0/bench_flatten") is True
    assert is_path_allowed("/obstacles/rock_density") is True
    assert is_path_allowed("/embodiment/max_grade_deg", allow_embodiment_edit=False) is False

    bad_plan, issues = apply_plan_patch(
        plan,
        [PatchOp(op="replace", path="/embodiment/max_grade_deg", value=45.0)],
        allow_embodiment_edit=False,
    )
    assert bad_plan is None
    assert any(i["code"] == "PATCH_PATH_FORBIDDEN" for i in issues)

    good_plan, ok_issues = apply_plan_patch(
        plan,
        [
            PatchOp(op="replace", path="/routes/0/bench_flatten", value=0.85),
            PatchOp(op="replace", path="/obstacles/rock_density", value=0.8),
        ],
    )
    assert good_plan is not None and ok_issues == []
    assert good_plan.routes[0].bench_flatten == pytest.approx(0.85)
    assert good_plan.obstacles.rock_density == pytest.approx(0.8)


def test_three_gate_critic_passes_preset_and_detects_craft_and_grade_defects() -> None:
    """3-Gate Critic passes curated alpine_ridge and catches sterile X-crossroad & steep straight routes."""
    ok_scene = build_scene("alpine_ridge", seed=20261208)
    ok_rep = critique_scene(ok_scene, strict_craft=False)
    assert ok_rep.passed is True, ok_rep.to_dict()
    assert ok_rep.gate_status["gate1_kinodynamic"] in ("passed", "warn")
    assert ok_rep.gate_status["gate3_geometry_clearance"] in ("passed", "warn")
    assert ok_rep.scene_card["quality_score"] >= 80

    # Construct a defective plan: single unextended steep ribbon on scree_gully for strict humanoid
    bad_plan = load_preset("scree_gully").to_dict()
    bad_plan["embodiment"]["max_grade_deg"] = 14.0
    bad_plan["embodiment"]["max_cross_slope_deg"] = 10.0
    bad_plan["routes"] = [
        {
            "name": "BadMain",
            "label": "Short Steep Ribbon",
            "tier": "primary",
            "control_points_xy": [[22.0, 20.0], [48.0, 32.0], [72.0, 44.0]],
            "half_width_m": 0.95,
            "wear": 0.75,
            "bench_flatten": 0.40,
            "is_loop": False,
        }
    ]
    from lumifield.schema import WorldPlan

    bad_scene = build_scene(WorldPlan.from_dict(bad_plan), seed=20261208)
    bad_rep = critique_scene(bad_scene, strict_craft=True)
    assert bad_rep.passed is False
    codes = {i.code for i in bad_rep.issues}
    assert "SINGLE_RIBBON_NETWORK" in codes
    assert "UNEXTENDED_PRIMARY_ROUTE" in codes
    assert ("ROUTE_GRADE_EXCEEDED" in codes) or ("ROUTE_CROSS_SLOPE_EXCEEDED" in codes)


def test_t0_to_t1_mutator_preserves_terrain_and_injects_blockage() -> None:
    """T0->T1 fallen_log_blockage preserves terrain hash bit-for-bit and injects rigid hazard."""
    t0 = build_scene("river_bench", seed=20261208)
    t1, rep = mutate_scene_t1(t0, kind="fallen_log_blockage", station_frac=0.50)

    assert rep.terrain_preserved is True
    assert rep.t0_heights_sha256 == rep.t1_heights_sha256
    assert "t1_injected_fallen_log" in t1.meshes
    assert len(t1.rock_footprints) == len(t0.rock_footprints) + 5
    main_delta = rep.route_detour_deltas[t0.routes[0].name]
    assert main_delta["t0_reachable"] is True
    assert main_delta["t1_reachable"] is True
    # Detour around the fallen log should cost strictly more or increase path length
    assert main_delta["t1_cost"] >= main_delta["t0_cost"]


def test_mcp_server_jsonrpc_stdio_protocol(tmp_path: Path) -> None:
    """Zero-dependency stdio MCP server handles initialize, tools/list, resources, and tools/call."""
    server = LumiFieldMCPServer(work_dir=tmp_path / "mcp_work")
    requests_jsonl = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {}}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "resources/read",
                    "params": {"uri": "lumifield://skill/scene-compiler"},
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "retrieve_dem", "arguments": {"biome": "alpine"}},
                }
            ),
        ]
    ) + "\n"

    out_buf = io.StringIO()
    rc = server.serve_stdio(io.StringIO(requests_jsonl), out_buf)
    assert rc == 0
    replies = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert len(replies) == 5  # notification emits no reply

    assert replies[0]["result"]["serverInfo"]["name"] == "lumifield-mcp"
    tool_names = {t["name"] for t in replies[1]["result"]["tools"]}
    assert {"list_dems", "retrieve_dem", "plan_route_astar", "build_scene", "critique_scene", "mutate_scene_t1"} <= tool_names
    assert len(replies[2]["result"]["resources"]) == 2
    assert "LumiField" in replies[3]["result"]["contents"][0]["text"]
    call_payload = json.loads(replies[4]["result"]["content"][0]["text"])
    assert call_payload["ok"] is True
    assert call_payload["data"]["dem_id"].startswith("dem_")


def test_agent_loop_repairs_broken_plan_and_records_trace(tmp_path: Path) -> None:
    """Agent loop repairs both scripted schema errors and live C0 craft/grade defects via JSON Patch."""
    # 1. ScriptedMockBackend test: invalid dem_id fixed in round 1 -> accepted in round 2
    valid_plan = load_preset("river_bench").to_dict()
    broken_plan = dict(valid_plan)
    broken_plan["dem_id"] = "invalid_dem_placeholder"
    mock = ScriptedMockBackend(
        initial_plan=broken_plan,
        repair_script=[[PatchOp(op="replace", path="/dem_id", value="dem_04_river_bench")]],
    )
    res_mock = run_agent_workflow(
        "River bench scene for quadruped",
        tmp_path / "mock_run",
        backend=mock,
        seed=20261208,
        budget=AgentBudget(max_rounds=3),
        render_final_maps=False,
    )
    assert res_mock.accepted is True
    assert res_mock.rounds_used == 2
    events = TraceRecorder.load(tmp_path / "mock_run" / "trace.jsonl")
    assert len(events) >= 5
    assert any(ev["phase"] == "repair" and ev["payload"].get("applied") is True for ev in events)

    # 2. Live HeuristicAgentBackend repairing a broken C0 plan under strict_craft=True
    c0_broken = load_preset("valley_slope").to_dict()
    c0_broken["routes"] = [
        {
            "name": "Main",
            "label": "Short Main",
            "tier": "primary",
            "control_points_xy": [[16.0, 20.0], [48.0, 32.0], [78.0, 44.0]],
            "half_width_m": 0.90,
            "wear": 0.75,
            "bench_flatten": 0.45,
            "is_loop": False,
        }
    ]
    res_live = run_agent_workflow(
        "Woodland valley multi-branch trail for quadruped Go2, medium difficulty",
        tmp_path / "repair_run",
        backend="c3_structured",
        seed=20261208,
        budget=AgentBudget(max_rounds=4, strict_craft=True),
        render_final_maps=False,
        export_targets=["nav2"],
        mutate_t1_kind="fallen_log_blockage",
        initial_plan_override=c0_broken,
    )
    assert res_live.accepted is True, res_live.to_dict()
    assert res_live.rounds_used >= 2
    assert (tmp_path / "repair_run" / "accepted" / "export_nav2" / "nav2_map.yaml").is_file()
    assert (tmp_path / "repair_run" / "t1_mutated" / "mutation_report.json").is_file()


def test_declarative_workflow_dag_and_cli_subcommands(tmp_path: Path) -> None:
    """Declarative DAG runner executes multi-step pipeline, curates index.jsonl, and catches cycles."""
    spec = {
        "name": "test_dag",
        "seed": 20261208,
        "steps": [
            {
                "id": "build",
                "uses": "build_batch",
                "params": {"presets": ["river_bench"], "difficulties": ["easy"], "seeds": [20261208]},
            },
            {
                "id": "audit",
                "uses": "critique",
                "needs": ["build"],
                "params": {"strict_craft": False, "render_cards": False},
            },
            {
                "id": "export_targets",
                "uses": "export",
                "needs": ["audit"],
                "params": {"targets": ["nav2", "heightmap16"]},
            },
            {
                "id": "curate",
                "uses": "dataset_index",
                "needs": ["export_targets"],
                "params": {"filename": "index.jsonl"},
            },
        ],
    }
    wf_rep = run_workflow_spec(spec, tmp_path / "wf_out")
    assert wf_rep.passed is True
    assert wf_rep.execution_order == ["build", "audit", "export_targets", "curate"]
    assert (tmp_path / "wf_out" / "workflow_provenance.json").is_file()
    idx_lines = (tmp_path / "wf_out" / "index.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(idx_lines) == 1
    row = json.loads(idx_lines[0])
    assert row["split"] in ("train", "val", "test")
    assert len(row["scene_npz_sha256"]) == 64

    # Cycle detection
    cyclic = {
        "name": "bad_cycle",
        "steps": [
            {"id": "a", "uses": "critique", "needs": ["b"]},
            {"id": "b", "uses": "critique", "needs": ["a"]},
        ],
    }
    with pytest.raises(ValueError, match="cycle"):
        run_workflow_spec(cyclic, tmp_path / "wf_bad")

    # CLI agent / critique / mutate smoke tests
    assert (
        cli_main(
            [
                "agent",
                "River bench trail for quadruped Go2, easy difficulty",
                "-o",
                str(tmp_path / "cli_agent"),
                "--no-maps",
                "--json",
            ]
        )
        == 0
    )
    assert cli_main(["critique", "--preset", "river_bench", "--json"]) == 0
    assert cli_main(["mutate", "--preset", "river_bench", "-o", str(tmp_path / "cli_mut"), "--json"]) == 0
