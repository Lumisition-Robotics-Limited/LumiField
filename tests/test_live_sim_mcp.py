"""Tests for live square-block SimSession, 6-DoF RGBD/Semantic camera, surgical edits, and MCP image blocks."""
from __future__ import annotations

import json
from pathlib import Path

from lumifield.agent.mcp_server import LumiFieldMCPServer
from lumifield.sim import SimSession


def test_sim_session_square_block_camera_and_edits(tmp_path: Path) -> None:
    """Square 64x64 m block initializes cleanly, moves camera, captures RGBD+Seg, and performs surgical edits."""
    sim = SimSession(tmp_path / "sim", backend="cpu_preview", default_size_m=64.0)
    info = sim.init_world(size_m=64.0, mode="blank_square", biome="alpine", seed=42)
    assert info["size_m"] == [64.0, 64.0]
    assert info["scene_id"].startswith("square_sandbox_64m")
    assert info["version"] == 1

    # Camera pose & relative 6-DoF flight
    p1 = sim.camera_snap_view(mode="route_eye", station_frac=0.35, eye_height_m=0.70)
    p2 = sim.camera_move(forward_m=2.5, right_m=0.5, d_yaw_deg=10.0, d_pitch_deg=-3.0)
    assert p2["eye_xyz"] != p1["eye_xyz"]
    assert p2["yaw_deg"] != p1["yaw_deg"]

    # Capture RGB + Depth + Semantic
    cap = sim.camera_capture(modalities=["rgb", "depth", "semantic"], width=320, height=200)
    assert cap["ok"] is True
    for key in ("rgb", "depth_vis", "depth_npy", "semantic_vis", "semantic_npy"):
        assert Path(cap["files"][key]).is_file()
    assert cap["telemetry"]["depth_stats"]["valid_ratio"] > 0.5
    assert "terrain" in cap["telemetry"]["semantic_full_pct"]

    # Surgical edits: sculpt hill, add puddle, add boulders, place prop, clear obstacles
    e1 = sim.edit_region(center_xy=(32.0, 32.0), radius_m=5.0, action="sculpt_hill", delta_z_m=2.5)
    assert e1["version"] == 2
    e2 = sim.edit_region(center_xy=(26.0, 30.0), radius_m=2.0, action="add_puddle")
    assert "water_surface_z_m" in e2["edit"]
    e3 = sim.edit_region(center_xy=(36.0, 30.0), radius_m=2.5, action="add_boulders", count=4)
    assert e3["edit"]["added_boulders"] == 4
    p_res = sim.place_prop(kind="supply_box", xy=(28.0, 34.0), yaw_deg=15.0)
    assert p_res["prop"]["kind"] == "supply_box"
    e4 = sim.edit_region(center_xy=(36.0, 30.0), radius_m=3.5, action="clear_obstacles")
    assert e4["edit"]["removed_rock_footprints"] >= 1

    # Verify edit log persisted
    log_lines = (tmp_path / "sim" / "edit_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) >= 6
    sim.close()


def test_mcp_live_sim_tools_and_image_blocks(tmp_path: Path) -> None:
    """MCP server exposes all 23 tools and returns native base64 image blocks on camera_capture."""
    srv = LumiFieldMCPServer(work_dir=tmp_path / "mcp", sim_backend="cpu_preview", auto_sim=False)
    try:
        tools_rep = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_rep["result"]["tools"]}
        assert len(tool_names) >= 23
        for required in (
            "sim_init_world",
            "sim_status",
            "camera_set_pose",
            "camera_move",
            "camera_snap_view",
            "camera_capture",
            "world_edit_region",
            "world_place_prop",
            "world_set_lighting",
        ):
            assert required in tool_names

        # Init square world with real cropped DEM and capture RGB + Semantic image blocks
        r_init = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "sim_init_world",
                    "arguments": {"size_m": 48.0, "dem_id": "dem_03_glacial_basin", "mode": "dem"},
                },
            }
        )
        d_init = json.loads(r_init["result"]["content"][0]["text"])
        assert d_init["ok"] is True
        assert d_init["data"]["scene_key"] == "live"
        assert d_init["data"]["size_m"] == [48.0, 48.0]

        r_cap = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "camera_capture",
                    "arguments": {"modalities": ["rgb", "depth", "semantic"], "width": 320, "height": 200},
                },
            }
        )
        blocks = r_cap["result"]["content"]
        assert blocks[0]["type"] == "text"
        img_blocks = [b for b in blocks if b["type"] == "image"]
        assert len(img_blocks) == 3
        assert all(b["mimeType"] == "image/jpeg" and len(b["data"]) > 100 for b in img_blocks)
    finally:
        srv.toolbox.close()


def test_greybox_layout_multiview_and_highpoly_lift(tmp_path: Path) -> None:
    """Coarse-to-fine workflow: Greybox 4-view -> anchor adjust -> High-Poly asset lift."""
    srv = LumiFieldMCPServer(work_dir=tmp_path / "gb_mcp", sim_backend="cpu_preview", auto_sim=False)
    try:
        tools_rep = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = {t["name"] for t in tools_rep["result"]["tools"]}
        assert len(names) >= 30
        for req in ("sim_init_greybox", "sim_capture_multiview", "layout_list_anchors", "layout_upsert_anchor", "layout_remove_anchor", "layout_update_route", "sim_lift_to_highpoly"):
            assert req in names

        r_gb = srv.handle_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "sim_init_greybox", "arguments": {"size_m": 48.0, "dem_id": "dem_03_glacial_basin", "mode": "dem"}},
        })
        d_gb = json.loads(r_gb["result"]["content"][0]["text"])
        assert d_gb["ok"] is True and d_gb["data"]["phase"] == "greybox"
        assert len(d_gb["data"]["anchors"]) >= 5

        r_mv = srv.handle_request({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "sim_capture_multiview", "arguments": {"modality": "rgb", "width": 240, "height": 150}},
        })
        assert len([b for b in r_mv["result"]["content"] if b["type"] == "image"]) == 1

        r_up = srv.handle_request({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "layout_upsert_anchor", "arguments": {"anchor_id": "puddle_custom", "kind": "puddle", "xy": [24.0, 24.0], "radius_m": 2.0}},
        })
        assert json.loads(r_up["result"]["content"][0]["text"])["ok"] is True

        r_hp = srv.handle_request({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "sim_lift_to_highpoly", "arguments": {}},
        })
        d_hp = json.loads(r_hp["result"]["content"][0]["text"])
        assert d_hp["ok"] is True and d_hp["data"]["phase"] == "highpoly"
        assert d_hp["data"]["spacing_m"] == 0.10
        assert d_hp["data"]["lifted_anchors"].get("puddle", 0) >= 1
    finally:
        srv.toolbox.close()
