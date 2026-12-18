# Agentic Workflow & MCP Integration Protocol

## 1. Connecting via MCP (Claude Code / Codex / Cursor / Antigravity)

Run the zero-dependency JSON-RPC 2.0 stdio server directly from any installed environment:

```bash
# Core CPU + OpenUSD compiler & task tools
lumifield mcp --work-dir ./out/mcp_session

# Optional: auto-boot persistent NVIDIA Isaac Sim 5.1 RTX RGBD/Semantic daemon on a 64x64 m square block
export LUMIFIELD_ISAAC_PYTHON="/path/to/isaac-env/bin/python"
lumifield mcp --work-dir ./out/mcp_session --auto-sim --square-size 64
```

Exposed MCP resources:
- `lumifield://skill/scene-compiler` — this skill's domain instructions
- `lumifield://schema/world-plan` — Draft 2020-12 JSON Schema for `WorldPlan.json`

Exposed **30 MCP tools** (all return non-throwing `{ok, tool, data, issues, error}` envelopes; camera tools also attach native MCP `image` blocks):

### Compiler, Audit & Embodied Tasks (14 tools)
1. `list_dems` / `retrieve_dem`
2. `list_presets` / `load_preset`
3. `plan_route_astar` / `synthesize_network`
4. `validate_plan` / `apply_plan_patch`
5. `build_scene` / `critique_scene`
6. `mutate_scene_t1` / `export_scene_target`
7. `render_scene_views` / `generate_embodied_tasks`

### Phase 1–2 Coarse-to-Fine Greybox Layout & High-Poly Lifting (7 tools)
8. `sim_init_greybox` / `sim_capture_multiview`
9. `layout_list_anchors` / `layout_upsert_anchor` / `layout_remove_anchor`
10. `layout_update_route` / `sim_lift_to_highpoly`

### Phase 3 Live Active-Vision Camera & Surgical Editing (9 tools)
11. `sim_init_world` / `sim_status`
12. `camera_set_pose` / `camera_move` / `camera_snap_view` / `camera_capture`
13. `world_edit_region` / `world_place_prop` / `world_set_lighting`

## 2. Whitelisted JSON Patch Paths

`apply_plan_patch` enforces strict structural safety:
- **Allowed**: `/plan_id`, `/dem_id`, `/biome`, `/micro_relief_m`, `/routes/*`, `/zones/*`,
  `/obstacles/*`, `/metadata/*`
- **Protected by default**: `/embodiment/*` (cannot be relaxed during automated repair
  unless explicitly permitted by caller via `allow_embodiment_edit=True`).

## 3. OpenAI-Compatible Live LLM Configuration

To run `lumifield agent` with any OpenAI-compatible API endpoint,
export neutral environment variables:

```bash
export LUMIFIELD_LLM_BASE_URL="https://api.example.com/v1"
export LUMIFIELD_LLM_API_KEY="your-key"
export LUMIFIELD_LLM_MODEL="your-model-name"
lumifield agent "Alpine ridge with 3 branches for quadruped Go2, hard difficulty" -o ./out/live --backend openai-compat
```
