# Changelog

All notable changes to LumiField are documented in this file.

## [0.2.0] - 2026-12-18

### Added
- **Agentic Scene Compiler (`lumifield.agent`)**:
  - Budgeted preview-first state machine (`plan -> validate -> build -> 3-gate critique -> whitelisted JSON-Patch repair -> promote`) with full `trace.jsonl` provenance (`lumifield agent`).
  - **3-Gate Critic (`critique_scene`)**: Gate 1 directional 2.5D A* reachability, Gate 2 quantitative procedural realism & anti-pattern audit (staggered Y-forks vs sterile X-crossroads, primary boundary extension, junction shrub sightline apron, obstacle coverage), and Gate 3 static geometry/slope/clearance verification + `SceneCard` metrics & PNG.
  - **30 L1 JSON-Schema Tools (`LumiFieldToolbox`)** exposed identically to the in-process loop and a **zero-dependency JSON-RPC 2.0 stdio MCP Server (`lumifield mcp`)** (14 compiler/task tools + 7 Greybox-to-Highpoly layout tools + 9 live Sim-in-the-Loop active-vision & surgical editing tools returning native MCP `image` blocks).
- **4-Phase Coarse-to-Fine Greybox → High-Poly Asset Lift (`lumifield.sim.greybox`)**:
  - Phase 1 fast `0.40 m` Low-Poly Greybox blockout (`sim_init_greybox`, `sim_capture_multiview` 2×2 contact sheet in `< 1 s`, `layout_upsert_anchor`, `layout_remove_anchor`, `layout_update_route`) → Phase 2 one-call `sim_lift_to_highpoly()` replacing every approved proxy anchor with full `0.10 m` procedural geometry, hydrology, and 5-layer PBR → Phase 3 active-vision RGBD+Semantic surgical polish.
- **Persistent Live NVIDIA Isaac Sim 5.1 Daemon & Active-Vision Camera (`lumifield.sim`)**:
  - Background `isaac_daemon.py` TCP JSON-line server (`LUMIFIELD_ISAAC_PYTHON` / `ISAAC_PYTHON` discovery + CPU fallback) auto-initializing a **`64 m × 64 m` square metric block** (`--auto-sim --square-size 64`) with USD hot-reloading (`~0.73 s`) and live RTX `omni.replicator` **RGB + Metric Depth (`distance_to_image_plane`) + 15-Class Semantic Segmentation** (`~0.22 s/shot`).
  - Controllable 6-DoF observer camera (`camera_set_pose`, `camera_move`, `camera_snap_view`, `camera_capture`) + event-sourced surgical editing (`world_edit_region`, `world_place_prop`, `world_set_lighting`, `edit_log.jsonl`).
  - **Pluggable Agent Backends**: OpenAI-compatible HTTP client (`LUMIFIELD_LLM_*`), deterministic tool-calling `HeuristicAgentBackend`, and offline `ScriptedMockBackend`.
  - **T0 -> T1 Dynamic World Mutator (`mutate_scene_t1`, `lumifield mutate`)**: injects fallen timber blockages, rockfalls, isolated obstacle re-seeding, or difficulty escalation while proving exact base-terrain preservation and measuring 2.5D A* detour deltas.
- **2.5D Kinodynamic Traversability & Runtime Query (`lumifield.traversability`)**:
  - 2.5D cost field incorporating slope, roughness, rigid obstacle inflation, trail wear preference, and spatially varying friction proxy `mu(x, y)`.
  - 8-connected directional-grade & cross-slope 2.5D A* pathfinder + RDP spline control-point synthesizer (`plan_path_astar_25d`, `synthesize_network_for_dem`).
  - `FieldIR.load(dir)` O(1) query API (`height_at`, `normal_at`, `slope_at`, `cost_at`, `friction_at`, `is_traversable`, `nearest_route`, `plan_path`) and `lumifield query` CLI.
- **Simulator Interop & Plugin Registry (`lumifield.interop`)**:
  - Unified `Exporter` protocol with `entry_points` discovery (`lumifield.exporters`) and built-in round-trip verified exporters for **ROS2 / Nav2** (`PGM + YAML`), **MuJoCo** (`MJCF + 16-bit hfield`), **16-bit PNG Heightmap** (with quantization RMSE audit), **Wavefront OBJ**, and **OpenUSD** (`pxr`).
  - Runtime environment diagnostics via `lumifield doctor`.
- **Declarative DAG Workflow Engine (`lumifield.workflow`)**:
  - Topological YAML/JSON DAG runner with SHA-256 stage provenance (`workflow_provenance.json`), `entry_points` step plugins (`lumifield.steps`), and `dataset_index` curation (`index.jsonl` with deterministic train/val/test splits).
- **Variation & Schema (`lumifield.variation`)**:
  - Hierarchical layer seeding (`SeedSpec`), monotonic `DifficultyProfile`, 6 robot embodiment presets (`quadruped_go2`, `quadruped_medium`, `wheeled_legged`, `heavy_ugv_m20`, `humanoid_g1`, `mobile_manipulator`), and Draft 2020-12 JSON Schema export (`lumifield schema`).
- **Sanitized Skill Package (`skills/lumifield-scene-compiler/`)**:
  - Distilled outdoor scene-craft `SKILL.md` + anti-pattern checklist + MCP protocol guide injected into the compiler prompt and served as an MCP resource.
- **5-Layer Procedural World Complexity (`lumifield.world`)**:
  - **D8 Hydrology & Terramechanics (`hydrology.py`)**: steepest-descent flow accumulation, Topographic Wetness Index, spatially coupled `friction_mu(x,y)` (`[0.18, 0.80]`), Bekker `sinkage_depth_m`, and 7-class `surface_class` serialized into `scene.npz`.
  - **Environmental Hazards (`hazards.py`)**: hydrologically sited flooded trail puddles (depressed basins + zero-collision reflective `water_puddles` mesh) and rutted mud mires with dual wheel/foot tracks and coupled friction/sinkage penalties.
  - **Field Structures & Task Props (`structures.py`)**: 18-plank `timber_boardwalk` trail decking, corridor-safe `trail_signposts` & 4-tier `trail_cairns`, and `CampClearing` `camp_stone_pad` + rigid red `supply_box` for mobile manipulation.
  - **Self-Contained 5-Layer PBR Soil + Contact-AO (`pbr_surface.py`)**: domain-warped 5-layer biome shading + Gaussian-feathered snowline/mud shorelines + exponential Contact-AO under rocks and trunks, baked directly into `scene.usdc` `primvars:displayColor` & `primvars:surfaceRoughness` (`0` external textures) alongside scalloped 5-whorl conifers.
- **Automatic Blender `pxr` OpenUSD Bridge & Gate 4 Cycles Visual Audit (`export/render_cycles.py`, `interop/usd_adapter.py`)**:
  - Auto-detects headless Blender bundled `pxr` when standalone `usd-core` is absent, emits `isaac_sim_manifest.json`, renders 5 canonical Cycles views across 4 weather presets (`lumifield render`), and runs quantitative Gate 4 exposure/contrast/color checks.
- **Embodied Tasks 01–03 & Closed-Loop Slip Rollout Evaluator (`lumifield.tasks`, `lumifield tasks`)**:
  - Generates 6-DoF reference trajectories (`trajectories.npz`) and `tasks.json` for Task 01 (All-Terrain Locomotion), Task 02 (Dynamic Wild VLN T0→T1 fallen-log detour + NL instructions), and Task 03 (Mobile Manipulation), evaluated via a 20 Hz pure-pursuit + reactive-avoidance terramechanics slip simulator.
- **Reproducible Evaluation Suite (`experiments/e1..e4`)**:
  - E1 determinism & T0->T1 isolation, E2 difficulty/traversability sweep, E3 core craft ablation, and E4 closed-loop embodied tasks & terramechanics rollouts.

## [0.1.0] - 2026-12-17

### Added
- Initial DEM-first deterministic outdoor world pipeline (`topo`, `core`, `obstacles`, `export`), 5 geo-anonymized USGS 3DEP 1 m DEM patches, 5 curated `WorldPlan` presets, swept-corridor clearance solver, FieldIR export, optional pure-`pxr` dual-layer OpenUSD exporter, and release compliance auditor.
