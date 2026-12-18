---
name: lumifield-scene-compiler
description: >-
  Author, compile, audit, repair, and mutate realistic metric outdoor simulation worlds
  with LumiField's Agentic Scene Compiler and MCP toolset. Use when translating natural-language
  field robotics requirements into verified WorldPlan contracts, 2.5D kinodynamic trail networks,
  dual-layer OpenUSD / Nav2 / MuJoCo exports, and T0->T1 dynamic world mutations.
---

# LumiField Agentic Scene Compiler Skill

A preview-first, tool-grounded, closed-loop workflow for turning real 1 m LiDAR DEMs and
natural-language robotics requirements into verified, Z-up metric (`metersPerUnit = 1.0`)
outdoor simulation scenes—without toy-CG uniformity or unverified geometry.

## Core Principles

1. **Preview-first draft isolation.** Always build candidate plans into isolated draft
   directories (`draft_r1`, `draft_r2`, ...) and run the 3-Gate Critic before promoting a
   verified world to `accepted/`. Never overwrite a verified T0 world before gates pass.
2. **Never hand-author geometry or NumPy.** The planner/repair agent outputs ONLY
   schema-validated `WorldPlan.json` contracts or whitelisted JSON Patch operations.
   Deterministic synthesis (`lumifield.topo`, `core`, `obstacles`, `export`) owns all
   elevation grids, meshes, and seeds for bit-exact reproducibility.
3. **Never relax `/embodiment/*` to cheat a failing route.** If a route violates
   `max_grade_deg`, `max_cross_slope_deg`, or 2.5D A* reachability, fix the route spline
   via `plan_route_astar`, increase `bench_flatten`, or retrieve a matching DEM patch—do
   not weaken the robot envelope.
4. **Decouple rigid physics from Fake-Depth visuals.** Rigid terrain, non-step-over rocks
   (`h > step_over_height_m`), primary roots, fallen logs, and tree trunks belong under
   `/World/Physics/*`. Fine pebbles (`3-11 cm`), grass tussocks, twigs, and canopies stay
   strictly zero-collision under `/World/Visual/*`.

## Closed-Loop Compilation Protocol

### Step 1: Retrieve & Inspect Topography First
- Call `list_dems()` or `retrieve_dem(biome=..., max_slope_p90_deg=...)` before writing
  any coordinates.
- Always inspect **`nonplanar_relief_m`** and **`plane_r2`** alongside raw `relief_m`:
  prefer high non-planar relief (`dem_03_glacial_basin`: `15.1 m`, `dem_05_scree_gully`: `12.1 m`)
  for dramatic mountain/ridge benchmarks, and gentler tiles (`dem_01_alpine_ridge`, `dem_04_river_bench`)
  for bipedal or wetland/mud slip evaluations.
- Core resampling applies Gaussian pre-smoothing + cubic spline (`order=3`) interpolation
  to `0.10 m` resolution to prevent bilinear grid cross-hatch striations.

### Step 2: Synthesize Hierarchical Multi-Branch Trails (2.5D Kinodynamic)
Follow [realism-checklist.md](./references/realism-checklist.md) to avoid toy-CG layouts:
- **Extend primary routes toward stage boundaries** (avoid isolated ribbons hanging mid-map).
- **Include >= 2-3 branches**: primary spine + bypass loop or secondary exit spur.
- **Stagger opposite forks by >= 3-6 m** to form organic Y-junctions instead of sterile
  X-crossroads (enforced by Gate 2 `STERILE_X_CROSSROAD`).
- **Use `plan_route_astar` / `synthesize_network`** when authoring new trails or targeting
  strict embodiments (e.g., `humanoid_g1`, `mobile_manipulator`) on steep DEMs.
- **Keep corridor width >= `0.5 * footprint_width_m + clearance_margin_m + 0.25 m`**.

### Step 3: Build & Run the 3-Gate Critic (`critique_scene`)
Every draft is audited across three automated gates returning structured `Issue[]` + `fix_hints`:
1. **Gate 1 — Kinodynamic 2.5D Reachability**: Verifies 8-connected directional-grade &
   cross-slope A* paths between every route's start and end on the obstacle-inflated cost field.
2. **Gate 2 — Procedural Realism & Craft**: Checks multi-branch hierarchy, primary boundary
   extension, Y-junction stagger separation, junction shrub sightline apron (`> 2.4 m`),
   and geological obstacle coverage.
3. **Gate 3 — Static Geometry & Swept Clearance**: Checks grid finiteness, mesh integrity,
   route longitudinal grade / cross-slope limits, junction vertical continuity (`<= 0.15 m`),
   and swept-corridor rigid obstacle clearance.

### Step 4: Constrained JSON-Patch Repair
When `critique_scene` returns errors:
- Inspect each `Issue` (`code`, `where`, `measured`, `limit`, `fix_hints`).
- Call `plan_route_astar` for `ROUTE_GRADE_EXCEEDED`, `ROUTE_CROSS_SLOPE_EXCEEDED`, or
  `ASTAR_ROUTE_UNREACHABLE`, then apply minimal `PatchOp`s via `apply_plan_patch`.
- Re-build and re-critique until all gates pass or the round budget terminates.

### Step 5: Promote, Export, Visual Audit & Task Generation
Once accepted:
- Export downstream artifacts with `export_scene_target` (`nav2`, `mujoco`, `heightmap16`,
  `obj`, or `usd` / `isaacsim`)—each includes automatic round-trip verification (`0` external USD refs).
- Run `render_scene_views(scene_key=..., weather=...)` to render 5 canonical Cycles OPTIX views
  (including adaptive uphill 3D diorama & robot eye-level) and pass **Gate 4 Visual Audit**.
- Run `generate_embodied_tasks(scene_key=...)` to produce Task 01 (All-Terrain), Task 02
  (Dynamic Wild VLN T0->T1), and Task 03 (Mobile Manipulation) with 6-DoF trajectories & 20 Hz slip rollouts.
- Fork dynamic evaluation variants via `mutate_scene_t1` (`fallen_log_blockage`,
  `rockfall_cluster`, `obstacle_reseed`, `difficulty_escalation`) while verifying exact
  terrain SHA-256 preservation and measuring 2.5D A* replan detour deltas.

## Coarse-to-Fine 4-Phase Design & Self-Repair Protocol (Live Isaac Sim MCP)
Always follow this strict 4-phase progression so layout decisions happen cheaply in Greybox before high-poly lifting, and active-vision RGBD+Semantic inspection focuses on surgical polish:

1. **Phase 0 · Intent & Topography Retrieval (`list_dems` / `retrieve_dem`)**
   - Parse user intent (biome, dramatic relief vs gentle terrain, robot embodiment, task goals).
   - Inspect `nonplanar_relief_m` and `plane_r2` (choose `dem_03_glacial_basin` / `dem_05_scree_gully` for steep ridges; `dem_04_river_bench` for mud/wetlands).
2. **Phase 1 · Low-Poly Greybox Blockout & Multi-View Layout Iteration**
   - Call `sim_init_greybox(size_m=64, dem_id=..., biome=...)` to build a fast (`0.40 m`) contour-shaded terrain with bright ochre route ribbons and color-coded low-poly proxy anchors (`camp`, `boardwalk`, `puddle`, `mud`, `tree_grove`, `boulder_cluster`, `signpost`, `cairn`, `supply_box`).
   - Call `sim_capture_multiview(modality="rgb")` (and optionally `"semantic"`) to inspect a single **2×2 Multi-View Contact Sheet** (Top-Down BEV + Uphill 3D + Opposite 3D + Trail Eye-Level).
   - Inspect route grades/anchor slopes via `layout_list_anchors()`, then iterate rapidly (`< 0.5 s` reload!) with `layout_upsert_anchor`, `layout_remove_anchor`, and `layout_update_route` until spatial composition, junction spacing, and grades look clean from all 4 views.
3. **Phase 2 · High-Poly Procedural Asset Lifting (`sim_lift_to_highpoly`)**
   - Once the Greybox layout is approved, call `sim_lift_to_highpoly()` to replace every proxy anchor & route with full `0.10 m` high-poly procedural geometry, D8 hydrology, 5-layer curvature PBR + Contact-AO, geological skirt, and Swept-Corridor Clearance Solver.
4. **Phase 3 · Active-Vision RGBD/Semantic Inspection & Surgical Self-Repair**
   - Now fly the 6-DoF observer camera (`camera_snap_view`, `camera_set_pose`, `camera_move`) to junctions, props, and steep bends and call `camera_capture(modalities=["rgb", "depth", "semantic"])`.
   - Fix fine defects in-place (`world_edit_region`, `world_place_prop`, `world_set_lighting`) and re-capture to visually confirm before running final `critique_scene(scene_key="live")`, `export_scene_target`, and `generate_embodied_tasks`.

## Delivery Modes
- **Autonomous CLI**: `lumifield agent "<natural language prompt>" -o ./out/run`
- **Live Isaac Sim MCP Server**: `lumifield mcp --auto-sim --square-size 64` (30 tools: 4-phase Greybox->Highpoly->Active-Vision + Compiler + Tasks + Skill & Schema)
- **Declarative DAG**: `lumifield workflow run workflows/alpine_agent_pipeline.yaml -o ./out/wf`
