# LumiField

[![Project Page](https://img.shields.io/badge/Project-Page-FF304C.svg)](https://lumisition-robotics-limited.github.io/LumiField/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CPU Reproducible](https://img.shields.io/badge/Runtime-CPU%20Only-10B981.svg)](#installation)
[![MCP Ready](https://img.shields.io/badge/MCP-JSON--RPC%202.0%20Stdio-7C3AED.svg)](#2-mcp-server-with-persistent-live-isaac-sim--active-rgbdsemantic-camera)

[![LumiField Official Film](site/media/img/film_poster.webp)](https://lumisition-robotics-limited.github.io/LumiField/#film)

## Open-Source Roadmap / TODO

- [x] **Skill & Scene Compiler** — Open-source agentic skill package ([`skills/lumifield-scene-compiler/`](skills/lumifield-scene-compiler/SKILL.md)), 30-tool MCP server, deterministic DEM compiler, 3-Gate Critic, and multi-simulator exporters
- [ ] **Outdoor Scenes** — Release curated multi-biome outdoor scene packs (ready-to-run OpenUSD / Isaac Sim / Nav2 / MuJoCo worlds)
- [ ] **3D Assets** — Release 1:1 metric outdoor asset library (geology, vegetation, field structures, hazards, and manipulation props)

---

**LumiField** is a DEM-first **agentic procedural outdoor scene compiler** for embodied robotics. Starting from real 1 m USGS LiDAR Digital Elevation Models (DEMs), it combines a **deterministic metric geometry core**, **2.5D kinodynamic A\* routing**, a **3-Gate Critic** (+ optional Gate 4 Cycles 5-view audit), **whitelisted JSON-Patch repair**, a **30-tool live Isaac Sim MCP server**, **T0 → T1 mutations**, and **round-trip verified exporters** (`FieldIR`, `OpenUSD`, `ROS2/Nav2`, `MuJoCo`, `16-bit Heightmap`, `Wavefront OBJ`).

- **Executable outdoor craft**: Scene-craft rules (`skills/lumifield-scene-compiler/SKILL.md`) are quantitatively enforced in Gate 2 and paired with **30 JSON-Schema tools** (compiler/task, Greybox-to-Highpoly layout, and live active-vision editing), **5-layer physically coupled complexity** (D8 hydrology, Bekker sinkage, puddles/mud mires, field structures, vertex PBR + Contact-AO), **Task 01–03 slip rollouts**, and reproducible CPU benchmarks (`make reproduce`).
- **Metric Z-up & CPU-reproducible**: `metersPerUnit = 1.0`, `upAxis = Z`, local origin `(0, 0)` at the south-west corner; core pipeline runs on standard CPU Python (`NumPy`, `SciPy`, `Pillow`, `Matplotlib`, `PyYAML`).
- **Bit-exact determinism**: Agent decisions produce schema-validated `WorldPlan.json` contracts or whitelisted JSON Patches—geometry synthesis remains 100% deterministic under hierarchical `SeedSpec` streams.

---

## 5-Layer System Architecture

Full diagrams and design decisions: [`docs/architecture.md`](docs/architecture.md) · Full experiment logs: [`docs/benchmarks.md`](docs/benchmarks.md) · [Project Page](https://lumisition-robotics-limited.github.io/LumiField/)

```text
Natural-Language Task / YAML Workflow / External MCP Agent (Claude, Codex, Cursor)
        │                                                    ▲
        ▼                                                    │ Sidecar Skill Knowledge
[L4] lumifield.agent     ── Budgeted Compiler Loop           │ (skills/lumifield-scene-compiler/SKILL.md)
                            Plan -> Validate -> Draft Build -> 3-Gate Critique -> Patch Repair -> Promote
                            + 30 JSON-Schema L1 Tools + Stdio MCP Server + Live Sim Daemon + T0->T1 Mutator + trace.jsonl
        │
[L3] lumifield.workflow / lumifield.tasks
                         ── Declarative YAML/JSON DAG Runner (SHA-256 provenance, index.jsonl)
                            + Embodied Task 01-03 Pack (6-DoF Trajectories + 20 Hz Closed-Loop Slip Rollout)
        │
[L2] lumifield.traversability / lumifield.world
                         ── D8 Hydrology + Friction mu(x,y) + Bekker Sinkage + 2.5D Directional A*
                            + Flooded Puddles, Rutted Mud Mires, Field Structures & 5-Layer Curvature PBR
                            + FieldIR.load() Runtime Query API (height/normal/slope/cost/is_traversable)
        │
[L1] lumifield.interop   ── Plugin Registry (entry_points) + Optional Cycles 5-View Renderer (Gate 4 Visual Audit):
                            ROS2/Nav2 (PGM+YAML) | MuJoCo (MJCF+hfield) | PNG16 | OBJ | OpenUSD (pxr/Blender)
        │
[L0] lumifield.topo/core/obstacles/export/variation
                         ── 5 Geo-Anonymized USGS 3DEP 1 m DEMs -> Order-3 Cubic Prior (0.10 m)
                            -> CubicSpline + smin SDF + Junction-Faded Bench-Cut -> Procedural Geology & Ecology
                            -> Swept-Corridor Clearance Solver -> FieldIR (allow_pickle=False)
```

---

## Empirical Results (`make reproduce`)

Every number below is produced directly on CPU by `make reproduce` and recorded in `experiments/*/results.json`:

| Benchmark | Key Quantitative Result | Evidence |
| --- | --- | --- |
| **E1 · Determinism & T0 → T1** | **5/5** DEMs achieve bit-exact `scene.npz` SHA-256, isolated `obstacle_seed` terrain preservation, and `+0.29 m` to `+1.66 m` measurable A\* detours under `fallen_log_blockage` | [`experiments/e1_determinism/results.json`](experiments/e1_determinism/results.json) |
| **E2 · Difficulty & Traversability** | **50/50 (100%)** scenes pass across 5 DEMs × 5 difficulties; rock density ramps `1.90 → 8.34 /100 m²`, traversable area `93.3% → 88.1%`, clearance interventions `0.4 → 16.8/scene` | [`experiments/e2_difficulty_traversability/figure.png`](experiments/e2_difficulty_traversability/figure.png) |
| **E3 · Core Craft Ablation** | Cubic `order=3` resampling cuts slope Laplacian striation energy **9.98×** (`0.4937° → 0.0495°`); clearance solver cuts intrusions `5 → 0`; 2.5D A\* slashes `scree_gully` peak grade `26.86° → 18.25°` | [`experiments/e3_ablation/figure.png`](experiments/e3_ablation/figure.png) |
| **E4 · Embodied Tasks & Terramechanics** | **5/5 (100%)** T0 Locomotion, **5/5 (100%)** T1 Fallen-Log Detours (`0` collisions), **5/5 (100%)** Task 03 Mobile Manip reachability; clear biome slip separation (`river_bench` `215.8` slip / `86.9 s` mud vs `scree_gully` `5.4` slip / `0 s` mud) | [`experiments/e4_embodied_tasks/figure.png`](experiments/e4_embodied_tasks/figure.png) |

---

## Installation

Requires Python `>= 3.10`.

```bash
# Core CPU framework (NumPy, SciPy, Pillow, Matplotlib, PyYAML)
pip install .

# Optional: Agent HTTP + Draft 2020-12 JSON Schema validation
pip install ".[agent]"

# Optional: standalone dual-layer OpenUSD export & stage audit (usd-core / pxr)
pip install ".[usd]"

# Optional: GeoTIFF DEM loader (rasterio)
pip install ".[geotiff]"

# Optional: live MuJoCo MjModel runtime load verification
pip install ".[mujoco]"

# Development & test suite
pip install ".[dev]"
```

Inspect your runtime environment and available export targets at any time:

```bash
lumifield doctor
```

---

## Quickstart

### 1. Autonomous Agentic Scene Compiler (CLI)

```bash
# Compile, 3-gate critique, repair, export Nav2 + MuJoCo, and fork T1 fallen-log blockage
lumifield agent \
  "Alpine ridge trail network with 3 branches for quadruped Go2, medium difficulty" \
  -o ./out/agent_alpine \
  --strict-craft \
  --export nav2,mujoco,heightmap16 \
  --mutate-t1 fallen_log_blockage

# Use any live OpenAI-compatible LLM endpoint (optional):
export LUMIFIELD_LLM_BASE_URL="https://api.example.com/v1"
export LUMIFIELD_LLM_API_KEY="your-key"
export LUMIFIELD_LLM_MODEL="your-model"
lumifield agent "Woodland valley trail for humanoid G1, easy difficulty" -o ./out/live --backend openai-compat
```

### 2. MCP Server with Persistent Live Isaac Sim & Active RGBD/Semantic Camera

Expose all **30 JSON-Schema tools** (14 compiler/task tools + **7 Phase 1/2 Greybox-to-Highpoly layout tools** `sim_init_greybox`, `sim_capture_multiview`, `layout_list_anchors`, `layout_upsert_anchor`, `layout_remove_anchor`, `layout_update_route`, `sim_lift_to_highpoly` + **9 Phase 3 live active-vision & surgical-editing tools** `sim_init_world`, `sim_status`, `camera_set_pose`, `camera_move`, `camera_snap_view`, `camera_capture`, `world_edit_region`, `world_place_prop`, `world_set_lighting`) plus `lumifield://skill/scene-compiler` and `lumifield://schema/world-plan` over zero-dependency JSON-RPC 2.0 stdio:

```bash
# Optional: point to an NVIDIA Isaac Sim Python runtime for live RTX RGBD + Semantic camera IPC
export LUMIFIELD_ISAAC_PYTHON="/path/to/isaac-env/bin/python"

# Warm-boot persistent background Isaac Sim with a default 64x64 m square block
lumifield mcp --work-dir ./out/mcp_session --auto-sim --square-size 64
```

### 3. Declarative Multi-Step DAG Workflow

```bash
# Execute agent compilation, preset batch build, 3-Gate critique, T1 mutations, simulator exports, and index.jsonl curation
lumifield workflow run workflows/alpine_agent_pipeline.yaml -o ./out/wf_demo
```

### 4. Direct Deterministic Build, 3-Gate Critique, T0 → T1 Mutation & Runtime Query

```bash
# Inspect bundled DEMs and curated presets
lumifield dem list
lumifield preset list

# Build with difficulty & robot embodiment adaptation + interop exports
lumifield build --preset alpine_ridge --embodiment quadruped_go2 --difficulty hard \
  --export nav2,mujoco,heightmap16,obj --seed 20261208 -o ./out/alpine

# Run 3-Gate Critic & render SceneCard + 2.5D cost field
lumifield critique --preset alpine_ridge -o ./out/critique --render-card

# Fork a verified T0 world into a mutated T1 scenario
lumifield mutate --preset alpine_ridge --kind fallen_log_blockage -o ./out/alpine_t1

# Query elevation, normal, slope, friction, traversability cost, and 2.5D A* path on an exported FieldIR
lumifield query ./out/alpine --x 18.0 --y 28.0 --goal-x 78.0 --goal-y 44.0

# Generate Task 01-03 benchmarks, 6-DoF trajectories & 20 Hz closed-loop slip rollouts
lumifield tasks --preset glacial_basin -o ./out/tasks_glacial

# Export WorldPlan Draft 2020-12 JSON Schema
lumifield schema -o world_plan.schema.json

# Optional (requires `pip install ".[usd]"` or headless Blender):
# Export dual-layer OpenUSD (scene.usdc), audit stage, and render 5 Cycles views (Gate 4, requires Blender)
lumifield build --preset alpine_ridge --seed 20261208 -o ./out/alpine_usd --usd
lumifield verify ./out/alpine_usd
lumifield render ./out/alpine_usd --weather golden_raking
```

### 5. Python API Quickstart

```python
from lumifield import AgentBudget, FieldIR, run_agent_workflow

res = run_agent_workflow(
    "Alpine ridge with 3 branches for quadruped Go2, medium difficulty",
    "./out/py_agent",
    budget=AgentBudget(max_rounds=4, strict_craft=True),
    export_targets=["nav2", "heightmap16"],
    mutate_t1_kind="fallen_log_blockage",
)
assert res.accepted, res.final_issues

# Downstream robotics query API (O(1) bilinear elevation/normal/cost + 2.5D A*)
ir = FieldIR.load("./out/py_agent/accepted")
print(ir.query_point(48.0, 32.0))
astar = ir.plan_path((4.0, 24.0), (92.0, 50.0))
print("2.5D A* reachable:", astar.reachable, "length_m:", round(astar.length_m, 2))
```

Runnable standalone scripts in `examples/`:
- [`examples/quickstart_alpine.py`](examples/quickstart_alpine.py) — Deterministic alpine preset build & static verification.
- [`examples/custom_dem_example.py`](examples/custom_dem_example.py) — Custom local `.npz` DEM + Python `WorldPlan`.
- [`examples/agent_workflow_example.py`](examples/agent_workflow_example.py) — End-to-end Agentic Compiler + `FieldIR` query + T0→T1 mutation.

---

## Bundled Open DEM Bank

Five geo-anonymized USGS 3DEP 1 m LiDAR patches (`65 × 97`, `96.0 m × 64.0 m`, `1.0 m` spacing, relative `z_min = 0.0 m`, zero geographic coordinates or place identifiers):

| DEM ID | Preset Alias | Biome Tags | Relief (m) | Non-Planar Relief (m) | Slope p50 (°) | Slope p90 (°) | Slope Max (°) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dem_01_alpine_ridge` | `alpine_ridge` | `alpine`, `mountain`, `ridge`, `woodland` | `11.29` | `6.89` | `4.56` | `13.73` | `25.07` |
| `dem_02_valley_slope` | `valley_slope` | `woodland`, `valley`, `slope` | `15.88` | `3.22` | `8.62` | `11.28` | `16.55` |
| `dem_03_glacial_basin` | `glacial_basin` | `alpine`, `basin`, `moraine` | `19.68` | **`15.10`** | `14.63` | `25.22` | `43.76` |
| `dem_04_river_bench` | `river_bench` | `river`, `wetland`, `bench`, `valley` | `4.74` | `1.80` | `3.59` | `6.28` | `16.63` |
| `dem_05_scree_gully` | `scree_gully` | `scree`, `gully`, `steep`, `mountain` | `26.43` | **`12.06`** | `19.82` | `34.39` | `51.11` |

---

## Supported Simulators & Capabilities

| Target / Capability | Status | Verification |
| --- | --- | --- |
| **FieldIR + 2D Diagnostics + `FieldIR.load()` Query** | **Stable** | `tests/test_export.py`, `tests/test_traversability_interop.py` |
| **2.5D Kinodynamic Cost Field & Directional A\* Router** | **Stable** | `tests/test_traversability_interop.py`, E2, E3 |
| **D8 Hydrology, Terramechanics, Hazards, Structures & 5-Layer PBR** | **Stable** | `tests/test_world_complexity_tasks.py`, E4 |
| **Embodied Tasks 01–03 & 20 Hz Closed-Loop Slip Rollouts** | **Stable** | `tests/test_world_complexity_tasks.py`, E4 |
| **3-Gate Critic + Agent Loop + 30-Tool Stdio MCP Server** | **Stable** | `tests/test_agent_workflow.py`, `tests/test_live_sim_mcp.py` |
| **T0 → T1 Dynamic World Mutator** | **Stable** | `tests/test_agent_workflow.py`, E1, E4 |
| **ROS2 / Nav2 Occupancy Grid (`PGM + YAML`)** | **Stable** | Round-trip verified (`tests/test_traversability_interop.py`) |
| **16-bit PNG Heightmap (Unity / Unreal / Godot / Gazebo)** | **Stable** | Round-trip `< 1 mm` quantization check |
| **Wavefront OBJ (Terrain + Rigid Colliders)** | **Stable** | Round-trip vertex/face count audit |
| **MuJoCo MJCF + 16-bit Hfield** | **Experimental** | Static XML/PNG round-trip + optional `MjModel` check |
| **Dual-Layer OpenUSD (`pxr` or Auto Blender Bridge) + Optional Gate 4 Cycles 5-View Audit** | **Optional / Stable** | `verify_usd()` (`0` external refs, per-surface friction subsets), `lumifield render` |
| **Live NVIDIA Isaac Sim 5.1 Daemon (RTX RGBD + Semantic + Greybox Lift)** | **Optional / Stable** | `tests/test_live_sim_mcp.py` (`LUMIFIELD_ISAAC_PYTHON` + CPU fallback) |

---

## Testing, Compliance Audit & Reproduction

```bash
# Run full test suite (76 tests)
make test

# Verify zero host-path, credential, internal-repo, or geo-metadata leaks
make audit

# Reproduce all E1-E4 JSON results and figures
make reproduce
```

---

## Data Attribution & Licensing

- **Software License**: [Apache License 2.0](LICENSE).
- **Bundled DEM Data**: Derived from U.S. Geological Survey (USGS) 3D Elevation Program (3DEP) 1-meter LiDAR elevation products (Public Domain; 17 U.S.C. § 105), cropped to local metric grids and stripped of all geographic reference metadata. See [`NOTICE.md`](NOTICE.md).
- **Citation**: See [`CITATION.cff`](CITATION.cff).
