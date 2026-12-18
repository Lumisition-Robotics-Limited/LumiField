# LumiField v0.2 Architecture — 5-Layer Agentic Procedural World Compiler

LumiField is structured as a five-layer architecture (`L0–L4`) plus a Sidecar Skill Knowledge layer, separating **LLM/agentic decision making** from **deterministic metric geometry synthesis**, connected by a strict declarative `WorldPlan.json` contract, a **3-Gate Critic** (plus optional **Gate 4 Cycles 5-View visual audit**), and a **JSON-Schema L1 Tool / MCP layer**.

---

## 1. Layered System Diagram

```mermaid
flowchart TD
    NL["Natural-Language Task / YAML Workflow / MCP Client"] --> L4

    subgraph SKILL ["Sidecar Knowledge Layer"]
        S1["skills/lumifield-scene-compiler/SKILL.md\n+ realism-checklist.md + workflow-protocol.md"]
    end

    subgraph L4 ["L4 · Agentic Scene Compiler & MCP (lumifield.agent)"]
        P["Planner / Backend\n(OpenAI-Compatible | Heuristic | Mock)"]
        L["Budgeted Compiler Loop\n(Preview-First Draft -> Promote + trace.jsonl)"]
        R["Whitelisted JSON-Patch Repair\n(Protects /embodiment/*)"]
        M["T0 -> T1 Dynamic Mutator\n(Fallen Log | Rockfall | Layer Re-Seed)"]
        MCP["Stdio MCP Server (lumifield mcp --auto-sim)\n30 JSON-Schema Tools + Native Image Blocks + 2 Resources"]
        SIM["Persistent NVIDIA Isaac Sim 5.1 Daemon (lumifield.sim)\nPhase 1 Greybox 4-View -> Phase 2 High-Poly Lift -> Phase 3 Active 6-DoF RGBD+Semantic Polish"]
    end

    SKILL -. "System prompt & MCP resource" .-> P
    SKILL -. "Craft rules" .-> C

    subgraph L3 ["L3 · 3-Gate Critic, Embodied Tasks & DAG Workflow (agent / tasks / workflow)"]
        C["3-Gate Critic & SceneCard\nG1: 2.5D A* Reachability\nG2: Realism Anti-Pattern Audit\nG3: Static Geometry & Clearance"]
        TSK["Embodied Task 01-03 Pack (lumifield.tasks)\n6-DoF Trajectories + 20 Hz Closed-Loop Slip Rollout"]
        DAG["Declarative YAML/JSON DAG Runner\n(Topological Sort + SHA256 Provenance + index.jsonl)"]
    end

    subgraph L2 ["L2 · 2.5D Kinodynamic Traversability, Hydrology & Query (traversability / world)"]
        CF["2.5D Cost Field + D8 Hydrology + Friction mu(x,y) + Bekker Sinkage"]
        AS["8-Connected Directional-Grade 2.5D A* Router"]
        FQ["FieldIR.load() Runtime Query API\nheight_at / normal_at / cost_at / is_traversable"]
    end

    subgraph L1 ["L1 · Simulator Interop, Cycles Renderer & Plugins (interop / export)"]
        EX["Exporter Protocol + entry_points Registry\nNav2 (PGM+YAML) | MuJoCo (MJCF+hfield) | PNG16 | OBJ | OpenUSD (pxr/Blender)"]
        RND["Optional Cycles 5-View Renderer (Gate 4 Visual Audit, 4 Weather Presets)"]
        DOC["Runtime Diagnostics (lumifield doctor)"]
    end

    subgraph L0 ["L0 · Deterministic Metric Geometry & 5-Layer PBR Core (topo / core / obstacles / world / export)"]
        CORE["Open DEM Bank (5 USGS 3DEP 1m Tiles + Non-Planar Morphology) -> Order-3 Cubic Prior (0.10m)\n-> CubicSpline + smin SDF + Junction-Faded Bench-Cut\n-> D8 Hydrology + Flooded Puddles + Rutted Mud Mires + Boardwalk/Landmarks/SupplyBox\n-> 5-Layer Curvature PBR + Contact-AO + Geological Skirt -> Clearance Solver -> FieldIR"]
        VAR["Hierarchical SeedSpec + DifficultyProfile + 6 Embodiments + JSON Schema"]
    end

    P --> L
    L --> AS
    L --> CORE
    CORE --> C
    C -- "Structured Issue[] + FixHints" --> R
    R -- "Whitelisted PatchOp[]" --> L
    C -- "Accepted" --> M
    C -- "Accepted" --> TSK
    C -- "Accepted" --> EX
    EX --> RND
    RND -. "Gate 4 Visual Audit" .-> C
    CORE --> FQ
    CF --> AS
    CF --> C
    DAG --> L
    DAG --> EX
    MCP --> L
```

---

## 2. Design Decisions

1. **Deterministic Core Isolation**: Agents never generate raw NumPy arrays, triangles, or USD prims directly. All agent outputs pass through Draft 2020-12 JSON Schema validation (`lumifield.variation.schema_export`) and execute inside the deterministic CPU core. Given identical `(WorldPlan, SeedSpec)`, `scene.npz` numerical content hashes are 100% bit-exact (verified in E1).
2. **Preview-First Draft Isolation**: Adapted directly from procedural USD scene-craft discipline, each compiler iteration builds into `workspace/draft_r{k}/`. Only after passing all 3 Critic gates is a world promoted to `accepted/` and exported to downstream simulator formats.
3. **Anti-Cheating Patch Whitelist**: `lumifield.agent.patcher` enforces a strict path whitelist on repair patches. By default `/embodiment/*` is protected—preventing an agent from "solving" a steep route failure by weakening the robot's physical limits instead of fixing the route via 2.5D A\* or DEM selection.
4. **Executable Craft Rules (Skill → Gate 2 Critic)**: Qualitative procedural craft anti-patterns (sterile X-crossroads, single unextended trail ribbons, junction shrub sightline occlusion, bilinear DEM striations, rigid corridor intrusions) are encoded as quantitative Gate 2 checks emitting pinpoint `Issue` records with whitelisted `FixHint`s.
5. **Three Delivery Surfaces Over One Tool Layer**:
   - **Knowledge only**: `skills/lumifield-scene-compiler/SKILL.md`
   - **External Agent Tools (MCP)**: `lumifield mcp` (zero-dependency JSON-RPC 2.0 stdio server)
   - **Autonomous CLI & DAG**: `lumifield agent "..."` and `lumifield workflow run <file.yaml>`

---

## 3. Integration & Capability Matrix

Every integration status below reflects actual verification in this repository:

| Target / Subsystem | Status | Verification Evidence | Notes |
| --- | --- | --- | --- |
| **FieldIR (`scene.npz`, JSON, 2D maps)** | **Stable** | `tests/test_export.py`, `tests/test_e2e.py`, E1 | Strict `allow_pickle=False`, metric Z-up, 13 grids incl. hydrology & PBR |
| **D8 Hydrology, Terramechanics & Hazards (`lumifield.world`)** | **Stable** | `tests/test_world_complexity_tasks.py`, E4 | D8 flow accumulation, TWI, `friction_mu`, Bekker sinkage, puddles, rutted mud |
| **Field Structures & 5-Layer Self-Contained PBR (`lumifield.world`)** | **Stable** | `tests/test_world_complexity_tasks.py`, `verify_usd` | Boardwalks, signposts, cairns, stone pad + supply box, vertex `displayColor` + Contact-AO + geological skirt (`0` external textures) |
| **Embodied Tasks 01–03 & 20 Hz Slip Rollouts (`lumifield.tasks`)** | **Stable** | `tests/test_world_complexity_tasks.py`, E4 | 6-DoF reference trajectories, T0→T1 VLN detour, Task 03 approach, torque/slip metrics |
| **FieldIR Runtime Query API** | **Stable** | `tests/test_traversability_interop.py` | `height_at`, `normal_at`, `cost_at`, `plan_path` |
| **2.5D Kinodynamic Cost & A\* Router** | **Stable** | `tests/test_traversability_interop.py`, E2, E3 | Directional longitudinal grade & cross-slope checks |
| **3-Gate Critic + Agent Loop + 30-Tool Live Isaac Sim MCP** | **Stable** | `tests/test_agent_workflow.py`, `tests/test_live_sim_mcp.py` | Coarse-to-fine Greybox 4-view -> High-Poly Lift -> Active RGBD+Semantic surgical repair |
| **T0 → T1 Dynamic World Mutator** | **Stable** | `tests/test_agent_workflow.py`, E1, E4 | Fallen-log blockage, rockfall, layer re-seed |
| **ROS2 / Nav2 Occupancy Map** | **Stable** | `tests/test_traversability_interop.py` | Round-trip verified `PGM + YAML` (`map_server` format) |
| **16-bit Heightmap (Unity/Unreal/Godot)** | **Stable** | `tests/test_traversability_interop.py` | Round-trip verified `< 1 mm` quantization error |
| **Wavefront OBJ Terrain + Rigid Meshes** | **Stable** | `tests/test_traversability_interop.py` | Round-trip vertex & triangle count audit |
| **MuJoCo MJCF + 16-bit Hfield** | **Experimental** | `tests/test_traversability_interop.py` | Static XML/PNG verified; live `MjModel` check when `mujoco` installed |
| **Dual-Layer OpenUSD (`pxr` or auto Blender bridge)** | **Optional / Stable** | `tests/test_export.py`, CI `optional-usd`, live MCP test | Zero external asset refs, `isaac_sim_manifest.json`, 616k-vert PBR terrain + per-surface friction subsets |
| **Optional Cycles 5-View Renderer + Gate 4 Visual Audit** | **Optional / Stable** | `lumifield render`, `render_scene_views` MCP tool | 4 weather presets (`clear_alpine`, `golden_raking`, `overcast_mist`, `alpine_blizzard`), adaptive uphill camera, micro-bump |
| **GeoTIFF DEM Loader (`rasterio`)** | **Optional / Stable** | `tests/test_topo.py` | Strips geo headers on load (`pip install ".[geotiff]"`) |

---

## 4. Outdoor Embodied Compilation vs Indoor Scene Generators

| Dimension | Typical Indoor Scene Generators (Floor-Plan / Asset Assemblers) | LumiField v0.2 (Outdoor Agentic World Compiler) |
| --- | --- | --- |
| **Spatial Prior** | Synthetic 2D Manhattan floor plans (`z = 0` flat planes) | Real 1 m USGS LiDAR DEMs (`0.10 m` order-3 cubic continuous 2.5D relief + non-planar morphology) |
| **Asset Licensing & Self-Containment** | Relies on multi-GB external 3D asset libraries / texture packs | **100% procedural & self-contained** (`0` external refs in `scene.usdc`; Apache-2.0) |
| **Physics Coupling** | Static rigid furniture collision on flat floors | **Hydrology-coupled terramechanics**: D8 flow, TWI, `friction_mu(x,y)`, Bekker sinkage, rutted mud, sidehill bench-cut |
| **Verification Loop** | Visual or bounding-box overlap checks | **3-Gate Critic (+ Optional Gate 4)**: 2.5D directional A\* + quantitative craft audit + swept-corridor clearance + optional Cycles 5-view audit |
| **Temporal & Task Readiness** | Mostly static T0 scenes | **T0 → T1 dynamic mutations** (fallen logs/rockfalls) + **Task 01–03** 6-DoF trajectories + 20 Hz closed-loop slip rollouts |
