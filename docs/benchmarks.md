# LumiField v0.2 Empirical Benchmarks & Ablation Report

All numbers and figures in this document were measured directly on CPU (`Python 3.12.3`, NumPy `1.26.4`, SciPy `1.11.4`) using `make reproduce`. Raw machine-readable logs are checked into `experiments/*/results.json`.

---

## E1 · Hierarchical Seed Determinism, Layer Isolation & T0 → T1 Mutation

Source: [`experiments/e1_determinism/results.json`](../experiments/e1_determinism/results.json) (`make e1`)

| DEM Preset | Build Time (ms) | `scene.npz` SHA-256 (prefix) | Repeat Byte-Exact | Obstacle Re-Seed Isolates Terrain | T1 Terrain Preserved | T0 → T1 A\* Length (m) | T1 Detour Δ (m) | T0 → T1 Cost |
| --- | ---: | --- | :---: | :---: | :---: | --- | ---: | --- |
| `dem_01_alpine_ridge` | 2181.5 | `80e74e12945dba4c` | PASS | PASS | PASS | `99.18 → 100.01` | `+0.83` | `111.14 → 118.51` |
| `dem_02_valley_slope` | 1900.5 | `59aa2b148fe4f161` | PASS | PASS | PASS | `99.55 → 99.84` | `+0.29` | `164.33 → 168.03` |
| `dem_03_glacial_basin` | 1835.8 | `695bc9f59b685b45` | PASS | PASS | PASS | `105.55 → 106.43` | `+0.88` | `230.30 → 240.06` |
| `dem_04_river_bench` | 1849.3 | `5583caa0b7c089a8` | PASS | PASS | PASS | `94.63 → 96.28` | `+1.66` | `99.66 → 103.96` |
| `dem_05_scree_gully` | 2100.7 | `a26c6a2340d209a2` | PASS | PASS | PASS | `47.73 → 48.14` | `+0.41` | `67.43 → 71.22` |

- **5 / 5** presets achieve byte-exact `scene.npz` reproducibility across independent builds.
- **5 / 5** preserve `base_heights_m` and carved `heights_m` bit-for-bit when overriding `SeedSpec.obstacle_seed`.
- **5 / 5** `fallen_log_blockage` T0→T1 forks preserve base terrain identically while inducing measurable 2.5D A\* replan detours (`+0.29 m` to `+1.66 m`).

---

## E2 · Multi-Preset Difficulty Sweep & 2.5D Traversability (50 Scenes)

Source: [`experiments/e2_difficulty_traversability/results.json`](../experiments/e2_difficulty_traversability/results.json) (`make e2`)

![E2 Difficulty and Traversability Sweep](../experiments/e2_difficulty_traversability/figure.png)

| Difficulty Level | Scenes (`n`) | 3-Gate Pass Rate | Mean Rock Density (`/100 m²`) | Mean 2.5D Traversable Area | 2.5D A\* Reachability | Mean Clearance Events | Mean Build Time (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` (Easy) | 10 | 100.0% | `1.895` | `93.32%` | `100.0%` | `0.4` | `1831.5` |
| `0.25` | 10 | 100.0% | `3.285` | `92.04%` | `100.0%` | `2.2` | `1935.5` |
| `0.50` (Medium) | 10 | 100.0% | `4.832` | `90.58%` | `100.0%` | `4.9` | `2035.0` |
| `0.75` | 10 | 100.0% | `6.576` | `89.26%` | `100.0%` | `11.6` | `2134.4` |
| `1.00` (Extreme) | 10 | 100.0% | `8.340` | `88.13%` | `100.0%` | `16.8` | `2256.3` |

Every metric responds monotonically across all 5 bundled DEMs: obstacle density increases **4.4×**, traversable area tightens cleanly from **93.3% → 88.1%**, and clearance solver activity scales **42×** (`0.4 → 16.8` interventions/scene) while keeping 3-Gate acceptance and 2.5D A\* reachability at **50 / 50 (100%)**.

---

## E3 · Core Procedural Craft & Kinodynamic Module Ablation

Source: [`experiments/e3_ablation/results.json`](../experiments/e3_ablation/results.json) (`make e3`)

![E3 Module Ablations](../experiments/e3_ablation/figure.png)

| Module / Craft Rule | Metric (Lower is Better) | Ablated (OFF) | LumiField (ON) | Observed Effect |
| --- | --- | ---: | ---: | --- |
| **Cubic (`order=3`) DEM Resampling** | Slope Laplacian RMS (`deg`) | `0.4937` | `0.0495` | **9.98× smoother**; eliminates 1 m bilinear cross-hatch striations |
| **Swept-Corridor Clearance Solver** | Unresolved rigid intrusions | `5` | `0` | **100% elimination** of rigid boulder encroachments |
| **2.5D Kinodynamic A\* Router (`scree_gully`)** | Route peak grade (`deg`, limit `26°`) | `26.86°` (FAIL) | `18.25°` (PASS) | **-8.61°** peak grade reduction on steep gully terrain |
| **Sidehill Bench-Cut + 3.5 m Junction Fade** | Max cross-slope (`deg`, `valley_slope`) | `12.42°` | `10.57°` | **-1.85°** cross-slope while keeping junction Z-step `0.024 m` (`<= 0.15 m`) |

---

## E4 · Closed-Loop Embodied Tasks (Task 01–03) & Terramechanics Rollouts

Source: [`experiments/e4_embodied_tasks/results.json`](../experiments/e4_embodied_tasks/results.json) (`make e4`)

Evaluates the 5-layer physical complexity stack (D8 hydrology & Topographic Wetness Index, spatially coupled `friction_mu` & Bekker `sinkage_depth_m`, flooded puddles & rutted mud mires, boardwalk/signpost/cairn/supply-box structures, and closed-loop 20 Hz pure-pursuit + reactive avoidance rollouts) across all 5 bundled USGS DEM biomes:

![E4 Closed-Loop Embodied Tasks and Terramechanics](../experiments/e4_embodied_tasks/figure.png)

| DEM Preset | Biome | Hazards | Landmarks | T0 Rollout | T1 Fallen-Log Detour | Collisions (T0/T1) | Peak Torque Mult | Slip Energy Index | Mud Exposure (s) | Task 03 Approach |
| --- | --- | ---: | ---: | :---: | --- | :---: | ---: | ---: | ---: | --- |
| `dem_01_alpine_ridge` | `alpine` | `2` | `5` | PASS (`93.05 m`) | PASS (`94.44 m`, `+1.24 m`) | `0 / 0` | `5.19×` | `28.73` | `9.15` | PASS (`30.51 m`) |
| `dem_02_valley_slope` | `woodland` | `4` | `5` | PASS (`92.77 m`) | PASS (`93.82 m`, `+0.29 m`) | `0 / 0` | `5.15×` | `9.88` | `3.15` | PASS (`25.61 m`) |
| `dem_03_glacial_basin` | `alpine` | `2` | `4` | PASS (`100.17 m`) | PASS (`102.00 m`, `+0.88 m`) | `0 / 0` | `5.56×` | `22.81` | `11.35` | PASS (`83.70 m`) |
| `dem_04_river_bench` | `river` | `6` | `5` | PASS (`90.20 m`) | PASS (`91.95 m`, `+1.95 m`) | `0 / 0` | `5.60×` | `215.78` | `86.85` | PASS (`29.80 m`) |
| `dem_05_scree_gully` | `scree` | `0` | `4` | PASS (`45.35 m`) | PASS (`46.05 m`, `+0.41 m`) | `0 / 0` | `2.42×` | `5.44` | `0.00` | PASS (`33.78 m`) |

- **5 / 5 (100%)** T0 All-Terrain Locomotion, **5 / 5 (100%)** T1 Dynamic Wild VLN fallen-log detours with **0 collisions**, and **5 / 5 (100%)** Task 03 Mobile Manipulation approach reachability to the camp `supply_box` & `camp_stone_pad` (total wall time: `13.13 s` on CPU).
- **Strong Biome Terramechanics Differentiation**: Wet riparian terrain (`dem_04_river_bench`, 6 hydrologically placed mud/puddle hazards) induces **`86.85 s`** mud exposure, **`215.78`** slip energy, and **`5.60×`** peak torque demand vs dry steep scree (`dem_05_scree_gully`: `0.0 s` mud, `5.44` slip energy, `2.42×` torque).
- **Gate 4 Cycles Visual Audit (`lumifield render`)**: Multi-view OPTIX Cycles renders across `clear_alpine` and `golden_raking` presets pass exposure, dynamic-range, and PBR color-separation thresholds directly from single-file self-contained `scene.usdc` (`0` external texture/asset references).
