# LumiField Reproducible Experiments (E1 – E4)

Every quantitative number reported in [`README.md`](../README.md) and [`docs/benchmarks.md`](../docs/benchmarks.md) is produced directly on CPU by the scripts in this directory—zero fabricated numbers, zero cloud credentials, and zero GPU required.

Run all four experiments end-to-end:

```bash
make reproduce
```

Or run individually:

| Experiment | Script | What It Measures | Outputs |
| --- | --- | --- | --- |
| **E1** | `experiments/e1_determinism/run.py` | Repeat byte-exact `scene.npz` SHA-256 across all 5 DEMs, isolated `obstacle_seed` terrain preservation, and `T0 -> T1` fallen-log blockage detour deltas | `results.json` |
| **E2** | `experiments/e2_difficulty_traversability/run.py` | 5 DEM presets × 5 difficulty levels × 2 seeds (50 scenes): obstacle density, 2.5D traversable area %, clearance interventions, and 2.5D A\* reachability | `results.json`, `figure.png` |
| **E3** | `experiments/e3_ablation/run.py` | 4 quantitative module ablations: cubic (`order=3`) vs bilinear (`order=1`) resampling striations, clearance solver ON vs OFF, 2.5D A\* vs straight-line routing on `scree_gully`, and sidehill bench-cut flattening | `results.json`, `figure.png` |
| **E4** | `experiments/e4_embodied_tasks/run.py` | Closed-loop embodied Tasks 01–03 & 20 Hz terramechanics slip rollouts across all 5 DEM biomes (T0 locomotion, T0→T1 fallen-log detour, Task 03 camp approach, peak torque & mud exposure) | `results.json`, `figure.png` |
