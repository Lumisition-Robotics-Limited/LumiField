# Procedural Realism Checklist & Gate 2 Anti-Pattern Matrix

Concrete outdoor scene-craft anti-patterns mapped directly to LumiField's deterministic
synthesis primitives and Gate 2 Critic issue codes.

## Anti-Pattern Matrix

| Symptom (Looks Artificial) | Root Cause | LumiField Primitive / Fix | Automated Critic Code |
| --- | --- | --- | --- |
| Single isolated ribbon hanging in mid-forest | One unextended polyline | Extend primary route within 4 m of tile edges; add >= 1 bypass loop or spur merged via `smin(k=0.72)` | `SINGLE_RIBBON_NETWORK`, `UNEXTENDED_PRIMARY_ROUTE` |
| Sterile X-crossroads | Two opposite forks attach at the same primary station | Stagger opposite junction anchors by `3-6 m` to form organic Y-forks | `STERILE_X_CROSSROAD` |
| Uniform tube width & ruler-smooth edges | Constant half-width without spatial warp | Combine `width_profile` modulation with 2D fBm warped SDF (`±0.14 m`) | Handled in `core/carve.py` |
| Elevation step at sidehill junctions | Constant `bench_flatten` right into intersection | Fade sidehill bench-cut smoothly to zero over `3.5 m` around every junction | `JUNCTION_STEP_DISCONTINUITY` |
| Subtle grid cross-hatch in DEM hillshade | Bilinear (`order=1`) upsampling of 1 m DEM | Gaussian pre-smooth + cubic spline (`order=3`) resampling to `0.10 m` | Verified in E3 ablation |
| "Park stepping stones" / uniform rows | Fixed lateral offset & narrow size range | Neyman-Scott boulder clusters + companion cobbles + visual pebble halo | Handled in `obstacles/rocks.py` |
| Copy-pasted rock cracks | Fixed split stencil stamped repeatedly | Clipped Voronoi bedrock sheets with irregular margins & buried skirts | Handled in `obstacles/rocks.py` |
| Shrubs occluding Y-fork sightlines | Vegetation filtered only by trail centerline | Explicit junction apron exclusion (`r >= 2.6 m`) for shrubs | `SHRUB_JUNCTION_OCCLUSION` |
| Rigid rock snagging robot corridor | Obstacles scattered without swept footprint check | Swept-corridor clearance solver (relocate / downgrade to step-over / reject) | `CORRIDOR_CLEARANCE_VIOLATION` |
| Unreachable steep trail for strict robot | Hand-placed spline ignoring 2.5D grade limits | Directional 2.5D kinodynamic A* routing (`plan_route_astar`) | `ROUTE_GRADE_EXCEEDED`, `ASTAR_ROUTE_UNREACHABLE` |

## Suggested Trail Hierarchy & Wear Parameters

| Tier | Typical Half-Width | Soil Wear | Bench Flatten | Role |
| --- | ---: | ---: | ---: | --- |
| `primary` | `1.00 - 1.35 m` | `0.82 - 0.95` | `0.65 - 0.85` | Edge-to-edge main spine |
| `secondary` / `bypass` | `0.85 - 1.10 m` | `0.65 - 0.78` | `0.60 - 0.80` | Bypass loop around steep/rocky stretches |
| `spur` | `0.75 - 0.95 m` | `0.50 - 0.68` | `0.50 - 0.72` | Faint exit spur / clearing connector |

## Dual-Layer Collision Split

- **Collidable (`/World/Physics/*`)**: terrain mesh, bedrock outcrops, boulders & cobbles
  with `height_m > embodiment.step_over_height_m`, primary roots, fallen logs, tree trunks.
- **Visual-Only (`/World/Visual/*`)**: fine pebbles (`3-11 cm`), grass tussocks, fallen
  twigs, canopy foliage—strictly zero `UsdPhysics.CollisionAPI` leakage.
