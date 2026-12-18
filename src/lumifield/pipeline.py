"""Unified DEM-first scene construction and export pipeline for LumiField."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np

from .core import carve_terrain
from .core.math_utils import terrain_slope_grad
from .core.routes import evaluate_routes
from .export import (
    export_field_ir,
    export_usd,
    render_bev_overview,
    render_clearance_overlay,
    verify_scene,
)
from .obstacles import generate_obstacles, generate_vegetation
from .presets import load_preset
from .schema import DemPatch, SceneData, WorldPlan
from .topo import (
    OpenDemBank,
    ProceduralDemSource,
    load_dem,
    prepare_terrain_prior,
    render_contour_map,
)
from .variation import (
    WORLD_PLAN_SCHEMA_VERSION,
    SeedSpec,
    apply_difficulty,
    apply_embodiment,
    array_sha256,
    plan_sha256,
)
from .world import (
    bake_pbr_terrain_surface,
    compute_hydrology_terramechanics,
    synthesize_environmental_hazards,
    synthesize_field_structures,
)


def _resolve_plan(plan: WorldPlan | str | Path) -> WorldPlan:
    if isinstance(plan, WorldPlan):
        return plan
    if isinstance(plan, Path):
        if not plan.is_file():
            raise FileNotFoundError(f"WorldPlan JSON file not found: {plan}")
        return WorldPlan.load(plan)

    text = str(plan).strip()
    as_path = Path(text)
    if as_path.is_file():
        return WorldPlan.load(as_path)

    # Distinguish a missing explicit file path from a preset name/alias.
    if text.lower().endswith(".json") or "/" in text or "\\" in text:
        try:
            return load_preset(text)
        except KeyError:
            raise FileNotFoundError(f"WorldPlan JSON file not found: {as_path}") from None

    return load_preset(text)


def _load_dem_patch(
    world_plan: WorldPlan,
    *,
    dem_path: str | Path | None,
    seed: int,
    use_procedural_fallback: bool,
    dem_bank_dir: str | Path | None,
) -> DemPatch:
    if dem_path is not None:
        return load_dem(dem_path)
    if use_procedural_fallback:
        return ProceduralDemSource().generate(
            width_m=world_plan.width_m,
            height_m=world_plan.height_m,
            seed=int(seed),
            dem_id=world_plan.dem_id,
        )
    return OpenDemBank(dem_bank_dir).load(world_plan.dem_id)


def build_scene(
    plan: WorldPlan | str | Path,
    *,
    dem_path: str | Path | None = None,
    seed: int = 20261208,
    seed_spec: SeedSpec | None = None,
    difficulty: float | str | None = None,
    embodiment: str | None = None,
    use_procedural_fallback: bool = False,
    dem_bank_dir: str | Path | None = None,
    dem_patch: DemPatch | None = None,
) -> SceneData:
    """Build a complete deterministic in-memory ``SceneData`` from a ``WorldPlan`` or preset."""
    world_plan = _resolve_plan(plan)
    if embodiment is not None:
        world_plan = apply_embodiment(world_plan, embodiment)
    if difficulty is not None:
        world_plan = apply_difficulty(world_plan, difficulty)

    resolved_seeds = seed_spec if seed_spec is not None else SeedSpec(master_seed=int(seed))
    seed_int = int(resolved_seeds.master_seed)
    terrain_seed = (
        int(resolved_seeds.terrain_seed)
        if resolved_seeds.terrain_seed is not None
        else seed_int
    )

    patch = (
        dem_patch
        if dem_patch is not None
        else _load_dem_patch(
            world_plan,
            dem_path=dem_path,
            seed=terrain_seed,
            use_procedural_fallback=use_procedural_fallback,
            dem_bank_dir=dem_bank_dir,
        )
    )

    prior = prepare_terrain_prior(
        patch,
        target_spacing_m=world_plan.spacing_m,
        micro_relief_m=world_plan.micro_relief_m,
        seed=terrain_seed,
    )

    # Isolate RNG streams per stage so carving, obstacles, and vegetation are independently seeded.
    ss_carve, ss_obs, ss_veg = np.random.SeedSequence(seed_int).spawn(3)
    rng_carve = (
        np.random.default_rng(int(resolved_seeds.carve_seed))
        if resolved_seeds.carve_seed is not None
        else np.random.default_rng(ss_carve)
    )
    rng_obs = (
        np.random.default_rng(int(resolved_seeds.obstacle_seed))
        if resolved_seeds.obstacle_seed is not None
        else np.random.default_rng(ss_obs)
    )
    rng_veg = (
        np.random.default_rng(int(resolved_seeds.vegetation_seed))
        if resolved_seeds.vegetation_seed is not None
        else np.random.default_rng(ss_veg)
    )

    carved = carve_terrain(prior, world_plan, rng_carve)

    # Isolated world-complexity RNG stream derived from terrain_seed so obstacle_seed overrides
    # continue to preserve terrain heightfields bit-for-bit.
    ss_hydro, ss_haz, ss_struct, ss_pbr = np.random.SeedSequence([terrain_seed, 404]).spawn(4)
    rng_hydro = np.random.default_rng(ss_hydro)
    rng_haz = np.random.default_rng(ss_haz)
    rng_struct = np.random.default_rng(ss_struct)
    rng_pbr = np.random.default_rng(ss_pbr)

    # Box 1 & 2: D8 hydrology, terramechanics (friction mu & sinkage), puddles, and mud ruts
    hydro = compute_hydrology_terramechanics(
        carved.heights_m,
        carved.edge_sdf_m,
        carved.wear_field,
        carved.slope_deg,
        spacing_m=float(prior.spacing_m),
        biome=world_plan.biome,
        rng=rng_hydro,
    )
    hazards = synthesize_environmental_hazards(
        carved.heights_m,
        carved.edge_sdf_m,
        carved.route_data,
        hydro,
        world_plan,
        rng_haz,
    )
    final_heights = hazards.heights_m
    if hazards.hazard_zones:
        _, _, final_slope = terrain_slope_grad(final_heights, spacing=float(prior.spacing_m))
        final_route_data = evaluate_routes(
            carved.routes,
            final_heights,
            width_m=float(prior.width_m),
            height_m=float(prior.height_m),
            spacing_m=float(prior.spacing_m),
        )
    else:
        final_slope = carved.slope_deg
        final_route_data = carved.route_data

    meshes, rock_footprints, clearance_events = generate_obstacles(
        final_heights,
        carved.edge_sdf_m,
        carved.wear_field,
        final_route_data,
        carved.junctions,
        world_plan,
        rng_obs,
    )

    instances = generate_vegetation(
        final_heights,
        carved.edge_sdf_m,
        final_slope,
        carved.junctions,
        world_plan,
        rng_veg,
    )

    # Box 3: Outdoor field structures (boardwalks, junction cairns/signposts, Task 03 camp pad & supply box)
    structures = synthesize_field_structures(
        final_heights,
        final_route_data,
        carved.junctions,
        hazards.hazard_zones,
        world_plan,
        rng_struct,
    )
    meshes.update(hazards.meshes)
    meshes.update(structures.meshes)

    # Box 4: Procedural 5-layer PBR soil albedo, roughness & rock/tree Contact-AO (0 external textures)
    trees_layer = instances.get("trees")
    tree_pos = trees_layer.positions if trees_layer is not None else None
    pbr_bake = bake_pbr_terrain_surface(
        final_heights,
        carved.edge_sdf_m,
        carved.wear_field,
        final_slope,
        hydro,
        spacing_m=float(prior.spacing_m),
        biome=world_plan.biome,
        rock_footprints=rock_footprints,
        tree_positions=tree_pos,
        rng=rng_pbr,
    )

    extra_grids: dict[str, np.ndarray] = {
        "wetness": hydro.wetness,
        "flow_accum": hydro.flow_accum,
        "friction_mu": hazards.friction_mu,
        "sinkage_depth_m": hazards.sinkage_depth_m,
        "surface_class": hazards.surface_class,
        "terrain_colors": pbr_bake.albedo_rgb,
        "terrain_roughness": pbr_bake.roughness,
        "terrain_ao": pbr_bake.ao_factor,
    }

    base_h32 = prior.base_heights_m.astype(np.float32)
    metadata: dict[str, Any] = {
        "dem_id": patch.dem_id,
        "dem_source_license": patch.source_license,
        "dem_stats": dict(patch.stats),
        "biome_tags": list(patch.biome_tags),
        "use_procedural_fallback": bool(use_procedural_fallback),
        "custom_dem": dem_path is not None,
        "hydrology_stats": hydro.stats,
        "hazard_zones": hazards.hazard_zones,
        "landmarks": structures.landmarks,
        "task_props": structures.task_props,
        "provenance": {
            "schema_version": WORLD_PLAN_SCHEMA_VERSION,
            "master_seed": seed_int,
            "layer_seeds": resolved_seeds.resolved_dict(),
            "dem_id": patch.dem_id,
            "plan_sha256": plan_sha256(world_plan),
            "base_heights_sha256": array_sha256(base_h32),
            "heights_sha256": array_sha256(final_heights),
        },
    }

    return SceneData(
        scene_id=f"{world_plan.plan_id}_s{seed_int}",
        seed=seed_int,
        world_plan=world_plan,
        width_m=float(prior.width_m),
        height_m=float(prior.height_m),
        spacing_m=float(prior.spacing_m),
        base_heights_m=base_h32,
        heights_m=final_heights,
        edge_sdf_m=carved.edge_sdf_m,
        wear_field=carved.wear_field,
        slope_deg=final_slope,
        routes=final_route_data,
        junctions=carved.junctions,
        meshes=meshes,
        instances=instances,
        rock_footprints=rock_footprints,
        clearance_events=clearance_events,
        extra_grids=extra_grids,
        metadata=metadata,
    )


def generate_and_export(
    plan: WorldPlan | str | Path,
    out_dir: str | Path,
    *,
    dem_path: str | Path | None = None,
    seed: int = 20261208,
    seed_spec: SeedSpec | None = None,
    difficulty: float | str | None = None,
    embodiment: str | None = None,
    use_procedural_fallback: bool = False,
    export_usd_file: bool = False,
    render_maps: bool = True,
    dem_bank_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build, verify, and export FieldIR, 2D maps, and optional OpenUSD artifacts."""
    t0 = time.perf_counter()
    scene = build_scene(
        plan,
        dem_path=dem_path,
        seed=seed,
        seed_spec=seed_spec,
        difficulty=difficulty,
        embodiment=embodiment,
        use_procedural_fallback=use_procedural_fallback,
        dem_bank_dir=dem_bank_dir,
    )
    t_build = (time.perf_counter() - t0) * 1000.0
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t1 = time.perf_counter()
    report = verify_scene(scene)
    files: dict[str, Path] = export_field_ir(scene, out, report=report)
    t_export = (time.perf_counter() - t1) * 1000.0

    t_maps = 0.0
    if render_maps:
        tm = time.perf_counter()
        routes_xy = [r.xy_m for r in scene.routes if len(r.xy_m) >= 2]
        contour_path = render_contour_map(
            scene.base_heights_m,
            out / "contour_map.png",
            width_m=scene.width_m,
            height_m=scene.height_m,
            title=f"{scene.world_plan.plan_id} — Base DEM Contours & Routes",
            routes_xy=routes_xy,
        )
        bev_path = render_bev_overview(scene, out / "bev_overview.png")
        clearance_path = render_clearance_overlay(scene, out / "clearance_overlay.png")
        files["contour_map_png"] = contour_path
        files["bev_overview_png"] = bev_path
        files["clearance_overlay_png"] = clearance_path
        t_maps = (time.perf_counter() - tm) * 1000.0

    if export_usd_file:
        from .interop.usd_adapter import OpenUsdExporter

        usd_res = OpenUsdExporter().export(scene, out, filename="scene.usdc", field_ir_dir=out)
        if not usd_res.passed or not (out / "scene.usdc").is_file():
            msg = usd_res.checks[0].message if usd_res.checks else "OpenUSD export failed"
            raise RuntimeError(f"USD export failed: {msg}")
        usd_chk = usd_res.checks[0]
        # Replace the skipped usd_stage_audit check inside ValidationReport with actual audit
        updated_checks = [usd_chk if c.name == "usd_stage_audit" else c for c in report.checks]
        failed_cnt = sum(1 for c in updated_checks if c.status == "failed")
        report.checks = updated_checks
        report.passed = failed_cnt == 0
        report.summary["passed_count"] = sum(1 for c in updated_checks if c.status == "passed")
        report.summary["failed_count"] = failed_cnt
        report.summary["skipped_count"] = sum(1 for c in updated_checks if c.status == "skipped")
        report.save(out / "report.json")
        files["scene_usdc"] = out / "scene.usdc"
        if (out / "isaac_sim_manifest.json").is_file():
            files["isaac_sim_manifest"] = out / "isaac_sim_manifest.json"

    return {
        "scene": scene,
        "report": report,
        "files": files,
        "timings_ms": {
            "build_ms": round(t_build, 2),
            "export_ir_ms": round(t_export, 2),
            "render_maps_ms": round(t_maps, 2),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }


__all__ = [
    "build_scene",
    "generate_and_export",
]
