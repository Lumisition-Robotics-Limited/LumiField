#!/usr/bin/env python3
"""Custom DEM example: synthesize a local metric .npz DEM and build a custom WorldPlan.

Run from any working directory once LumiField is installed (or with PYTHONPATH=src):

    python3 examples/custom_dem_example.py --out /tmp/lumifield_custom --seed 20261208
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

from lumifield import (
    ObstacleRecipe,
    PoiZoneSpec,
    RobotEnvelope,
    RouteSpec,
    WorldPlan,
    generate_and_export,
)


def _create_custom_dem_npz(path: Path, width_m: float = 96.0, height_m: float = 64.0) -> Path:
    """Create a smooth custom local-metric 1 m DEM archive (allow_pickle=False)."""
    spacing_m = 1.0
    nx = int(round(width_m / spacing_m)) + 1
    ny = int(round(height_m / spacing_m)) + 1
    xs = np.linspace(0.0, width_m, nx, dtype=np.float64)
    ys = np.linspace(0.0, height_m, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)

    u = xx / width_m
    v = yy / height_m

    # Gentle valley corridor rising smoothly from west to east
    slope_trend = 6.5 * u + 2.0 * v
    corridor_valley = -1.6 * np.exp(-((v - (0.50 + 0.08 * np.sin(np.pi * u))) / 0.24) ** 2)
    undulation = 0.85 * np.sin(2.0 * np.pi * u) * np.cos(np.pi * v)
    heights = slope_trend + corridor_valley + undulation
    heights = (heights - float(np.min(heights))).astype(np.float32)

    np.savez_compressed(
        path,
        heights_m=heights,
        spacing_m=np.float32(spacing_m),
        width_m=np.float32(width_m),
        height_m=np.float32(height_m),
    )
    return path


def _build_custom_world_plan() -> WorldPlan:
    """Author a declarative WorldPlan matching the custom synthetic DEM."""
    return WorldPlan(
        plan_id="custom_valley_demo",
        dem_id="custom_synthetic_valley",
        biome="alpine",
        width_m=96.0,
        height_m=64.0,
        spacing_m=0.10,
        micro_relief_m=0.06,
        embodiment=RobotEnvelope(
            footprint_width_m=0.65,
            footprint_length_m=0.96,
            max_grade_deg=22.0,
            max_cross_slope_deg=15.0,
            step_over_height_m=0.15,
            clearance_margin_m=0.15,
        ),
        routes=[
            RouteSpec(
                name="main_valley_trail",
                label="Main Valley Trail",
                tier="primary",
                control_points_xy=[
                    [6.0, 31.0],
                    [26.0, 34.0],
                    [48.0, 36.0],
                    [70.0, 34.5],
                    [90.0, 32.0],
                ],
                half_width_m=1.10,
                wear=0.80,
                bench_flatten=0.70,
            ),
            RouteSpec(
                name="north_spur",
                label="North Overlook Spur",
                tier="secondary",
                control_points_xy=[
                    [48.0, 36.0],
                    [54.0, 44.0],
                    [64.0, 50.0],
                    [76.0, 53.0],
                ],
                half_width_m=0.85,
                wear=0.65,
                bench_flatten=0.65,
            ),
        ],
        zones=[
            PoiZoneSpec(
                name="trailhead_clearing",
                kind="clearing",
                center_xy=[10.0, 31.5],
                radius_m=3.2,
                flatten_strength=0.45,
            ),
            PoiZoneSpec(
                name="north_overlook",
                kind="overlook",
                center_xy=[76.0, 53.0],
                radius_m=3.0,
                flatten_strength=0.40,
            ),
        ],
        obstacles=ObstacleRecipe(
            rock_density=0.85,
            cluster_count=6,
            bedrock_sheets=1,
            root_complexes=5,
            fallen_logs=4,
            tree_count=80,
            shrub_count=120,
            tussock_count=400,
            pebble_count=800,
            twig_count=500,
            include_snow_caps=False,
            include_ice_patches=False,
        ),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a LumiField scene from a custom synthetic .npz DEM and WorldPlan."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/lumifield_custom"),
        help="Output directory for exported FieldIR artifacts (default: /tmp/lumifield_custom).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261208,
        help="Deterministic random seed (default: 20261208).",
    )
    parser.add_argument(
        "--usd",
        action="store_true",
        help="Also export and audit a dual-layer OpenUSD stage (requires lumifield[usd]).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    plan = _build_custom_world_plan()

    with tempfile.TemporaryDirectory(prefix="lumifield_custom_dem_") as tmp_dir:
        dem_path = _create_custom_dem_npz(Path(tmp_dir) / "custom_valley.npz")
        result = generate_and_export(
            plan,
            args.out,
            dem_path=dem_path,
            seed=args.seed,
            export_usd_file=args.usd,
        )

    report = result["report"]
    files = result["files"]

    print(f"Custom Plan : {plan.plan_id}")
    print(f"Seed        : {args.seed}")
    print(f"Output dir  : {args.out.resolve()}")
    print(f"Verification: {'PASSED' if report.passed else 'FAILED'}")
    for check in report.checks:
        print(f"  - [{check.status.upper():7s}] {check.name}: {check.message}")

    if files:
        print("Generated files:")
        for key, path in sorted(files.items()):
            print(f"  - {key}: {path}")

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
