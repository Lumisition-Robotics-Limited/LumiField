#!/usr/bin/env python3
"""Quickstart example: build, export, and verify the bundled alpine_ridge preset.

Run from any working directory once LumiField is installed (or with PYTHONPATH=src):

    python3 examples/quickstart_alpine.py --out /tmp/lumifield_demo --seed 20261208
    python3 examples/quickstart_alpine.py --out /tmp/lumifield_demo --seed 20261208 --usd
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from lumifield import generate_and_export, load_preset


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and verify the bundled LumiField alpine_ridge preset."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/lumifield_demo"),
        help="Output directory for FieldIR artifacts and renders (default: /tmp/lumifield_demo).",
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

    plan = load_preset("alpine_ridge")
    result = generate_and_export(
        plan,
        args.out,
        seed=args.seed,
        export_usd_file=args.usd,
    )
    report = result["report"]
    files = result["files"]

    print(f"Preset      : {plan.plan_id} (DEM: {plan.dem_id})")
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
