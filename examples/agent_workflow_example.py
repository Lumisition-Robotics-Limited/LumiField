#!/usr/bin/env python3
"""Standalone example: Agentic Scene Compiler + FieldIR Runtime Query + T0->T1 Mutation."""
from __future__ import annotations

import argparse
from pathlib import Path

from lumifield import AgentBudget, FieldIR, run_agent_workflow


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LumiField Agentic Scene Compiler demo.")
    parser.add_argument("--out", default="./out/agent_demo", help="Output directory.")
    parser.add_argument("--seed", type=int, default=20261208, help="Deterministic master seed.")
    parser.add_argument(
        "--task",
        default="Alpine ridge trail network with 3 branches for quadruped Go2, medium difficulty",
        help="Natural-language scene specification.",
    )
    parser.add_argument("--backend", default="heuristic", help="Agent backend (heuristic | openai-compat).")
    args = parser.parse_args()

    out_dir = Path(args.out)
    res = run_agent_workflow(
        args.task,
        out_dir,
        backend=args.backend,
        seed=args.seed,
        budget=AgentBudget(max_rounds=4, strict_craft=True),
        render_final_maps=True,
        export_targets=["nav2", "mujoco", "heightmap16"],
        mutate_t1_kind="fallen_log_blockage",
    )

    print(f"Accepted     : {res.accepted} ({res.reason})")
    print(f"Scene ID     : {res.scene_id}")
    print(f"Rounds / Tool: {res.rounds_used} round(s), {res.tool_calls_used} tool call(s)")
    print(f"Quality Score: {res.scene_card.get('quality_score')}/100")

    if res.accepted:
        ir = FieldIR.load(out_dir / res.out_dir)
        sample = ir.query_point(48.0, 32.0)
        print(
            f"FieldIR @ (48, 32): z={sample['height_m']:.3f} m, slope={sample['slope_deg']:.2f} deg, "
            f"traversable={sample['is_traversable']}, mu={sample['friction_mu']}"
        )


if __name__ == "__main__":
    main()
