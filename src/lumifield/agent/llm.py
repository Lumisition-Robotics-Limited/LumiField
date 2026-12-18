"""Pluggable LLM / Heuristic / Mock Agent backends + Skill knowledge sidecar loader."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Protocol

from ..schema import WorldPlan
from .protocol import PatchOp
from .tools import LumiFieldToolbox


def load_skill_knowledge() -> str:
    """Load the LumiField scene-compiler SKILL.md knowledge layer for system prompt injection."""
    candidates = (
        Path(__file__).resolve().parents[3] / "skills" / "lumifield-scene-compiler" / "SKILL.md",
        Path(__file__).resolve().parents[1] / "data" / "skill" / "SKILL.md",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    return (
        "# LumiField Scene Compiler Skill\n"
        "- Always retrieve an appropriate DEM patch before authoring routes.\n"
        "- Use 2.5D kinodynamic A* to guarantee grade and cross-slope compliance.\n"
        "- Maintain multi-branch hierarchy with staggered Y-junctions (>= 3 m apart).\n"
        "- Keep rigid obstacles out of swept robot corridors and shrubs out of junction aprons.\n"
    )


class AgentBackend(Protocol):
    """Protocol for planner & repair decision backends."""

    name: str

    def plan_initial(
        self,
        task: str,
        toolbox: LumiFieldToolbox,
        skill_prompt: str,
    ) -> tuple[dict[str, Any], dict[str, int], str]: ...

    def propose_repair(
        self,
        task: str,
        plan: dict[str, Any],
        issues: list[dict[str, Any]],
        toolbox: LumiFieldToolbox,
        skill_prompt: str,
        *,
        feedback_mode: str = "structured",
        round_idx: int = 1,
    ) -> tuple[list[PatchOp], dict[str, int], str]: ...


def _extract_json_block(text: str) -> Any:
    """Robustly extract the first JSON object or array from an LLM response."""
    raw = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if m:
        raw = m.group(1).strip()
    return json.loads(raw)


class OpenAICompatibleBackend:
    """Model-agnostic OpenAI-compatible HTTP backend configured via neutral LumiField env vars.

    Configuration env vars:
      - ``LUMIFIELD_LLM_BASE_URL`` (default: ``https://api.openai.com/v1``)
      - ``LUMIFIELD_LLM_API_KEY``  (required for live calls)
      - ``LUMIFIELD_LLM_MODEL``    (default: ``gpt-4o-mini``)
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("LUMIFIELD_LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("LUMIFIELD_LLM_API_KEY") or ""
        self.model = model or os.environ.get("LUMIFIELD_LLM_MODEL") or "gpt-4o-mini"
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self.name = f"openai-compat:{self.model}"

    def _chat(self, system: str, user: str) -> tuple[str, dict[str, int]]:
        if not self.api_key:
            raise RuntimeError(
                "LUMIFIELD_LLM_API_KEY is not set. Export LUMIFIELD_LLM_API_KEY "
                "(and optionally LUMIFIELD_LLM_BASE_URL / LUMIFIELD_LLM_MODEL) or use --backend heuristic."
            )
        import requests

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        resp = requests.post(url, headers=headers, json=body, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        tokens = {
            "tokens_in": int(usage.get("prompt_tokens", 0)),
            "tokens_out": int(usage.get("completion_tokens", 0)),
        }
        return content, tokens

    def plan_initial(
        self,
        task: str,
        toolbox: LumiFieldToolbox,
        skill_prompt: str,
    ) -> tuple[dict[str, Any], dict[str, int], str]:
        dems = toolbox.invoke("list_dems").data.get("dems", [])
        presets = toolbox.invoke("list_presets").data
        sys_msg = (
            skill_prompt
            + "\n\nYou are the LumiField WorldPlan Planner. Return ONLY a valid JSON WorldPlan object "
            "grounded in the provided DEM bank and embodiment presets."
        )
        user_msg = (
            f"User Task: {task}\n\n"
            f"Available DEM patches:\n{json.dumps(dems, indent=2)}\n\n"
            f"Available embodiments:\n{json.dumps(presets.get('embodiments', []), indent=2)}\n\n"
            "Output ONLY the WorldPlan JSON object."
        )
        content, tokens = self._chat(sys_msg, user_msg)
        plan = _extract_json_block(content)
        return plan, tokens, "LLM synthesized initial WorldPlan from DEM catalog and skill craft rules."

    def propose_repair(
        self,
        task: str,
        plan: dict[str, Any],
        issues: list[dict[str, Any]],
        toolbox: LumiFieldToolbox,
        skill_prompt: str,
        *,
        feedback_mode: str = "structured",
        round_idx: int = 1,
    ) -> tuple[list[PatchOp], dict[str, int], str]:
        sys_msg = (
            skill_prompt
            + "\n\nYou are the LumiField Repair Agent. Propose minimal JSON Patch operations "
            "(list of {op, path, value}) to fix the listed issues WITHOUT modifying /embodiment/*. "
            "Return ONLY a JSON array of PatchOp objects."
        )
        if feedback_mode == "binary":
            fb_text = "Verification FAILED. No detailed issues provided."
        else:
            fb_text = json.dumps(issues, indent=2)
        user_msg = (
            f"Task: {task}\nRound: {round_idx}\n"
            f"Current WorldPlan:\n{json.dumps(plan, indent=2)}\n\n"
            f"Critic Feedback:\n{fb_text}\n\n"
            "Return ONLY a JSON array of patch ops."
        )
        content, tokens = self._chat(sys_msg, user_msg)
        raw_ops = _extract_json_block(content)
        ops = [PatchOp.from_dict(x) for x in raw_ops]
        return ops, tokens, f"LLM proposed {len(ops)} repair patch op(s) at round {round_idx}."


def _parse_task_intent(task: str) -> dict[str, Any]:
    """Deterministically parse biome, robot embodiment, difficulty, and branch intent from text."""
    t = task.lower()

    biome = "alpine"
    if any(k in t for k in ("scree", "gully", "steep", "cliff", "碎石", "陡坡", "悬崖")):
        biome = "scree"
    elif any(k in t for k in ("river", "wetland", "bench", "flat", "marsh", "河谷", "湿地", "缓滩")):
        biome = "river"
    elif any(k in t for k in ("glacial", "moraine", "basin", "ice", "冰川", "冰碛")):
        biome = "glacial"
    elif any(k in t for k in ("valley", "woodland", "forest", "林谷", "森林", "林道")):
        biome = "valley"
    elif any(k in t for k in ("alpine", "ridge", "snow", "mountain", "高山", "脊线", "雪山")):
        biome = "alpine"

    embodiment = "quadruped_medium"
    if any(k in t for k in ("humanoid", "g1", "biped", "人形")):
        embodiment = "humanoid_g1"
    elif any(k in t for k in ("manipulator", "arm", "grasp", "操作", "机械臂")):
        embodiment = "mobile_manipulator"
    elif any(k in t for k in ("go2", "compact quadruped", "小型四足")):
        embodiment = "quadruped_go2"
    elif any(k in t for k in ("m20", "heavy", "ugv", "重型")):
        embodiment = "heavy_ugv_m20"
    elif any(k in t for k in ("wheeled-legged", "wheeled", "轮足")):
        embodiment = "wheeled_legged"

    difficulty: str = "medium"
    if any(k in t for k in ("extreme", "极限", "极难")):
        difficulty = "extreme"
    elif any(k in t for k in ("hard", "difficult", "challenging", "高难", "困难", "复杂")):
        difficulty = "hard"
    elif any(k in t for k in ("easy", "gentle", "beginner", "简单", "平缓")):
        difficulty = "easy"

    num_branches = 3
    m_br = re.search(r"(\d+)\s*(?:branch|route|trail|条|分支)", t)
    if m_br:
        num_branches = max(1, min(4, int(m_br.group(1))))
    elif any(k in t for k in ("single trail", "single route", "单路")):
        num_branches = 1
    elif any(k in t for k in ("four", "4-branch", "四分支")):
        num_branches = 4
    elif any(k in t for k in ("two", "2-branch", "两条", "双分支")):
        num_branches = 2

    want_t1 = any(k in t for k in ("t1", "mutat", "fallen log", "blockage", "rockfall", "变异", "倒木", "落石"))
    from_scratch = any(k in t for k in ("scratch", "custom route", "auto route", "astar", "从零", "自动寻路"))

    return {
        "biome": biome,
        "embodiment": embodiment,
        "difficulty": difficulty,
        "num_branches": num_branches,
        "want_t1": want_t1,
        "from_scratch": from_scratch,
    }


class HeuristicAgentBackend:
    """Deterministic tool-calling local Planner & Issue-Driven Repair Agent.

    Designed for zero-API-key reproducibility, CI verification, and controlled C0-C3
    architectural ablation experiments:
      - ``strategy="c0_blind"``: drafts raw geometric straight-line splines without querying
        DEM topology or kinodynamic A* (represents skill-only text generation without tools).
      - ``strategy="c1_tool_oneshot"``: uses DEM retrieval + presets/tools for initial plan,
        with no repair loop.
      - ``strategy="c2_binary_loop"``: uses blind perturbation when only pass/fail is given.
      - ``strategy="c3_structured"`` (default): uses full L1 tools, structured Issue[] +
        FixHints, and 2.5D kinodynamic A* rerouting to repair every failure systematically.
    """

    def __init__(self, *, strategy: str = "c3_structured") -> None:
        self.strategy = strategy
        self.name = f"heuristic:{strategy}"

    def plan_initial(
        self,
        task: str,
        toolbox: LumiFieldToolbox,
        skill_prompt: str,
    ) -> tuple[dict[str, Any], dict[str, int], str]:
        intent = _parse_task_intent(task)
        biome = intent["biome"]
        emb_name = intent["embodiment"]
        difficulty = intent["difficulty"]
        num_branches = intent["num_branches"]

        # C0 blind baseline: guesses straight-line routes directly across the DEM without calling A* or presets
        if self.strategy == "c0_blind":
            dem_map = {
                "alpine": "dem_01_alpine_ridge",
                "valley": "dem_02_valley_slope",
                "glacial": "dem_03_glacial_basin",
                "river": "dem_04_river_bench",
                "scree": "dem_05_scree_gully",
            }
            dem_id = dem_map.get(biome, "dem_01_alpine_ridge")
            env_resp = toolbox.invoke("list_presets").data["embodiments"]
            env_dict = next((e["envelope"] for e in env_resp if e["name"] == emb_name), env_resp[0]["envelope"])
            # Naive straight-line diagonal across terrain + un-staggered X-crossroad if >=3 branches
            routes = [
                {
                    "name": "Main",
                    "label": "Naive Diagonal Main",
                    "tier": "primary",
                    "control_points_xy": [[14.0, 14.0], [48.0, 32.0], [82.0, 50.0]],
                    "half_width_m": 0.90,
                    "wear": 0.80,
                    "bench_flatten": 0.50,
                    "is_loop": False,
                }
            ]
            if num_branches >= 2:
                routes.append(
                    {
                        "name": "BranchN",
                        "label": "Naive North Branch",
                        "tier": "secondary",
                        "control_points_xy": [[48.0, 32.0], [48.0, 46.0], [48.0, 58.0]],
                        "half_width_m": 0.85,
                        "wear": 0.65,
                        "bench_flatten": 0.45,
                        "is_loop": False,
                    }
                )
            if num_branches >= 3:
                routes.append(
                    {
                        "name": "BranchS",
                        "label": "Naive South Branch (X-crossroad)",
                        "tier": "spur",
                        "control_points_xy": [[48.0, 32.0], [48.0, 18.0], [48.0, 8.0]],
                        "half_width_m": 0.80,
                        "wear": 0.60,
                        "bench_flatten": 0.45,
                        "is_loop": False,
                    }
                )
            plan = {
                "plan_id": f"c0_{biome}_{emb_name}",
                "dem_id": dem_id,
                "biome": biome,
                "width_m": 96.0,
                "height_m": 64.0,
                "spacing_m": 0.10,
                "micro_relief_m": 0.08,
                "embodiment": env_dict,
                "routes": routes,
                "zones": [{"name": "Camp", "kind": "clearing", "center_xy": [48.0, 32.0], "radius_m": 3.2, "flatten_strength": 0.45}],
                "obstacles": {"rock_density": 1.0, "cluster_count": 8, "bedrock_sheets": 2, "root_complexes": 6, "fallen_logs": 5, "tree_count": 100, "shrub_count": 150, "tussock_count": 500, "pebble_count": 900, "twig_count": 600, "include_snow_caps": biome in ("alpine", "glacial"), "include_ice_patches": False},
                "metadata": {"planner_strategy": "c0_blind", "task": task},
            }
            return plan, {"tokens_in": 0, "tokens_out": 0}, f"C0 unguided draft on {dem_id} without tool grounding."

        # Tool-grounded planning: retrieve DEM via tool, then build from kinodynamic A* or adapted preset
        dem_resp = toolbox.invoke("retrieve_dem", {"biome": biome, "strict": False})
        dem_id = dem_resp.data["dem_id"]

        if intent["from_scratch"] or self.strategy in ("c2_binary_loop", "c3_structured") and biome in ("scree", "glacial") and emb_name in ("humanoid_g1", "mobile_manipulator"):
            # Synthesize kinodynamically tailored routes via 2.5D A* tool
            base_plan = toolbox.invoke(
                "load_preset",
                {"name": dem_id, "embodiment": emb_name, "difficulty": difficulty},
            ).data["plan"]
            net_resp = toolbox.invoke(
                "synthesize_network",
                {
                    "dem_id": dem_id,
                    "embodiment": emb_name,
                    "num_branches": max(2, num_branches),
                    "biome": biome,
                },
            )
            if net_resp.ok and net_resp.data.get("routes"):
                base_plan["routes"] = net_resp.data["routes"]
                base_plan["plan_id"] = f"agent_{biome}_{emb_name}"
                base_plan.setdefault("metadata", {})["planner_strategy"] = self.strategy
                return (
                    base_plan,
                    {"tokens_in": 0, "tokens_out": 0},
                    f"Retrieved {dem_id} and synthesized {len(base_plan['routes'])} kinodynamic A* routes for {emb_name}.",
                )

        # Otherwise load curated terrain-aligned preset with embodiment + difficulty
        preset_resp = toolbox.invoke(
            "load_preset",
            {"name": dem_id, "embodiment": emb_name, "difficulty": difficulty},
        )
        plan = preset_resp.data["plan"]
        plan["plan_id"] = f"agent_{biome}_{emb_name}"
        if num_branches < len(plan["routes"]):
            plan["routes"] = plan["routes"][: max(1, num_branches)]
        plan.setdefault("metadata", {})["planner_strategy"] = self.strategy
        return (
            plan,
            {"tokens_in": 0, "tokens_out": 0},
            f"Retrieved {dem_id}, adapted preset for {emb_name} (difficulty={difficulty}, routes={len(plan['routes'])}).",
        )

    def propose_repair(
        self,
        task: str,
        plan: dict[str, Any],
        issues: list[dict[str, Any]],
        toolbox: LumiFieldToolbox,
        skill_prompt: str,
        *,
        feedback_mode: str = "structured",
        round_idx: int = 1,
    ) -> tuple[list[PatchOp], dict[str, int], str]:
        ops: list[PatchOp] = []
        notes: list[str] = []

        # Binary-only feedback (C2): agent only knows "FAILED", so it applies generic cautious tweaks
        if feedback_mode == "binary" or self.strategy == "c2_binary_loop":
            routes = plan.get("routes", [])
            if routes:
                idx = (round_idx - 1) % len(routes)
                cur_bf = float(routes[idx].get("bench_flatten", 0.65))
                ops.append(PatchOp(op="replace", path=f"/routes/{idx}/bench_flatten", value=round(min(0.95, cur_bf + 0.12), 2)))
                cur_hw = float(routes[idx].get("half_width_m", 1.0))
                ops.append(PatchOp(op="replace", path=f"/routes/{idx}/half_width_m", value=round(min(1.6, cur_hw + 0.12), 2)))
            cur_rd = float(plan.get("obstacles", {}).get("rock_density", 1.0))
            ops.append(PatchOp(op="replace", path="/obstacles/rock_density", value=round(max(0.35, cur_rd * 0.85), 2)))
            return ops, {"tokens_in": 0, "tokens_out": 0}, f"Binary-feedback blind heuristic nudge at round {round_idx}."

        # Structured feedback (C3): act directly on structured Issue codes & FixHints
        dem_id = str(plan.get("dem_id", "dem_01_alpine_ridge"))
        emb = plan.get("embodiment", {})
        routes = plan.get("routes", [])
        width_m = float(plan.get("width_m", 96.0))
        height_m = float(plan.get("height_m", 64.0))
        handled_routes: set[int] = set()
        switched_dem = False

        for issue in issues:
            code = issue.get("code", "")
            where = issue.get("where", {}) or {}
            sev = issue.get("severity", "warning")
            if sev == "info":
                continue

            if code == "UNKNOWN_DEM_ID":
                intent = _parse_task_intent(task)
                rec = toolbox.invoke("retrieve_dem", {"biome": intent["biome"], "strict": False})
                ops.append(PatchOp(op="replace", path="/dem_id", value=rec.data["dem_id"]))
                notes.append(f"Fixed unknown dem_id -> {rec.data['dem_id']}")
                switched_dem = True

            elif code == "ROUTE_TOO_NARROW_FOR_ROBOT":
                limit_hw = float(issue.get("limit", 0.6))
                path = issue.get("path", "/routes/0/half_width_m")
                ops.append(PatchOp(op="replace", path=path, value=round(limit_hw + 0.25, 2)))
                notes.append(f"Widened {path} to {limit_hw + 0.25:.2f} m")

            elif code in ("ROUTE_GRADE_EXCEEDED", "ROUTE_CROSS_SLOPE_EXCEEDED", "ASTAR_ROUTE_UNREACHABLE"):
                r_idx = int(where.get("route_index", 0))
                if r_idx in handled_routes or r_idx >= len(routes):
                    continue
                handled_routes.add(r_idx)
                rt = routes[r_idx]
                cur_bf = float(rt.get("bench_flatten", 0.65))
                if code == "ROUTE_CROSS_SLOPE_EXCEEDED" and cur_bf < 0.90:
                    ops.append(
                        PatchOp(
                            op="replace",
                            path=f"/routes/{r_idx}/bench_flatten",
                            value=round(min(0.95, max(0.88, cur_bf + 0.20)), 2),
                        )
                    )
                    notes.append(f"Boosted bench_flatten on route[{r_idx}]")

                # Re-synthesize feasible control points via 2.5D kinodynamic A*
                start_xy = where.get("start_xy") or rt["control_points_xy"][0]
                goal_xy = where.get("goal_xy") or rt["control_points_xy"][-1]
                astar_resp = toolbox.invoke(
                    "plan_route_astar",
                    {
                        "dem_id": dem_id,
                        "start_xy": start_xy,
                        "goal_xy": goal_xy,
                        "embodiment": emb,
                        "name": rt.get("name", f"Route{r_idx}"),
                        "tier": rt.get("tier", "primary"),
                        "half_width_m": float(rt.get("half_width_m", 1.05)),
                        "bench_flatten": round(min(0.95, max(0.85, cur_bf + 0.15)), 2),
                        "biome": str(plan.get("biome", "alpine")),
                    },
                )
                if astar_resp.ok:
                    new_pts = astar_resp.data["route"]["control_points_xy"]
                    # If grade still exceeds limit on a very steep DEM for a strict embodiment on round >= 2,
                    # fall back to regenerating a full low-slope network or gentler DEM matching max_grade_deg.
                    max_g = float(astar_resp.data["astar"].get("max_grade_deg", 0.0))
                    max_lim = float(emb.get("max_grade_deg", 22.0))
                    if round_idx >= 2 and max_g > max_lim * 1.05 and not switched_dem:
                        rec = toolbox.invoke(
                            "retrieve_dem",
                            {"max_slope_p90_deg": max(8.0, max_lim * 0.85), "strict": False},
                        )
                        new_dem = rec.data["dem_id"]
                        net = toolbox.invoke(
                            "synthesize_network",
                            {"dem_id": new_dem, "embodiment": emb, "num_branches": max(2, len(routes))},
                        )
                        if net.ok and net.data.get("routes"):
                            ops.append(PatchOp(op="replace", path="/dem_id", value=new_dem))
                            ops.append(PatchOp(op="replace", path="/routes", value=net.data["routes"]))
                            notes.append(f"Switched steep DEM -> {new_dem} and re-synthesized A* network")
                            switched_dem = True
                            break
                    ops.append(PatchOp(op="replace", path=f"/routes/{r_idx}/control_points_xy", value=new_pts))
                    ops.append(PatchOp(op="replace", path=f"/routes/{r_idx}/bench_flatten", value=round(min(0.95, max(0.85, cur_bf + 0.15)), 2)))
                    notes.append(f"Rerouted route[{r_idx}] via 2.5D A* ({len(new_pts)} knots)")
                elif not switched_dem:
                    # Endpoint pair impossible on this DEM for strict robot -> synthesize gentle network on feasible DEM
                    max_lim = float(emb.get("max_grade_deg", 22.0))
                    rec = toolbox.invoke(
                        "retrieve_dem",
                        {"max_slope_p90_deg": max(8.0, max_lim * 0.80), "strict": False},
                    )
                    new_dem = rec.data["dem_id"]
                    net = toolbox.invoke(
                        "synthesize_network",
                        {"dem_id": new_dem, "embodiment": emb, "num_branches": max(2, len(routes))},
                    )
                    if net.ok and net.data.get("routes"):
                        ops.append(PatchOp(op="replace", path="/dem_id", value=new_dem))
                        ops.append(PatchOp(op="replace", path="/routes", value=net.data["routes"]))
                        notes.append(f"Recovered unreachable DEM -> {new_dem} with fresh A* network")
                        switched_dem = True
                        break

            elif code == "STERILE_X_CROSSROAD" and not switched_dem:
                r_idx = int(where.get("route_index", min(1, len(routes) - 1)))
                if r_idx < len(routes) and len(routes[r_idx].get("control_points_xy", [])) >= 2:
                    pts = copy.deepcopy(routes[r_idx]["control_points_xy"])
                    # Shift attachment point +5.5 m along X (clamped inside tile) to form staggered Y-fork
                    ax, ay = float(pts[0][0]), float(pts[0][1])
                    shift_x = min(width_m - 6.0, ax + 6.0) if ax < width_m - 14.0 else max(6.0, ax - 6.0)
                    # Interpolate Y slightly toward primary route if available
                    if routes and r_idx != 0:
                        p0 = routes[0]["control_points_xy"][0]
                        p1 = routes[0]["control_points_xy"][-1]
                        if abs(p1[0] - p0[0]) > 1e-3:
                            t_frac = max(0.0, min(1.0, (shift_x - p0[0]) / (p1[0] - p0[0])))
                            ay = p0[1] + t_frac * (p1[1] - p0[1])
                    pts[0] = [round(shift_x, 2), round(max(4.0, min(height_m - 4.0, ay)), 2)]
                    ops.append(PatchOp(op="replace", path=f"/routes/{r_idx}/control_points_xy", value=pts))
                    notes.append(f"Staggered route[{r_idx}] junction anchor to {pts[0]} (Y-fork)")

            elif code == "UNEXTENDED_PRIMARY_ROUTE" and not switched_dem:
                r_idx = int(where.get("route_index", 0))
                if r_idx < len(routes) and len(routes[r_idx].get("control_points_xy", [])) >= 2:
                    pts = copy.deepcopy(routes[r_idx]["control_points_xy"])
                    pts[0] = [3.5, round(float(pts[0][1]), 2)]
                    pts[-1] = [round(width_m - 3.5, 2), round(float(pts[-1][1]), 2)]
                    astar_resp = toolbox.invoke(
                        "plan_route_astar",
                        {
                            "dem_id": dem_id,
                            "start_xy": pts[0],
                            "goal_xy": pts[-1],
                            "embodiment": emb,
                            "name": routes[r_idx].get("name", "Main"),
                            "tier": "primary",
                        },
                    )
                    if astar_resp.ok:
                        pts = astar_resp.data["route"]["control_points_xy"]
                    ops.append(PatchOp(op="replace", path=f"/routes/{r_idx}/control_points_xy", value=pts))
                    notes.append(f"Extended primary route[{r_idx}] endpoints to tile edges")

            elif code == "SINGLE_RIBBON_NETWORK" and not switched_dem:
                net = toolbox.invoke(
                    "synthesize_network",
                    {"dem_id": dem_id, "embodiment": emb, "num_branches": 2, "biome": str(plan.get("biome", "alpine"))},
                )
                if net.ok and len(net.data.get("routes", [])) >= 2:
                    ops.append(PatchOp(op="add", path="/routes/-", value=net.data["routes"][1]))
                    notes.append("Added staggered secondary Y-fork branch via 2.5D A*")

            elif code in ("CORRIDOR_CLEARANCE_VIOLATION", "HIGH_CLEARANCE_REJECTION_RATE"):
                cur_rd = float(plan.get("obstacles", {}).get("rock_density", 1.0))
                ops.append(PatchOp(op="replace", path="/obstacles/rock_density", value=round(max(0.3, cur_rd * 0.72), 2)))
                notes.append("Reduced rock_density to relieve corridor clearance pressure")

            elif code == "JUNCTION_STEP_DISCONTINUITY":
                for r_idx in range(len(routes)):
                    ops.append(PatchOp(op="replace", path=f"/routes/{r_idx}/bench_flatten", value=0.55))
                notes.append("Softened bench_flatten across branches to eliminate junction step")

        # Fallback: if no specific op was matched on a remaining error, synthesize a fresh A* network
        if not ops and any(i.get("severity") == "error" for i in issues):
            net = toolbox.invoke(
                "synthesize_network",
                {"dem_id": dem_id, "embodiment": emb, "num_branches": max(2, len(routes))},
            )
            if net.ok and net.data.get("routes"):
                ops.append(PatchOp(op="replace", path="/routes", value=net.data["routes"]))
                notes.append("Fallback: re-synthesized full kinodynamic A* trail network")

        return ops, {"tokens_in": 0, "tokens_out": 0}, "; ".join(notes) if notes else "No patch needed."


class ScriptedMockBackend:
    """Deterministic scripted backend for offline CI tests of loop & patch rejection."""

    def __init__(
        self,
        initial_plan: dict[str, Any],
        repair_script: list[list[PatchOp | dict[str, Any]]] | None = None,
    ) -> None:
        self.name = "mock:scripted"
        self._initial_plan = copy.deepcopy(initial_plan)
        self._repair_script = [
            [op if isinstance(op, PatchOp) else PatchOp.from_dict(op) for op in step_ops]
            for step_ops in (repair_script or [])
        ]
        self._repair_idx = 0

    def plan_initial(
        self,
        task: str,
        toolbox: LumiFieldToolbox,
        skill_prompt: str,
    ) -> tuple[dict[str, Any], dict[str, int], str]:
        return copy.deepcopy(self._initial_plan), {"tokens_in": 120, "tokens_out": 240}, "Scripted initial plan."

    def propose_repair(
        self,
        task: str,
        plan: dict[str, Any],
        issues: list[dict[str, Any]],
        toolbox: LumiFieldToolbox,
        skill_prompt: str,
        *,
        feedback_mode: str = "structured",
        round_idx: int = 1,
    ) -> tuple[list[PatchOp], dict[str, int], str]:
        if self._repair_idx < len(self._repair_script):
            ops = self._repair_script[self._repair_idx]
            self._repair_idx += 1
            return ops, {"tokens_in": 150, "tokens_out": 85}, f"Scripted repair step {self._repair_idx}."
        return [], {"tokens_in": 50, "tokens_out": 10}, "Scripted backend exhausted."


def create_backend(name: str = "heuristic") -> AgentBackend:
    """Factory resolving backend name ('heuristic', 'openai-compat', 'c0_blind', 'c1_tool_oneshot', 'c2_binary_loop', 'c3_structured')."""
    key = name.strip().lower()
    if key in ("heuristic", "c3", "c3_structured"):
        return HeuristicAgentBackend(strategy="c3_structured")
    if key in ("c0", "c0_blind"):
        return HeuristicAgentBackend(strategy="c0_blind")
    if key in ("c1", "c1_tool_oneshot"):
        return HeuristicAgentBackend(strategy="c1_tool_oneshot")
    if key in ("c2", "c2_binary_loop"):
        return HeuristicAgentBackend(strategy="c2_binary_loop")
    if key in ("openai-compat", "openai", "llm"):
        return OpenAICompatibleBackend()
    raise ValueError(f"Unknown agent backend: {name!r}")
