"""Declarative YAML/JSON DAG Workflow Runner with topological sort and provenance tracking."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any

import yaml

from ..variation import canonical_json_sha256
from .registry import STEP_REGISTRY, WorkflowContext
from . import steps as _builtin_steps  # noqa: F401  (ensure built-in steps register)


@dataclass
class StepExecutionRecord:
    """Provenance record for one executed DAG step."""

    step_id: str
    uses: str
    needs: list[str]
    input_sha256: str
    status: str
    latency_ms: float
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class WorkflowRunReport:
    """Top-level report written to workflow_provenance.json."""

    workflow_name: str
    passed: bool
    master_seed: int
    execution_order: list[str]
    total_ms: float
    steps: list[StepExecutionRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_name": self.workflow_name,
            "passed": self.passed,
            "master_seed": self.master_seed,
            "execution_order": self.execution_order,
            "total_ms": self.total_ms,
            "steps": [asdict(s) for s in self.steps],
        }


def _topological_sort(step_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    indegree: dict[str, int] = {}
    children: dict[str, list[str]] = {}

    for idx, raw in enumerate(step_specs):
        sid = str(raw.get("id", f"step_{idx}"))
        if sid in by_id:
            raise ValueError(f"Duplicate workflow step id: {sid!r}")
        spec = dict(raw)
        spec["id"] = sid
        spec["needs"] = list(raw.get("needs", []))
        by_id[sid] = spec
        indegree[sid] = 0
        children[sid] = []

    for sid, spec in by_id.items():
        for dep in spec["needs"]:
            if dep not in by_id:
                raise ValueError(f"Step {sid!r} depends on unknown step {dep!r}")
            children[dep].append(sid)
            indegree[sid] += 1

    q = deque([sid for sid, deg in indegree.items() if deg == 0])
    order: list[dict[str, Any]] = []
    while q:
        curr = q.popleft()
        order.append(by_id[curr])
        for ch in children[curr]:
            indegree[ch] -= 1
            if indegree[ch] == 0:
                q.append(ch)

    if len(order) != len(by_id):
        raise ValueError("Workflow DAG contains a cycle")
    return order


def run_workflow_spec(
    spec: dict[str, Any],
    out_dir: str | Path,
) -> WorkflowRunReport:
    """Execute a declarative DAG workflow dict and record full SHA256 provenance."""
    t0 = time.perf_counter()
    wf_name = str(spec.get("name", "lumifield_workflow"))
    master_seed = int(spec.get("seed", 20261208))
    raw_steps = spec.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("Workflow specification must contain a non-empty 'steps' list")

    ordered = _topological_sort(raw_steps)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ctx = WorkflowContext(workflow_name=wf_name, out_dir=out, master_seed=master_seed)

    records: list[StepExecutionRecord] = []
    passed_all = True

    for step in ordered:
        sid = step["id"]
        uses = str(step["uses"])
        needs = list(step["needs"])
        params = dict(step.get("params", {}))
        upstream_hashes = {d: next((r.input_sha256 for r in records if r.step_id == d), "") for d in needs}
        in_hash = canonical_json_sha256(
            {"id": sid, "uses": uses, "params": params, "seed": master_seed, "upstream": upstream_hashes}
        )

        ts = time.perf_counter()
        try:
            handler = STEP_REGISTRY.get(uses)
            output = handler(ctx, params)
            ctx.step_outputs[sid] = output
            records.append(
                StepExecutionRecord(
                    step_id=sid,
                    uses=uses,
                    needs=needs,
                    input_sha256=in_hash,
                    status="passed",
                    latency_ms=round((time.perf_counter() - ts) * 1000.0, 2),
                    output=output,
                )
            )
        except Exception as exc:
            passed_all = False
            records.append(
                StepExecutionRecord(
                    step_id=sid,
                    uses=uses,
                    needs=needs,
                    input_sha256=in_hash,
                    status="failed",
                    latency_ms=round((time.perf_counter() - ts) * 1000.0, 2),
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            break

    report = WorkflowRunReport(
        workflow_name=wf_name,
        passed=passed_all,
        master_seed=master_seed,
        execution_order=[s["id"] for s in ordered],
        total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        steps=records,
    )
    (out / "workflow_provenance.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def run_workflow_file(path: str | Path, out_dir: str | Path) -> WorkflowRunReport:
    """Load a YAML or JSON declarative workflow file and execute its DAG."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    spec = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(spec, dict):
        raise ValueError(f"Workflow file must define a YAML/JSON mapping: {p}")
    return run_workflow_spec(spec, out_dir)
