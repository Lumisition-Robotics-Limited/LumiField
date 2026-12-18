"""Declarative workflow step registry with Python entry_points plugin discovery."""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.metadata
from pathlib import Path
from typing import Any, Callable


@dataclass
class WorkflowContext:
    """Mutable shared state passed through DAG steps in a single workflow execution."""

    workflow_name: str
    out_dir: Path
    master_seed: int
    scenes: dict[str, Any] = field(default_factory=dict)
    scene_dirs: dict[str, Path] = field(default_factory=dict)
    critics: dict[str, Any] = field(default_factory=dict)
    step_outputs: dict[str, dict[str, Any]] = field(default_factory=dict)


StepHandler = Callable[[WorkflowContext, dict[str, Any]], dict[str, Any]]


class StepRegistry:
    """Registry for built-in and plugin workflow steps."""

    def __init__(self) -> None:
        self._steps: dict[str, StepHandler] = {}
        self._descriptions: dict[str, str] = {}
        self._plugins_loaded = False

    def register(self, name: str, fn: StepHandler, *, description: str = "") -> StepHandler:
        self._steps[name] = fn
        self._descriptions[name] = description or (fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else ""
        return fn

    def load_entry_points(self, group: str = "lumifield.steps") -> None:
        if self._plugins_loaded:
            return
        self._plugins_loaded = True
        try:
            eps = importlib.metadata.entry_points()
            selected = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, ())
            for ep in selected:
                try:
                    fn = ep.load()
                    if callable(fn):
                        self.register(ep.name, fn)
                except Exception:
                    continue
        except Exception:
            pass

    def get(self, name: str) -> StepHandler:
        self.load_entry_points()
        if name not in self._steps:
            avail = ", ".join(sorted(self._steps))
            raise KeyError(f"Unknown workflow step {name!r}. Available: {avail}")
        return self._steps[name]

    def list_steps(self) -> list[dict[str, str]]:
        self.load_entry_points()
        return [{"name": k, "description": self._descriptions.get(k, "")} for k in sorted(self._steps)]


STEP_REGISTRY = StepRegistry()


def register_step(name: str, *, description: str = "") -> Callable[[StepHandler], StepHandler]:
    """Decorator registering a workflow step function into the global StepRegistry."""
    def _wrap(fn: StepHandler) -> StepHandler:
        return STEP_REGISTRY.register(name, fn, description=description)

    return _wrap
