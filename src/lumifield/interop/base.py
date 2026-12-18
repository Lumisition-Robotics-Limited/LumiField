"""Exporter protocol, result containers, and entry-point plugin registry."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.metadata
import importlib.util
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..schema import CheckResult, SceneData


@dataclass
class ExportResult:
    """Structured outcome returned by every LumiField interop exporter."""

    exporter: str
    out_dir: str
    files: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.status != "failed" for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "exporter": self.exporter,
            "out_dir": self.out_dir,
            "passed": self.passed,
            "files": dict(self.files),
            "metrics": dict(self.metrics),
            "checks": [asdict(c) for c in self.checks],
        }


@runtime_checkable
class Exporter(Protocol):
    """Protocol shared by all built-in and plugin target exporters."""

    name: str
    status: str  # "stable" | "experimental" | "optional"
    description: str
    requires: tuple[str, ...]

    def available(self) -> bool: ...

    def export(self, scene: SceneData, out_dir: Path, **opts: Any) -> ExportResult: ...

    def verify(self, out_dir: Path) -> list[CheckResult]: ...


class BaseExporter:
    """Convenience base class implementing dependency availability checks."""

    name: str = "base"
    status: str = "experimental"
    description: str = ""
    requires: tuple[str, ...] = ()

    def available(self) -> bool:
        return all(importlib.util.find_spec(pkg) is not None for pkg in self.requires)


class ExporterRegistry:
    """Registry supporting decorator registration and Python entry_points discovery."""

    def __init__(self) -> None:
        self._exporters: dict[str, Exporter] = {}
        self._plugins_loaded: bool = False

    def register(self, exporter: Exporter) -> Exporter:
        self._exporters[exporter.name] = exporter
        return exporter

    def load_entry_points(self, group: str = "lumifield.exporters") -> None:
        if self._plugins_loaded:
            return
        self._plugins_loaded = True
        try:
            eps = importlib.metadata.entry_points()
            selected = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, ())
            for ep in selected:
                try:
                    loaded = ep.load()
                    inst = loaded() if callable(loaded) and not isinstance(loaded, BaseExporter) else loaded
                    if hasattr(inst, "name") and hasattr(inst, "export"):
                        self.register(inst)
                except Exception:
                    continue
        except Exception:
            pass

    def get(self, name: str) -> Exporter:
        self.load_entry_points()
        aliases = {"isaac": "usd", "isaacsim": "usd", "isaac_sim": "usd", "openusd": "usd"}
        key = aliases.get(name.strip().lower(), name.strip().lower())
        if key not in self._exporters:
            avail = ", ".join(sorted(self._exporters))
            raise KeyError(f"Unknown exporter {name!r}. Available: {avail}")
        return self._exporters[key]

    def list_exporters(self) -> list[dict[str, Any]]:
        self.load_entry_points()
        items: list[dict[str, Any]] = []
        for name in sorted(self._exporters):
            exp = self._exporters[name]
            items.append(
                {
                    "name": exp.name,
                    "status": exp.status,
                    "available": exp.available(),
                    "requires": list(exp.requires),
                    "description": exp.description,
                }
            )
        return items


EXPORTER_REGISTRY = ExporterRegistry()


def register_exporter(cls: type[Any]) -> type[Any]:
    """Class decorator registering an Exporter instance into the global registry."""
    EXPORTER_REGISTRY.register(cls())
    return cls
