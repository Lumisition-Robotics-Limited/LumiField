"""Runtime capability diagnostics (`lumifield doctor`)."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import sys
from typing import Any

from ..presets import list_presets
from ..topo.bank import OpenDemBank
from .base import EXPORTER_REGISTRY
from .usd_adapter import detect_pxr_runtime

_CORE_DEPS: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("Pillow", "PIL"),
    ("matplotlib", "matplotlib"),
    ("PyYAML", "yaml"),
)

_OPTIONAL_DEPS: tuple[tuple[str, str, str], ...] = (
    ("usd-core", "pxr", "Dual-layer OpenUSD export & stage audit"),
    ("rasterio", "rasterio", "GeoTIFF DEM loader"),
    ("jsonschema", "jsonschema", "Draft 2020-12 WorldPlan JSON Schema validation"),
    ("requests", "requests", "OpenAI-compatible HTTP LLM backend"),
    ("mujoco", "mujoco", "Live MuJoCo MjModel runtime verification"),
    ("trimesh", "trimesh", "Extended mesh inspection & GLB/PLY conversion"),
)


def _pkg_version(dist_name: str, module_name: str) -> str | None:
    if importlib.util.find_spec(module_name) is None:
        return None
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "installed"


def run_doctor() -> dict[str, Any]:
    """Inspect runtime environment, DEM bank, presets, and interop backends."""
    core_status = {
        dist: {
            "installed": importlib.util.find_spec(mod) is not None,
            "version": _pkg_version(dist, mod),
        }
        for dist, mod in _CORE_DEPS
    }
    optional_status = {
        dist: {
            "installed": importlib.util.find_spec(mod) is not None,
            "version": _pkg_version(dist, mod),
            "purpose": purpose,
        }
        for dist, mod, purpose in _OPTIONAL_DEPS
    }

    bank = OpenDemBank()
    patches = bank.list_patches()
    presets = list_presets()
    exporters = EXPORTER_REGISTRY.list_exporters()
    pxr_mode, _ = detect_pxr_runtime()
    optional_status["openusd_runtime"] = {
        "installed": pxr_mode != "none",
        "version": pxr_mode,
        "purpose": "Dual-layer Isaac Sim / OpenUSD export (in-process pxr or headless Blender bridge)",
    }
    from ..sim.session import find_isaac_python

    isaac_py = find_isaac_python()
    optional_status["isaac_sim"] = {
        "installed": isaac_py is not None,
        "version": "configured" if isaac_py is not None else None,
        "purpose": "Persistent live NVIDIA Isaac Sim 5.1 RTX RGBD/Semantic daemon (LUMIFIELD_ISAAC_PYTHON)",
    }

    core_ok = all(item["installed"] for item in core_status.values())
    return {
        "healthy": core_ok and len(patches) >= 3 and len(presets) >= 3,
        "python": {
            "version": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "core_dependencies": core_status,
        "optional_backends": optional_status,
        "dem_bank": {
            "patch_count": len(patches),
            "dem_ids": [p["dem_id"] for p in patches],
        },
        "presets": {
            "preset_count": len(presets),
            "plan_ids": [p["plan_id"] for p in presets],
        },
        "exporters": exporters,
    }
