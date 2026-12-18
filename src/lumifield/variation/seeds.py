"""Deterministic hierarchical seeding, hashing, and provenance helpers."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import numpy as np

from ..schema import WorldPlan

LAYER_NAMES: tuple[str, ...] = ("terrain", "carve", "obstacle", "vegetation")


def derive_layer_seed(master_seed: int, layer: str) -> int:
    """Derive a deterministic 31-bit integer seed for a pipeline layer."""
    digest = hashlib.sha256(f"lumifield:{int(master_seed)}:{layer}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


@dataclass(frozen=True)
class SeedSpec:
    """Explicit per-layer seed specification supporting isolated re-generation.

    When all layer overrides are ``None``, ``build_scene`` preserves the exact v0.1
    ``SeedSequence(master_seed).spawn(3)`` stream layout. Setting any individual layer
    seed isolates that stage (e.g. re-seeding obstacles without changing carved terrain).
    """

    master_seed: int = 20261208
    terrain_seed: int | None = None
    carve_seed: int | None = None
    obstacle_seed: int | None = None
    vegetation_seed: int | None = None

    @classmethod
    def from_master(cls, master_seed: int, *, explicit_layers: bool = False) -> "SeedSpec":
        m = int(master_seed)
        if not explicit_layers:
            return cls(master_seed=m)
        return cls(
            master_seed=m,
            terrain_seed=derive_layer_seed(m, "terrain"),
            carve_seed=derive_layer_seed(m, "carve"),
            obstacle_seed=derive_layer_seed(m, "obstacle"),
            vegetation_seed=derive_layer_seed(m, "vegetation"),
        )

    def with_overrides(
        self,
        *,
        terrain_seed: int | None = None,
        carve_seed: int | None = None,
        obstacle_seed: int | None = None,
        vegetation_seed: int | None = None,
    ) -> "SeedSpec":
        """Return a derived SeedSpec overriding one or more stage streams."""
        return SeedSpec(
            master_seed=self.master_seed,
            terrain_seed=self.terrain_seed if terrain_seed is None else int(terrain_seed),
            carve_seed=self.carve_seed if carve_seed is None else int(carve_seed),
            obstacle_seed=self.obstacle_seed if obstacle_seed is None else int(obstacle_seed),
            vegetation_seed=self.vegetation_seed if vegetation_seed is None else int(vegetation_seed),
        )

    def resolved_dict(self) -> dict[str, int | None]:
        return asdict(self)


def canonical_json_sha256(payload: Any) -> str:
    """Compute a stable SHA-256 hex digest over a JSON-serializable object."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def plan_sha256(plan: WorldPlan) -> str:
    """Return a deterministic SHA-256 digest of a WorldPlan."""
    return canonical_json_sha256(plan.to_dict())


def array_sha256(arr: np.ndarray) -> str:
    """Compute a deterministic SHA-256 digest of a NumPy array's shape, dtype, and bytes."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}:{a.shape}".encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def npz_content_sha256(arrays: dict[str, np.ndarray]) -> str:
    """Compute a deterministic content hash across all arrays in a FieldIR scene.npz.

    Unlike raw zip bytes (which include archive timestamps), this hash depends purely on
    sorted array names, dtypes, shapes, and numerical contents.
    """
    h = hashlib.sha256()
    for key in sorted(arrays):
        h.update(key.encode("utf-8"))
        h.update(b"=")
        h.update(array_sha256(arrays[key]).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()
