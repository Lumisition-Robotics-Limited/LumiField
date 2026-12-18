"""Bundled Open DEM Bank loader and deterministic biome/relief retriever."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..schema import DemPatch
from .loaders import load_dem_npz


def _compute_relief_morphology(heights_m: np.ndarray) -> dict[str, float]:
    """Quantify true non-planar relief (detrended from best-fit linear slope plane)."""
    h = np.asarray(heights_m, dtype=np.float64)
    ny, nx = h.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    A = np.column_stack([xx.ravel(), yy.ravel(), np.ones(h.size)])
    coef, *_ = np.linalg.lstsq(A, h.ravel(), rcond=None)
    resid = h - (A @ coef).reshape(h.shape)
    plane_r2 = float(1.0 - np.var(resid) / (np.var(h) + 1e-9))
    p10, p90 = np.percentile(h, [10.0, 90.0])
    return {
        "nonplanar_relief_m": round(float(np.ptp(resid)), 2),
        "plane_r2": round(float(np.clip(plane_r2, 0.0, 1.0)), 3),
        "relief_iqr_m": round(float(p90 - p10), 2),
    }


def _default_bank_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "dem_bank"


class OpenDemBank:
    """Repository of bundled, geo-anonymized local-metric 1 m DEM patches."""

    def __init__(self, bank_dir: Path | str | None = None) -> None:
        self.bank_dir = Path(bank_dir) if bank_dir is not None else _default_bank_dir()
        self.manifest_path = self.bank_dir / "manifest.json"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"DEM bank manifest not found: {self.manifest_path}")
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        patches = raw.get("patches")
        if not isinstance(patches, list) or not patches:
            raise ValueError(f"Invalid or empty DEM manifest: {self.manifest_path}")
        self._entries: list[dict[str, Any]] = patches
        self._by_id: dict[str, dict[str, Any]] = {
            str(entry["dem_id"]): entry for entry in patches
        }
        self._morph_cache: dict[str, dict[str, float]] = {}

    def _entry_morphology(self, entry: dict[str, Any]) -> dict[str, float]:
        did = str(entry["dem_id"])
        if did not in self._morph_cache:
            npz_path = self.bank_dir / str(entry["file"])
            if npz_path.is_file():
                patch = load_dem_npz(npz_path, dem_id=did, normalize_z=False)
                self._morph_cache[did] = _compute_relief_morphology(patch.heights_m)
            else:
                self._morph_cache[did] = {}
        return self._morph_cache[did]

    def list_patches(self) -> list[dict[str, Any]]:
        """Return manifest metadata entries enriched with non-planar relief morphology stats."""
        out: list[dict[str, Any]] = []
        for entry in self._entries:
            item = copy.deepcopy(entry)
            item.setdefault("stats", {}).update(self._entry_morphology(entry))
            out.append(item)
        return out

    def load(self, dem_id: str) -> DemPatch:
        """Load a bundled DEM patch by its ``dem_id``."""
        if dem_id not in self._by_id:
            available = ", ".join(sorted(self._by_id))
            raise KeyError(f"Unknown DEM patch {dem_id!r}. Available: {available}")

        entry = self._by_id[dem_id]
        npz_path = self.bank_dir / str(entry["file"])
        patch = load_dem_npz(npz_path, dem_id=dem_id, normalize_z=False)
        patch.biome_tags = tuple(str(t) for t in entry.get("biome_tags", ()))
        patch.source_license = str(
            entry.get("source_license", "Public Domain (USGS 3DEP 1m DEM, geo-anonymized)")
        )
        patch.metadata = {
            "source_format": "npz",
            "bank_file": str(entry["file"]),
        }
        return patch

    def retrieve(
        self,
        biome: str | None = None,
        min_relief_m: float | None = None,
        max_relief_m: float | None = None,
        max_slope_p90_deg: float | None = None,
        min_nonplanar_relief_m: float | None = None,
        strict: bool = True,
    ) -> DemPatch:
        """Deterministically filter and rank bundled patches by biome, relief, and slope.

        When ``strict=True`` (default), raises ``ValueError`` if no patch satisfies all
        provided constraints. When ``strict=False``, falls back to the lowest-penalty patch.
        """
        biome_norm = biome.strip().lower() if biome is not None else None
        if (
            min_relief_m is not None
            and max_relief_m is not None
            and min_relief_m > max_relief_m
        ):
            raise ValueError(
                f"min_relief_m ({min_relief_m}) cannot exceed max_relief_m ({max_relief_m})"
            )

        matches: list[dict[str, Any]] = []
        for entry in self._entries:
            tags = [str(t).lower() for t in entry.get("biome_tags", ())]
            stats = entry.get("stats", {})
            relief = float(stats["relief_m"])
            slope_p90 = float(stats["slope_p90_deg"])

            if biome_norm is not None and biome_norm not in tags:
                continue
            if min_relief_m is not None and relief < min_relief_m:
                continue
            if max_relief_m is not None and relief > max_relief_m:
                continue
            if max_slope_p90_deg is not None and slope_p90 > max_slope_p90_deg:
                continue
            if min_nonplanar_relief_m is not None:
                np_rel = float(self._entry_morphology(entry).get("nonplanar_relief_m", 0.0))
                if np_rel < min_nonplanar_relief_m:
                    continue
            matches.append(entry)

        if matches:
            target_relief: float | None = None
            if min_relief_m is not None and max_relief_m is not None:
                target_relief = 0.5 * (min_relief_m + max_relief_m)

            def _match_rank(entry: dict[str, Any]) -> tuple[int, float, str]:
                tags = [str(t).lower() for t in entry.get("biome_tags", ())]
                tag_rank = tags.index(biome_norm) if biome_norm is not None else 0
                relief = float(entry["stats"]["relief_m"])
                relief_dist = (
                    abs(relief - target_relief) if target_relief is not None else 0.0
                )
                return (tag_rank, relief_dist, str(entry["dem_id"]))

            best = min(matches, key=_match_rank)
            return self.load(str(best["dem_id"]))

        if strict:
            raise ValueError(
                "No DEM patch matches constraints "
                f"(biome={biome!r}, min_relief_m={min_relief_m}, "
                f"max_relief_m={max_relief_m}, max_slope_p90_deg={max_slope_p90_deg})"
            )

        def _fallback_penalty(entry: dict[str, Any]) -> tuple[float, int, str]:
            tags = [str(t).lower() for t in entry.get("biome_tags", ())]
            stats = entry.get("stats", {})
            relief = float(stats["relief_m"])
            slope_p90 = float(stats["slope_p90_deg"])
            penalty = 0.0
            tag_rank = 0
            if biome_norm is not None:
                if biome_norm in tags:
                    tag_rank = tags.index(biome_norm)
                else:
                    penalty += 10.0
            if min_relief_m is not None and relief < min_relief_m:
                penalty += (min_relief_m - relief) / max(min_relief_m, 1.0)
            if max_relief_m is not None and relief > max_relief_m:
                penalty += (relief - max_relief_m) / max(max_relief_m, 1.0)
            if max_slope_p90_deg is not None and slope_p90 > max_slope_p90_deg:
                penalty += (slope_p90 - max_slope_p90_deg) / max(max_slope_p90_deg, 1.0)
            return (penalty, tag_rank, str(entry["dem_id"]))

        best_fallback = min(self._entries, key=_fallback_penalty)
        return self.load(str(best_fallback["dem_id"]))
