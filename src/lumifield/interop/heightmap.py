"""Engine-agnostic 16-bit PNG heightmap exporter (Unity / Unreal / Godot / Gazebo)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..schema import CheckResult, SceneData
from .base import BaseExporter, ExportResult, register_exporter


@register_exporter
class Heightmap16Exporter(BaseExporter):
    """Export lossless 16-bit PNG heightmap with explicit quantization-error audit."""

    name = "heightmap16"
    status = "stable"
    description = "16-bit PNG metric heightmap + metadata JSON for Unity/Unreal/Godot/Gazebo"
    requires: tuple[str, ...] = ()

    def export(self, scene: SceneData, out_dir: Path, **opts: Any) -> ExportResult:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        h = np.asarray(scene.heights_m, dtype=np.float64)
        z_min = float(np.min(h))
        z_max = float(np.max(h))
        z_span = max(z_max - z_min, 1e-6)

        q16 = np.ascontiguousarray(
            np.round(np.clip((h - z_min) / z_span, 0.0, 1.0) * 65535.0).astype(np.uint16)
        )
        png_path = out / "heightmap_16bit.png"
        Image.fromarray(q16).save(png_path)

        # Round-trip quantization accuracy check
        reconstructed = z_min + (q16.astype(np.float64) / 65535.0) * z_span
        abs_err = np.abs(h - reconstructed)
        max_err_mm = float(np.max(abs_err)) * 1000.0
        rmse_mm = float(np.sqrt(np.mean(abs_err * abs_err))) * 1000.0

        meta = {
            "scene_id": scene.scene_id,
            "file": png_path.name,
            "shape_ny_nx": [int(h.shape[0]), int(h.shape[1])],
            "width_m": float(scene.width_m),
            "height_m": float(scene.height_m),
            "spacing_m": float(scene.spacing_m),
            "z_min_m": round(z_min, 6),
            "z_max_m": round(z_max, 6),
            "z_span_m": round(z_span, 6),
            "quantization_max_abs_err_mm": round(max_err_mm, 4),
            "quantization_rmse_mm": round(rmse_mm, 4),
            "origin_convention": "row_0_south_col_0_west_z_up",
        }
        meta_path = out / "heightmap_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        checks = self.verify(out)
        return ExportResult(
            exporter=self.name,
            out_dir=str(out),
            files={"png16": str(png_path), "meta_json": str(meta_path)},
            metrics={
                "max_abs_err_mm": round(max_err_mm, 4),
                "rmse_mm": round(rmse_mm, 4),
                "shape": [int(h.shape[0]), int(h.shape[1])],
            },
            checks=checks,
        )

    def verify(self, out_dir: Path) -> list[CheckResult]:
        out = Path(out_dir)
        png_path = out / "heightmap_16bit.png"
        meta_path = out / "heightmap_meta.json"
        if not png_path.is_file() or not meta_path.is_file():
            return [
                CheckResult(
                    name="heightmap16_roundtrip",
                    status="failed",
                    message="Missing heightmap_16bit.png or heightmap_meta.json",
                )
            ]

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with Image.open(png_path) as im:
            arr = np.asarray(im)
        expected_shape = tuple(meta["shape_ny_nx"])
        if arr.shape != expected_shape:
            return [
                CheckResult(
                    name="heightmap16_roundtrip",
                    status="failed",
                    message=f"Shape mismatch: {arr.shape} != {expected_shape}",
                )
            ]
        max_err_mm = float(meta.get("quantization_max_abs_err_mm", 999.0))
        if max_err_mm > 2.0:
            return [
                CheckResult(
                    name="heightmap16_roundtrip",
                    status="failed",
                    message=f"Quantization error too high: {max_err_mm:.3f} mm > 2.0 mm",
                )
            ]
        return [
            CheckResult(
                name="heightmap16_roundtrip",
                status="passed",
                message=(
                    f"Verified 16-bit heightmap {arr.shape[1]}x{arr.shape[0]} "
                    f"(max quantization err {max_err_mm:.3f} mm)"
                ),
                metrics={"shape": list(arr.shape), "max_abs_err_mm": max_err_mm},
            )
        ]
