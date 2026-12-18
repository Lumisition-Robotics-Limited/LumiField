"""ROS2 / Nav2 map_server compatible occupancy grid (PGM + YAML) exporter."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import yaml

from ..schema import CheckResult, SceneData
from ..traversability import compute_cost_field_for_scene
from .base import BaseExporter, ExportResult, register_exporter


@register_exporter
class Nav2OccupancyExporter(BaseExporter):
    """Export 2.5D traversability lethal mask as a ROS2 Nav2 occupancy map (PGM + YAML)."""

    name = "nav2"
    status = "stable"
    description = "ROS2 / Nav2 map_server occupancy grid (nav2_map.pgm + nav2_map.yaml)"
    requires: tuple[str, ...] = ()

    def export(
        self,
        scene: SceneData,
        out_dir: Path,
        *,
        resolution_m: float = 0.25,
        **opts: Any,
    ) -> ExportResult:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        tf = compute_cost_field_for_scene(scene, plan_spacing_m=float(resolution_m))
        # Nav2 trinary/scale convention (negate=0): 254=free, 0=occupied, 205=high-cost/caution
        # PGM row 0 is north (+Y), while FieldIR row 0 is south (y=0), so flip vertically.
        ny, nx = tf.cost.shape
        img_u8 = np.full((ny, nx), 254, dtype=np.uint8)
        finite = np.isfinite(tf.cost)
        caution = finite & (tf.cost > 4.5)
        img_u8[caution] = 205
        img_u8[tf.lethal_mask] = 0
        pgm_arr = np.flipud(img_u8)

        pgm_path = out / "nav2_map.pgm"
        Image.fromarray(pgm_arr, mode="L").save(pgm_path)

        yaml_payload = {
            "image": pgm_path.name,
            "mode": "trinary",
            "resolution": round(float(tf.spacing_m), 4),
            "origin": [0.0, 0.0, 0.0],
            "negate": 0,
            "occupied_thresh": 0.65,
            "free_thresh": 0.25,
        }
        yaml_path = out / "nav2_map.yaml"
        yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

        checks = self.verify(out)
        return ExportResult(
            exporter=self.name,
            out_dir=str(out),
            files={"pgm": str(pgm_path), "yaml": str(yaml_path)},
            metrics={
                "grid_shape": [ny, nx],
                "resolution_m": round(float(tf.spacing_m), 4),
                "free_ratio": round(float(np.mean(img_u8 == 254)), 4),
                "caution_ratio": round(float(np.mean(img_u8 == 205)), 4),
                "occupied_ratio": round(float(np.mean(img_u8 == 0)), 4),
            },
            checks=checks,
        )

    def verify(self, out_dir: Path) -> list[CheckResult]:
        out = Path(out_dir)
        yaml_path = out / "nav2_map.yaml"
        pgm_path = out / "nav2_map.pgm"
        if not yaml_path.is_file() or not pgm_path.is_file():
            return [
                CheckResult(
                    name="nav2_roundtrip",
                    status="failed",
                    message="Missing nav2_map.yaml or nav2_map.pgm",
                )
            ]

        meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        required = {"image", "resolution", "origin", "negate", "occupied_thresh", "free_thresh"}
        missing = sorted(required - set(meta.keys()))
        if missing:
            return [
                CheckResult(
                    name="nav2_roundtrip",
                    status="failed",
                    message=f"nav2_map.yaml missing required keys: {missing}",
                )
            ]

        with Image.open(pgm_path) as im:
            arr = np.asarray(im)
        if arr.ndim != 2 or arr.size == 0:
            return [
                CheckResult(
                    name="nav2_roundtrip",
                    status="failed",
                    message=f"Invalid PGM array shape {arr.shape}",
                )
            ]

        return [
            CheckResult(
                name="nav2_roundtrip",
                status="passed",
                message=(
                    f"Verified Nav2 map {arr.shape[1]}x{arr.shape[0]} "
                    f"@ {meta['resolution']} m/px (origin={meta['origin']})"
                ),
                metrics={"shape": list(arr.shape), "resolution": meta["resolution"]},
            )
        ]
