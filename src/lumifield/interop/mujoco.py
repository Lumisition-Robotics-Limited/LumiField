"""MuJoCo MJCF + 16-bit hfield + rigid collider geoms exporter."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from ..schema import CheckResult, SceneData
from ..traversability import compute_cost_field_for_scene
from .base import BaseExporter, ExportResult, register_exporter


@register_exporter
class MuJoCoExporter(BaseExporter):
    """Export metric Z-up MuJoCo MJCF stage with 16-bit terrain hfield & rigid obstacles."""

    name = "mujoco"
    status = "experimental"
    description = "MuJoCo MJCF XML (scene.xml) + 16-bit PNG hfield + rigid obstacle geoms"
    requires: tuple[str, ...] = ()

    def export(
        self,
        scene: SceneData,
        out_dir: Path,
        *,
        hfield_stride: int = 2,
        max_obstacle_geoms: int = 250,
        **opts: Any,
    ) -> ExportResult:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        stride = max(1, int(hfield_stride))
        h = np.asarray(scene.heights_m[::stride, ::stride], dtype=np.float64)
        z_min = float(np.min(h))
        z_max = float(np.max(h))
        z_span = max(z_max - z_min, 1e-3)

        norm = np.clip((h - z_min) / z_span, 0.0, 1.0)
        # MuJoCo PNG hfield row 0 is +Y (north), so flip vertically from FieldIR south-origin.
        h16 = np.ascontiguousarray(np.flipud(np.round(norm * 65535.0).astype(np.uint16)))
        hfield_path = out / "terrain_hfield.png"
        Image.fromarray(h16).save(hfield_path)

        tf = compute_cost_field_for_scene(scene, plan_spacing_m=1.0)
        mean_mu = float(tf.stats.get("friction_mu_mean", 0.65))

        half_x = 0.5 * float(scene.width_m)
        half_y = 0.5 * float(scene.height_m)
        base_thick = 0.50

        step_over = float(scene.world_plan.embodiment.step_over_height_m)
        rock_lines: list[str] = []
        rigid_count = 0
        for idx, fp in enumerate(scene.rock_footprints):
            if rigid_count >= max_obstacle_geoms:
                break
            if fp.get("collision") is False:
                continue
            h_obs = float(fp.get("height_m", fp.get("height", 0.0)))
            if h_obs <= step_over:
                continue
            cx = float(fp.get("cx", fp.get("center_xy", [0.0, 0.0])[0]))
            cy = float(fp.get("cy", fp.get("center_xy", [0.0, 0.0])[1]))
            rad = max(0.06, float(fp.get("radius_m", fp.get("radius", 0.25))))
            ix = int(np.clip(round(cx / scene.spacing_m), 0, scene.heights_m.shape[1] - 1))
            iy = int(np.clip(round(cy / scene.spacing_m), 0, scene.heights_m.shape[0] - 1))
            gz = float(scene.heights_m[iy, ix]) + 0.35 * h_obs
            rock_lines.append(
                f'    <geom name="rock_{idx}" type="ellipsoid" '
                f'pos="{cx:.3f} {cy:.3f} {gz:.3f}" '
                f'size="{rad:.3f} {rad * 0.85:.3f} {max(0.05, 0.55 * h_obs):.3f}" '
                f'friction="{mean_mu:.2f} 0.02 0.005" rgba="0.48 0.44 0.38 1"/>'
            )
            rigid_count += 1

        xml_lines = [
            f'<mujoco model="{scene.scene_id}">',
            '  <compiler angle="radian" coordinate="local"/>',
            '  <option gravity="0 0 -9.81" timestep="0.005"/>',
            "  <asset>",
            f'    <hfield name="terrain_hf" file="{hfield_path.name}" '
            f'size="{half_x:.3f} {half_y:.3f} {z_span:.4f} {base_thick:.3f}"/>',
            "  </asset>",
            "  <worldbody>",
            '    <light pos="48 32 55" dir="0 0 -1" directional="true"/>',
            f'    <geom name="terrain" type="hfield" hfield="terrain_hf" '
            f'pos="{half_x:.3f} {half_y:.3f} {z_min:.4f}" '
            f'friction="{mean_mu:.2f} 0.02 0.005" rgba="0.52 0.46 0.36 1"/>',
            *rock_lines,
            "  </worldbody>",
            "</mujoco>",
            "",
        ]
        xml_path = out / "scene.xml"
        xml_path.write_text("\n".join(xml_lines), encoding="utf-8")

        checks = self.verify(out)
        return ExportResult(
            exporter=self.name,
            out_dir=str(out),
            files={"mjcf_xml": str(xml_path), "hfield_png": str(hfield_path)},
            metrics={
                "hfield_shape": list(h16.shape),
                "z_min_m": round(z_min, 4),
                "z_span_m": round(z_span, 4),
                "rigid_rock_geoms": rigid_count,
                "mean_friction_mu": round(mean_mu, 3),
            },
            checks=checks,
        )

    def verify(self, out_dir: Path) -> list[CheckResult]:
        out = Path(out_dir)
        xml_path = out / "scene.xml"
        hfield_path = out / "terrain_hfield.png"
        checks: list[CheckResult] = []

        if not xml_path.is_file() or not hfield_path.is_file():
            return [
                CheckResult(
                    name="mujoco_xml_roundtrip",
                    status="failed",
                    message="Missing scene.xml or terrain_hfield.png",
                )
            ]

        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            if root.tag != "mujoco":
                raise ValueError(f"Expected root <mujoco>, got <{root.tag}>")
            hfield_el = root.find("./asset/hfield")
            if hfield_el is None:
                raise ValueError("Missing <asset><hfield>")
            geoms = root.findall("./worldbody/geom")
            with Image.open(hfield_path) as im:
                arr = np.asarray(im)
            checks.append(
                CheckResult(
                    name="mujoco_xml_roundtrip",
                    status="passed",
                    message=(
                        f"Parsed MJCF XML with {len(geoms)} geoms and "
                        f"{arr.shape[1]}x{arr.shape[0]} 16-bit hfield"
                    ),
                    metrics={"geom_count": len(geoms), "hfield_shape": list(arr.shape)},
                )
            )
        except Exception as exc:
            checks.append(
                CheckResult(
                    name="mujoco_xml_roundtrip",
                    status="failed",
                    message=f"MJCF XML verification failed: {exc}",
                )
            )
            return checks

        if importlib.util.find_spec("mujoco") is not None:
            try:
                import mujoco  # type: ignore[import-untyped]

                model = mujoco.MjModel.from_xml_path(str(xml_path))
                checks.append(
                    CheckResult(
                        name="mujoco_runtime_load",
                        status="passed",
                        message=f"Loaded MjModel successfully (ngeom={model.ngeom})",
                        metrics={"ngeom": int(model.ngeom)},
                    )
                )
            except Exception as exc:
                checks.append(
                    CheckResult(
                        name="mujoco_runtime_load",
                        status="failed",
                        message=f"mujoco.MjModel.from_xml_path failed: {exc}",
                    )
                )
        else:
            checks.append(
                CheckResult(
                    name="mujoco_runtime_load",
                    status="skipped",
                    message="mujoco package not installed; XML and 16-bit hfield verified statically",
                )
            )

        return checks
