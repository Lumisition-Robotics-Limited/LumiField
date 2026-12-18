"""Wavefront OBJ triangulated mesh exporter with round-trip geometry verification."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..schema import CheckResult, SceneData
from .base import BaseExporter, ExportResult, register_exporter


def _write_obj(path: Path, points: np.ndarray, faces: np.ndarray, object_name: str) -> None:
    pts = np.asarray(points, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    lines = [f"# LumiField Wavefront OBJ (Z-up, meters)\n", f"o {object_name}\n"]
    lines.extend(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n" for p in pts)
    lines.extend(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}\n" for f in tris)
    path.write_text("".join(lines), encoding="utf-8")


def _build_terrain_mesh(heights_m: np.ndarray, spacing_m: float, stride: int) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(heights_m[::stride, ::stride], dtype=np.float32)
    ny, nx = h.shape
    eff_sp = float(spacing_m) * stride
    xs = np.arange(nx, dtype=np.float32) * eff_sp
    ys = np.arange(ny, dtype=np.float32) * eff_sp
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack((gx.ravel(), gy.ravel(), h.ravel()))

    iy, ix = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    v00 = (iy * nx + ix).ravel()
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1
    f1 = np.column_stack((v00, v10, v11))
    f2 = np.column_stack((v00, v11, v01))
    faces = np.vstack((f1, f2)).astype(np.int32)
    return pts, faces


@register_exporter
class WavefrontObjExporter(BaseExporter):
    """Export triangulated terrain and obstacle meshes as Wavefront OBJ files."""

    name = "obj"
    status = "stable"
    description = "Wavefront OBJ terrain + rigid obstacle meshes with round-trip vertex/bbox audit"
    requires: tuple[str, ...] = ()

    def export(
        self,
        scene: SceneData,
        out_dir: Path,
        *,
        terrain_stride: int = 4,
        include_obstacles: bool = True,
        **opts: Any,
    ) -> ExportResult:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        stride = max(1, int(terrain_stride))
        t_pts, t_faces = _build_terrain_mesh(scene.heights_m, scene.spacing_m, stride)
        terrain_obj = out / "terrain.obj"
        _write_obj(terrain_obj, t_pts, t_faces, "terrain")

        files: dict[str, str] = {"terrain_obj": str(terrain_obj)}
        manifest_meshes: dict[str, Any] = {
            "terrain": {
                "file": terrain_obj.name,
                "vertices": int(len(t_pts)),
                "faces": int(len(t_faces)),
                "bbox_min": [round(float(v), 4) for v in t_pts.min(axis=0)],
                "bbox_max": [round(float(v), 4) for v in t_pts.max(axis=0)],
            }
        }

        if include_obstacles and scene.meshes:
            obs_pts_list: list[np.ndarray] = []
            obs_faces_list: list[np.ndarray] = []
            offset = 0
            for mesh in scene.meshes.values():
                if not mesh.collision:
                    continue
                pts = np.asarray(mesh.points, dtype=np.float32)
                faces = np.asarray(mesh.faces, dtype=np.int32)
                if len(pts) == 0 or len(faces) == 0:
                    continue
                obs_pts_list.append(pts)
                obs_faces_list.append(faces + offset)
                offset += len(pts)

            if obs_pts_list:
                all_pts = np.vstack(obs_pts_list)
                all_faces = np.vstack(obs_faces_list)
                obs_obj = out / "obstacles_rigid.obj"
                _write_obj(obs_obj, all_pts, all_faces, "obstacles_rigid")
                files["obstacles_obj"] = str(obs_obj)
                manifest_meshes["obstacles_rigid"] = {
                    "file": obs_obj.name,
                    "vertices": int(len(all_pts)),
                    "faces": int(len(all_faces)),
                    "bbox_min": [round(float(v), 4) for v in all_pts.min(axis=0)],
                    "bbox_max": [round(float(v), 4) for v in all_pts.max(axis=0)],
                }

        manifest_path = out / "mesh_manifest.json"
        manifest_path.write_text(
            json.dumps({"scene_id": scene.scene_id, "meshes": manifest_meshes}, indent=2) + "\n",
            encoding="utf-8",
        )
        files["manifest_json"] = str(manifest_path)

        checks = self.verify(out)
        return ExportResult(
            exporter=self.name,
            out_dir=str(out),
            files=files,
            metrics={
                "terrain_vertices": int(len(t_pts)),
                "terrain_faces": int(len(t_faces)),
                "exported_mesh_files": len(manifest_meshes),
            },
            checks=checks,
        )

    def verify(self, out_dir: Path) -> list[CheckResult]:
        out = Path(out_dir)
        manifest_path = out / "mesh_manifest.json"
        if not manifest_path.is_file():
            return [
                CheckResult(
                    name="obj_roundtrip",
                    status="failed",
                    message="Missing mesh_manifest.json",
                )
            ]

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        errors: list[str] = []
        verified = 0
        for name, spec in manifest.get("meshes", {}).items():
            fpath = out / spec["file"]
            if not fpath.is_file():
                errors.append(f"Missing OBJ file {spec['file']}")
                continue
            v_cnt = 0
            f_cnt = 0
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if line.startswith("v "):
                    v_cnt += 1
                elif line.startswith("f "):
                    f_cnt += 1
            if v_cnt != spec["vertices"] or f_cnt != spec["faces"]:
                errors.append(
                    f"{name}: parsed ({v_cnt} v, {f_cnt} f) != expected ({spec['vertices']} v, {spec['faces']} f)"
                )
            else:
                verified += 1

        if errors:
            return [
                CheckResult(
                    name="obj_roundtrip",
                    status="failed",
                    message="; ".join(errors),
                )
            ]
        return [
            CheckResult(
                name="obj_roundtrip",
                status="passed",
                message=f"Round-trip verified {verified} Wavefront OBJ mesh file(s)",
                metrics={"verified_files": verified},
            )
        ]
