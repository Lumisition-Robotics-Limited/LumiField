"""OpenUSD / Isaac Sim exporter adapter with automatic in-process pxr or headless Blender bridge."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from ..export.field_ir import export_field_ir
from ..export.usd import export_usd, verify_usd
from ..schema import CheckResult, SceneData
from .base import BaseExporter, ExportResult, register_exporter


def find_blender_bin() -> Path | None:
    """Locate a local Blender executable shipping bundled OpenUSD (pxr)."""
    found = shutil.which("blender")
    if found:
        return Path(found)
    local_bin = Path.home() / ".local" / "bin" / "blender"
    return local_bin if local_bin.is_file() else None


def detect_pxr_runtime() -> tuple[str, str | None]:
    """Detect available OpenUSD runtime: ('inprocess', 'pxr') | ('blender', path) | ('none', None)."""
    if importlib.util.find_spec("pxr") is not None:
        return "inprocess", "pxr"
    blender = find_blender_bin()
    if blender is not None:
        return "blender", str(blender)
    return "none", None


def _run_blender_usd_compile(
    field_ir_dir: Path,
    usdc_path: Path,
    blender_bin: Path,
) -> dict[str, Any]:
    """Compile and audit a dual-layer OpenUSD stage from FieldIR inside headless Blender."""
    src_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="lumifield_usd_bridge_") as td:
        tmp = Path(td)
        driver = tmp / "compile_and_verify_usd.py"
        result_json = tmp / "usd_result.json"

        driver.write_text(
            f"""import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, {str(src_root)!r})

from lumifield.export.field_ir import load_scene_npz, verify_scene
from lumifield.export.usd import export_usd, verify_usd
from lumifield.schema import InstanceLayer, MeshData, RouteData, SceneData, WorldPlan

ir_dir = Path({str(field_ir_dir.resolve())!r})
plan = WorldPlan.load(ir_dir / "world_plan.json")
routes_meta = json.loads((ir_dir / "routes.json").read_text(encoding="utf-8"))
arrays = load_scene_npz(ir_dir / "scene.npz")

routes = [
    RouteData(
        name=r["name"],
        label=r["label"],
        tier=r["tier"],
        s_m=np.asarray(r["s_m"], dtype=np.float32),
        xy_m=np.asarray(r["xy_m"], dtype=np.float32),
        z_m=np.asarray(r["z_m"], dtype=np.float32),
        half_width_m=np.asarray(r["half_width_m"], dtype=np.float32),
        grade_deg=np.asarray(r["grade_deg"], dtype=np.float32),
        cross_slope_deg=np.asarray(r["cross_slope_deg"], dtype=np.float32),
        length_m=float(r["length_m"]),
        in_bounds_length_m=float(r["in_bounds_length_m"]),
    )
    for r in routes_meta["routes"]
]

meshes = {{}}
for mname, minfo in routes_meta["mesh_counts"].items():
    uv_key = f"mesh_{{mname}}_uv"
    meshes[mname] = MeshData(
        name=mname,
        points=arrays[f"mesh_{{mname}}_pts"],
        faces=arrays[f"mesh_{{mname}}_faces"],
        uv=arrays[uv_key] if uv_key in arrays else None,
        collision=bool(minfo["collision"]),
        material_tag=str(minfo["material_tag"]),
    )

instances = {{}}
for iname, iinfo in routes_meta["instance_counts"].items():
    instances[iname] = InstanceLayer(
        name=iname,
        positions=arrays[f"inst_{{iname}}_pos"],
        rotations_xyz=arrays[f"inst_{{iname}}_rot"],
        scales=arrays[f"inst_{{iname}}_scl"],
        proto_ids=arrays[f"inst_{{iname}}_proto"],
        collision=bool(iinfo["collision"]),
        category=str(iinfo["category"]),
    )

extra_grids = {{
    k[5:]: arrays[k]
    for k in arrays
    if k.startswith("grid_")
}}

scene = SceneData(
    scene_id=routes_meta["scene_id"],
    seed=int(routes_meta["seed"]),
    world_plan=plan,
    width_m=float(routes_meta["width_m"]),
    height_m=float(routes_meta["height_m"]),
    spacing_m=float(routes_meta["spacing_m"]),
    base_heights_m=arrays["base_heights_m"],
    heights_m=arrays["heights_m"],
    edge_sdf_m=arrays["edge_sdf_m"],
    wear_field=arrays["wear_field"],
    slope_deg=arrays["slope_deg"],
    routes=routes,
    junctions=routes_meta["junctions"],
    meshes=meshes,
    instances=instances,
    rock_footprints=routes_meta["rock_footprints"],
    extra_grids=extra_grids,
)

usdc_out = Path({str(usdc_path.resolve())!r})
usdc_out.parent.mkdir(parents=True, exist_ok=True)
exported = export_usd(scene, usdc_out)
usd_res = verify_usd(exported)
full_rep = verify_scene(scene, usd_path=exported)

payload = {{
    "status": usd_res.status,
    "message": usd_res.message,
    "metrics": usd_res.metrics,
    "full_report_passed": full_rep.passed,
}}
Path({str(result_json)!r}).write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")
""",
            encoding="utf-8",
        )

        proc = subprocess.run(
            [
                str(blender_bin),
                "--background",
                "--python-exit-code",
                "1",
                "--python",
                str(driver),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if proc.returncode != 0 or not result_json.is_file():
            tail = (proc.stderr or proc.stdout or "")[-600:]
            raise RuntimeError(f"Blender pxr bridge failed (rc={proc.returncode}): {tail}")
        return json.loads(result_json.read_text(encoding="utf-8"))


def _run_blender_usd_verify(usdc_path: Path, blender_bin: Path) -> CheckResult:
    """Audit an existing USD stage using headless Blender's bundled pxr."""
    src_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="lumifield_usd_verify_") as td:
        tmp = Path(td)
        driver = tmp / "verify_usd_only.py"
        result_json = tmp / "verify_result.json"
        driver.write_text(
            f"""import json
from pathlib import Path
import sys
sys.path.insert(0, {str(src_root)!r})
from lumifield.export.usd import verify_usd
res = verify_usd(Path({str(usdc_path.resolve())!r}))
Path({str(result_json)!r}).write_text(
    json.dumps({{"name": res.name, "status": res.status, "message": res.message, "metrics": res.metrics}}, indent=2) + "\\n",
    encoding="utf-8",
)
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [str(blender_bin), "--background", "--python-exit-code", "1", "--python", str(driver)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if proc.returncode != 0 or not result_json.is_file():
            return CheckResult(
                name="usd_stage_audit",
                status="failed",
                message=f"Blender pxr verify failed (rc={proc.returncode})",
            )
        data = json.loads(result_json.read_text(encoding="utf-8"))
        return CheckResult(
            name=str(data["name"]),
            status=data["status"],
            message=str(data["message"]),
            metrics=dict(data.get("metrics", {})),
        )


def _write_isaac_sim_manifest(scene: SceneData, out_dir: Path, usdc_name: str, usd_metrics: dict[str, Any]) -> Path:
    """Write an Isaac Sim / IsaacLab ready scene manifest alongside scene.usdc."""
    spawn_xyz = [4.0, 32.0, 0.5]
    goal_xyz = [90.0, 32.0, 0.5]
    if scene.routes:
        r0 = scene.routes[0]
        if len(r0.xy_m) >= 2:
            spawn_xyz = [
                round(float(r0.xy_m[0, 0]), 3),
                round(float(r0.xy_m[0, 1]), 3),
                round(float(r0.z_m[0]) + 0.45, 3),
            ]
            goal_xyz = [
                round(float(r0.xy_m[-1, 0]), 3),
                round(float(r0.xy_m[-1, 1]), 3),
                round(float(r0.z_m[-1]) + 0.45, 3),
            ]

    manifest = {
        "format": "isaac_sim_openusd_scene",
        "scene_id": scene.scene_id,
        "usd_file": usdc_name,
        "up_axis": "Z",
        "meters_per_unit": 1.0,
        "default_prim": "/World",
        "physics_layer_root": "/World/Physics",
        "visual_layer_root": "/World/Visual",
        "recommended_spawn_xyz_m": spawn_xyz,
        "recommended_goal_xyz_m": goal_xyz,
        "embodiment": {
            "footprint_width_m": scene.world_plan.embodiment.footprint_width_m,
            "footprint_length_m": scene.world_plan.embodiment.footprint_length_m,
            "max_grade_deg": scene.world_plan.embodiment.max_grade_deg,
            "max_cross_slope_deg": scene.world_plan.embodiment.max_cross_slope_deg,
            "step_over_height_m": scene.world_plan.embodiment.step_over_height_m,
        },
        "route_names": [r.name for r in scene.routes],
        "t1_mutation": scene.metadata.get("t1_mutation"),
        "usd_audit_metrics": usd_metrics,
    }
    mpath = out_dir / "isaac_sim_manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return mpath


@register_exporter
class OpenUsdExporter(BaseExporter):
    """Dual-layer Isaac Sim / OpenUSD exporter (/World/Physics/* || /World/Visual/*).

    Automatically uses in-process ``pxr`` when installed, or seamlessly bridges to a
    local headless Blender binary shipping bundled ``pxr``.
    """

    name = "usd"
    status = "stable"
    description = "Self-contained dual-layer Isaac Sim / OpenUSD stage (scene.usdc + isaac_sim_manifest.json)"
    requires: tuple[str, ...] = ("pxr",)

    def available(self) -> bool:
        mode, _ = detect_pxr_runtime()
        return mode != "none"

    def export(
        self,
        scene: SceneData,
        out_dir: Path,
        *,
        filename: str = "scene.usdc",
        field_ir_dir: Path | None = None,
        **opts: Any,
    ) -> ExportResult:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        mode, runtime_ref = detect_pxr_runtime()

        if mode == "none":
            return ExportResult(
                exporter=self.name,
                out_dir=str(out),
                checks=[
                    CheckResult(
                        name="usd_stage_audit",
                        status="skipped",
                        message="Neither pxr (usd-core) nor headless Blender with pxr found in runtime",
                    )
                ],
            )

        usdc_path = out / filename
        if mode == "inprocess":
            export_usd(scene, usdc_path)
            chk = verify_usd(usdc_path)
            if "usd_path" in chk.metrics:
                chk.metrics["usd_path"] = usdc_path.name
            mpath = _write_isaac_sim_manifest(scene, out, usdc_path.name, chk.metrics)
            return ExportResult(
                exporter=self.name,
                out_dir=str(out),
                files={"scene_usdc": str(usdc_path), "isaac_sim_manifest": str(mpath)},
                metrics={"runtime": "inprocess_pxr", "usdc_bytes": usdc_path.stat().st_size, **chk.metrics},
                checks=[chk],
            )

        # Headless Blender pxr bridge
        assert runtime_ref is not None
        blender_bin = Path(runtime_ref)
        if field_ir_dir is not None and (field_ir_dir / "scene.npz").is_file():
            payload = _run_blender_usd_compile(field_ir_dir, usdc_path, blender_bin)
        else:
            with tempfile.TemporaryDirectory(prefix="lumifield_ir_tmp_") as td:
                tmp_ir = Path(td)
                export_field_ir(scene, tmp_ir)
                payload = _run_blender_usd_compile(tmp_ir, usdc_path, blender_bin)

        clean_metrics = dict(payload.get("metrics", {}))
        if "usd_path" in clean_metrics:
            clean_metrics["usd_path"] = usdc_path.name
        chk = CheckResult(
            name="usd_stage_audit",
            status=payload["status"],
            message=str(payload["message"]),
            metrics=clean_metrics,
        )
        mpath = _write_isaac_sim_manifest(scene, out, usdc_path.name, chk.metrics)
        return ExportResult(
            exporter=self.name,
            out_dir=str(out),
            files={"scene_usdc": str(usdc_path), "isaac_sim_manifest": str(mpath)},
            metrics={"runtime": "blender_pxr_bridge", "usdc_bytes": usdc_path.stat().st_size, **chk.metrics},
            checks=[chk],
        )

    def verify(self, out_dir: Path) -> list[CheckResult]:
        usd_path = Path(out_dir) / "scene.usdc"
        mode, runtime_ref = detect_pxr_runtime()
        if mode == "none":
            return [
                CheckResult(
                    name="usd_stage_audit",
                    status="skipped",
                    message="Neither pxr nor Blender available to audit USD stage",
                )
            ]
        if not usd_path.is_file():
            return [
                CheckResult(
                    name="usd_stage_audit",
                    status="failed",
                    message=f"USD file not found: {usd_path}",
                )
            ]
        if mode == "inprocess":
            return [verify_usd(usd_path)]
        assert runtime_ref is not None
        return [_run_blender_usd_verify(usd_path, Path(runtime_ref))]
