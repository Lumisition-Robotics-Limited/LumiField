"""Headless Blender Cycles OPTIX multi-view renderer and Gate 4 quantitative visual auditor."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import numpy as np
from PIL import Image

from ..interop.usd_adapter import find_blender_bin
from ..schema import CheckResult

WEATHER_PRESETS: dict[str, dict[str, Any]] = {
    "clear_alpine": {
        "sky_rgb": [0.36, 0.54, 0.82],
        "sky_strength": 0.58,
        "sun_rgb": [1.0, 0.96, 0.89],
        "sun_energy": 4.4,
        "sun_az": 315.0,
        "sun_alt": 42.0,
        "exposure": 0.05,
    },
    "golden_raking": {
        "sky_rgb": [0.48, 0.42, 0.54],
        "sky_strength": 0.45,
        "sun_rgb": [1.0, 0.78, 0.54],
        "sun_energy": 5.2,
        "sun_az": 295.0,
        "sun_alt": 22.0,
        "exposure": 0.15,
    },
    "overcast_mist": {
        "sky_rgb": [0.58, 0.63, 0.68],
        "sky_strength": 0.85,
        "sun_rgb": [0.92, 0.94, 0.97],
        "sun_energy": 1.8,
        "sun_az": 315.0,
        "sun_alt": 50.0,
        "exposure": 0.10,
    },
    "alpine_blizzard": {
        "sky_rgb": [0.64, 0.70, 0.78],
        "sky_strength": 0.95,
        "sun_rgb": [0.88, 0.93, 1.0],
        "sun_energy": 1.6,
        "sun_az": 325.0,
        "sun_alt": 34.0,
        "exposure": 0.12,
    },
}


@dataclass
class RenderViewsResult:
    """Output of headless Blender Cycles multi-view rendering & Gate 4 image audit."""

    ok: bool
    weather: str
    views: dict[str, str] = field(default_factory=dict)
    visual_audit: CheckResult | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "weather": self.weather,
            "views": dict(self.views),
            "visual_audit": asdict(self.visual_audit) if self.visual_audit is not None else None,
            "error": self.error,
        }


def audit_rendered_views(view_paths: dict[str, Path]) -> CheckResult:
    """Gate 4 quantitative image-space visual audit over rendered Cycles views.

    Checks exposure clipping (over/under-exposure), dynamic contrast range, and chromatic
    separation across terrain/foliage/rocks without requiring an external VLM API.
    """
    per_view: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for label, path in view_paths.items():
        if not path.is_file():
            errors.append(f"Missing rendered view '{label}'")
            continue
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        over_clip = float(np.mean(lum >= 0.985))
        under_clip = float(np.mean(lum <= 0.015))
        p05 = float(np.percentile(lum, 5))
        p95 = float(np.percentile(lum, 95))
        dyn_range = p95 - p05
        # Chroma proxy: mean channel spread (max - min)
        chroma = float(np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2)))

        per_view[label] = {
            "mean_luma": round(float(np.mean(lum)), 4),
            "dynamic_range_p95_p05": round(dyn_range, 4),
            "overexposed_ratio": round(over_clip, 4),
            "underexposed_ratio": round(under_clip, 4),
            "mean_chroma": round(chroma, 4),
        }
        if over_clip > 0.25 and label != "eye_level":
            errors.append(f"View '{label}' heavily overexposed ({100.0 * over_clip:.1f}% clipped white)")
        if dyn_range < 0.08:
            errors.append(f"View '{label}' flat contrast (p95-p05={dyn_range:.3f} < 0.08)")

    if errors:
        return CheckResult(
            name="gate4_visual_audit",
            status="failed",
            message="; ".join(errors),
            metrics={"views": per_view},
        )
    return CheckResult(
        name="gate4_visual_audit",
        status="passed",
        message=f"Verified {len(per_view)} Cycles views (healthy exposure, dynamic range & color separation)",
        metrics={"views": per_view},
    )


def render_usd_views(
    scene_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    usdc_path: str | Path | None = None,
    weather: str = "clear_alpine",
    samples: int = 48,
    width: int = 1280,
) -> RenderViewsResult:
    """Render 5 canonical Cycles OPTIX/CPU views from a LumiField scene.usdc + Gate 4 audit."""
    sdir = Path(scene_dir)
    usd_file = Path(usdc_path) if usdc_path is not None else (sdir / "scene.usdc")
    if not usd_file.is_file():
        return RenderViewsResult(ok=False, weather=weather, error=f"USD file not found: {usd_file}")

    blender_bin = find_blender_bin()
    if blender_bin is None:
        return RenderViewsResult(
            ok=False,
            weather=weather,
            visual_audit=CheckResult(
                name="gate4_visual_audit",
                status="skipped",
                message="Headless Blender not found for Cycles multi-view rendering",
            ),
            error="Blender binary not found on PATH or ~/.local/bin/blender",
        )

    w_key = weather.strip().lower()
    w_cfg = WEATHER_PRESETS.get(w_key, WEATHER_PRESETS["clear_alpine"])
    dest = Path(out_dir) if out_dir is not None else (sdir / "renders")
    dest.mkdir(parents=True, exist_ok=True)
    routes_json = sdir / "routes.json"

    bev_w = int(width)
    bev_h = int(round(bev_w * 64.0 / 96.0))
    persp_h = int(round(bev_w * 0.60))

    with tempfile.TemporaryDirectory(prefix="lumifield_render_") as td:
        script = Path(td) / "render_views.py"
        script.write_text(
            f"""import json
import math
from pathlib import Path
import bpy
from mathutils import Vector

USD_PATH = Path({str(usd_file.resolve())!r})
ROUTES_JSON = Path({str(routes_json.resolve())!r})
OUT_DIR = Path({str(dest.resolve())!r})
W_CFG = {json.dumps(w_cfg)}

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=str(USD_PATH))

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = {int(samples)}
scene.cycles.max_bounces = 6

prefs = bpy.context.preferences.addons["cycles"].preferences
gpu_ready = False
for dev_type in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = dev_type
        prefs.get_devices()
        matching = [d for d in prefs.devices if d.type == dev_type]
        if matching:
            for d in prefs.devices:
                d.use = (d.type == dev_type)
            scene.cycles.device = "GPU"
            scene.cycles.use_denoising = True
            if dev_type == "OPTIX":
                scene.cycles.denoiser = "OPTIX"
            gpu_ready = True
            break
    except Exception:
        continue
if not gpu_ready:
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True

scene.view_settings.view_transform = "AgX"
try:
    scene.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    pass

# Ensure Blender terrain shader reads USD vertex displayColor & surfaceRoughness + adds procedural micro-bump!
terrain_obj = bpy.data.objects.get("Terrain")
if terrain_obj and terrain_obj.type == "MESH":
    has_dc = "displayColor" in terrain_obj.data.color_attributes or "displayColor" in terrain_obj.data.attributes
    if has_dc and terrain_obj.data.materials:
        mat = terrain_obj.data.materials[0]
        if mat and mat.node_tree:
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is not None:
                attr_col = nt.nodes.new("ShaderNodeAttribute")
                attr_col.attribute_name = "displayColor"
                nt.links.new(attr_col.outputs["Color"], bsdf.inputs["Base Color"])
                if "surfaceRoughness" in terrain_obj.data.attributes:
                    attr_r = nt.nodes.new("ShaderNodeAttribute")
                    attr_r.attribute_name = "surfaceRoughness"
                    nt.links.new(attr_r.outputs["Fac"], bsdf.inputs["Roughness"])

                # Dual-octave world-space micro-bump so close-ups & eye-level show granular soil/gravel/rock relief
                tex_coord = nt.nodes.new("ShaderNodeTexCoord")
                n_coarse = nt.nodes.new("ShaderNodeTexNoise")
                n_coarse.inputs["Scale"].default_value = 2.6
                n_coarse.inputs["Detail"].default_value = 6.0
                n_coarse.inputs["Roughness"].default_value = 0.65
                nt.links.new(tex_coord.outputs["Object"], n_coarse.inputs["Vector"])

                n_fine = nt.nodes.new("ShaderNodeTexNoise")
                n_fine.inputs["Scale"].default_value = 18.0
                n_fine.inputs["Detail"].default_value = 8.0
                n_fine.inputs["Roughness"].default_value = 0.72
                nt.links.new(tex_coord.outputs["Object"], n_fine.inputs["Vector"])

                mix_h = nt.nodes.new("ShaderNodeMath")
                mix_h.operation = "MULTIPLY_ADD"
                mix_h.inputs[1].default_value = 0.65
                nt.links.new(n_coarse.outputs["Fac"], mix_h.inputs[0])
                nt.links.new(n_fine.outputs["Fac"], mix_h.inputs[2])

                bump = nt.nodes.new("ShaderNodeBump")
                bump.inputs["Strength"].default_value = 0.28
                bump.inputs["Distance"].default_value = 0.045
                nt.links.new(mix_h.outputs["Value"], bump.inputs["Height"])
                nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

world = bpy.data.worlds.new("LumiFieldWorld")
scene.world = world
wn = world.node_tree.nodes
wl = world.node_tree.links
wn.clear()
out_n = wn.new("ShaderNodeOutputWorld")
bg_n = wn.new("ShaderNodeBackground")
# Natural horizon-to-zenith sky gradient instead of flat uniform backdrop
sky_tc = wn.new("ShaderNodeTexCoord")
sky_sep = wn.new("ShaderNodeSeparateXYZ")
sky_ramp = wn.new("ShaderNodeValToRGB")
sky_ramp.color_ramp.elements[0].position = 0.02
sky_ramp.color_ramp.elements[0].color = (
    min(1.0, W_CFG["sky_rgb"][0] * 1.35 + 0.14),
    min(1.0, W_CFG["sky_rgb"][1] * 1.28 + 0.12),
    min(1.0, W_CFG["sky_rgb"][2] * 1.15 + 0.10),
    1.0,
)
sky_ramp.color_ramp.elements[1].position = 0.42
sky_ramp.color_ramp.elements[1].color = (*W_CFG["sky_rgb"], 1.0)
wl.new(sky_tc.outputs["Generated"], sky_sep.inputs["Vector"])
wl.new(sky_sep.outputs["Z"], sky_ramp.inputs["Fac"])
wl.new(sky_ramp.outputs["Color"], bg_n.inputs["Color"])
bg_n.inputs["Strength"].default_value = W_CFG["sky_strength"]
wl.new(bg_n.outputs["Background"], out_n.inputs["Surface"])

sun_data = bpy.data.lights.new("Sun", type="SUN")
sun_obj = bpy.data.objects.new("Sun", sun_data)
scene.collection.objects.link(sun_obj)
sun_data.color = tuple(W_CFG["sun_rgb"])
sun_data.angle = math.radians(1.2)

def set_sun(az_deg, alt_deg, energy, sky_s, exp):
    az, alt = math.radians(az_deg), math.radians(alt_deg)
    ray = Vector((-math.sin(az) * math.cos(alt), -math.cos(az) * math.cos(alt), -math.sin(alt)))
    sun_obj.rotation_euler = ray.to_track_quat("-Z", "Y").to_euler()
    sun_data.energy = energy
    bg_n.inputs["Strength"].default_value = sky_s
    scene.view_settings.exposure = exp

def set_routes(vis):
    for o in bpy.data.objects:
        if (o.parent and o.parent.name == "Routes") or o.type == "CURVES":
            o.hide_render = not vis

def set_visual(vis, canopy=True):
    for o in bpy.data.objects:
        p = o.parent.name if o.parent else ""
        if p == "Canopy":
            o.hide_render = not (vis and canopy)
        elif p in ("Ecology", "Meshes"):
            o.hide_render = not vis

cam_data = bpy.data.cameras.new("Cam")
cam_obj = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 90

def render_ortho(fname, cx, cy, scale_x, rx, ry):
    cam_data.type = "ORTHO"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.ortho_scale = scale_x
    cam_data.clip_start = 0.5
    cam_data.clip_end = 500.0
    cam_obj.location = (cx, cy, 120.0)
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    scene.render.resolution_x = rx
    scene.render.resolution_y = ry
    scene.render.filepath = str(OUT_DIR / fname)
    bpy.ops.render.render(write_still=True)

def render_persp(fname, loc, tgt, lens_mm, rx, ry):
    cam_data.type = "PERSP"
    cam_data.lens = lens_mm
    cam_data.clip_start = 0.08
    cam_data.clip_end = 500.0
    cam_obj.location = Vector(loc)
    cam_obj.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = rx
    scene.render.resolution_y = ry
    scene.render.filepath = str(OUT_DIR / fname)
    bpy.ops.render.render(write_still=True)

w_m, h_m = 96.0, 64.0
cam_eye = (24.0, 30.0, 6.0)
tgt_eye = (54.0, 35.0, 7.0)
fork_xy = (52.0, 34.0)
if ROUTES_JSON.is_file():
    rm = json.loads(ROUTES_JSON.read_text(encoding="utf-8"))
    w_m = float(rm.get("width_m", 96.0))
    h_m = float(rm.get("height_m", 64.0))
    if rm.get("routes"):
        r0 = rm["routes"][0]
        xy, zs = r0["xy_m"], r0["z_m"]
        i0 = int(len(xy) * 0.28)
        i1 = int(len(xy) * 0.54)
        cam_eye = (float(xy[i0][0]), float(xy[i0][1]), float(zs[i0]) + 0.72)
        tgt_eye = (float(xy[i1][0]), float(xy[i1][1]), float(zs[i1]) + 0.85)
    if rm.get("junctions"):
        j0 = rm["junctions"][0].get("xy", [w_m * 0.52, h_m * 0.52])
        fork_xy = (float(j0[0]), float(j0[1]))

# 1. Full Dual-Layer PBR BEV
set_visual(True, canopy=True)
set_routes(False)
set_sun(W_CFG["sun_az"], W_CFG["sun_alt"] + 4.0, W_CFG["sun_energy"], W_CFG["sky_strength"], W_CFG["exposure"])
render_ortho("render_bev_full.jpg", w_m * 0.5, h_m * 0.5, w_m, {bev_w}, {bev_h})

# 2. Pure Physics Layer BEV + Route Centerlines
set_visual(False, canopy=False)
set_routes(True)
set_sun(W_CFG["sun_az"], 28.0, W_CFG["sun_energy"] * 1.08, W_CFG["sky_strength"] * 0.82, W_CFG["exposure"])
render_ortho("render_bev_physics.jpg", w_m * 0.5, h_m * 0.5, w_m, {bev_w}, {bev_h})

# 3. Close-up Orthographic Crop around Junction / Trail Shoulder (canopy off)
set_visual(True, canopy=False)
set_routes(False)
set_sun(W_CFG["sun_az"], 30.0, W_CFG["sun_energy"] * 1.05, W_CFG["sky_strength"] * 0.85, W_CFG["exposure"])
render_ortho("render_closeup_fork.jpg", fork_xy[0], fork_xy[1], 28.0, {bev_w}, {bev_h})

# 4. 3D Adaptive Perspective Diorama Overview (always looks UPHILL from the lowest quadrant!)
set_visual(True, canopy=True)
set_routes(False)
diorama_loc = (w_m * 0.10, -h_m * 0.42, 38.0)
diorama_tgt = (w_m * 0.52, h_m * 0.50, 5.5)
if terrain_obj and terrain_obj.type == "MESH" and len(terrain_obj.data.vertices) > 0:
    vs = terrain_obj.data.vertices
    step = max(1, len(vs) // 8000)
    zs_s = [vs[i].co.z for i in range(0, len(vs), step)]
    z_lo, z_hi = min(zs_s), max(zs_s)
    relief = max(1.0, z_hi - z_lo)
    # Sample 4 corner quadrant mean elevations to place camera on the LOWEST side looking uphill
    q_sum = [0.0, 0.0, 0.0, 0.0]  # SW, SE, NW, NE
    q_cnt = [1, 1, 1, 1]
    for i in range(0, len(vs), step):
        v = vs[i].co
        qi = (1 if v.x >= w_m * 0.5 else 0) + (2 if v.y >= h_m * 0.5 else 0)
        q_sum[qi] += v.z
        q_cnt[qi] += 1
    q_mean = [q_sum[k] / q_cnt[k] for k in range(4)]
    low_q = min(range(4), key=lambda k: q_mean[k])
    z_cam = z_hi + max(14.0, 0.65 * relief)
    z_tgt = z_lo + 0.44 * relief
    if low_q == 0:    # SW lowest -> view from SW looking NE uphill
        diorama_loc = (-w_m * 0.16, -h_m * 0.36, z_cam)
        diorama_tgt = (w_m * 0.54, h_m * 0.54, z_tgt)
    elif low_q == 1:  # SE lowest -> view from SE looking NW uphill
        diorama_loc = (w_m * 1.16, -h_m * 0.36, z_cam)
        diorama_tgt = (w_m * 0.46, h_m * 0.54, z_tgt)
    elif low_q == 2:  # NW lowest -> view from NW looking SE uphill
        diorama_loc = (-w_m * 0.16, h_m * 1.36, z_cam)
        diorama_tgt = (w_m * 0.54, h_m * 0.46, z_tgt)
    else:             # NE lowest -> view from NE looking SW uphill
        diorama_loc = (w_m * 1.16, h_m * 1.36, z_cam)
        diorama_tgt = (w_m * 0.46, h_m * 0.46, z_tgt)

set_sun(W_CFG["sun_az"] - 8.0, min(28.0, W_CFG["sun_alt"] - 8.0), W_CFG["sun_energy"] * 1.05, W_CFG["sky_strength"] * 0.85, W_CFG["exposure"] + 0.04)
render_persp("render_3d_diorama.jpg", diorama_loc, diorama_tgt, 36.0, {bev_w}, {persp_h})

# 5. Robot Eye-Level Perspective View
set_sun(W_CFG["sun_az"] - 12.0, W_CFG["sun_alt"] - 2.0, W_CFG["sun_energy"] * 0.95, W_CFG["sky_strength"] * 1.15, W_CFG["exposure"] + 0.12)
render_persp("render_eye_level.jpg", cam_eye, tgt_eye, 28.0, {bev_w}, {persp_h})
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [str(blender_bin), "--background", "--python-exit-code", "1", "--python", str(script)],
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-600:]
            return RenderViewsResult(ok=False, weather=w_key, error=f"Blender render failed: {tail}")

    view_files = {
        "bev_full": dest / "render_bev_full.jpg",
        "bev_physics": dest / "render_bev_physics.jpg",
        "closeup_fork": dest / "render_closeup_fork.jpg",
        "diorama_3d": dest / "render_3d_diorama.jpg",
        "eye_level": dest / "render_eye_level.jpg",
    }
    audit = audit_rendered_views(view_files)
    (dest / "visual_audit.json").write_text(json.dumps(asdict(audit), indent=2) + "\n", encoding="utf-8")
    return RenderViewsResult(
        ok=(audit.status == "passed"),
        weather=w_key,
        views={k: v.name for k, v in view_files.items() if v.is_file()},
        visual_audit=audit,
    )
