"""Persistent headless NVIDIA Isaac Sim 5.1 daemon for live OpenUSD + RGBD/Semantic camera IPC.

Launched as a long-lived background subprocess by ``SimSession`` using the host's
Isaac Sim Python interpreter (configured via ``LUMIFIELD_ISAAC_PYTHON`` or ``ISAAC_PYTHON``).
Communicates exclusively over a localhost TCP JSON-lines socket so Isaac Sim's native
stdout/stderr logs never interfere with MCP stdio JSON-RPC framing.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import socket
import sys
import time
from typing import Any

# Fixed deterministic RGB palette per semantic class for human & VLM visual clarity
SEMANTIC_PALETTE: dict[str, tuple[int, int, int]] = {
    "BACKGROUND": (24, 30, 42),
    "UNLABELLED": (90, 90, 96),
    "terrain": (168, 146, 114),
    "bedrock_strata": (72, 68, 64),
    "rock": (140, 148, 162),
    "bedrock": (108, 100, 92),
    "water": (42, 157, 244),
    "boardwalk": (214, 142, 58),
    "tree": (46, 152, 74),
    "shrub": (132, 204, 72),
    "signpost": (246, 198, 44),
    "cairn": (196, 186, 168),
    "supply_box": (235, 58, 52),
    "stone_pad": (176, 178, 184),
    "fallen_log": (146, 86, 44),
    "root": (122, 78, 42),
    "snow_cap": (232, 240, 250),
}


def _classify_prim_path(path_str: str) -> str | None:
    p = path_str
    pl = p.lower()
    if p == "/World/Physics/Terrain":
        return "terrain"
    if "terrain_skirt" in pl:
        return "bedrock_strata"
    if "water_puddles" in pl or "/water" in pl:
        return "water"
    if "timber_boardwalk" in pl or "boardwalk" in pl:
        return "boardwalk"
    if "signpost" in pl:
        return "signpost"
    if "cairn" in pl:
        return "cairn"
    if "supply_box" in pl:
        return "supply_box"
    if "stone_pad" in pl:
        return "stone_pad"
    if "bedrock" in pl:
        return "bedrock"
    if "fallen_log" in pl or "log" in pl:
        return "fallen_log"
    if "root" in pl or "twig" in pl:
        return "root"
    if "snow" in pl:
        return "snow_cap"
    if "rock" in pl or "boulder" in pl or "pebble" in pl:
        return "rock"
    if "/canopy" in pl or "/trees" in pl or "/snags" in pl or "tree" in pl:
        return "tree"
    if "shrub" in pl or "tussock" in pl or "bush" in pl:
        return "shrub"
    return None


def _colorize_depth(depth_m: Any, max_range_m: float | None = None) -> Any:
    """Convert float32 metric depth (m) to a high-contrast RGB uint8 Turbo-like image with range bar."""
    import numpy as np
    from PIL import Image, ImageDraw

    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0.05) & (d < 450.0)
    h, w = d.shape
    rgb = np.full((h, w, 3), (16, 20, 30), dtype=np.uint8)
    d_lo, d_hi = 0.5, 50.0
    if np.any(valid):
        v_vals = d[valid]
        d_lo = float(np.percentile(v_vals, 2))
        d_hi = float(max_range_m) if max_range_m is not None else float(np.percentile(v_vals, 98))
        d_hi = max(d_lo + 1.5, d_hi)
        # Near = bright warm yellow/red, Mid = green/cyan, Far = deep indigo
        d_clip = np.clip(d, d_lo, d_hi)
        t = 1.0 - (d_clip - d_lo) / max(d_hi - d_lo, 1e-4)
        t = np.clip(t, 0.0, 1.0)
        r = np.clip(1.5 - np.abs(4.0 * t - 3.1), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * t - 0.9), 0.0, 1.0)
        rgb[valid, 0] = (r[valid] * 255.0).astype(np.uint8)
        rgb[valid, 1] = (g[valid] * 255.0).astype(np.uint8)
        rgb[valid, 2] = (b[valid] * 255.0).astype(np.uint8)

    bar_h = 26
    canvas = Image.new("RGB", (w, h + bar_h), (16, 20, 28))
    canvas.paste(Image.fromarray(rgb, mode="RGB"), (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, h + 6), f"Depth (m)  near={d_lo:.1f}m", fill=(255, 196, 86))
    for i in range(140):
        ti = 1.0 - i / 139.0
        rc = int(np.clip(1.5 - abs(4.0 * ti - 3.1), 0.0, 1.0) * 255)
        gc = int(np.clip(1.5 - abs(4.0 * ti - 2.0), 0.0, 1.0) * 255)
        bc = int(np.clip(1.5 - abs(4.0 * ti - 0.9), 0.0, 1.0) * 255)
        draw.line([(165 + i, h + 7), (165 + i, h + 18)], fill=(rc, gc, bc))
    draw.text((314, h + 6), f"far={d_hi:.1f}m", fill=(130, 190, 255))
    return canvas


def _colorize_semantic(seg_ids: Any, id_to_label: dict[int, str]) -> Any:
    """Render deterministic colorized semantic segmentation mask with a bottom class legend."""
    import numpy as np
    from PIL import Image, ImageDraw

    arr = np.asarray(seg_ids, dtype=np.int32)
    h, w = arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    present_labels: list[tuple[str, tuple[int, int, int], float]] = []
    total = float(arr.size) if arr.size > 0 else 1.0

    for cid, label in sorted(id_to_label.items()):
        mask = arr == cid
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        col = SEMANTIC_PALETTE.get(label, ((cid * 67) % 200 + 40, (cid * 131) % 200 + 40, (cid * 197) % 200 + 40))
        rgb[mask] = col
        present_labels.append((label, col, 100.0 * cnt / total))

    # Append compact legend strip at the bottom so humans & VLMs read classes directly
    bar_h = 28
    canvas = Image.new("RGB", (w, h + bar_h), (16, 20, 28))
    canvas.paste(Image.fromarray(rgb, mode="RGB"), (0, 0))
    draw = ImageDraw.Draw(canvas)
    x = 8
    present_labels.sort(key=lambda item: -item[2])
    for label, col, pct in present_labels[:8]:
        if x > w - 110:
            break
        draw.rectangle([x, h + 7, x + 12, h + 19], fill=col, outline=(220, 226, 234))
        txt = f"{label}:{pct:.0f}%"
        draw.text((x + 16, h + 7), txt, fill=(230, 236, 244))
        x += max(74, len(txt) * 6 + 24)
    return canvas


def run_daemon(ready_file: Path, width: int = 800, height: int = 480) -> None:
    """Boot headless Isaac Sim 5.1 once and serve TCP JSON-line scene/camera commands."""
    t_boot = time.perf_counter()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "width": int(width),
            "height": int(height),
            "renderer": "RaytracedLighting",
            "anti_aliasing": 1,
            "multi_gpu": False,
        }
    )

    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import Gf, UsdGeom, UsdLux

    add_labels_fn = None
    add_update_fn = None
    try:
        from isaacsim.core.utils.semantics import add_labels as _al
        add_labels_fn = _al
    except Exception:
        pass
    try:
        from isaacsim.core.utils.semantics import add_update_semantics as _au
        add_update_fn = _au
    except Exception:
        try:
            from omni.isaac.core.utils.semantics import add_update_semantics as _au2
            add_update_fn = _au2
        except Exception:
            pass

    boot_s = round(time.perf_counter() - t_boot, 2)
    ctx = omni.usd.get_context()

    state: dict[str, Any] = {
        "usdc_path": None,
        "width": int(width),
        "height": int(height),
        "eye": [32.0, -18.0, 26.0],
        "target": [32.0, 32.0, 2.0],
        "fov_deg": 60.0,
        "sun_az": 315.0,
        "sun_alt": 36.0,
        "sun_intensity": 3400.0,
        "sky_intensity": 620.0,
        "sun_rgb": [1.0, 0.96, 0.89],
        "sky_rgb": [0.60, 0.74, 0.95],
        "rp": None,
        "rgb_ann": None,
        "depth_ann": None,
        "seg_ann": None,
        "tagged_prims": 0,
    }

    def _ensure_lights(stage: Any) -> None:
        sun = UsdLux.DistantLight.Define(stage, "/World/SimLights/Sun")
        sun.CreateIntensityAttr(float(state["sun_intensity"]))
        sun.CreateAngleAttr(1.2)
        sun.CreateColorAttr(Gf.Vec3f(*[float(c) for c in state["sun_rgb"]]))
        alt = float(state["sun_alt"])
        az = float(state["sun_az"])
        UsdGeom.XformCommonAPI(sun).SetRotate((90.0 - alt, 0.0, az - 180.0))

        dome = UsdLux.DomeLight.Define(stage, "/World/SimLights/Sky")
        dome.CreateIntensityAttr(float(state["sky_intensity"]))
        dome.CreateColorAttr(Gf.Vec3f(*[float(c) for c in state["sky_rgb"]]))

    def _tag_semantics(stage: Any) -> int:
        count = 0
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Imageable):
                continue
            label = _classify_prim_path(str(prim.GetPath()))
            if label:
                if add_labels_fn is not None:
                    add_labels_fn(prim, labels=[label], instance_name="class")
                elif add_update_fn is not None:
                    add_update_fn(prim, semantic_label=label, type_label="class")
                count += 1
        return count

    def _apply_camera(stage: Any) -> None:
        cam = UsdGeom.Camera.Define(stage, "/World/ObserverCamera")
        # Convert horizontal FOV (deg) to focal length for 36mm full-frame horizontal aperture
        horiz_ap = 36.0
        fov_rad = math.radians(max(15.0, min(130.0, float(state["fov_deg"]))))
        focal = horiz_ap / (2.0 * math.tan(0.5 * fov_rad))
        cam.CreateHorizontalApertureAttr(horiz_ap)
        cam.CreateFocalLengthAttr(float(focal))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 500.0))

        eye = Gf.Vec3d(*[float(v) for v in state["eye"]])
        tgt = Gf.Vec3d(*[float(v) for v in state["target"]])
        diff = tgt - eye
        if diff.GetLength() < 1e-4:
            tgt = eye + Gf.Vec3d(1.0, 0.0, 0.0)
        # Avoid degenerate LookAt when looking straight down along Z
        dir_n = (tgt - eye).GetNormalized()
        up = Gf.Vec3d(0.0, 1.0, 0.0) if abs(dir_n[2]) > 0.995 else Gf.Vec3d(0.0, 0.0, 1.0)
        mat = Gf.Matrix4d().SetLookAt(eye, tgt, up).GetInverse()
        xf = UsdGeom.Xformable(cam)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(mat)

    def _rebuild_replicator(w: int, h: int) -> None:
        for key in ("rgb_ann", "depth_ann", "seg_ann"):
            ann = state.get(key)
            if ann is not None and state.get("rp") is not None:
                try:
                    ann.detach([state["rp"]])
                except Exception:
                    pass
        if state.get("rp") is not None:
            try:
                state["rp"].destroy()
            except Exception:
                pass

        rp = rep.create.render_product("/World/ObserverCamera", (int(w), int(h)))
        rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        seg_ann = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
        rgb_ann.attach([rp])
        depth_ann.attach([rp])
        seg_ann.attach([rp])
        state["rp"] = rp
        state["rgb_ann"] = rgb_ann
        state["depth_ann"] = depth_ann
        state["seg_ann"] = seg_ann
        state["width"] = int(w)
        state["height"] = int(h)
        for _ in range(3):
            app.update()
            rep.orchestrator.step(rt_subframes=2)

    def _handle_load_stage(req: dict[str, Any]) -> dict[str, Any]:
        usdc_path = str(req["usdc_path"])
        t0 = time.perf_counter()
        ok = ctx.open_stage(usdc_path)
        if not ok:
            return {"ok": False, "error": f"Isaac Sim failed to open stage: {usdc_path}"}
        for _ in range(3):
            app.update()
        stage = ctx.get_stage()
        if "lighting" in req and isinstance(req["lighting"], dict):
            for k in ("sun_az", "sun_alt", "sun_intensity", "sky_intensity", "sun_rgb", "sky_rgb"):
                if k in req["lighting"]:
                    state[k] = req["lighting"][k]
        _ensure_lights(stage)
        # Hide /World/Routes debug curves by default so live RGB & semantic masks stay photorealistic
        routes_prim = stage.GetPrimAtPath("/World/Routes")
        if routes_prim and routes_prim.IsValid():
            show_routes = bool(req.get("show_routes", False))
            img_api = UsdGeom.Imageable(routes_prim)
            if show_routes:
                img_api.MakeVisible()
            else:
                img_api.MakeInvisible()
        tagged = _tag_semantics(stage)
        _apply_camera(stage)
        _rebuild_replicator(state["width"], state["height"])
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=2)
        state["usdc_path"] = usdc_path
        state["tagged_prims"] = tagged
        return {
            "ok": True,
            "usdc_path": Path(usdc_path).name,
            "tagged_prims": tagged,
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def _handle_set_camera(req: dict[str, Any]) -> dict[str, Any]:
        if "eye" in req:
            state["eye"] = [float(v) for v in req["eye"]]
        if "target" in req:
            state["target"] = [float(v) for v in req["target"]]
        if "fov_deg" in req:
            state["fov_deg"] = float(req["fov_deg"])
        stage = ctx.get_stage()
        if stage is not None:
            _apply_camera(stage)
        return {"ok": True, "eye": state["eye"], "target": state["target"], "fov_deg": state["fov_deg"]}

    def _handle_set_lighting(req: dict[str, Any]) -> dict[str, Any]:
        for k in ("sun_az", "sun_alt", "sun_intensity", "sky_intensity", "sun_rgb", "sky_rgb"):
            if k in req and req[k] is not None:
                state[k] = req[k]
        stage = ctx.get_stage()
        if stage is not None:
            _ensure_lights(stage)
        return {
            "ok": True,
            "lighting": {k: state[k] for k in ("sun_az", "sun_alt", "sun_intensity", "sky_intensity")},
        }

    def _handle_capture(req: dict[str, Any]) -> dict[str, Any]:
        if state["rp"] is None:
            return {"ok": False, "error": "No USD stage loaded yet; call load_stage first."}
        t0 = time.perf_counter()
        w = int(req.get("width", state["width"]))
        h = int(req.get("height", state["height"]))
        subframes = max(1, min(16, int(req.get("rt_subframes", 4))))
        steps = max(2, min(8, int(req.get("steps", 4))))
        modalities = [str(m).lower() for m in req.get("modalities", ["rgb", "depth", "semantic"])]
        out_prefix = Path(req["out_prefix"])
        out_prefix.parent.mkdir(parents=True, exist_ok=True)

        for _ in range(steps):
            rep.orchestrator.step(rt_subframes=subframes)

        files: dict[str, str] = {}
        telemetry: dict[str, Any] = {
            "camera": {"eye": state["eye"], "target": state["target"], "fov_deg": state["fov_deg"]},
            "resolution": [w, h],
        }

        if "rgb" in modalities:
            raw_rgb = state["rgb_ann"].get_data()
            rgb_arr = np.asarray(raw_rgb, dtype=np.uint8)
            if rgb_arr.size == 0 or rgb_arr.ndim < 3:
                for _ in range(4):
                    app.update()
                    rep.orchestrator.step(rt_subframes=subframes)
                rgb_arr = np.asarray(state["rgb_ann"].get_data(), dtype=np.uint8)
            rgb_arr = rgb_arr[..., :3]
            rgb_im = Image.fromarray(rgb_arr, mode="RGB")
            if (rgb_im.width, rgb_im.height) != (w, h):
                rgb_im = rgb_im.resize((w, h), Image.Resampling.BILINEAR)
            rgb_path = Path(f"{out_prefix}_rgb.jpg")
            rgb_im.save(rgb_path, quality=90)
            files["rgb"] = str(rgb_path)
            lum = (0.2126 * rgb_arr[..., 0] + 0.7152 * rgb_arr[..., 1] + 0.0722 * rgb_arr[..., 2]) / 255.0
            telemetry["rgb_stats"] = {
                "mean_luma": round(float(np.mean(lum)), 4),
                "dynamic_range_p95_p05": round(float(np.percentile(lum, 95) - np.percentile(lum, 5)), 4),
                "overexposed_ratio": round(float(np.mean(lum >= 0.985)), 4),
            }

        if "depth" in modalities:
            raw_d = state["depth_ann"].get_data()
            d_arr = np.asarray(raw_d, dtype=np.float32)
            if d_arr.ndim == 3:
                d_arr = d_arr[..., 0]
            d_npy = Path(f"{out_prefix}_depth.npy")
            np.save(d_npy, d_arr)
            d_vis_path = Path(f"{out_prefix}_depth.jpg")
            _colorize_depth(d_arr).save(d_vis_path, quality=88)
            files["depth_npy"] = str(d_npy)
            files["depth_vis"] = str(d_vis_path)

            valid = np.isfinite(d_arr) & (d_arr > 0.05) & (d_arr < 450.0)
            cy0, cy1 = int(h * 0.30), int(h * 0.70)
            cx0, cx1 = int(w * 0.30), int(w * 0.70)
            c_crop = d_arr[cy0:cy1, cx0:cx1]
            c_valid = np.isfinite(c_crop) & (c_crop > 0.05) & (c_crop < 450.0)
            if np.any(valid):
                v_vals = d_arr[valid]
                c_min = float(np.min(c_crop[c_valid])) if np.any(c_valid) else 999.0
                telemetry["depth_stats"] = {
                    "min_m": round(float(np.min(v_vals)), 2),
                    "p05_m": round(float(np.percentile(v_vals, 5)), 2),
                    "median_m": round(float(np.median(v_vals)), 2),
                    "p90_m": round(float(np.percentile(v_vals, 90)), 2),
                    "valid_ratio": round(float(np.mean(valid)), 4),
                    "center_min_m": round(c_min, 2),
                    "near_occlusion_warning": bool(c_min < 1.5),
                }
            else:
                telemetry["depth_stats"] = {"valid_ratio": 0.0, "near_occlusion_warning": False}

        if "semantic" in modalities:
            raw_seg = state["seg_ann"].get_data()
            if isinstance(raw_seg, dict):
                seg_arr = np.asarray(raw_seg.get("data"), dtype=np.int32)
                raw_map = raw_seg.get("info", {}).get("idToLabels", {})
            else:
                seg_arr = np.asarray(raw_seg, dtype=np.int32)
                raw_map = {}
            id_to_label: dict[int, str] = {}
            for k, v in raw_map.items():
                cid = int(k)
                lbl = v.get("class", str(v)) if isinstance(v, dict) else str(v)
                id_to_label[cid] = lbl

            seg_npy = Path(f"{out_prefix}_semantic.npy")
            np.save(seg_npy, seg_arr.astype(np.uint16))
            seg_vis_path = Path(f"{out_prefix}_semantic.jpg")
            _colorize_semantic(seg_arr, id_to_label).save(seg_vis_path, quality=90)
            files["semantic_npy"] = str(seg_npy)
            files["semantic_vis"] = str(seg_vis_path)

            cy0, cy1 = int(h * 0.30), int(h * 0.70)
            cx0, cx1 = int(w * 0.30), int(w * 0.70)
            c_seg = seg_arr[cy0:cy1, cx0:cx1]
            full_pct: dict[str, float] = {}
            center_pct: dict[str, float] = {}
            tot = float(seg_arr.size) if seg_arr.size else 1.0
            ctot = float(c_seg.size) if c_seg.size else 1.0
            for cid, lbl in id_to_label.items():
                fp = 100.0 * float(np.sum(seg_arr == cid)) / tot
                cp = 100.0 * float(np.sum(c_seg == cid)) / ctot
                if fp >= 0.05:
                    full_pct[lbl] = round(fp, 2)
                if cp >= 0.05:
                    center_pct[lbl] = round(cp, 2)
            telemetry["semantic_full_pct"] = dict(sorted(full_pct.items(), key=lambda kv: -kv[1]))
            telemetry["semantic_center_pct"] = dict(sorted(center_pct.items(), key=lambda kv: -kv[1]))

        telemetry["render_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": True, "files": files, "telemetry": telemetry}

    # Bind localhost ephemeral TCP port & signal ready
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = int(srv.getsockname()[1])

    ready_file.parent.mkdir(parents=True, exist_ok=True)
    ready_file.write_text(
        json.dumps({"status": "ready", "port": port, "boot_s": boot_s, "renderer": "IsaacSim-RTX"}),
        encoding="utf-8",
    )

    running = True
    try:
        while running:
            conn, _addr = srv.accept()
            with conn:
                reader = conn.makefile("r", encoding="utf-8")
                writer = conn.makefile("w", encoding="utf-8")
                for line in reader:
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        req = json.loads(raw)
                        cmd = str(req.get("cmd", ""))
                        if cmd == "ping":
                            resp = {"ok": True, "boot_s": boot_s, "usdc_path": Path(state["usdc_path"]).name if state["usdc_path"] else None}
                        elif cmd == "load_stage":
                            resp = _handle_load_stage(req)
                        elif cmd == "set_camera":
                            resp = _handle_set_camera(req)
                        elif cmd == "set_lighting":
                            resp = _handle_set_lighting(req)
                        elif cmd == "capture":
                            resp = _handle_capture(req)
                        elif cmd == "shutdown":
                            resp = {"ok": True, "status": "shutting_down"}
                            running = False
                        else:
                            resp = {"ok": False, "error": f"Unknown command: {cmd!r}"}
                    except Exception as exc:
                        resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    writer.write(json.dumps(resp) + "\n")
                    writer.flush()
                    if not running:
                        break
    finally:
        srv.close()
        app.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LumiField persistent Isaac Sim 5.1 RGBD/Semantic daemon.")
    parser.add_argument("--ready-file", required=True, help="Path to write JSON ready handshake.")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args(argv)
    run_daemon(Path(args.ready_file), width=args.width, height=args.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
