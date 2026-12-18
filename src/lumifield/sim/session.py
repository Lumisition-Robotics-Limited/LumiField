"""Persistent live SimSession controller (NVIDIA Isaac Sim 5.1 daemon + CPU fallback).

Maintains a live simulation stage initialized with a square metric block (default 64 m x 64 m),
a controllable 6-DoF RGBD + Semantic Segmentation observer camera, and real-time hot-reloading
whenever an Agent edits the world.
"""
from __future__ import annotations

import atexit
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

from ..core.math_utils import sample_bilinear
from .canvas import WorldCanvas
from .greybox import compose_multiview_sheet
from .isaac_daemon import SEMANTIC_PALETTE, _colorize_depth, _colorize_semantic


def find_isaac_python(explicit: str | Path | None = None) -> Path | None:
    """Locate an Isaac Sim Python interpreter via explicit path or neutral env vars."""
    candidates: list[str] = []
    if explicit is not None:
        candidates.append(str(explicit))
    for env_key in ("LUMIFIELD_ISAAC_PYTHON", "ISAAC_PYTHON"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(val)
    for raw in candidates:
        p = Path(raw).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


class _IsaacDaemonClient:
    """TCP JSON-line IPC client managing a persistent headless Isaac Sim subprocess."""

    def __init__(self, isaac_python: Path, work_dir: Path, width: int = 800, height: int = 480) -> None:
        self.isaac_python = isaac_python
        self.work_dir = work_dir
        self.width = int(width)
        self.height = int(height)
        self.proc: subprocess.Popen[str] | None = None
        self.port: int | None = None
        self.boot_s: float = 0.0
        self.ready_file = self.work_dir / "isaac_daemon_ready.json"
        self.log_file = self.work_dir / "isaac_daemon.log"

    def start(self, timeout_s: float = 90.0) -> dict[str, Any]:
        if self.is_alive():
            return {"ok": True, "port": self.port, "boot_s": self.boot_s, "reused": True}
        self.work_dir.mkdir(parents=True, exist_ok=True)
        if self.ready_file.exists():
            self.ready_file.unlink()
        daemon_script = Path(__file__).resolve().parent / "isaac_daemon.py"
        log_fh = self.log_file.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                str(self.isaac_python),
                str(daemon_script),
                "--ready-file",
                str(self.ready_file),
                "--width",
                str(self.width),
                "--height",
                str(self.height),
            ],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            if self.ready_file.is_file():
                try:
                    info = json.loads(self.ready_file.read_text(encoding="utf-8"))
                    if info.get("status") == "ready" and info.get("port"):
                        self.port = int(info["port"])
                        self.boot_s = float(info.get("boot_s", time.perf_counter() - t0))
                        return {"ok": True, "port": self.port, "boot_s": self.boot_s, "reused": False}
                except Exception:
                    pass
            if self.proc.poll() is not None:
                tail = self.log_file.read_text(encoding="utf-8", errors="replace")[-800:] if self.log_file.is_file() else ""
                raise RuntimeError(f"Isaac Sim daemon exited early (rc={self.proc.returncode}): {tail}")
            time.sleep(0.25)
        self.stop()
        raise TimeoutError(f"Timed out waiting {timeout_s}s for Isaac Sim daemon ready handshake")

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and self.port is not None

    def request(self, payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
        if not self.is_alive():
            self.start()
        assert self.port is not None
        with socket.create_connection(("127.0.0.1", self.port), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            writer = sock.makefile("w", encoding="utf-8")
            reader = sock.makefile("r", encoding="utf-8")
            writer.write(json.dumps(payload) + "\n")
            writer.flush()
            line = reader.readline()
            if not line:
                raise RuntimeError("Isaac Sim daemon closed connection without response")
            return json.loads(line)

    def stop(self) -> None:
        if self.is_alive():
            try:
                self.request({"cmd": "shutdown"}, timeout_s=5.0)
            except Exception:
                pass
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        self.port = None


class SimSession:
    """High-level live simulation + 6-DoF RGBD/Semantic observer session for MCP & Agents."""

    def __init__(
        self,
        work_dir: str | Path,
        *,
        backend: str = "auto",
        isaac_python: str | Path | None = None,
        default_size_m: float = 64.0,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.requested_backend = backend.strip().lower()
        self.isaac_python = find_isaac_python(isaac_python)
        self.default_size_m = float(default_size_m)

        if self.requested_backend == "isaacsim":
            if self.isaac_python is None:
                raise RuntimeError("Requested backend='isaacsim' but LUMIFIELD_ISAAC_PYTHON / ISAAC_PYTHON is not set.")
            self.active_backend = "isaacsim"
        elif self.requested_backend == "cpu_preview":
            self.active_backend = "cpu_preview"
        else:
            self.active_backend = "isaacsim" if self.isaac_python is not None else "cpu_preview"

        self.canvas = WorldCanvas(self.work_dir)
        self._daemon: _IsaacDaemonClient | None = None
        if self.active_backend == "isaacsim":
            assert self.isaac_python is not None
            self._daemon = _IsaacDaemonClient(self.isaac_python, self.work_dir / "isaac_runtime")
            atexit.register(self.close)

        # Canonical 6-DoF Observer Camera State (Z-up metric world coordinates)
        self.eye: list[float] = [self.default_size_m * 0.5, -18.0, 26.0]
        self.yaw_deg: float = 90.0    # 0=+X (East), 90=+Y (North)
        self.pitch_deg: float = -30.0 # negative = looking down
        self.fov_deg: float = 60.0
        self.capture_count: int = 0
        self.last_usdc_path: Path | None = None
        self.initialized: bool = False

    def close(self) -> None:
        if self._daemon is not None:
            self._daemon.stop()

    def _target_from_angles(self, dist: float = 12.0) -> list[float]:
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        dx = math.cos(pitch) * math.cos(yaw) * dist
        dy = math.cos(pitch) * math.sin(yaw) * dist
        dz = math.sin(pitch) * dist
        return [self.eye[0] + dx, self.eye[1] + dy, self.eye[2] + dz]

    def _sync_camera_to_daemon(self) -> None:
        if self._daemon is not None and self._daemon.is_alive():
            self._daemon.request(
                {
                    "cmd": "set_camera",
                    "eye": self.eye,
                    "target": self._target_from_angles(18.0),
                    "fov_deg": self.fov_deg,
                }
            )

    def _hot_reload_stage(self) -> dict[str, Any]:
        if self.active_backend != "isaacsim":
            return {"backend": "cpu_preview", "hot_reloaded": True}
        assert self._daemon is not None
        if not self._daemon.is_alive():
            self._daemon.start()
        usdc = self.canvas.compile_usd()
        self.last_usdc_path = usdc
        resp = self._daemon.request({"cmd": "load_stage", "usdc_path": str(usdc.resolve())})
        if not resp.get("ok"):
            raise RuntimeError(f"Isaac Sim stage reload failed: {resp.get('error')}")
        self._sync_camera_to_daemon()
        return resp

    def ensure_initialized(self) -> None:
        if not self.initialized:
            self.init_world(size_m=self.default_size_m, mode="blank_square")

    def init_world(
        self,
        *,
        size_m: float = 64.0,
        dem_id: str | None = None,
        biome: str = "alpine",
        seed: int = 20261208,
        mode: str = "blank_square",
        embodiment: str | None = None,
        difficulty: str | float | None = None,
    ) -> dict[str, Any]:
        """Initialize (or reset) the live square metric block in the background simulator."""
        scene = self.canvas.initialize(
            size_m=size_m,
            dem_id=dem_id,
            biome=biome,
            seed=seed,
            mode=mode,
            embodiment=embodiment,
            difficulty=difficulty,
        )
        self.initialized = True
        # Position observer camera at a smart uphill overview pose immediately
        self.camera_snap_view(mode="overview", sync=False)
        reload_info = self._hot_reload_stage()
        return {
            "backend": self.active_backend,
            "scene_id": scene.scene_id,
            "size_m": [float(scene.width_m), float(scene.height_m)],
            "relief_m": round(float(np.ptp(scene.heights_m)), 2),
            "biome": scene.world_plan.biome,
            "mode": self.canvas.mode,
            "version": self.canvas.version,
            "routes": [r.name for r in scene.routes],
            "camera": self.camera_state(),
            "sim_reload": reload_info,
        }

    def load_scene_into_sim(self, scene: Any) -> dict[str, Any]:
        """Load an already-built SceneData directly into the live Isaac Sim stage."""
        self.canvas.load_existing_scene(scene)
        self.initialized = True
        self.camera_snap_view(mode="overview", sync=False)
        reload_info = self._hot_reload_stage()
        return {
            "backend": self.active_backend,
            "scene_id": scene.scene_id,
            "size_m": [float(scene.width_m), float(scene.height_m)],
            "version": self.canvas.version,
            "camera": self.camera_state(),
            "sim_reload": reload_info,
        }

    def camera_state(self) -> dict[str, Any]:
        return {
            "eye_xyz": [round(v, 2) for v in self.eye],
            "target_xyz": [round(v, 2) for v in self._target_from_angles(14.0)],
            "yaw_deg": round(self.yaw_deg, 1),
            "pitch_deg": round(self.pitch_deg, 1),
            "fov_deg": round(self.fov_deg, 1),
        }

    def camera_set_pose(
        self,
        *,
        eye_xyz: list[float],
        look_at_xyz: list[float] | None = None,
        yaw_deg: float | None = None,
        pitch_deg: float | None = None,
        fov_deg: float | None = None,
        sync: bool = True,
    ) -> dict[str, Any]:
        self.ensure_initialized()
        self.eye = [float(eye_xyz[0]), float(eye_xyz[1]), float(eye_xyz[2])]
        if look_at_xyz is not None:
            dx = float(look_at_xyz[0]) - self.eye[0]
            dy = float(look_at_xyz[1]) - self.eye[1]
            dz = float(look_at_xyz[2]) - self.eye[2]
            horiz = max(1e-5, math.hypot(dx, dy))
            self.yaw_deg = math.degrees(math.atan2(dy, dx))
            self.pitch_deg = float(np.clip(math.degrees(math.atan2(dz, horiz)), -88.0, 88.0))
        else:
            if yaw_deg is not None:
                self.yaw_deg = float(yaw_deg) % 360.0
            if pitch_deg is not None:
                self.pitch_deg = float(np.clip(float(pitch_deg), -88.0, 88.0))
        if fov_deg is not None:
            self.fov_deg = float(np.clip(float(fov_deg), 20.0, 120.0))
        if sync:
            self._sync_camera_to_daemon()
        return self.camera_state()

    def camera_move(
        self,
        *,
        forward_m: float = 0.0,
        right_m: float = 0.0,
        up_m: float = 0.0,
        d_yaw_deg: float = 0.0,
        d_pitch_deg: float = 0.0,
        keep_above_ground: bool = True,
    ) -> dict[str, Any]:
        """Move and rotate the observer camera in its local heading frame."""
        self.ensure_initialized()
        self.yaw_deg = (self.yaw_deg + float(d_yaw_deg)) % 360.0
        self.pitch_deg = float(np.clip(self.pitch_deg + float(d_pitch_deg), -88.0, 88.0))
        yaw = math.radians(self.yaw_deg)
        # Forward vector on XY plane, right vector perpendicular CW
        fx, fy = math.cos(yaw), math.sin(yaw)
        rx, ry = math.sin(yaw), -math.cos(yaw)
        nx = self.eye[0] + float(forward_m) * fx + float(right_m) * rx
        ny = self.eye[1] + float(forward_m) * fy + float(right_m) * ry
        nz = self.eye[2] + float(up_m)

        sc = self.canvas.scene
        if keep_above_ground and sc is not None:
            if 0.0 <= nx <= sc.width_m and 0.0 <= ny <= sc.height_m:
                gz = float(sample_bilinear(sc.heights_m, nx, ny, spacing=sc.spacing_m))
                nz = max(nz, gz + 0.35)
        self.eye = [nx, ny, nz]
        self._sync_camera_to_daemon()
        return self.camera_state()

    def camera_snap_view(
        self,
        *,
        mode: str = "overview",
        route_name: str | None = None,
        station_frac: float = 0.30,
        eye_height_m: float = 0.65,
        target_xy: list[float] | None = None,
        azimuth_deg: float = 225.0,
        elevation_deg: float = 32.0,
        distance_m: float = 16.0,
        sync: bool = True,
    ) -> dict[str, Any]:
        """Snap observer camera to a smart semantic viewpoint (overview, topdown, route_eye, junction, orbit)."""
        self.ensure_initialized()
        sc = self.canvas.scene
        assert sc is not None
        w_m, h_m = float(sc.width_m), float(sc.height_m)
        z_lo, z_hi = float(np.min(sc.heights_m)), float(np.max(sc.heights_m))
        relief = max(1.0, z_hi - z_lo)
        m = mode.strip().lower()

        if m == "overview":
            # Pick lowest corner quadrant so camera looks uphill over ridges
            ny, nx = sc.heights_m.shape
            my, mx = ny // 2, nx // 2
            q_means = [
                float(np.mean(sc.heights_m[:my, :mx])),   # SW
                float(np.mean(sc.heights_m[:my, mx:])),   # SE
                float(np.mean(sc.heights_m[my:, :mx])),   # NW
                float(np.mean(sc.heights_m[my:, mx:])),   # NE
            ]
            low_q = int(np.argmin(q_means))
            z_cam = z_hi + max(14.0, 0.60 * relief)
            z_tgt = z_lo + 0.42 * relief
            corners = [
                ([-w_m * 0.14, -h_m * 0.28, z_cam], [w_m * 0.52, h_m * 0.52, z_tgt]),
                ([w_m * 1.14, -h_m * 0.28, z_cam], [w_m * 0.48, h_m * 0.52, z_tgt]),
                ([-w_m * 0.14, h_m * 1.28, z_cam], [w_m * 0.52, h_m * 0.48, z_tgt]),
                ([w_m * 1.14, h_m * 1.28, z_cam], [w_m * 0.48, h_m * 0.48, z_tgt]),
            ]
            eye, tgt = corners[low_q]
            return self.camera_set_pose(eye_xyz=eye, look_at_xyz=tgt, fov_deg=56.0, sync=sync)

        if m == "topdown":
            cx = float(target_xy[0]) if target_xy is not None else (0.5 * w_m)
            cy = float(target_xy[1]) if target_xy is not None else (0.5 * h_m)
            gz = float(sample_bilinear(sc.heights_m, cx, cy, spacing=sc.spacing_m))
            h_alt = max(24.0, float(distance_m) * 2.5 if target_xy is not None else max(w_m, h_m) * 0.92)
            return self.camera_set_pose(
                eye_xyz=[cx, cy - 0.15, gz + h_alt],
                look_at_xyz=[cx, cy, gz],
                fov_deg=58.0,
                sync=sync,
            )

        if m == "route_eye" and sc.routes:
            rt = next((r for r in sc.routes if r.name == route_name), sc.routes[0])
            frac = float(np.clip(station_frac, 0.05, 0.85))
            i0 = int(frac * (len(rt.xy_m) - 1))
            i1 = min(len(rt.xy_m) - 1, i0 + max(8, int(0.16 * len(rt.xy_m))))
            ex, ey = float(rt.xy_m[i0, 0]), float(rt.xy_m[i0, 1])
            tx, ty = float(rt.xy_m[i1, 0]), float(rt.xy_m[i1, 1])
            ez = float(sample_bilinear(sc.heights_m, ex, ey, spacing=sc.spacing_m)) + float(eye_height_m)
            tz = float(sample_bilinear(sc.heights_m, tx, ty, spacing=sc.spacing_m)) + float(eye_height_m) + 0.15
            return self.camera_set_pose(eye_xyz=[ex, ey, ez], look_at_xyz=[tx, ty, tz], fov_deg=64.0, sync=sync)

        if m == "junction":
            if sc.junctions:
                jx, jy = float(sc.junctions[0]["xy"][0]), float(sc.junctions[0]["xy"][1])
            else:
                jx, jy = 0.5 * w_m, 0.5 * h_m
            jz = float(sample_bilinear(sc.heights_m, jx, jy, spacing=sc.spacing_m))
            return self.camera_snap_view(
                mode="orbit",
                target_xy=[jx, jy],
                azimuth_deg=azimuth_deg,
                elevation_deg=34.0,
                distance_m=12.5,
                sync=sync,
            )

        # Orbit around target_xy
        tx = float(target_xy[0]) if target_xy is not None else (0.5 * w_m)
        ty = float(target_xy[1]) if target_xy is not None else (0.5 * h_m)
        tz = float(sample_bilinear(sc.heights_m, tx, ty, spacing=sc.spacing_m)) + 0.6
        az = math.radians(float(azimuth_deg))
        el = math.radians(float(np.clip(elevation_deg, 5.0, 82.0)))
        d = max(2.0, float(distance_m))
        ex = tx + d * math.cos(el) * math.cos(az)
        ey = ty + d * math.cos(el) * math.sin(az)
        ez = tz + d * math.sin(el)
        return self.camera_set_pose(eye_xyz=[ex, ey, ez], look_at_xyz=[tx, ty, tz], fov_deg=58.0, sync=sync)

    def _capture_cpu_preview(self, out_prefix: Path, modalities: list[str], width: int, height: int) -> dict[str, Any]:
        """Deterministic CPU heightfield/semantic fallback when Isaac Sim is not installed (e.g. CI)."""
        sc = self.canvas.scene
        assert sc is not None
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        # Render top-down local crop centered at camera look-at point
        tgt = self._target_from_angles(12.0)
        cx = float(np.clip(tgt[0], 0.0, sc.width_m))
        cy = float(np.clip(tgt[1], 0.0, sc.height_m))
        span = 24.0
        xs = np.linspace(max(0.0, cx - span * 0.5), min(sc.width_m, cx + span * 0.5), width)
        ys = np.linspace(min(sc.height_m, cy + span * 0.5), max(0.0, cy - span * 0.5), height)
        X, Y = np.meshgrid(xs, ys)
        ix = np.clip(np.round(X / sc.spacing_m).astype(int), 0, sc.heights_m.shape[1] - 1)
        iy = np.clip(np.round(Y / sc.spacing_m).astype(int), 0, sc.heights_m.shape[0] - 1)

        files: dict[str, str] = {}
        telemetry: dict[str, Any] = {
            "backend": "cpu_preview",
            "camera": self.camera_state(),
            "resolution": [width, height],
        }
        if "rgb" in modalities:
            t_col = sc.extra_grids.get("terrain_colors")
            if t_col is not None:
                rgb_arr = np.clip(t_col[iy, ix] * 255.0, 0, 255).astype(np.uint8)
            else:
                h_n = (sc.heights_m[iy, ix] - sc.heights_m.min()) / max(float(np.ptp(sc.heights_m)), 1.0)
                rgb_arr = np.stack([h_n * 200, h_n * 190, h_n * 165], axis=-1).astype(np.uint8)
            rgb_path = Path(f"{out_prefix}_rgb.jpg")
            Image.fromarray(rgb_arr, mode="RGB").save(rgb_path, quality=88)
            files["rgb"] = str(rgb_path)
            telemetry["rgb_stats"] = {"mean_luma": round(float(np.mean(rgb_arr) / 255.0), 4)}

        if "depth" in modalities:
            z_g = sc.heights_m[iy, ix]
            d_arr = np.sqrt((X - self.eye[0]) ** 2 + (Y - self.eye[1]) ** 2 + (z_g - self.eye[2]) ** 2).astype(np.float32)
            d_npy = Path(f"{out_prefix}_depth.npy")
            np.save(d_npy, d_arr)
            d_vis = Path(f"{out_prefix}_depth.jpg")
            _colorize_depth(d_arr).save(d_vis, quality=86)
            files["depth_npy"] = str(d_npy)
            files["depth_vis"] = str(d_vis)
            telemetry["depth_stats"] = {
                "min_m": round(float(d_arr.min()), 2),
                "median_m": round(float(np.median(d_arr)), 2),
                "p90_m": round(float(np.percentile(d_arr, 90)), 2),
                "valid_ratio": 1.0,
                "near_occlusion_warning": bool(float(d_arr.min()) < 1.5),
            }

        if "semantic" in modalities:
            cls = sc.extra_grids.get("surface_class")
            seg_arr = np.full((height, width), 1, dtype=np.int32)
            if cls is not None:
                c_sub = cls[iy, ix]
                seg_arr[c_sub == 3] = 2  # water
            id_map = {1: "terrain", 2: "water"}
            seg_npy = Path(f"{out_prefix}_semantic.npy")
            np.save(seg_npy, seg_arr.astype(np.uint16))
            seg_vis = Path(f"{out_prefix}_semantic.jpg")
            _colorize_semantic(seg_arr, id_map).save(seg_vis, quality=88)
            files["semantic_npy"] = str(seg_npy)
            files["semantic_vis"] = str(seg_vis)
            telemetry["semantic_full_pct"] = {"terrain": round(100.0 * float(np.mean(seg_arr == 1)), 2)}
            telemetry["semantic_center_pct"] = dict(telemetry["semantic_full_pct"])

        return {"ok": True, "files": files, "telemetry": telemetry}

    def camera_capture(
        self,
        *,
        modalities: list[str] | None = None,
        width: int = 800,
        height: int = 480,
        rt_subframes: int = 4,
    ) -> dict[str, Any]:
        """Capture RGB, Metric Depth, and Semantic Segmentation from the live observer camera."""
        self.ensure_initialized()
        mods = [str(m).lower() for m in (modalities or ["rgb", "depth", "semantic"])]
        self.capture_count += 1
        out_prefix = self.work_dir / "captures" / f"cap_{self.capture_count:04d}"

        if self.active_backend == "isaacsim":
            assert self._daemon is not None
            self._sync_camera_to_daemon()
            resp = self._daemon.request(
                {
                    "cmd": "capture",
                    "out_prefix": str(out_prefix.resolve()),
                    "modalities": mods,
                    "width": int(width),
                    "height": int(height),
                    "rt_subframes": int(rt_subframes),
                }
            )
            if not resp.get("ok"):
                raise RuntimeError(f"Isaac Sim capture failed: {resp.get('error')}")
            resp.setdefault("telemetry", {})["backend"] = "isaacsim"
            return resp
        return self._capture_cpu_preview(out_prefix, mods, int(width), int(height))

    def edit_region(
        self,
        *,
        center_xy: tuple[float, float],
        radius_m: float,
        action: str,
        delta_z_m: float = 1.5,
        count: int = 6,
    ) -> dict[str, Any]:
        self.ensure_initialized()
        summary = self.canvas.edit_region(
            center_xy=center_xy,
            radius_m=radius_m,
            action=action,
            delta_z_m=delta_z_m,
            count=count,
        )
        reload_info = self._hot_reload_stage()
        return {"edit": summary, "version": self.canvas.version, "sim_reload": reload_info}

    def place_prop(self, *, kind: str, xy: tuple[float, float], yaw_deg: float = 0.0) -> dict[str, Any]:
        self.ensure_initialized()
        info = self.canvas.place_prop(kind=kind, xy=xy, yaw_deg=yaw_deg)
        reload_info = self._hot_reload_stage()
        return {"prop": info, "version": self.canvas.version, "sim_reload": reload_info}

    def set_lighting(
        self,
        *,
        sun_azimuth_deg: float | None = None,
        sun_elevation_deg: float | None = None,
        sun_intensity: float | None = None,
        sky_intensity: float | None = None,
    ) -> dict[str, Any]:
        self.ensure_initialized()
        if self.active_backend == "isaacsim" and self._daemon is not None and self._daemon.is_alive():
            return self._daemon.request(
                {
                    "cmd": "set_lighting",
                    "sun_az": sun_azimuth_deg,
                    "sun_alt": sun_elevation_deg,
                    "sun_intensity": sun_intensity,
                    "sky_intensity": sky_intensity,
                }
            )
        return {
            "ok": True,
            "lighting": {
                "sun_az": sun_azimuth_deg,
                "sun_alt": sun_elevation_deg,
                "sun_intensity": sun_intensity,
                "sky_intensity": sky_intensity,
            },
        }

    def init_greybox(
        self,
        *,
        size_m: float = 64.0,
        dem_id: str | None = None,
        biome: str = "alpine",
        seed: int = 20261208,
        mode: str = "dem",
        embodiment: str | None = None,
        difficulty: str | float | None = None,
    ) -> dict[str, Any]:
        """Phase 1: Fast Low-Poly Greybox blockout loaded live into Isaac Sim for multi-view layout design."""
        scene = self.canvas.init_greybox(
            size_m=size_m,
            dem_id=dem_id,
            biome=biome,
            seed=seed,
            mode=mode,
            embodiment=embodiment,
            difficulty=difficulty,
        )
        self.initialized = True
        self.camera_snap_view(mode="overview", sync=False)
        reload_info = self._hot_reload_stage()
        return {
            "phase": self.canvas.phase,
            "backend": self.active_backend,
            "scene_id": scene.scene_id,
            "size_m": [float(scene.width_m), float(scene.height_m)],
            "relief_m": round(float(np.ptp(scene.heights_m)), 2),
            "version": self.canvas.version,
            "routes": [r.name for r in scene.routes],
            "anchors": self.canvas.list_anchors(),
            "sim_reload": reload_info,
        }

    def layout_list_anchors(self) -> dict[str, Any]:
        self.ensure_initialized()
        sc = self.canvas.scene
        routes_info = (
            [
                {
                    "name": r.name,
                    "length_m": round(float(r.length_m), 1),
                    "max_grade_deg": round(float(np.max(np.abs(r.grade_deg))), 1) if len(r.grade_deg) else 0.0,
                    "max_cross_slope_deg": round(float(np.max(np.abs(r.cross_slope_deg))), 1) if len(r.cross_slope_deg) else 0.0,
                }
                for r in sc.routes
            ]
            if sc is not None
            else []
        )
        return {
            "phase": self.canvas.phase,
            "routes": routes_info,
            "anchors": self.canvas.list_anchors(),
        }

    def layout_upsert_anchor(
        self,
        *,
        anchor_id: str,
        kind: str,
        xy: list[float],
        radius_m: float = 2.5,
        yaw_deg: float = 0.0,
        count: int = 5,
        label: str = "",
    ) -> dict[str, Any]:
        self.ensure_initialized()
        anc = self.canvas.upsert_anchor(
            anchor_id=anchor_id,
            kind=kind,
            xy=xy,
            radius_m=radius_m,
            yaw_deg=yaw_deg,
            count=count,
            label=label,
        )
        reload_info = self._hot_reload_stage()
        return {"phase": self.canvas.phase, "anchor": anc, "version": self.canvas.version, "sim_reload": reload_info}

    def layout_remove_anchor(self, anchor_id: str) -> dict[str, Any]:
        self.ensure_initialized()
        info = self.canvas.remove_anchor(anchor_id)
        reload_info = self._hot_reload_stage()
        return {"phase": self.canvas.phase, **info, "version": self.canvas.version, "sim_reload": reload_info}

    def layout_update_route(
        self,
        *,
        route_name: str,
        control_points_xy: list[list[float]],
        half_width_m: float | None = None,
        bench_flatten: float | None = None,
    ) -> dict[str, Any]:
        self.ensure_initialized()
        info = self.canvas.update_route(
            route_name=route_name,
            control_points_xy=control_points_xy,
            half_width_m=half_width_m,
            bench_flatten=bench_flatten,
        )
        reload_info = self._hot_reload_stage()
        return {"phase": self.canvas.phase, **info, "version": self.canvas.version, "sim_reload": reload_info}

    def capture_multiview(
        self,
        *,
        modality: str = "rgb",
        width: int = 560,
        height: int = 340,
    ) -> dict[str, Any]:
        """Capture 4 canonical views (BEV, Uphill 3D, Opposite 3D, Trail Eye) and stitch into a 2x2 sheet."""
        self.ensure_initialized()
        sc = self.canvas.scene
        assert sc is not None
        saved_eye = list(self.eye)
        saved_yaw, saved_pitch, saved_fov = self.yaw_deg, self.pitch_deg, self.fov_deg
        mod = "semantic" if modality.strip().lower() == "semantic" else "rgb"
        file_key = "semantic_vis" if mod == "semantic" else "rgb"

        w_m, h_m = float(sc.width_m), float(sc.height_m)
        views: list[tuple[str, Path]] = []
        per_view_tel: dict[str, Any] = {}

        try:
            # View 1: Top-down BEV
            self.camera_snap_view(mode="topdown")
            r1 = self.camera_capture(modalities=[mod], width=width, height=height, rt_subframes=3)
            views.append(("1. Top-Down BEV Layout", Path(r1["files"][file_key])))
            per_view_tel["topdown"] = r1["telemetry"]

            # View 2: Adaptive Uphill 3D Overview
            self.camera_snap_view(mode="overview")
            r2 = self.camera_capture(modalities=[mod], width=width, height=height, rt_subframes=3)
            views.append(("2. Uphill 3D Overview", Path(r2["files"][file_key])))
            per_view_tel["overview"] = r2["telemetry"]

            # View 3: Opposite-Azimuth 3D Orbit
            self.camera_snap_view(mode="orbit", target_xy=[w_m * 0.5, h_m * 0.5], azimuth_deg=45.0, elevation_deg=34.0, distance_m=w_m * 0.85)
            r3 = self.camera_capture(modalities=[mod], width=width, height=height, rt_subframes=3)
            views.append(("3. Opposite 3D Angle", Path(r3["files"][file_key])))
            per_view_tel["opposite_3d"] = r3["telemetry"]

            # View 4: Trailhead Robot Eye-Level
            self.camera_snap_view(mode="route_eye", station_frac=0.25, eye_height_m=1.15)
            r4 = self.camera_capture(modalities=[mod], width=width, height=height, rt_subframes=3)
            views.append(("4. Trail Eye-Level View", Path(r4["files"][file_key])))
            per_view_tel["route_eye"] = r4["telemetry"]
        finally:
            self.eye = saved_eye
            self.yaw_deg, self.pitch_deg, self.fov_deg = saved_yaw, saved_pitch, saved_fov
            self._sync_camera_to_daemon()

        sheet_path = self.work_dir / "captures" / f"multiview_{self.canvas.phase}_v{self.canvas.version:04d}_{mod}.jpg"
        compose_multiview_sheet(
            views,
            sheet_path,
            title=f"LumiField [{self.canvas.phase.upper()} v{self.canvas.version}] {sc.scene_id} | 4-View ({mod.upper()})",
        )
        return {
            "ok": True,
            "phase": self.canvas.phase,
            "modality": mod,
            "sheet_path": str(sheet_path),
            "views": {lbl: p.name for lbl, p in views},
            "telemetry": per_view_tel,
        }

    def lift_to_highpoly(self) -> dict[str, Any]:
        """Phase 2: Replace Greybox low-poly proxies with full 0.10 m high-poly procedural assets + PBR."""
        self.ensure_initialized()
        scene = self.canvas.lift_to_highpoly()
        reload_info = self._hot_reload_stage()
        return {
            "phase": self.canvas.phase,
            "scene_id": scene.scene_id,
            "spacing_m": float(scene.spacing_m),
            "size_m": [float(scene.width_m), float(scene.height_m)],
            "lifted_anchors": scene.metadata.get("lifted_anchors", {}),
            "rock_count": len(scene.rock_footprints),
            "version": self.canvas.version,
            "sim_reload": reload_info,
        }

    def status(self) -> dict[str, Any]:
        sc = self.canvas.scene
        return {
            "phase": self.canvas.phase,
            "backend": self.active_backend,
            "daemon_alive": bool(self._daemon.is_alive()) if self._daemon is not None else False,
            "initialized": self.initialized,
            "scene_id": sc.scene_id if sc is not None else None,
            "size_m": [float(sc.width_m), float(sc.height_m)] if sc is not None else None,
            "relief_m": round(float(np.ptp(sc.heights_m)), 2) if sc is not None else None,
            "anchor_count": len(self.canvas.anchors),
            "version": self.canvas.version,
            "edit_count": len(self.canvas.edit_log),
            "capture_count": self.capture_count,
            "camera": self.camera_state(),
        }
