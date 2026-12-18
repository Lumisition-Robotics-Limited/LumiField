"""Phase 1 Low-Poly Greybox Blockout builder & 2x2 Multi-View contact sheet composer.

Enables rapid (< 0.5 s) coarse-to-fine layout design inside persistent Isaac Sim before
lifting approved anchors and routes into full 0.10 m high-poly procedural geometry + PBR.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..core.carve import carve_terrain
from ..core.math_utils import sample_bilinear
from ..export.field_ir import export_field_ir
from ..interop import EXPORTER_REGISTRY
from ..schema import DemPatch, InstanceLayer, MeshData, SceneData, WorldPlan
from ..topo.resample import prepare_terrain_prior


@dataclass
class LayoutAnchor:
    """Declarative spatial anchor shared identically between Phase 1 Greybox and Phase 2 High-Poly Lift."""

    anchor_id: str
    kind: str  # camp | puddle | mud | boulder_cluster | tree_grove | boardwalk | signpost | cairn | supply_box | fallen_log
    xy: list[float]
    radius_m: float = 2.5
    yaw_deg: float = 0.0
    count: int = 5
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LayoutAnchor":
        return cls(
            anchor_id=str(data["anchor_id"]),
            kind=str(data["kind"]).strip().lower(),
            xy=[float(data["xy"][0]), float(data["xy"][1])],
            radius_m=float(data.get("radius_m", 2.5)),
            yaw_deg=float(data.get("yaw_deg", 0.0)),
            count=int(data.get("count", 5)),
            label=str(data.get("label", "")),
        )


def _proxy_box(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, yaw: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    hx, hy = 0.5 * sx, 0.5 * sy
    local = np.array(
        [
            [-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0],
            [-hx, -hy, sz], [hx, -hy, sz], [hx, hy, sz], [-hx, hy, sz],
        ],
        dtype=np.float32,
    )
    ca, sa = math.cos(yaw), math.sin(yaw)
    rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    pts = local @ rot.T + np.array([cx, cy, cz], dtype=np.float32)
    faces = np.array(
        [
            [0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return pts, faces


def _proxy_prism(cx: float, cy: float, cz: float, radius: float, height: float, sides: int = 8) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    bot = [[cx + radius * math.cos(a), cy + radius * math.sin(a), cz] for a in ang]
    top = [[cx + radius * 0.72 * math.cos(a), cy + radius * 0.72 * math.sin(a), cz + height] for a in ang]
    pts = np.asarray(bot + top + [[cx, cy, cz], [cx, cy, cz + height]], dtype=np.float32)
    faces: list[list[int]] = []
    cb, ct = 2 * sides, 2 * sides + 1
    for i in range(sides):
        j = (i + 1) % sides
        faces.append([i, j, sides + j])
        faces.append([i, sides + j, sides + i])
        faces.append([cb, j, i])
        faces.append([ct, sides + i, sides + j])
    return pts, np.asarray(faces, dtype=np.int32)


def _proxy_disc(cx: float, cy: float, cz: float, radius: float, sides: int = 16) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    pts = np.asarray([[cx, cy, cz]] + [[cx + radius * math.cos(a), cy + radius * math.sin(a), cz] for a in ang], dtype=np.float32)
    faces = np.asarray([[0, 1 + i, 1 + (i + 1) % sides] for i in range(sides)], dtype=np.int32)
    return pts, faces


def generate_default_anchors(plan: WorldPlan, carved_routes: list[Any], junctions: list[dict[str, Any]]) -> list[LayoutAnchor]:
    """Propose an initial set of semantic Greybox anchors aligned to routes, junctions, and POI zones."""
    anchors: list[LayoutAnchor] = []
    w_m, h_m = float(plan.width_m), float(plan.height_m)

    # 1. Camp clearing + supply box from POI zones
    for i, z in enumerate(plan.zones):
        cx, cy = float(z.center_xy[0]), float(z.center_xy[1])
        anchors.append(
            LayoutAnchor(
                anchor_id=f"camp_{i+1}",
                kind="camp",
                xy=[round(cx, 2), round(cy, 2)],
                radius_m=float(z.radius_m),
                label=z.name,
            )
        )
        anchors.append(
            LayoutAnchor(
                anchor_id=f"supply_box_{i+1}",
                kind="supply_box",
                xy=[round(cx + 0.8, 2), round(cy - 0.5, 2)],
                radius_m=1.0,
                yaw_deg=18.0,
                label="Task 03 Supply Box",
            )
        )

    # 2. Junction signpost & cairn safely offset outside swept corridor
    for i, jn in enumerate(junctions[:2]):
        jx, jy = float(jn["xy"][0]), float(jn["xy"][1])
        kind = "signpost" if i == 0 else "cairn"
        anchors.append(
            LayoutAnchor(
                anchor_id=f"{kind}_{i+1}",
                kind=kind,
                xy=[round(min(w_m - 2.0, jx + 2.4), 2), round(min(h_m - 2.0, jy + 2.2), 2)],
                radius_m=0.8,
                yaw_deg=25.0 * (i + 1),
                label=f"Junction {i+1} {kind}",
            )
        )

    # 3. Route-aligned boardwalk & wet puddle along primary / secondary trails
    if carved_routes:
        r0 = carved_routes[0]
        i_bw = int(len(r0.xy_m) * 0.62)
        i_bw_n = min(len(r0.xy_m) - 1, i_bw + 4)
        yaw_bw = math.degrees(math.atan2(r0.xy_m[i_bw_n, 1] - r0.xy_m[i_bw, 1], r0.xy_m[i_bw_n, 0] - r0.xy_m[i_bw, 0]))
        anchors.append(
            LayoutAnchor(
                anchor_id="boardwalk_1",
                kind="boardwalk",
                xy=[round(float(r0.xy_m[i_bw, 0]), 2), round(float(r0.xy_m[i_bw, 1]), 2)],
                radius_m=1.8,
                yaw_deg=round(yaw_bw, 1),
                label="Trail Drainage Deck",
            )
        )
        i_pd = int(len(r0.xy_m) * 0.28)
        anchors.append(
            LayoutAnchor(
                anchor_id="puddle_1",
                kind="puddle",
                xy=[round(float(r0.xy_m[i_pd, 0]), 2), round(float(r0.xy_m[i_pd, 1]), 2)],
                radius_m=1.8,
                label="Trailside Puddle",
            )
        )

    # 4. Three off-trail tree groves + two boulder clusters framing the scene
    grove_pts = [(w_m * 0.18, h_m * 0.20), (w_m * 0.80, h_m * 0.22), (w_m * 0.78, h_m * 0.78)]
    for i, (gx, gy) in enumerate(grove_pts):
        anchors.append(
            LayoutAnchor(
                anchor_id=f"tree_grove_{i+1}",
                kind="tree_grove",
                xy=[round(gx, 2), round(gy, 2)],
                radius_m=min(8.5, w_m * 0.13),
                count=8,
                label=f"Conifer Grove {i+1}",
            )
        )

    boulder_pts = [(w_m * 0.34, h_m * 0.28), (w_m * 0.64, h_m * 0.68)]
    for i, (bx, by) in enumerate(boulder_pts):
        anchors.append(
            LayoutAnchor(
                anchor_id=f"boulder_cluster_{i+1}",
                kind="boulder_cluster",
                xy=[round(bx, 2), round(by, 2)],
                radius_m=3.8,
                count=5,
                label=f"Scree Cluster {i+1}",
            )
        )

    return anchors


def build_greybox_scene(
    plan: WorldPlan,
    dem_patch: DemPatch,
    anchors: list[LayoutAnchor],
    *,
    seed: int = 20261208,
    coarse_spacing_m: float = 0.40,
) -> SceneData:
    """Build a fast (< 0.15 s) Low-Poly Greybox SceneData with architectural proxy blockout."""
    gb_plan = WorldPlan.from_dict(plan.to_dict())
    gb_plan.spacing_m = float(coarse_spacing_m)
    gb_plan.micro_relief_m = 0.0

    prior = prepare_terrain_prior(
        dem_patch,
        target_spacing_m=float(coarse_spacing_m),
        micro_relief_m=0.0,
        seed=int(seed),
    )
    carved = carve_terrain(prior, gb_plan, np.random.default_rng(int(seed)))
    h = carved.heights_m
    sp = float(coarse_spacing_m)
    ny, nx = h.shape

    # High-contrast Greybox architectural shading: subtle elevation contour bands + bright ochre route ribbons!
    h_lo, h_hi = float(np.min(h)), float(np.max(h))
    h_norm = ((h - h_lo) / max(h_hi - h_lo, 1.0)).astype(np.float32)
    # 1-meter contour rings so the Agent immediately reads slopes & ridges in Greybox!
    contour_line = (np.abs(((h - h_lo) % 2.0) - 1.0) > 0.94).astype(np.float32)
    col = np.zeros((ny, nx, 3), dtype=np.float32)
    col[..., 0] = 0.42 + 0.18 * h_norm - 0.12 * contour_line
    col[..., 1] = 0.45 + 0.16 * h_norm - 0.12 * contour_line
    col[..., 2] = 0.42 + 0.15 * h_norm - 0.10 * contour_line

    # Paint carved route corridors vivid warm sand-ochre so trail topology pops in all 4 views
    on_route = np.clip(1.0 - (carved.edge_sdf_m + 0.05) / 0.45, 0.0, 1.0).astype(np.float32)
    route_col = np.array([0.82, 0.64, 0.28], dtype=np.float32)
    col = col * (1.0 - on_route[..., None]) + route_col * on_route[..., None]
    col = np.clip(col, 0.05, 0.95).astype(np.float32)
    rough = np.full((ny, nx), 0.85, dtype=np.float32)

    # Assemble color-coded Low-Poly Proxy Meshes grouped by semantic category!
    mesh_buckets: dict[str, tuple[list[np.ndarray], list[np.ndarray], bool, str]] = {}

    def _add_proxy(key: str, verts: np.ndarray, faces: np.ndarray, *, collision: bool, mat: str) -> None:
        if key not in mesh_buckets:
            mesh_buckets[key] = ([], [], collision, mat)
        v_list, f_list, _, _ = mesh_buckets[key]
        off = sum(len(v) for v in v_list)
        v_list.append(verts.astype(np.float32))
        f_list.append(faces.astype(np.int32) + off)

    for anc in anchors:
        ax, ay = float(anc.xy[0]), float(anc.xy[1])
        az = float(sample_bilinear(h, ax, ay, spacing=sp))
        yaw = math.radians(float(anc.yaw_deg))
        r = max(0.5, float(anc.radius_m))
        k = anc.kind

        if k == "tree_grove":
            # Low-poly green proxy cylinders representing grove footprint & approximate canopy height
            rng_g = np.random.default_rng(abs(hash(anc.anchor_id)) % (2**31))
            n_t = max(3, min(12, int(anc.count)))
            for _ in range(n_t):
                ang = float(rng_g.uniform(0.0, 2.0 * math.pi))
                rr = float(rng_g.uniform(0.0, r * 0.85))
                tx = float(np.clip(ax + rr * math.cos(ang), 1.0, gb_plan.width_m - 1.0))
                ty = float(np.clip(ay + rr * math.sin(ang), 1.0, gb_plan.height_m - 1.0))
                tz = float(sample_bilinear(h, tx, ty, spacing=sp))
                pv, pf = _proxy_prism(tx, ty, tz - 0.2, 1.05, 5.2, sides=6)
                _add_proxy("greybox_trees", pv, pf, collision=False, mat="foliage")
        elif k == "boulder_cluster":
            pv, pf = _proxy_prism(ax, ay, az - 0.25, max(0.7, r * 0.36), 1.35, sides=6)
            _add_proxy("greybox_rocks", pv, pf, collision=True, mat="rocks_slate")
        elif k == "puddle":
            pv, pf = _proxy_disc(ax, ay, az + 0.06, r, sides=16)
            _add_proxy("water_puddles", pv, pf, collision=False, mat="water")
        elif k == "mud":
            pv, pf = _proxy_disc(ax, ay, az + 0.05, r, sides=16)
            _add_proxy("greybox_mud", pv, pf, collision=False, mat="wood")
        elif k == "boardwalk":
            pv, pf = _proxy_box(ax, ay, az - 0.10, 3.6, 1.7, 0.24, yaw)
            _add_proxy("timber_boardwalk", pv, pf, collision=True, mat="wood")
        elif k == "camp":
            pv, pf = _proxy_disc(ax, ay, az + 0.05, r, sides=20)
            _add_proxy("camp_stone_pad", pv, pf, collision=False, mat="stone_pad")
        elif k == "supply_box":
            pv, pf = _proxy_box(ax, ay, az - 0.05, 0.70, 0.55, 0.55, yaw)
            _add_proxy("supply_box", pv, pf, collision=True, mat="supply_box_red")
        elif k == "signpost":
            pv, pf = _proxy_box(ax, ay, az - 0.15, 0.22, 0.22, 2.2, yaw)
            _add_proxy("trail_signposts", pv, pf, collision=True, mat="route")
        elif k == "cairn":
            pv, pf = _proxy_prism(ax, ay, az - 0.10, 0.55, 0.95, sides=6)
            _add_proxy("trail_cairns", pv, pf, collision=True, mat="rocks_cool")
        elif k == "fallen_log":
            pv, pf = _proxy_box(ax, ay, az - 0.10, 3.6, 0.42, 0.42, yaw)
            _add_proxy("fallen_logs", pv, pf, collision=True, mat="bark")

    meshes: dict[str, MeshData] = {}
    for key, (v_list, f_list, coll, mat) in mesh_buckets.items():
        meshes[key] = MeshData(
            name=key,
            points=np.vstack(v_list),
            faces=np.vstack(f_list),
            collision=coll,
            material_tag=mat,
        )

    return SceneData(
        scene_id=f"{gb_plan.plan_id}_greybox",
        world_plan=gb_plan,
        seed=int(seed),
        spacing_m=sp,
        width_m=float(gb_plan.width_m),
        height_m=float(gb_plan.height_m),
        base_heights_m=prior.base_heights_m,
        heights_m=h,
        edge_sdf_m=carved.edge_sdf_m,
        wear_field=carved.wear_field,
        slope_deg=carved.slope_deg,
        routes=carved.route_data,
        junctions=carved.junctions,
        meshes=meshes,
        instances={},
        rock_footprints=[],
        clearance_events=[],
        extra_grids={"terrain_colors": col, "terrain_roughness": rough},
        metadata={
            "phase": "greybox",
            "anchor_count": len(anchors),
            "anchors": [a.to_dict() for a in anchors],
        },
    )


def compose_multiview_sheet(
    view_items: list[tuple[str, Path]],
    out_path: str | Path,
    *,
    title: str = "LumiField Multi-View Layout Inspection",
) -> Path:
    """Compose up to 4 rendered views into a crisp labeled 2x2 contact sheet JPEG."""
    imgs: list[tuple[str, Image.Image]] = []
    for label, p in view_items[:4]:
        if p.is_file():
            with Image.open(p) as im:
                imgs.append((label, im.convert("RGB").copy()))
    if not imgs:
        raise RuntimeError("No rendered view images available to compose multi-view sheet")

    tw, th = imgs[0][1].size
    pad = 8
    header_h = 34
    label_h = 22
    cols = 2
    rows = 2 if len(imgs) > 2 else 1
    W = cols * tw + (cols + 1) * pad
    H = header_h + rows * (th + label_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (W, H), (14, 18, 24))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad + 4, 10), title, fill=(235, 240, 248))

    for idx, (label, im) in enumerate(imgs):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = header_h + pad + r * (th + label_h + pad)
        if im.size != (tw, th):
            im = im.resize((tw, th), Image.Resampling.BILINEAR)
        draw.rectangle([x0, y0, x0 + tw, y0 + label_h], fill=(24, 30, 42))
        draw.text((x0 + 8, y0 + 5), label, fill=(130, 196, 255))
        sheet.paste(im, (x0, y0 + label_h))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, quality=90)
    return dest
