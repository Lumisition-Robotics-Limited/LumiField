"""Standalone optional dual-layer OpenUSD exporter and pxr stage verifier.

Zero bpy, zero mathutils, zero Isaac Sim, and zero external texture dependencies.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from ..schema import CheckResult, InstanceLayer, SceneData

TAU = 2.0 * math.pi

_PXR_IMPORT_ERROR = (
    "OpenUSD (pxr) is required for USD export. "
    "Install with `pip install lumifield[usd]` or run in a Python environment with pxr."
)


def _require_pxr() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Lazily import OpenUSD pxr modules or raise a helpful ImportError."""
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    except ImportError as exc:
        raise ImportError(_PXR_IMPORT_ERROR) from exc
    return Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


def _sanitize_prim_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(name).strip())
    if not cleaned:
        return "Prim"
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned


def _quat_from_euler_xyz(Gf: Any, rx: float, ry: float, rz: float) -> Any:
    """Return Gf.Quath (w, x, y, z) from XYZ Euler angles in radians."""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return Gf.Quath(float(w), float(x), float(y), float(z))


def _make_solid_material(
    UsdShade: Any,
    Sdf: Any,
    Gf: Any,
    stage: Any,
    path: str,
    color_lin: tuple[float, float, float],
    roughness: float = 0.80,
    metallic: float = 0.0,
    ior: float = 1.45,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.12,
) -> Any:
    """Create a self-contained UsdPreviewSurface material with zero external textures."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    t = Sdf.ValueTypeNames
    sh.CreateInput("diffuseColor", t.Color3f).Set(Gf.Vec3f(*[float(c) for c in color_lin]))
    sh.CreateInput("roughness", t.Float).Set(float(roughness))
    sh.CreateInput("metallic", t.Float).Set(float(metallic))
    sh.CreateInput("ior", t.Float).Set(float(ior))
    if clearcoat > 0.0:
        sh.CreateInput("clearcoat", t.Float).Set(float(clearcoat))
        sh.CreateInput("clearcoatRoughness", t.Float).Set(float(clearcoat_roughness))
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", t.Token))
    return mat


def _make_vertex_pbr_material(
    UsdShade: Any,
    Sdf: Any,
    Gf: Any,
    stage: Any,
    path: str,
) -> Any:
    """Create a self-contained UsdPreviewSurface driven by per-vertex displayColor & roughness primvars."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    t = Sdf.ValueTypeNames

    col_reader = UsdShade.Shader.Define(stage, f"{path}/DisplayColorReader")
    col_reader.CreateIdAttr("UsdPrimvarReader_float3")
    col_reader.CreateInput("varname", t.Token).Set("displayColor")
    col_reader.CreateInput("fallback", t.Float3).Set(Gf.Vec3f(0.27, 0.21, 0.14))
    sh.CreateInput("diffuseColor", t.Color3f).ConnectToSource(col_reader.CreateOutput("result", t.Float3))

    rough_reader = UsdShade.Shader.Define(stage, f"{path}/RoughnessReader")
    rough_reader.CreateIdAttr("UsdPrimvarReader_float")
    rough_reader.CreateInput("varname", t.Token).Set("surfaceRoughness")
    rough_reader.CreateInput("fallback", t.Float).Set(0.86)
    sh.CreateInput("roughness", t.Float).ConnectToSource(rough_reader.CreateOutput("result", t.Float))

    sh.CreateInput("metallic", t.Float).Set(0.0)
    sh.CreateInput("ior", t.Float).Set(1.42)
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", t.Token))
    return mat


def _build_default_materials(UsdShade: Any, Sdf: Any, Gf: Any, stage: Any) -> dict[str, Any]:
    specs: dict[str, dict[str, Any]] = {
        "ground": {"color_lin": (0.28, 0.22, 0.15), "roughness": 0.88, "ior": 1.42},
        "rock": {"color_lin": (0.31, 0.26, 0.21), "roughness": 0.85, "ior": 1.50},
        "rocks_buff": {"color_lin": (0.37, 0.29, 0.21), "roughness": 0.86, "ior": 1.50},
        "rocks_slate": {"color_lin": (0.19, 0.20, 0.19), "roughness": 0.82, "ior": 1.52},
        "rocks_cool": {"color_lin": (0.27, 0.26, 0.24), "roughness": 0.84, "ior": 1.50},
        "bedrock": {"color_lin": (0.29, 0.24, 0.19), "roughness": 0.88, "ior": 1.52},
        "bedrock_strata": {"color_lin": (0.115, 0.105, 0.095), "roughness": 0.92, "ior": 1.50},
        "stepover_rock": {"color_lin": (0.34, 0.28, 0.21), "roughness": 0.86, "ior": 1.48},
        "wood": {"color_lin": (0.21, 0.135, 0.075), "roughness": 0.88, "ior": 1.45},
        "water": {
            "color_lin": (0.04, 0.085, 0.105),
            "roughness": 0.045,
            "ior": 1.33,
            "clearcoat": 0.95,
            "clearcoat_roughness": 0.03,
        },
        "stone_pad": {"color_lin": (0.32, 0.30, 0.27), "roughness": 0.82, "ior": 1.50},
        "supply_box_red": {
            "color_lin": (0.68, 0.09, 0.075),
            "roughness": 0.42,
            "metallic": 0.08,
            "ior": 1.48,
        },
        "ice": {
            "color_lin": (0.58, 0.76, 0.88),
            "roughness": 0.16,
            "ior": 1.31,
            "clearcoat": 0.82,
            "clearcoat_roughness": 0.07,
        },
        "snow": {"color_lin": (0.80, 0.84, 0.90), "roughness": 0.64, "ior": 1.32},
        "foliage": {"color_lin": (0.055, 0.145, 0.062), "roughness": 0.72, "ior": 1.40},
        "shrub_foliage": {"color_lin": (0.105, 0.175, 0.068), "roughness": 0.76, "ior": 1.40},
        "tussock_grass": {"color_lin": (0.15, 0.21, 0.072), "roughness": 0.74, "ior": 1.40},
        "bark": {"color_lin": (0.17, 0.115, 0.072), "roughness": 0.91, "ior": 1.45},
        "route": {"color_lin": (0.08, 0.62, 0.76), "roughness": 0.48, "ior": 1.40},
    }
    mats = {
        tag: _make_solid_material(UsdShade, Sdf, Gf, stage, f"/World/Looks/{tag}", **cfg)
        for tag, cfg in specs.items()
    }
    mats["ground_pbr"] = _make_vertex_pbr_material(UsdShade, Sdf, Gf, stage, "/World/Looks/ground_pbr")
    return mats


def _resolve_material(materials: dict[str, Any], tag: str, fallback: str = "rock") -> Any:
    norm = str(tag).strip().lower()
    if norm in materials:
        return materials[norm]
    for key in materials:
        if key in norm:
            return materials[key]
    return materials[fallback]


def _author_mesh(
    pxr_mods: tuple[Any, ...],
    stage: Any,
    path: str,
    pts: np.ndarray,
    faces: np.ndarray,
    mat: Any = None,
    uv: np.ndarray | None = None,
    uv_interp: str | None = None,
    normals: np.ndarray | None = None,
    collision: bool = False,
    static_friction: float | None = None,
    dynamic_friction: float | None = None,
    double_sided: bool = False,
) -> Any:
    Gf, Sdf, _Usd, UsdGeom, UsdPhysics, UsdShade, Vt = pxr_mods
    pts_arr = np.ascontiguousarray(pts, dtype=np.float32)
    faces_arr = np.ascontiguousarray(faces, dtype=np.int32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    if len(pts_arr) == 0 or len(faces_arr) == 0:
        return mesh

    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts_arr))
    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray.FromNumpy(np.full(len(faces_arr), 3, dtype=np.int32))
    )
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces_arr.ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pmin = pts_arr.min(axis=0).tolist()
    pmax = pts_arr.max(axis=0).tolist()
    mesh.CreateExtentAttr([Gf.Vec3f(*pmin), Gf.Vec3f(*pmax)])

    if double_sided:
        mesh.CreateDoubleSidedAttr(True)
    if normals is not None:
        nrm_arr = np.ascontiguousarray(normals, dtype=np.float32)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(nrm_arr))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if uv is not None:
        uv_raw = np.asarray(uv, dtype=np.float32)
        uv_flat = np.ascontiguousarray(uv_raw.reshape(-1, 2), dtype=np.float32)
        interp = uv_interp
        if interp is None:
            if len(uv_flat) == len(pts_arr):
                interp = UsdGeom.Tokens.vertex
            elif len(uv_flat) == len(faces_arr) * 3:
                interp = UsdGeom.Tokens.faceVarying
            else:
                interp = UsdGeom.Tokens.vertex
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interp)
        pv.Set(Vt.Vec2fArray.FromNumpy(uv_flat))
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    if collision:
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
        if static_friction is not None or dynamic_friction is not None:
            pmat = UsdPhysics.MaterialAPI.Apply(prim)
            if static_friction is not None:
                pmat.CreateStaticFrictionAttr(float(static_friction))
            if dynamic_friction is not None:
                pmat.CreateDynamicFrictionAttr(float(dynamic_friction))
    return mesh


# ---------------------------------------------------------------------------
# Lightweight Procedural Prototype Geometry (Pure NumPy, Zero External Assets)
# ---------------------------------------------------------------------------


def _make_cylinder_mesh(
    radius_bottom: float,
    radius_top: float,
    height: float,
    sides: int = 8,
    z_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, TAU, sides, endpoint=False)
    pts: list[tuple[float, float, float]] = []
    for a in angles:
        pts.append((math.cos(a) * radius_bottom, math.sin(a) * radius_bottom, z_offset))
    for a in angles:
        pts.append((math.cos(a) * radius_top, math.sin(a) * radius_top, z_offset + height))
    pts.append((0.0, 0.0, z_offset))
    pts.append((0.0, 0.0, z_offset + height))
    faces: list[tuple[int, int, int]] = []
    bot_c = 2 * sides
    top_c = 2 * sides + 1
    for j in range(sides):
        k = (j + 1) % sides
        faces.append((j, k, sides + k))
        faces.append((j, sides + k, sides + j))
        faces.append((bot_c, k, j))
        faces.append((top_c, sides + j, sides + k))
    return np.asarray(pts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _make_conifer_canopy_mesh(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Multi-whorl organic drooping alpine conifer crown mesh (visual-only, zero collision)."""
    rng = np.random.default_rng(seed)
    pts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    offset = 0
    sides = 12
    base_angles = np.linspace(0.0, TAU, sides, endpoint=False)
    lean_x = float(rng.uniform(-0.14, 0.14))
    lean_y = float(rng.uniform(-0.14, 0.14))
    tiers = [
        (0.95, 2.35, float(rng.uniform(1.30, 1.62)), 0.18),
        (1.80, 3.25, float(rng.uniform(1.08, 1.32)), 0.16),
        (2.65, 4.15, float(rng.uniform(0.84, 1.05)), 0.14),
        (3.55, 5.05, float(rng.uniform(0.58, 0.76)), 0.11),
        (4.40, 6.05, float(rng.uniform(0.32, 0.46)), 0.07),
    ]
    for t_idx, (z_base, z_apex, rad, droop) in enumerate(tiers):
        twist = float(rng.uniform(0.0, TAU))
        angles = base_angles + twist
        cx = lean_x * (t_idx / 4.0)
        cy = lean_y * (t_idx / 4.0)
        ring: list[tuple[float, float, float]] = []
        for j, a in enumerate(angles):
            # Alternate long bough tips and indented branch notches for organic silhouette
            scallop = float(rng.uniform(0.96, 1.16)) if (j % 2 == 0) else float(rng.uniform(0.62, 0.78))
            r_j = rad * scallop
            z_j = z_base - droop * (1.0 if (j % 2 == 0) else 0.25) + float(rng.uniform(-0.06, 0.06))
            ring.append((cx + math.cos(a) * r_j, cy + math.sin(a) * r_j, z_j))
        ring.append((cx, cy, z_base + 0.08))
        ring.append((cx + lean_x * 0.25, cy + lean_y * 0.25, z_apex))
        f: list[tuple[int, int, int]] = []
        for j in range(sides):
            k = (j + 1) % sides
            f.append((j, k, sides + 1))
            f.append((sides, k, j))
        pts_list.append(np.asarray(ring, dtype=np.float32))
        faces_list.append(np.asarray(f, dtype=np.int32) + offset)
        offset += len(ring)
    return np.vstack(pts_list), np.vstack(faces_list)


def _make_shrub_mesh(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Low-poly faceted bush/krummholz dome."""
    rng = np.random.default_rng(seed)
    sides = 7
    angles = np.linspace(0.0, TAU, sides, endpoint=False) + rng.uniform(-0.15, 0.15, sides)
    r_mid = rng.uniform(0.32, 0.48, sides)
    pts: list[tuple[float, float, float]] = []
    for a, r in zip(angles, r_mid):
        pts.append((math.cos(a) * r * 0.75, math.sin(a) * r * 0.75, 0.0))
    for a, r in zip(angles, r_mid):
        pts.append((math.cos(a) * r, math.sin(a) * r, float(rng.uniform(0.24, 0.36))))
    pts.append((0.0, 0.0, float(rng.uniform(0.46, 0.62))))
    faces: list[tuple[int, int, int]] = []
    top_idx = 2 * sides
    for j in range(sides):
        k = (j + 1) % sides
        faces.append((j, k, sides + k))
        faces.append((j, sides + k, sides + j))
        faces.append((sides + j, sides + k, top_idx))
    return np.asarray(pts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _make_tussock_mesh(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Arching multi-blade sedge/grass tuft."""
    rng = np.random.default_rng(seed)
    n_blades = 10
    pts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    off = 0
    for i in range(n_blades):
        az = i * TAU / n_blades + float(rng.uniform(-0.25, 0.25))
        dx, dy = math.cos(az), math.sin(az)
        px, py = -dy, dx
        h = float(rng.uniform(0.14, 0.26))
        reach = h * float(rng.uniform(0.7, 1.15))
        w = 0.012
        blade = np.array(
            [
                (px * w, py * w, 0.0),
                (-px * w, -py * w, 0.0),
                (dx * reach * 0.45 + px * w * 0.6, dy * reach * 0.45 + py * w * 0.6, h * 0.65),
                (dx * reach * 0.45 - px * w * 0.6, dy * reach * 0.45 - py * w * 0.6, h * 0.65),
                (dx * reach, dy * reach, h * 0.72),
            ],
            dtype=np.float32,
        )
        f = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32) + off
        pts_list.append(blade)
        faces_list.append(f)
        off += 5
    return np.vstack(pts_list), np.vstack(faces_list)


def _make_pebble_mesh(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Low-poly angular scree/pebble mesh (~1 m unit diameter, scaled by instancer)."""
    rng = np.random.default_rng(seed)
    n = 6
    ang = np.linspace(0.0, TAU, n, endpoint=False) + rng.uniform(-0.2, 0.2, n)
    rad = rng.uniform(0.36, 0.54, n)
    pts: list[tuple[float, float, float]] = []
    for z, sc in ((-0.36, 0.70), (0.04, 1.0), (0.38, 0.60)):
        for a, r in zip(ang, rad):
            pts.append((math.cos(a) * r * sc, math.sin(a) * r * sc, z + float(rng.uniform(-0.06, 0.06))))
    pts.append((0.0, 0.0, -0.44))
    pts.append((0.0, 0.0, 0.46))
    faces: list[tuple[int, int, int]] = []
    for lv in range(2):
        lo, hi = lv * n, (lv + 1) * n
        for j in range(n):
            k = (j + 1) % n
            faces.append((lo + j, lo + k, hi + k))
            faces.append((lo + j, hi + k, hi + j))
    for j in range(n):
        k = (j + 1) % n
        faces.append((3 * n, k, j))
        faces.append((3 * n + 1, 2 * n + j, 2 * n + k))
    return np.asarray(pts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _make_twig_mesh(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight bent fallen twig mesh."""
    rng = np.random.default_rng(seed)
    ln = float(rng.uniform(0.16, 0.30))
    w = float(rng.uniform(0.008, 0.014))
    bend = float(rng.uniform(-0.02, 0.02))
    pts = np.array(
        [
            (-0.5 * ln, -w, 0.0),
            (-0.5 * ln, w, 0.0),
            (0.0, bend - w * 0.8, 0.012),
            (0.0, bend + w * 0.8, 0.012),
            (0.5 * ln, -w * 0.4, 0.004),
            (0.5 * ln, w * 0.4, 0.004),
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]], dtype=np.int32)
    return pts, faces


def _author_point_instancer(
    pxr_mods: tuple[Any, ...],
    stage: Any,
    path: str,
    proto_paths: list[str],
    layer: InstanceLayer,
) -> Any:
    Gf, Sdf, _Usd, UsdGeom, _UsdPhysics, _UsdShade, Vt = pxr_mods
    pi = UsdGeom.PointInstancer.Define(stage, path)
    pi.GetPrototypesRel().SetTargets([Sdf.Path(p) for p in proto_paths])

    pos = np.ascontiguousarray(layer.positions, dtype=np.float32)
    rot = np.asarray(layer.rotations_xyz, dtype=np.float64)
    scl = np.ascontiguousarray(layer.scales, dtype=np.float32)
    n_protos = max(1, len(proto_paths))
    pids = np.ascontiguousarray(np.mod(np.asarray(layer.proto_ids, dtype=np.int32), n_protos), dtype=np.int32)

    pi.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(pids))
    pi.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(pos))
    quats = [_quat_from_euler_xyz(Gf, float(rx), float(ry), float(rz)) for rx, ry, rz in rot]
    pi.CreateOrientationsAttr(Vt.QuathArray(quats))
    pi.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(scl))
    return pi


def _author_terrain(
    pxr_mods: tuple[Any, ...],
    stage: Any,
    scene: SceneData,
    ground_mat: Any,
) -> Any:
    heights = np.asarray(scene.heights_m, dtype=np.float32)
    ny, nx = heights.shape
    xs = np.linspace(0.0, float(scene.width_m), nx, dtype=np.float32)
    ys = np.linspace(0.0, float(scene.height_m), ny, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    points = np.stack((X, Y, heights), axis=-1).reshape(-1, 3).astype(np.float32)

    a = np.arange(ny * nx, dtype=np.int32).reshape(ny, nx)[:-1, :-1].ravel()
    faces = np.column_stack((a, a + 1, a + nx, a + nx + 1, a + nx, a + 1)).reshape(-1, 3)

    dy, dx = np.gradient(heights.astype(np.float64), float(scene.spacing_m))
    normals = np.stack((-dx, -dy, np.ones_like(dx)), axis=-1)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)

    u = X.ravel() / max(float(scene.width_m), 1e-6)
    v = Y.ravel() / max(float(scene.height_m), 1e-6)
    uv = np.column_stack((u, v)).astype(np.float32)

    mesh = _author_mesh(
        pxr_mods,
        stage,
        "/World/Physics/Terrain",
        points,
        faces,
        mat=ground_mat,
        uv=uv,
        uv_interp=pxr_mods[3].Tokens.vertex,
        normals=normals.reshape(-1, 3).astype(np.float32),
        collision=True,
        static_friction=0.80,
        dynamic_friction=0.70,
    )

    # Attach baked 5-layer PBR vertex colors & roughness primvars if present (0 external textures!)
    _Gf, Sdf, _Usd, UsdGeom, UsdPhysics, UsdShade, Vt = pxr_mods
    t_colors = scene.extra_grids.get("terrain_colors")
    if t_colors is not None:
        c_arr = np.ascontiguousarray(t_colors, dtype=np.float32).reshape(-1, 3)
        if len(c_arr) == len(points):
            dc_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
            )
            dc_pv.Set(Vt.Vec3fArray.FromNumpy(c_arr))
    t_rough = scene.extra_grids.get("terrain_roughness")
    if t_rough is not None:
        r_arr = np.ascontiguousarray(t_rough, dtype=np.float32).ravel()
        if len(r_arr) == len(points):
            r_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "surfaceRoughness", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
            )
            r_pv.Set(Vt.FloatArray.FromNumpy(r_arr))

    # Bind spatially varying PhysX 5 friction subsets (mu = 0.18..0.80) per surface class
    # using materialPurpose="physics" so visual vertex PBR shading stays intact.
    surf_grid = scene.extra_grids.get("surface_class")
    if surf_grid is not None:
        surf_arr = np.asarray(surf_grid, dtype=np.uint8)
        if surf_arr.shape == heights.shape and ny >= 2 and nx >= 2:
            class_defaults: dict[int, tuple[str, float]] = {
                0: ("compacted_earth", 0.78),
                1: ("loose_gravel_scree", 0.54),
                2: ("wet_mud_mire", 0.22),
                3: ("standing_water_puddle", 0.24),
                4: ("moss_meadow", 0.64),
                5: ("alpine_snow", 0.36),
                6: ("forest_humus", 0.66),
            }
            cls_quad = surf_arr[:-1, :-1].ravel()
            cls_tri = np.repeat(cls_quad, 2)
            mu_grid = scene.extra_grids.get("friction_mu")
            mu_quad: np.ndarray | None = None
            if mu_grid is not None:
                mu_arr = np.asarray(mu_grid, dtype=np.float32)
                if mu_arr.shape == heights.shape:
                    mu_quad = (
                        0.25
                        * (
                            mu_arr[:-1, :-1]
                            + mu_arr[:-1, 1:]
                            + mu_arr[1:, :-1]
                            + mu_arr[1:, 1:]
                        )
                    ).ravel()

            created_subsets = 0
            for cls_id_np in np.unique(cls_quad):
                cls_id = int(cls_id_np)
                cname, fallback_mu = class_defaults.get(cls_id, (f"class_{cls_id}", 0.65))
                tri_indices = np.flatnonzero(cls_tri == cls_id).astype(np.int32)
                if len(tri_indices) == 0:
                    continue
                if mu_quad is not None:
                    q_mask = cls_quad == cls_id
                    static_mu = round(float(np.clip(np.mean(mu_quad[q_mask]), 0.18, 0.80)), 3)
                else:
                    static_mu = fallback_mu
                dynamic_mu = round(max(0.15, static_mu * 0.88), 3)

                pmat = UsdShade.Material.Define(stage, f"/World/Looks/Physics_{cname}")
                phys_api = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
                phys_api.CreateStaticFrictionAttr(float(static_mu))
                phys_api.CreateDynamicFrictionAttr(float(dynamic_mu))
                phys_api.CreateRestitutionAttr(0.05)

                subset = UsdGeom.Subset.CreateGeomSubset(
                    mesh,
                    f"PhysicsMat_{cname}",
                    UsdGeom.Tokens.face,
                    Vt.IntArray.FromNumpy(tri_indices),
                    familyName=UsdShade.Tokens.materialBind,
                )
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(
                    pmat,
                    UsdShade.Tokens.weakerThanDescendants,
                    "physics",
                )
                created_subsets += 1

            if created_subsets > 0:
                UsdGeom.Subset.SetFamilyType(
                    mesh, UsdShade.Tokens.materialBind, UsdGeom.Tokens.nonOverlapping
                )
    return mesh


def _author_terrain_skirt(
    pxr_mods: tuple[Any, ...],
    stage: Any,
    scene: SceneData,
    skirt_mat: Any,
) -> Any:
    """Author a zero-collision geological cross-section skirt closing the 4 terrain sides."""
    heights = np.asarray(scene.heights_m, dtype=np.float32)
    ny, nx = heights.shape
    xs = np.linspace(0.0, float(scene.width_m), nx, dtype=np.float32)
    ys = np.linspace(0.0, float(scene.height_m), ny, dtype=np.float32)
    z_floor = float(np.min(heights)) - max(2.2, 0.12 * float(np.ptp(heights)))

    # Walk perimeter CCW: South (y=0, x: 0->nx-1), East (x=nx-1, y: 0->ny-1),
    # North (y=ny-1, x: nx-1->0), West (x=0, y: ny-1->0)
    perim_xy_z: list[tuple[float, float, float]] = []
    for ix in range(nx):
        perim_xy_z.append((float(xs[ix]), float(ys[0]), float(heights[0, ix])))
    for iy in range(1, ny):
        perim_xy_z.append((float(xs[nx - 1]), float(ys[iy]), float(heights[iy, nx - 1])))
    for ix in range(nx - 2, -1, -1):
        perim_xy_z.append((float(xs[ix]), float(ys[ny - 1]), float(heights[ny - 1, ix])))
    for iy in range(ny - 2, 0, -1):
        perim_xy_z.append((float(xs[0]), float(ys[iy]), float(heights[iy, 0])))

    n = len(perim_xy_z)
    pts: list[tuple[float, float, float]] = []
    for x, y, z in perim_xy_z:
        pts.append((x, y, z))
    for x, y, _z in perim_xy_z:
        pts.append((x, y, z_floor))

    faces: list[tuple[int, int, int]] = []
    for i in range(n):
        j = (i + 1) % n
        top_i, top_j = i, j
        bot_i, bot_j = n + i, n + j
        # Outward-facing side quad split into 2 CCW triangles
        faces.append((top_i, bot_i, bot_j))
        faces.append((top_i, bot_j, top_j))

    # Solid bottom cap (4 corners at z_floor) so undersides are completely sealed
    b0 = len(pts)
    pts.extend(
        [
            (0.0, 0.0, z_floor),
            (float(scene.width_m), 0.0, z_floor),
            (float(scene.width_m), float(scene.height_m), z_floor),
            (0.0, float(scene.height_m), z_floor),
        ]
    )
    faces.append((b0, b0 + 3, b0 + 2))
    faces.append((b0, b0 + 2, b0 + 1))

    return _author_mesh(
        pxr_mods,
        stage,
        "/World/Visual/Meshes/terrain_skirt",
        np.asarray(pts, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        mat=skirt_mat,
        collision=False,
    )


def _select_visual_proto_builder(name: str, category: str) -> tuple[Any, str, bool]:
    key = f"{name} {category}".lower()
    if "shrub" in key or "bush" in key or "krummholz" in key:
        return _make_shrub_mesh, "shrub_foliage", False
    if "tussock" in key or "grass" in key or "sedge" in key:
        return _make_tussock_mesh, "tussock_grass", True
    if "twig" in key or "branch" in key or "stick" in key:
        return _make_twig_mesh, "wood", True
    if "pebble" in key or "scree" in key or "stone" in key or "rock" in key:
        return _make_pebble_mesh, "rocks_buff", False
    return _make_pebble_mesh, "foliage", False


def export_usd(scene: SceneData, out_path: str | Path) -> Path:
    """Export SceneData into a self-contained dual-layer OpenUSD stage (.usdc or .usda)."""
    pxr_mods = _require_pxr()
    Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt = pxr_mods

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    stage = Usd.Stage.CreateNew(str(out))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # Physics Scene (Z-down gravity)
    phys_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    phys_scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    phys_scene.CreateGravityMagnitudeAttr(9.81)

    # Scopes
    UsdGeom.Scope.Define(stage, "/World/Looks")
    UsdGeom.Scope.Define(stage, "/World/Prototypes")
    UsdGeom.Scope.Define(stage, "/World/Prototypes/Rigid")
    UsdGeom.Scope.Define(stage, "/World/Prototypes/Visual")
    UsdGeom.Scope.Define(stage, "/World/Physics")
    UsdGeom.Scope.Define(stage, "/World/Physics/Obstacles")
    UsdGeom.Scope.Define(stage, "/World/Physics/RigidInstances")
    UsdGeom.Scope.Define(stage, "/World/Visual")
    UsdGeom.Scope.Define(stage, "/World/Visual/Meshes")
    UsdGeom.Scope.Define(stage, "/World/Visual/Canopy")
    UsdGeom.Scope.Define(stage, "/World/Visual/Ecology")
    UsdGeom.Scope.Define(stage, "/World/Routes")

    materials = _build_default_materials(UsdShade, Sdf, Gf, stage)

    # 1. Physics Terrain (vertex-baked 5-layer PBR if available, else solid fallback)
    has_pbr = "terrain_colors" in scene.extra_grids
    _author_terrain(pxr_mods, stage, scene, materials["ground_pbr"] if has_pbr else materials["ground"])
    # Visual-only geological block skirt closing all 4 sides cleanly down to z_floor
    _author_terrain_skirt(pxr_mods, stage, scene, materials["bedrock_strata"])

    # 2. Meshes split strictly into Physics Obstacles vs Visual Meshes
    for raw_name, mesh_data in scene.meshes.items():
        safe_name = _sanitize_prim_name(raw_name)
        if raw_name.lower() in materials:
            mat = materials[raw_name.lower()]
        else:
            mat = _resolve_material(materials, mesh_data.material_tag, fallback="rock")
        if mesh_data.collision:
            _author_mesh(
                pxr_mods,
                stage,
                f"/World/Physics/Obstacles/{safe_name}",
                mesh_data.points,
                mesh_data.faces,
                mat=mat,
                uv=mesh_data.uv,
                collision=True,
                static_friction=mesh_data.static_friction,
                dynamic_friction=mesh_data.dynamic_friction,
            )
        else:
            _author_mesh(
                pxr_mods,
                stage,
                f"/World/Visual/Meshes/{safe_name}",
                mesh_data.points,
                mesh_data.faces,
                mat=mat,
                uv=mesh_data.uv,
                collision=False,
            )

    # 3. Instanced layers split strictly into RigidInstances vs Visual Ecology/Canopy
    base_seed = int(scene.seed)
    for layer_idx, (raw_name, layer) in enumerate(scene.instances.items()):
        if len(layer.positions) == 0:
            continue
        safe_name = _sanitize_prim_name(raw_name)
        pids = np.asarray(layer.proto_ids, dtype=np.int32)
        n_protos = max(1, min(8, int(pids.max()) + 1 if pids.size > 0 and int(pids.max()) >= 0 else 1))

        if layer.collision:
            proto_root = f"/World/Prototypes/Rigid/{safe_name}"
            UsdGeom.Scope.Define(stage, proto_root)
            rigid_proto_paths: list[str] = []
            for k in range(n_protos):
                r_bot = 0.16 + 0.02 * (k % 3)
                r_top = r_bot * 0.45
                h_trunk = 4.8 + 0.6 * (k % 3)
                t_pts, t_faces = _make_cylinder_mesh(r_bot, r_top, h_trunk, sides=8, z_offset=-0.15)
                ppath = f"{proto_root}/Proto_{k}"
                _author_mesh(
                    pxr_mods,
                    stage,
                    ppath,
                    t_pts,
                    t_faces,
                    mat=materials["bark"],
                    collision=True,
                    static_friction=0.75,
                    dynamic_friction=0.65,
                )
                rigid_proto_paths.append(ppath)

            _author_point_instancer(
                pxr_mods,
                stage,
                f"/World/Physics/RigidInstances/{safe_name}",
                rigid_proto_paths,
                layer,
            )

            # Separated zero-collision visual canopy for live tree layers
            lname = raw_name.lower()
            lcat = layer.category.lower()
            if ("tree" in lname or "conifer" in lname or "tree" in lcat) and "snag" not in lname:
                canopy_root = f"/World/Prototypes/Visual/{safe_name}_Canopy"
                UsdGeom.Scope.Define(stage, canopy_root)
                canopy_paths: list[str] = []
                for k in range(n_protos):
                    c_pts, c_faces = _make_conifer_canopy_mesh(base_seed + layer_idx * 97 + k)
                    cpath = f"{canopy_root}/Proto_{k}"
                    _author_mesh(
                        pxr_mods,
                        stage,
                        cpath,
                        c_pts,
                        c_faces,
                        mat=materials["foliage"],
                        collision=False,
                    )
                    canopy_paths.append(cpath)
                _author_point_instancer(
                    pxr_mods,
                    stage,
                    f"/World/Visual/Canopy/{safe_name}",
                    canopy_paths,
                    layer,
                )
        else:
            proto_root = f"/World/Prototypes/Visual/{safe_name}"
            UsdGeom.Scope.Define(stage, proto_root)
            builder, mat_tag, dbl = _select_visual_proto_builder(raw_name, layer.category)
            vmat = _resolve_material(materials, mat_tag, fallback="foliage")
            vis_proto_paths: list[str] = []
            for k in range(n_protos):
                v_pts, v_faces = builder(base_seed + layer_idx * 131 + k)
                ppath = f"{proto_root}/Proto_{k}"
                _author_mesh(
                    pxr_mods,
                    stage,
                    ppath,
                    v_pts,
                    v_faces,
                    mat=vmat,
                    collision=False,
                    double_sided=dbl,
                )
                vis_proto_paths.append(ppath)
            _author_point_instancer(
                pxr_mods,
                stage,
                f"/World/Visual/Ecology/{safe_name}",
                vis_proto_paths,
                layer,
            )

    # 4. Route Guide Curves (visual metadata only, zero collision)
    for route in scene.routes:
        xy = np.asarray(route.xy_m, dtype=np.float32)
        z = np.asarray(route.z_m, dtype=np.float32)
        if len(xy) < 2:
            continue
        safe_name = _sanitize_prim_name(route.name)
        curve = UsdGeom.BasisCurves.Define(stage, f"/World/Routes/{safe_name}")
        pts3 = np.column_stack((xy[:, 0], xy[:, 1], z + 0.05)).astype(np.float32)
        curve.CreateTypeAttr(UsdGeom.Tokens.linear)
        curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        curve.CreateCurveVertexCountsAttr(Vt.IntArray([len(pts3)]))
        curve.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts3))
        curve.CreateWidthsAttr(Vt.FloatArray([0.08]))
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        pmin = pts3.min(axis=0).tolist()
        pmax = pts3.max(axis=0).tolist()
        curve.CreateExtentAttr([Gf.Vec3f(*pmin), Gf.Vec3f(*pmax)])
        UsdShade.MaterialBindingAPI.Apply(curve.GetPrim()).Bind(materials["route"])

    stage.GetRootLayer().Save()
    return out


def verify_usd(usd_path: str | Path) -> CheckResult:
    """Re-open an exported OpenUSD stage with pxr and audit conventions & dual-layer isolation."""
    _Gf, Sdf, Usd, UsdGeom, UsdPhysics, _UsdShade, _Vt = _require_pxr()

    path = Path(usd_path)
    if not path.is_file():
        return CheckResult(
            name="usd_stage_audit",
            status="failed",
            message=f"USD file does not exist: {path}",
            metrics={"usd_path": str(path)},
        )

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        return CheckResult(
            name="usd_stage_audit",
            status="failed",
            message=f"Failed to open USD stage: {path}",
            metrics={"usd_path": str(path)},
        )

    errors: list[str] = []

    # 1. Stage upAxis & metersPerUnit
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    if up_axis != str(UsdGeom.Tokens.z):
        errors.append(f"Expected upAxis 'Z', got '{up_axis}'")
    if abs(meters_per_unit - 1.0) >= 1e-6:
        errors.append(f"Expected metersPerUnit 1.0, got {meters_per_unit}")

    # 2. defaultPrim == /World
    default_prim = stage.GetDefaultPrim()
    default_prim_path = str(default_prim.GetPath()) if default_prim and default_prim.IsValid() else None
    if default_prim_path != "/World":
        errors.append(f"Expected defaultPrim '/World', got '{default_prim_path}'")

    # 3. /World/Physics/Terrain exists, valid UsdGeom.Mesh with finite points & UsdPhysics.CollisionAPI
    terrain_prim = stage.GetPrimAtPath("/World/Physics/Terrain")
    terrain_vert_count = 0
    terrain_has_collision = False
    if not terrain_prim or not terrain_prim.IsValid():
        errors.append("Missing required prim /World/Physics/Terrain")
    elif not terrain_prim.IsA(UsdGeom.Mesh):
        errors.append("/World/Physics/Terrain is not a UsdGeom.Mesh")
    else:
        tmesh = UsdGeom.Mesh(terrain_prim)
        pts_attr = tmesh.GetPointsAttr().Get()
        if pts_attr is None or len(pts_attr) < 3:
            errors.append("/World/Physics/Terrain has empty or degenerate points")
        else:
            pts_np = np.asarray(pts_attr, dtype=np.float64)
            terrain_vert_count = int(len(pts_np))
            if not np.all(np.isfinite(pts_np)):
                errors.append("/World/Physics/Terrain contains non-finite vertex coordinates")
        terrain_has_collision = bool(terrain_prim.HasAPI(UsdPhysics.CollisionAPI))
        if not terrain_has_collision:
            errors.append("/World/Physics/Terrain is missing UsdPhysics.CollisionAPI")

    # 4. Every mesh under /World/Physics/Obstacles has UsdPhysics.CollisionAPI
    obstacle_meshes = 0
    obstacles_missing_collision: list[str] = []
    obs_scope = stage.GetPrimAtPath("/World/Physics/Obstacles")
    if obs_scope and obs_scope.IsValid():
        for prim in Usd.PrimRange(obs_scope):
            if prim.IsA(UsdGeom.Mesh):
                obstacle_meshes += 1
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    obstacles_missing_collision.append(str(prim.GetPath()))
    if obstacles_missing_collision:
        errors.append(
            f"Physics obstacle mesh(es) missing UsdPhysics.CollisionAPI: {obstacles_missing_collision}"
        )

    # 5. ZERO prims under /World/Visual have UsdPhysics.CollisionAPI (including referenced prototypes)
    visual_prim_count = 0
    visual_collision_violations: list[str] = []
    vis_scope = stage.GetPrimAtPath("/World/Visual")
    if vis_scope and vis_scope.IsValid():
        for prim in Usd.PrimRange(vis_scope):
            if prim == vis_scope:
                continue
            visual_prim_count += 1
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                visual_collision_violations.append(str(prim.GetPath()))
            if prim.IsA(UsdGeom.PointInstancer):
                pi = UsdGeom.PointInstancer(prim)
                for target_path in pi.GetPrototypesRel().GetTargets():
                    tprim = stage.GetPrimAtPath(target_path)
                    if tprim and tprim.IsValid():
                        for sub in Usd.PrimRange(tprim):
                            if sub.HasAPI(UsdPhysics.CollisionAPI):
                                visual_collision_violations.append(
                                    f"{prim.GetPath()} -> prototype {sub.GetPath()}"
                                )
    if visual_collision_violations:
        errors.append(
            f"Visual-physics decoupling violated under /World/Visual: {visual_collision_violations}"
        )

    # 6. ZERO external / missing asset references
    external_refs: list[str] = []
    root_layer = stage.GetRootLayer()
    for ref in root_layer.GetExternalReferences():
        if ref:
            external_refs.append(f"layer:{ref}")

    for prim in stage.Traverse():
        if prim.HasAuthoredReferences():
            external_refs.append(f"prim_ref:{prim.GetPath()}")
        if prim.HasAuthoredPayloads():
            external_refs.append(f"prim_payload:{prim.GetPath()}")
        for attr in prim.GetAttributes():
            val = attr.Get()
            if isinstance(val, Sdf.AssetPath):
                if val.path:
                    external_refs.append(f"asset:{attr.GetPath()}={val.path}")
            elif hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
                try:
                    for item in val:
                        if isinstance(item, Sdf.AssetPath) and item.path:
                            external_refs.append(f"asset:{attr.GetPath()}={item.path}")
                except TypeError:
                    pass

    if external_refs:
        errors.append(f"Stage contains external asset references: {external_refs}")

    terrain_friction_subsets = 0
    if terrain_prim and terrain_prim.IsValid():
        for child in terrain_prim.GetChildren():
            if child.IsA(UsdGeom.Subset) and child.GetName().startswith("PhysicsMat_"):
                terrain_friction_subsets += 1

    metrics: dict[str, Any] = {
        "usd_path": str(path),
        "up_axis": up_axis,
        "meters_per_unit": meters_per_unit,
        "default_prim": default_prim_path,
        "terrain_vertices": terrain_vert_count,
        "terrain_has_collision": terrain_has_collision,
        "terrain_friction_subsets": terrain_friction_subsets,
        "physics_obstacle_meshes": obstacle_meshes,
        "visual_prim_count": visual_prim_count,
        "visual_collision_violations": visual_collision_violations,
        "external_references": external_refs,
    }
    if errors:
        return CheckResult(
            name="usd_stage_audit",
            status="failed",
            message="; ".join(errors),
            metrics=metrics,
        )
    return CheckResult(
        name="usd_stage_audit",
        status="passed",
        message=(
            f"USD stage verified (Z-up, 1.0 m/u, defaultPrim=/World, "
            f"{terrain_vert_count} terrain verts, {obstacle_meshes} physics obstacles, "
            f"{visual_prim_count} zero-collision visual prims, 0 external refs)"
        ),
        metrics=metrics,
    )
