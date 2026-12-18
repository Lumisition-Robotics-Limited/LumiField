"""Comprehensive tests for lumifield.topo and the geo-anonymized Open DEM Bank."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from lumifield.schema import DemPatch, TerrainPrior
from lumifield.topo import (
    OpenDemBank,
    ProceduralDemSource,
    load_dem,
    load_dem_geotiff,
    load_dem_npz,
    load_dem_png,
    prepare_terrain_prior,
    render_contour_map,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BANK_DIR = REPO_ROOT / "src" / "lumifield" / "data" / "dem_bank"
TOPO_DIR = REPO_ROOT / "src" / "lumifield" / "topo"
NOTICE_PATH = REPO_ROOT / "NOTICE.md"

EXPECTED_DEM_IDS = [
    "dem_01_alpine_ridge",
    "dem_02_valley_slope",
    "dem_03_glacial_basin",
    "dem_04_river_bench",
    "dem_05_scree_gully",
]

FORBIDDEN_GEO_TOKENS = (
    "epsg",
    "wgs84",
    "latitude",
    "longitude",
    "crs",
    "geotransform",
    "bbox",
    "utm",
    "colorado",
    "washington",
    "california",
    "utah",
    "oregon",
    "montana",
    "wyoming",
    "alps",
    "yosemite",
    "rainier",
)


def test_bundled_dem_bank_loads_and_matches_manifest() -> None:
    bank = OpenDemBank()
    entries = bank.list_patches()
    assert [e["dem_id"] for e in entries] == EXPECTED_DEM_IDS

    manifest = json.loads((BANK_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["patches"]) == 5

    for entry in entries:
        dem_id = entry["dem_id"]
        npz_path = BANK_DIR / entry["file"]
        assert npz_path.is_file()

        # Verify allow_pickle=False directly on the archive
        with np.load(npz_path, allow_pickle=False) as raw:
            assert set(raw.files) == {"heights_m", "spacing_m", "width_m", "height_m"}

        patch = bank.load(dem_id)
        assert isinstance(patch, DemPatch)
        assert patch.dem_id == dem_id
        assert patch.heights_m.shape == (65, 97)
        assert patch.heights_m.dtype == np.float32
        assert np.all(np.isfinite(patch.heights_m))
        assert patch.spacing_m == pytest.approx(1.0)
        assert patch.width_m == pytest.approx(96.0)
        assert patch.height_m == pytest.approx(64.0)
        assert float(np.min(patch.heights_m)) == pytest.approx(0.0, abs=1e-5)

        relief = float(np.max(patch.heights_m) - np.min(patch.heights_m))
        assert relief > 1.5, f"{dem_id} appears too flat ({relief} m)"
        assert patch.stats["relief_m"] == pytest.approx(entry["stats"]["relief_m"], abs=1e-3)
        assert patch.stats["slope_p50_deg"] == pytest.approx(
            entry["stats"]["slope_p50_deg"], abs=1e-3
        )
        assert patch.stats["slope_p90_deg"] == pytest.approx(
            entry["stats"]["slope_p90_deg"], abs=1e-3
        )
        assert patch.stats["slope_max_deg"] == pytest.approx(
            entry["stats"]["slope_max_deg"], abs=1e-3
        )
        assert 0.5 < patch.stats["slope_p50_deg"] < patch.stats["slope_p90_deg"] <= patch.stats["slope_max_deg"]
        assert "USGS 3DEP" in patch.source_license
        assert len(patch.biome_tags) >= 2


def test_geo_anonymization_compliance() -> None:
    """Assert zero forbidden geographic tokens in manifest, npz keys, NOTICE.md, and topo/."""
    manifest_text = (BANK_DIR / "manifest.json").read_text(encoding="utf-8").lower()
    notice_text = NOTICE_PATH.read_text(encoding="utf-8").lower()

    texts_to_scan: list[tuple[str, str]] = [
        ("manifest.json", manifest_text),
        ("NOTICE.md", notice_text),
    ]

    for py_file in sorted(TOPO_DIR.glob("*.py")):
        texts_to_scan.append((py_file.name, py_file.read_text(encoding="utf-8").lower()))

    for npz_file in sorted(BANK_DIR.glob("*.npz")):
        with np.load(npz_file, allow_pickle=False) as archive:
            key_blob = " ".join(archive.files).lower()
            texts_to_scan.append((f"{npz_file.name}:keys", key_blob))

    violations: list[str] = []
    for label, text in texts_to_scan:
        for token in FORBIDDEN_GEO_TOKENS:
            if token in text:
                violations.append(f"{label} contains forbidden token {token!r}")

    assert not violations, "Geo-anonymization violations:\n" + "\n".join(violations)


def test_open_dem_bank_retrieve_filters_and_determinism() -> None:
    bank = OpenDemBank()

    # Biome + gentle slope filter selects river bench
    gentle = bank.retrieve(biome="river", max_relief_m=10.0, max_slope_p90_deg=10.0)
    assert gentle.dem_id == "dem_04_river_bench"

    # Biome + higher relief selects glacial basin over alpine ridge
    basin = bank.retrieve(biome="alpine", min_relief_m=15.0)
    assert basin.dem_id == "dem_03_glacial_basin"

    # Biome + lower slope selects alpine ridge over glacial basin
    ridge = bank.retrieve(biome="alpine", max_slope_p90_deg=18.0)
    assert ridge.dem_id == "dem_01_alpine_ridge"

    # Steep scree gully filter
    gully = bank.retrieve(biome="scree", min_relief_m=20.0)
    assert gully.dem_id == "dem_05_scree_gully"

    # Determinism across repeated calls
    r1 = bank.retrieve(biome="woodland")
    r2 = bank.retrieve(biome="woodland")
    assert r1.dem_id == r2.dem_id == "dem_02_valley_slope"

    # Strict mode raises on impossible constraints; strict=False falls back cleanly
    with pytest.raises(ValueError):
        bank.retrieve(biome="alpine", max_relief_m=1.0, strict=True)

    fallback = bank.retrieve(biome="alpine", max_relief_m=1.0, strict=False)
    assert isinstance(fallback, DemPatch)
    assert fallback.dem_id == "dem_01_alpine_ridge"

    # Unknown dem_id raises KeyError
    with pytest.raises(KeyError):
        bank.load("dem_99_nonexistent")


def test_loaders_npz_elevation_schema_and_key_stripping(tmp_path: Path) -> None:
    # External elevation_m + x_m + y_m schema with extraneous non-metric keys
    nx, ny = 49, 33
    x_m = np.linspace(0.0, 96.0, nx, dtype=np.float32)
    y_m = np.linspace(0.0, 64.0, ny, dtype=np.float32)
    xx, yy = np.meshgrid(x_m, y_m)
    elev = (1200.0 + 0.08 * xx + 0.05 * yy + np.sin(xx * 0.1)).astype(np.float32)

    npz_path = tmp_path / "custom_field.npz"
    np.savez_compressed(
        npz_path,
        elevation_m=elev,
        x_m=x_m,
        y_m=y_m,
        extra_secret=np.array([42.0], dtype=np.float32),
    )

    patch = load_dem(npz_path)
    assert patch.dem_id == "custom_field"
    assert patch.heights_m.shape == (ny, nx)
    assert patch.heights_m.dtype == np.float32
    assert patch.spacing_m == pytest.approx(2.0)
    assert patch.width_m == pytest.approx(96.0)
    assert patch.height_m == pytest.approx(64.0)
    assert float(np.min(patch.heights_m)) == pytest.approx(0.0, abs=1e-5)
    assert "extra_secret" not in patch.metadata

    # normalize_z=False preserves absolute offset
    patch_raw = load_dem_npz(npz_path, dem_id="raw_id", normalize_z=False)
    assert patch_raw.dem_id == "raw_id"
    assert float(np.min(patch_raw.heights_m)) > 1190.0


def test_loader_png_16bit_and_8bit_roundtrip(tmp_path: Path) -> None:
    ny, nx = 65, 97
    yy, xx = np.mgrid[0:ny, 0:nx]
    expected = (4.0 + 15.0 * (xx / (nx - 1)) * 0.6 + 6.0 * np.sin(yy / 12.0) * 0.5).astype(
        np.float32
    )
    z_min, z_max = 0.0, 20.0
    u16 = np.round(np.clip((expected - z_min) / (z_max - z_min), 0.0, 1.0) * 65535.0).astype(
        np.uint16
    )

    png16_path = tmp_path / "height16.png"
    Image.fromarray(u16).save(png16_path)

    patch16 = load_dem(
        png16_path,
        width_m=96.0,
        height_m=64.0,
        z_min_m=z_min,
        z_max_m=z_max,
    )
    assert patch16.heights_m.shape == (ny, nx)
    assert patch16.heights_m.dtype == np.float32
    assert patch16.metadata["bit_depth"] == 16
    assert np.max(np.abs(patch16.heights_m - expected)) < 1e-3

    # 8-bit PNG support
    u8 = np.round(np.clip((expected - z_min) / (z_max - z_min), 0.0, 1.0) * 255.0).astype(
        np.uint8
    )
    png8_path = tmp_path / "height8.png"
    Image.fromarray(u8, mode="L").save(png8_path)
    patch8 = load_dem_png(png8_path, width_m=96.0, height_m=64.0, z_min_m=z_min, z_max_m=z_max)
    assert patch8.metadata["bit_depth"] == 8
    assert np.max(np.abs(patch8.heights_m - expected)) < 0.1


def test_loader_geotiff_missing_rasterio_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "rasterio", None)
    fake_tif = tmp_path / "sample.tif"
    fake_tif.write_bytes(b"")
    with pytest.raises(ImportError, match=r"Install lumifield\[geotiff\] \(rasterio\)"):
        load_dem_geotiff(fake_tif)
    with pytest.raises(ImportError, match=r"Install lumifield\[geotiff\] \(rasterio\)"):
        load_dem(fake_tif)


def test_procedural_dem_source_reproducible() -> None:
    p1 = ProceduralDemSource.generate(seed=12345)
    p2 = ProceduralDemSource().generate(seed=12345)
    p3 = ProceduralDemSource.generate(seed=99999)

    assert p1.heights_m.shape == (129, 193)
    assert p1.heights_m.dtype == np.float32
    assert p1.source_license == "Procedural (MIT/Apache fallback)"
    assert np.array_equal(p1.heights_m, p2.heights_m)
    assert not np.array_equal(p1.heights_m, p3.heights_m)
    assert p1.stats["relief_m"] > 3.0


def test_prepare_terrain_prior_cubic_reproducibility_and_smoothness() -> None:
    bank = OpenDemBank()
    patch = bank.load("dem_01_alpine_ridge")

    prior_a = prepare_terrain_prior(patch, target_spacing_m=0.10, seed=20261208)
    prior_b = prepare_terrain_prior(patch, target_spacing_m=0.10, seed=20261208)
    prior_c = prepare_terrain_prior(patch, target_spacing_m=0.10, seed=7777)

    assert isinstance(prior_a, TerrainPrior)
    assert prior_a.heights_m.shape == (641, 961)
    assert prior_a.base_heights_m.shape == (641, 961)
    assert prior_a.slope_deg.shape == (641, 961)
    assert prior_a.grad_x.shape == (641, 961)
    assert prior_a.grad_y.shape == (641, 961)
    assert prior_a.heights_m.dtype == np.float32
    assert np.all(np.isfinite(prior_a.heights_m))
    assert np.all(np.isfinite(prior_a.slope_deg))

    # Bit-for-bit reproducibility with same seed
    assert np.array_equal(prior_a.heights_m, prior_b.heights_m)
    assert np.array_equal(prior_a.base_heights_m, prior_b.base_heights_m)
    assert np.array_equal(prior_a.slope_deg, prior_b.slope_deg)

    # Different seeds preserve base_heights_m identically and vary micro-relief
    assert np.array_equal(prior_a.base_heights_m, prior_c.base_heights_m)
    diff = prior_a.heights_m - prior_c.heights_m
    assert float(np.max(np.abs(diff))) > 0.01
    assert float(np.max(np.abs(diff))) < 0.25

    # Macro elevation correlation preserved (r > 0.99)
    corr_base = float(
        np.corrcoef(prior_a.heights_m.ravel(), prior_a.base_heights_m.ravel())[0, 1]
    )
    corr_seeds = float(
        np.corrcoef(prior_a.heights_m.ravel(), prior_c.heights_m.ravel())[0, 1]
    )
    assert corr_base > 0.999
    assert corr_seeds > 0.99

    # Verify cubic spline (order=3) avoids bilinear (order=1) gradient discontinuities
    smoothed = gaussian_filter(patch.heights_m.astype(np.float64), sigma=0.7, mode="nearest")
    yy, xx = np.meshgrid(
        np.linspace(0.0, 64.0, 641), np.linspace(0.0, 96.0, 961), indexing="ij"
    )
    bilinear = map_coordinates(smoothed, [yy, xx], order=1, mode="nearest")
    # Measure second derivative energy at coarse grid seams (every 10th pixel)
    d2_cubic = np.diff(prior_a.base_heights_m.astype(np.float64), n=2, axis=1)
    d2_bilinear = np.diff(bilinear, n=2, axis=1)
    seam_cols = np.arange(9, d2_cubic.shape[1], 10)
    seam_rms_cubic = float(np.sqrt(np.mean(d2_cubic[:, seam_cols] ** 2)))
    seam_rms_bilinear = float(np.sqrt(np.mean(d2_bilinear[:, seam_cols] ** 2)))
    assert seam_rms_cubic < seam_rms_bilinear * 0.5


def test_render_contour_map_outputs_valid_png(tmp_path: Path) -> None:
    bank = OpenDemBank()
    patch = bank.load("dem_02_valley_slope")
    prior = prepare_terrain_prior(patch, target_spacing_m=0.20, micro_relief_m=0.05)

    route = np.column_stack(
        [np.linspace(8.0, 88.0, 40), 32.0 + 10.0 * np.sin(np.linspace(0.0, np.pi, 40))]
    )
    out_png = tmp_path / "contours" / "valley_map.png"
    result = render_contour_map(
        prior.heights_m,
        out_png,
        width_m=prior.width_m,
        height_m=prior.height_m,
        title="DEM-02 Valley Slope",
        routes_xy=[route],
        dpi=120,
    )
    assert result == out_png
    assert out_png.is_file()
    assert out_png.stat().st_size > 10_000

    with Image.open(out_png) as img:
        assert img.format == "PNG"
        assert img.width > 400 and img.height > 200
