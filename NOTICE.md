# Third-Party Data Attribution Notice

LumiField bundles five compact, local-metric Digital Elevation Model (DEM) patches in
`src/lumifield/data/dem_bank/` for deterministic terrain prior construction and testing.

## USGS 3D Elevation Program (3DEP)

- **Source**: U.S. Geological Survey (USGS) 3D Elevation Program (3DEP) 1-meter LiDAR elevation products.
- **License**: Public Domain (U.S. Government work; 17 U.S.C. § 105).
- **Attribution**: Elevation data courtesy of the U.S. Geological Survey.
- **Processing & Geo-Anonymization**:
  - Each bundled patch (`dem_01_alpine_ridge.npz` through `dem_05_scree_gully.npz`) is cropped to a
    `96.0 m x 64.0 m` local metric grid at `1.0 m` ground spacing (`65 x 97`, `float32`).
  - Minimum elevation in every tile is shifted to `0.0 m` so only relative local relief is retained.
  - All geographic reference metadata, projection parameters, and place identifiers have been
    stripped prior to packaging.
