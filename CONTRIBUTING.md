# Contributing to LumiField

Thank you for your interest in contributing to **LumiField**! We welcome bug reports, documentation improvements, new simulator exporters, procedural geology/ecology primitives, and embodied robotics benchmarks.

## Development Setup

```bash
git clone https://github.com/Lumisition-Robotics-Limited/LumiField.git
cd LumiField
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Verify your environment:

```bash
lumifield doctor
make test
make audit
```

## Contribution Guidelines

1. **Deterministic CPU Core**: Changes under `src/lumifield/{topo,core,obstacles,world,traversability,export}` must preserve deterministic seed behavior (`make e1`) and run on CPU without requiring GPU or cloud credentials.
2. **Geo-Anonymized Data Only**: Any DEM patches or spatial fixtures submitted to `src/lumifield/data/` must be strictly Public Domain / CC0 / permissive open data, converted to local metric coordinates (`z_min = 0.0 m`) with all EPSG/CRS/lat-lon/place metadata stripped, and documented in `NOTICE.md`.
3. **Zero External Asset Leaks**: Exported `scene.usdc` stages must remain self-contained with zero external texture or binary asset paths (`lumifield verify`).
4. **Keep `SKILL.md` Synced**: If you update `skills/lumifield-scene-compiler/SKILL.md`, copy the identical file to `src/lumifield/data/skill/SKILL.md` (verified automatically by `tests/test_release_audit.py`).
5. **Tests & Compliance Audit**: Run `make test` and `make audit` before opening a pull request.

## Pull Request Process

1. Fork the repository and create a feature branch (`git checkout -b feat/my-improvement`).
2. Keep commits focused and descriptive (Conventional Commits style preferred, e.g., `feat(interop): ...`, `fix(traversability): ...`).
3. Include unit or regression tests for new functionality or bug fixes.
4. Open a pull request against `main` describing the motivation, changes, and verification steps.

## Licensing

By contributing to LumiField, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
