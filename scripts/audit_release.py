#!/usr/bin/env python3
"""Open-source release compliance auditor for LumiField.

Inspects the full public release surface (and optional generated output directories)
for host-path/credential leaks, optional custom forbidden tokens, geo-anonymization
compliance, license completeness, and required release hygiene.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Compliance Rules & Patterns
# ---------------------------------------------------------------------------

_HOST_AND_CREDENTIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("host_path_linux", re.compile(r"/home/")),
    ("host_path_macos", re.compile(r"/Users/")),
    ("host_path_windows", re.compile(r"C:\\Users", re.IGNORECASE)),
    ("credential_ak", re.compile(r"(?<![A-Za-z0-9_])AK=")),
    ("credential_sk", re.compile(r"(?<![A-Za-z0-9_])SK=")),
    ("openai_api_key", re.compile(r"\bOPENAI_API_KEY\b")),
    ("anthropic_api_key", re.compile(r"\bANTHROPIC_API_KEY\b")),
    (
        "secret_token_prefix",
        re.compile(r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"),
    ),
    (
        "private_email",
        re.compile(
            r"[A-Za-z0-9._%+-]+@(?:gmail|qq|163|126|outlook|hotmail|icloud|yahoo|protonmail|foxmail)\.com\b",
            re.IGNORECASE,
        ),
    ),
)

_GEO_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "epsg",
    "wgs84",
    "latitude",
    "longitude",
    "geotransform",
    "utm",
    "colorado",
    "washington",
    "california",
    "utah",
    "oregon",
    "montana",
    "wyoming",
    "yosemite",
    "rainier",
    "alps",
)

_GEO_TOKEN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(tok) for tok in _GEO_FORBIDDEN_TOKENS) + r")\b",
    re.IGNORECASE,
)

_ALLOWED_DEM_NPZ_KEYS = frozenset(
    {
        "heights_m",
        "spacing_m",
        "width_m",
        "height_m",
        "elevation_m",
        "x_m",
        "y_m",
    }
)

_FORBIDDEN_SRC_BINARY_EXTS = frozenset(
    {
        ".usdc",
        ".usdz",
        ".usda",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp",
        ".tga",
        ".dds",
        ".exr",
        ".hdr",
        ".tif",
        ".tiff",
        ".ktx",
        ".ktx2",
        ".blend",
        ".fbx",
        ".glb",
        ".gltf",
    }
)

_TEXT_EXTENSIONS = frozenset(
    {
        ".py",
        ".md",
        ".txt",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".cfg",
        ".ini",
        ".sh",
        ".rst",
        ".cff",
    }
)

_TEXT_BASENAMES = frozenset({"Makefile", "LICENSE", "NOTICE"})

_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "build",
        "dist",
    }
)

_TOP_LEVEL_SURFACE_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "README.md",
    "NOTICE.md",
    "LICENSE",
    "CHANGELOG.md",
    "CITATION.cff",
    "Makefile",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
)


@dataclass
class AuditFinding:
    """Single compliance violation discovered by the auditor."""

    category: str
    rule: str
    path: str
    line: int | None
    message: str


def _is_skipped_dir(path: Path) -> bool:
    name = path.name
    return name in _SKIP_DIR_NAMES or name.endswith(".egg-info")


def _iter_files(base: Path, *, exclude_dirs: set[Path] | None = None) -> list[Path]:
    """Deterministically enumerate files under ``base`` while pruning cache/VCS dirs."""
    if not base.exists():
        return []
    if base.is_file():
        return [base]

    excluded = {p.resolve() for p in (exclude_dirs or set())}
    results: list[Path] = []

    def _walk(curr: Path) -> None:
        if curr.resolve() in excluded:
            return
        for entry in sorted(curr.iterdir(), key=lambda p: p.name):
            if entry.is_dir():
                if _is_skipped_dir(entry) or entry.resolve() in excluded:
                    continue
                _walk(entry)
            elif entry.is_file():
                results.append(entry)

    _walk(base)
    return results


def _read_text_lines(path: Path) -> list[str] | None:
    if path.suffix.lower() not in _TEXT_EXTENSIONS and path.name not in _TEXT_BASENAMES:
        return None
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, OSError):
        return None


def _rel_str(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return path.name


def _is_self_script(path: Path, root: Path) -> bool:
    rel = _rel_str(path, root).replace("\\", "/")
    if rel == "scripts/audit_release.py":
        return True
    try:
        return path.resolve() == Path(__file__).resolve()
    except OSError:
        return False


def _compile_custom_token_patterns(
    forbidden_tokens: list[str] | tuple[str, ...] | None = None,
    forbidden_tokens_file: str | Path | None = None,
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Load optional caller-supplied forbidden tokens (CLI, file, or env var)."""
    raw_tokens: list[str] = []
    if forbidden_tokens:
        raw_tokens.extend(forbidden_tokens)

    env_val = os.environ.get("LUMIFIELD_AUDIT_FORBIDDEN_TOKENS", "").strip()
    if env_val:
        for chunk in re.split(r"[\r\n,]+", env_val):
            tok = chunk.strip()
            if tok:
                raw_tokens.append(tok)

    if forbidden_tokens_file is not None:
        tok_path = Path(forbidden_tokens_file)
        if tok_path.is_file():
            for line in tok_path.read_text(encoding="utf-8").splitlines():
                tok = line.strip()
                if tok and not tok.startswith("#"):
                    raw_tokens.append(tok)

    patterns: list[tuple[str, re.Pattern[str]]] = []
    seen: set[str] = set()
    for idx, tok in enumerate(raw_tokens, start=1):
        key = tok.lower()
        if key in seen:
            continue
        seen.add(key)
        safe_slug = re.sub(r"[^a-z0-9]+", "_", key).strip("_") or str(idx)
        patterns.append((f"custom_token_{safe_slug}", re.compile(re.escape(tok), re.IGNORECASE)))
    return tuple(patterns)


def _scan_text_patterns(
    files: list[Path],
    root: Path,
    category: str,
    patterns: tuple[tuple[str, re.Pattern[str]], ...],
    *,
    skip_self: bool = True,
) -> list[AuditFinding]:
    if not patterns:
        return []
    findings: list[AuditFinding] = []
    for path in files:
        if skip_self and _is_self_script(path, root):
            continue
        lines = _read_text_lines(path)
        if lines is None:
            continue
        rel = _rel_str(path, root)
        for lineno, line in enumerate(lines, start=1):
            for rule_name, regex in patterns:
                match = regex.search(line)
                if match:
                    findings.append(
                        AuditFinding(
                            category=category,
                            rule=rule_name,
                            path=rel,
                            line=lineno,
                            message=f"Matched forbidden token {match.group(0)!r}",
                        )
                    )
    return findings


def _check_npz_allow_pickle_and_metric_keys(
    npz_path: Path,
    root: Path,
    *,
    enforce_metric_keys: bool,
    category: str,
) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    rel = _rel_str(npz_path, root)
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            keys = list(archive.files)
            if not keys:
                findings.append(
                    AuditFinding(
                        category=category,
                        rule="npz_empty",
                        path=rel,
                        line=None,
                        message="NPZ archive contains no arrays",
                    )
                )
                return findings

            for key in keys:
                if enforce_metric_keys and key not in _ALLOWED_DEM_NPZ_KEYS:
                    findings.append(
                        AuditFinding(
                            category=category,
                            rule="npz_non_metric_key",
                            path=rel,
                            line=None,
                            message=f"Unexpected non-metric NPZ key {key!r}",
                        )
                    )
                arr = archive[key]
                if arr.dtype == object or arr.dtype.kind in {"U", "S", "O"}:
                    findings.append(
                        AuditFinding(
                            category=category,
                            rule="npz_non_numeric_dtype",
                            path=rel,
                            line=None,
                            message=f"Array {key!r} has non-numeric dtype {arr.dtype}",
                        )
                    )
                elif arr.dtype.kind in {"f", "c"} and not np.all(np.isfinite(arr)):
                    findings.append(
                        AuditFinding(
                            category=category,
                            rule="npz_non_finite",
                            path=rel,
                            line=None,
                            message=f"Array {key!r} contains NaN or infinite values",
                        )
                    )
    except Exception as exc:
        findings.append(
            AuditFinding(
                category=category,
                rule="npz_load_failed",
                path=rel,
                line=None,
                message=f"Failed to load NPZ with allow_pickle=False: {exc}",
            )
        )
    return findings


def _audit_output_dir(
    output_dir: Path,
    custom_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (),
) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    if not output_dir.is_dir():
        findings.append(
            AuditFinding(
                category="output_audit",
                rule="output_dir_missing",
                path=output_dir.name,
                line=None,
                message="Specified output directory does not exist",
            )
        )
        return findings

    scene_npz = output_dir / "scene.npz"
    if not scene_npz.is_file():
        findings.append(
            AuditFinding(
                category="output_audit",
                rule="missing_scene_npz",
                path="scene.npz",
                line=None,
                message="Required output file scene.npz is missing",
            )
        )
    else:
        findings.extend(
            _check_npz_allow_pickle_and_metric_keys(
                scene_npz,
                output_dir,
                enforce_metric_keys=False,
                category="output_audit",
            )
        )

    for json_name in ("world_plan.json", "routes.json", "report.json"):
        jpath = output_dir / json_name
        if not jpath.is_file():
            findings.append(
                AuditFinding(
                    category="output_audit",
                    rule="missing_output_json",
                    path=json_name,
                    line=None,
                    message=f"Required output file {json_name} is missing",
                )
            )
            continue

        findings.extend(
            _scan_text_patterns(
                [jpath],
                output_dir,
                "output_audit",
                _HOST_AND_CREDENTIAL_PATTERNS + custom_patterns,
                skip_self=False,
            )
        )

        try:
            payload = json.loads(jpath.read_text(encoding="utf-8"))
        except Exception as exc:
            findings.append(
                AuditFinding(
                    category="output_audit",
                    rule="invalid_output_json",
                    path=json_name,
                    line=None,
                    message=f"Failed to parse JSON: {exc}",
                )
            )
            continue

        if json_name == "report.json":
            if not isinstance(payload, dict) or payload.get("passed") is not True:
                findings.append(
                    AuditFinding(
                        category="output_audit",
                        rule="report_not_passed",
                        path=json_name,
                        line=None,
                        message=(
                            "Expected report.json 'passed': true, got "
                            f"{payload.get('passed') if isinstance(payload, dict) else type(payload).__name__!r}"
                        ),
                    )
                )

    return findings


def audit_release(
    root: str | Path,
    *,
    check_output: str | Path | None = None,
    exclude_internal_docs: bool = False,
    forbidden_tokens: list[str] | tuple[str, ...] | None = None,
    forbidden_tokens_file: str | Path | None = None,
) -> dict[str, Any]:
    """Run all open-source release compliance checks and return a structured report."""
    repo_root = Path(root).resolve()
    findings: list[AuditFinding] = []

    exclude_dirs: set[Path] = set()
    if exclude_internal_docs:
        exclude_dirs.add(repo_root / "docs")

    # Enumerate full public release surface
    top_public_files = [
        repo_root / name
        for name in _TOP_LEVEL_SURFACE_FILES
        if (repo_root / name).is_file()
    ]
    src_files = _iter_files(repo_root / "src", exclude_dirs=exclude_dirs)
    examples_files = _iter_files(repo_root / "examples", exclude_dirs=exclude_dirs)
    tests_files = _iter_files(repo_root / "tests", exclude_dirs=exclude_dirs)
    scripts_files = _iter_files(repo_root / "scripts", exclude_dirs=exclude_dirs)
    docs_files = [] if exclude_internal_docs else _iter_files(repo_root / "docs")
    skills_files = _iter_files(repo_root / "skills", exclude_dirs=exclude_dirs)
    workflows_files = _iter_files(repo_root / "workflows", exclude_dirs=exclude_dirs)
    experiments_files = _iter_files(repo_root / "experiments", exclude_dirs=exclude_dirs)
    github_files = _iter_files(repo_root / ".github", exclude_dirs=exclude_dirs)

    all_surface_files = (
        top_public_files
        + src_files
        + examples_files
        + tests_files
        + scripts_files
        + docs_files
        + skills_files
        + workflows_files
        + experiments_files
        + github_files
    )

    # 1. Forbidden host paths & credentials across full public release surface
    findings.extend(
        _scan_text_patterns(
            all_surface_files,
            repo_root,
            "host_paths_and_credentials",
            _HOST_AND_CREDENTIAL_PATTERNS,
            skip_self=True,
        )
    )

    # 2. Optional caller-provided forbidden tokens (e.g., private codenames via external file/env)
    custom_patterns = _compile_custom_token_patterns(
        forbidden_tokens=forbidden_tokens,
        forbidden_tokens_file=forbidden_tokens_file,
    )
    if custom_patterns:
        findings.extend(
            _scan_text_patterns(
                all_surface_files,
                repo_root,
                "forbidden_tokens",
                custom_patterns,
                skip_self=True,
            )
        )

    # 3. Geo-anonymization audit
    geo_text_files: list[Path] = []
    for name in ("README.md", "NOTICE.md"):
        candidate = repo_root / name
        if candidate.is_file():
            geo_text_files.append(candidate)
    geo_text_files.extend(_iter_files(repo_root / "src" / "lumifield" / "data"))
    geo_text_files.extend(_iter_files(repo_root / "src" / "lumifield" / "topo"))

    findings.extend(
        _scan_text_patterns(
            geo_text_files,
            repo_root,
            "geo_anonymization",
            (("forbidden_geo_token", _GEO_TOKEN_PATTERN),),
            skip_self=True,
        )
    )

    data_dir = repo_root / "src" / "lumifield" / "data"
    data_npz_files = [p for p in _iter_files(data_dir) if p.suffix.lower() == ".npz"]
    for npz_path in data_npz_files:
        findings.extend(
            _check_npz_allow_pickle_and_metric_keys(
                npz_path,
                repo_root,
                enforce_metric_keys=True,
                category="geo_anonymization",
            )
        )

    # 4. Required release hygiene
    for req_name in ("pyproject.toml", "README.md", "NOTICE.md", "LICENSE"):
        if not (repo_root / req_name).is_file():
            findings.append(
                AuditFinding(
                    category="release_hygiene",
                    rule="missing_required_file",
                    path=req_name,
                    line=None,
                    message=f"Required release file {req_name!r} is missing",
                )
            )

    license_path = repo_root / "LICENSE"
    if license_path.is_file():
        lic_text = license_path.read_text(encoding="utf-8", errors="replace")
        if "Apache License" in lic_text and "END OF TERMS AND CONDITIONS" not in lic_text:
            findings.append(
                AuditFinding(
                    category="release_hygiene",
                    rule="incomplete_apache_license",
                    path="LICENSE",
                    line=None,
                    message="Apache-2.0 LICENSE appears abridged (missing 'END OF TERMS AND CONDITIONS')",
                )
            )

    manifest_path = repo_root / "src" / "lumifield" / "data" / "dem_bank" / "manifest.json"
    valid_patch_count = 0
    if not manifest_path.is_file():
        findings.append(
            AuditFinding(
                category="release_hygiene",
                rule="missing_dem_manifest",
                path="src/lumifield/data/dem_bank/manifest.json",
                line=None,
                message="DEM bank manifest.json is missing",
            )
        )
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            patches = manifest.get("patches")
            if not isinstance(patches, list):
                findings.append(
                    AuditFinding(
                        category="release_hygiene",
                        rule="invalid_dem_manifest",
                        path="src/lumifield/data/dem_bank/manifest.json",
                        line=None,
                        message="manifest.json missing list field 'patches'",
                    )
                )
            else:
                for idx, entry in enumerate(patches):
                    if not isinstance(entry, dict) or not entry.get("file"):
                        findings.append(
                            AuditFinding(
                                category="release_hygiene",
                                rule="invalid_dem_manifest_entry",
                                path="src/lumifield/data/dem_bank/manifest.json",
                                line=None,
                                message=f"Patch entry #{idx} is missing 'file'",
                            )
                        )
                        continue
                    patch_file = manifest_path.parent / str(entry["file"])
                    if not patch_file.is_file() or patch_file.suffix.lower() != ".npz":
                        findings.append(
                            AuditFinding(
                                category="release_hygiene",
                                rule="missing_dem_patch",
                                path=_rel_str(patch_file, repo_root),
                                line=None,
                                message=f"Manifest patch file {entry['file']!r} is missing or not .npz",
                            )
                        )
                        continue
                    patch_errs = _check_npz_allow_pickle_and_metric_keys(
                        patch_file,
                        repo_root,
                        enforce_metric_keys=True,
                        category="release_hygiene",
                    )
                    if not patch_errs:
                        valid_patch_count += 1
                if valid_patch_count < 3:
                    findings.append(
                        AuditFinding(
                            category="release_hygiene",
                            rule="insufficient_dem_patches",
                            path="src/lumifield/data/dem_bank/manifest.json",
                            line=None,
                            message=f"Expected >= 3 valid .npz patches in manifest, found {valid_patch_count}",
                        )
                    )
        except Exception as exc:
            findings.append(
                AuditFinding(
                    category="release_hygiene",
                    rule="invalid_dem_manifest_json",
                    path="src/lumifield/data/dem_bank/manifest.json",
                    line=None,
                    message=f"Failed to parse manifest.json: {exc}",
                )
            )

    # Zero .usdc/.usdz/private texture binaries tracked inside src/
    for src_file in src_files:
        if src_file.suffix.lower() in _FORBIDDEN_SRC_BINARY_EXTS:
            findings.append(
                AuditFinding(
                    category="release_hygiene",
                    rule="forbidden_binary_in_src",
                    path=_rel_str(src_file, repo_root),
                    line=None,
                    message=f"Forbidden USD/texture/asset binary extension {src_file.suffix!r} inside src/",
                )
            )

    # 5. Optional output directory audit
    if check_output is not None:
        findings.extend(_audit_output_dir(Path(check_output).resolve(), custom_patterns))

    counts_by_category: dict[str, int] = {}
    for item in findings:
        counts_by_category[item.category] = counts_by_category.get(item.category, 0) + 1

    return {
        "passed": len(findings) == 0,
        "finding_count": len(findings),
        "counts_by_category": counts_by_category,
        "checked_files_count": len(all_surface_files),
        "dem_npz_count": len(data_npz_files),
        "valid_manifest_patches": valid_patch_count,
        "output_checked": check_output is not None,
        "findings": [asdict(f) for f in findings],
    }


def _format_text_report(report: dict[str, Any]) -> str:
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        f"LumiField Release Compliance Audit: {status}",
        f"  Checked surface files : {report['checked_files_count']}",
        f"  Bundled DEM .npz files: {report['dem_npz_count']} (valid manifest patches: {report['valid_manifest_patches']})",
        f"  Output dir audited    : {'yes' if report['output_checked'] else 'no'}",
        f"  Findings              : {report['finding_count']}",
    ]
    if report["findings"]:
        lines.append("")
        lines.append("Violations:")
        for item in report["findings"]:
            loc = f"{item['path']}:{item['line']}" if item["line"] is not None else item["path"]
            lines.append(
                f"  - [{item['category']}/{item['rule']}] {loc}: {item['message']}"
            )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit LumiField open-source release surface for compliance and hygiene."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory to audit (default: parent of scripts/).",
    )
    parser.add_argument(
        "--exclude-internal-docs",
        action="store_true",
        default=False,
        help="Optionally skip scanning docs/ directory.",
    )
    parser.add_argument(
        "--include-internal-docs",
        action="store_false",
        dest="exclude_internal_docs",
        help="Scan docs/ directory (enabled by default).",
    )
    parser.add_argument(
        "--forbidden-tokens-file",
        type=Path,
        default=None,
        help="Optional newline-delimited file of additional forbidden tokens to scan for.",
    )
    parser.add_argument(
        "--check-output",
        type=Path,
        default=None,
        help="Optional generated FieldIR output directory to audit.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    report = audit_release(
        args.root,
        check_output=args.check_output,
        exclude_internal_docs=bool(args.exclude_internal_docs),
        forbidden_tokens_file=args.forbidden_tokens_file,
    )
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(_format_text_report(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
