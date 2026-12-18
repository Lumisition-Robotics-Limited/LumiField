"""Tests for the LumiField open-source release compliance auditor, packaging, and example syntax."""
from __future__ import annotations

import json
from pathlib import Path
import py_compile
import subprocess
import sys

import numpy as np
import pytest

from lumifield.agent.llm import load_skill_knowledge

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "audit_release.py"


def _make_minimal_clean_repo(base: Path) -> Path:
    """Create a minimal compliant repository skeleton for negative audit testing."""
    base.mkdir(parents=True, exist_ok=True)
    (base / "pyproject.toml").write_text('[project]\nname = "lumifield"\n', encoding="utf-8")
    (base / "README.md").write_text("# LumiField\nClean README.\n", encoding="utf-8")
    (base / "NOTICE.md").write_text("# Notice\nPublic Domain DEM attribution.\n", encoding="utf-8")
    (base / "LICENSE").write_text(
        "Apache License\nVersion 2.0, January 2004\nEND OF TERMS AND CONDITIONS\n",
        encoding="utf-8",
    )

    bank_dir = base / "src" / "lumifield" / "data" / "dem_bank"
    bank_dir.mkdir(parents=True, exist_ok=True)
    (base / "src" / "lumifield" / "topo").mkdir(parents=True, exist_ok=True)
    (base / "src" / "lumifield" / "topo" / "__init__.py").write_text(
        '"""Clean topo module."""\n', encoding="utf-8"
    )
    (base / "examples").mkdir(parents=True, exist_ok=True)
    (base / "tests").mkdir(parents=True, exist_ok=True)
    (base / "scripts").mkdir(parents=True, exist_ok=True)
    (base / "docs").mkdir(parents=True, exist_ok=True)

    patches = []
    for idx in range(1, 4):
        fname = f"dem_0{idx}_sample.npz"
        np.savez_compressed(
            bank_dir / fname,
            heights_m=np.zeros((5, 5), dtype=np.float32),
            spacing_m=np.float32(1.0),
            width_m=np.float32(4.0),
            height_m=np.float32(4.0),
        )
        patches.append({"dem_id": f"dem_0{idx}_sample", "file": fname})

    (bank_dir / "manifest.json").write_text(
        json.dumps({"schema_version": "0.1", "patches": patches}, indent=2) + "\n",
        encoding="utf-8",
    )
    return base


def _run_auditor(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(AUDIT_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_release_audit_passes_on_repository() -> None:
    """scripts/audit_release.py must exit 0 with zero compliance violations on the repo."""
    proc = _run_auditor("--root", str(REPO_ROOT), "--format", "json")
    assert proc.returncode == 0, f"Audit failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    assert payload["finding_count"] == 0
    assert payload["findings"] == []
    assert payload["valid_manifest_patches"] >= 3


def test_release_audit_catches_host_path_leak(tmp_path: Path) -> None:
    """Negative test: auditor fails and pinpoints a forbidden host path."""
    repo = _make_minimal_clean_repo(tmp_path)
    leaked_path = "/" + "home" + "/alice/secret"
    (repo / "src" / "lumifield" / "bad_path.py").write_text(
        f'SECRET_DIR = "{leaked_path}"\n', encoding="utf-8"
    )

    proc = _run_auditor("--root", str(repo), "--format", "json")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["passed"] is False
    assert any(
        f["category"] == "host_paths_and_credentials"
        and f["rule"] == "host_path_linux"
        and f["path"].endswith("bad_path.py")
        for f in payload["findings"]
    ), f"Expected host_path_linux finding, got: {payload['findings']}"


def test_release_audit_catches_custom_forbidden_tokens(tmp_path: Path) -> None:
    """Negative test: auditor fails when a caller-supplied forbidden token appears in docs or README."""
    repo = _make_minimal_clean_repo(tmp_path / "repo")
    tokens_file = tmp_path / "forbidden.txt"
    tokens_file.write_text("# Private release watchlist\nACME_SECRET_CODENAME\n", encoding="utf-8")
    (repo / "docs" / "draft.md").write_text(
        "# Draft\nReference to ACME_SECRET_CODENAME.\n", encoding="utf-8"
    )

    proc = _run_auditor(
        "--root",
        str(repo),
        "--forbidden-tokens-file",
        str(tokens_file),
        "--format",
        "json",
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["passed"] is False
    assert any(
        f["category"] == "forbidden_tokens"
        and f["rule"] == "custom_token_acme_secret_codename"
        and f["path"] == "docs/draft.md"
        for f in payload["findings"]
    ), f"Expected custom forbidden token finding, got: {payload['findings']}"


def test_release_audit_catches_abridged_license(tmp_path: Path) -> None:
    """Negative test: auditor catches an abridged Apache-2.0 LICENSE file."""
    repo = _make_minimal_clean_repo(tmp_path)
    (repo / "LICENSE").write_text("Apache License\nVersion 2.0\nTruncated.\n", encoding="utf-8")

    proc = _run_auditor("--root", str(repo), "--format", "json")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert any(
        f["category"] == "release_hygiene" and f["rule"] == "incomplete_apache_license"
        for f in payload["findings"]
    ), f"Expected incomplete_apache_license finding, got: {payload['findings']}"


def test_release_audit_catches_geo_anonymization_leak(tmp_path: Path) -> None:
    """Negative test: auditor fails and pinpoints a forbidden geo token."""
    repo = _make_minimal_clean_repo(tmp_path)
    leaked_geo = "lati" + "tude"
    (repo / "src" / "lumifield" / "topo" / "bad_geo.py").write_text(
        f'META = {{"{leaked_geo}": 40.0}}\n', encoding="utf-8"
    )

    proc = _run_auditor("--root", str(repo), "--format", "json")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["passed"] is False
    assert any(
        f["category"] == "geo_anonymization"
        and f["rule"] == "forbidden_geo_token"
        and f["path"].endswith("bad_geo.py")
        for f in payload["findings"]
    ), f"Expected forbidden_geo_token finding, got: {payload['findings']}"


def test_release_audit_check_output_valid_and_invalid(tmp_path: Path) -> None:
    """Optional --check-output verifies scene.npz, JSON cleanliness, and report passed=true."""
    repo = _make_minimal_clean_repo(tmp_path / "repo")
    out_dir = tmp_path / "out_ok"
    out_dir.mkdir()
    np.savez_compressed(out_dir / "scene.npz", heights_m=np.zeros((4, 4), dtype=np.float32))
    (out_dir / "world_plan.json").write_text('{"plan_id": "demo"}\n', encoding="utf-8")
    (out_dir / "routes.json").write_text('{"routes": []}\n', encoding="utf-8")
    (out_dir / "report.json").write_text('{"passed": true, "checks": []}\n', encoding="utf-8")

    ok_proc = _run_auditor("--root", str(repo), "--check-output", str(out_dir), "--format", "json")
    assert ok_proc.returncode == 0, ok_proc.stdout

    # Mutate report.json to passed=false and inject host path into routes.json
    (out_dir / "report.json").write_text('{"passed": false, "checks": []}\n', encoding="utf-8")
    leaked = "/" + "home" + "/bob/run"
    (out_dir / "routes.json").write_text(
        json.dumps({"path": leaked}) + "\n", encoding="utf-8"
    )
    bad_proc = _run_auditor("--root", str(repo), "--check-output", str(out_dir), "--format", "json")
    assert bad_proc.returncode == 1
    bad_payload = json.loads(bad_proc.stdout)
    rules = {f["rule"] for f in bad_payload["findings"]}
    assert "report_not_passed" in rules
    assert "host_path_linux" in rules


def test_packaged_skill_knowledge_available() -> None:
    """Bundled SKILL.md inside package data stays synced with repo skills/ for wheel installs."""
    skill_text = load_skill_knowledge()
    assert "sim_init_greybox" in skill_text
    assert "apply_plan_patch" in skill_text
    packaged = REPO_ROOT / "src" / "lumifield" / "data" / "skill" / "SKILL.md"
    repo_skill = REPO_ROOT / "skills" / "lumifield-scene-compiler" / "SKILL.md"
    assert packaged.is_file()
    assert packaged.read_text(encoding="utf-8") == repo_skill.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "example_rel",
    [
        "examples/quickstart_alpine.py",
        "examples/custom_dem_example.py",
        "examples/agent_workflow_example.py",
    ],
)
def test_examples_compile_cleanly(example_rel: str) -> None:
    """Standalone example scripts must be syntactically valid Python."""
    script_path = REPO_ROOT / example_rel
    assert script_path.is_file(), f"Missing example script: {script_path}"
    py_compile.compile(str(script_path), doraise=True)
