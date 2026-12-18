"""Tests for Phase 4B reproducibility orchestrator, preflight checks, and frozen artifact verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import reproduce_all


def test_verify_frozen_artifacts_passes_on_workspace_manifest() -> None:
    manifest_p = Path("data_cache/research/phase4_consolidation/artifact_integrity_manifest.json")
    if not manifest_p.exists():
        pytest.skip("Phase 4 manifest not present in cache.")
    res = reproduce_all.verify_frozen_artifacts(manifest_path=manifest_p)
    assert res["ok"] is True
    assert res["verified"] == 40
    assert res["missing"] == []
    assert res["mismatched"] == []
    assert reproduce_all.main(["--verify-only"]) == 0


def test_verify_frozen_artifacts_detects_missing_and_mismatch(tmp_path: Path) -> None:
    good_file = tmp_path / "good.txt"
    good_file.write_text("relay", encoding="utf-8")
    good_sha = hashlib.sha256(b"relay").hexdigest()

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "frozen_artifacts": [
                    {"path": "good.txt", "sha256": good_sha},
                    {"path": "missing.txt", "sha256": "0" * 64},
                ]
            }
        ),
        encoding="utf-8",
    )
    res_missing = reproduce_all.verify_frozen_artifacts(manifest_path=manifest, root_dir=tmp_path)
    assert res_missing["ok"] is False
    assert res_missing["verified"] == 1
    assert res_missing["missing"] == ["missing.txt"]

    # Mutate file to verify hash mismatch detection
    (tmp_path / "missing.txt").write_text("tampered", encoding="utf-8")
    res_mismatch = reproduce_all.verify_frozen_artifacts(manifest_path=manifest, root_dir=tmp_path)
    assert res_mismatch["ok"] is False
    assert len(res_mismatch["mismatched"]) == 1
    assert res_mismatch["mismatched"][0]["path"] == "missing.txt"


def test_preflight_checks_missing_inputs_and_overwrite_protection(tmp_path: Path) -> None:
    cache_dir = tmp_path / "data_cache"
    cache_dir.mkdir(parents=True)

    # 1. Missing matches.json / matches/ fails with informative message
    with pytest.raises(FileNotFoundError, match="Missing local SkillCorner match cache"):
        reproduce_all.check_phase_prerequisites(["phase2"], cache_dir=cache_dir, allow_network_fetch=False)

    # Create dummy 20 match folders & matches.json
    (cache_dir / "matches.json").write_text("[]", encoding="utf-8")
    for idx in range(20):
        (cache_dir / "matches" / f"100{idx}").mkdir(parents=True)

    # 2. Upstream dependency check for Phase 3A without Phase 2 output
    with pytest.raises(FileNotFoundError, match="prospective_cohort.parquet"):
        reproduce_all.check_phase_prerequisites(["phase3a"], cache_dir=cache_dir, allow_network_fetch=False)

    # 3. Overwrite protection when Phase 2 frozen output already exists
    p2_out = cache_dir / "research" / "causal_v2" / "research_results_v2.json"
    p2_out.parent.mkdir(parents=True)
    p2_out.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        reproduce_all.check_phase_prerequisites(["phase2"], cache_dir=cache_dir, allow_overwrite=False)

    # Passes when allow_overwrite=True
    reproduce_all.check_phase_prerequisites(["phase2"], cache_dir=cache_dir, allow_overwrite=True)


def test_phase3b_and_phase4_scripts_avoid_stale_legacy_blockers() -> None:
    """Ensure Phase 3B handles absent Phase-1 sensitivity archive and Phase 4 has no stale R1 issue."""
    p3b_src = Path("scripts/run_phase3b_audit.py").read_text(encoding="utf-8")
    assert "sens_path.exists()" in p3b_src

    p4_src = Path("scripts/build_phase4_consolidation.py").read_text(encoding="utf-8")
    assert "Orchestrator still invokes legacy" not in p4_src
