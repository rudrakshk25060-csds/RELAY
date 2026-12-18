# RELAY Phase 4B — Reproducibility Repair Report

**Verdict:** **PASS** *(Phase 4B workflow, lockfile, HGBT determinism, and documentation repairs complete and verified on `Python 3.14.2` / `macOS arm64`; documented cross-platform, external-data, and archived-Phase-1 scope constraints apply).*

---

## 1. Executive Summary

Phase 4B resolved the four internal reproducibility gaps flagged in [`docs/RELAY_RESEARCH_MASTER_REPORT.md`](RELAY_RESEARCH_MASTER_REPORT.md) and [`docs/RELAY_REPRODUCIBILITY_INVENTORY.md`](RELAY_REPRODUCIBILITY_INVENTORY.md) without altering any causal cohorts, feature definitions, model hyperparameters, `docs/PRESENTATION_OUTLINE.md`, `app.py`, or any of the `40` frozen research artifacts verified by `data_cache/research/phase4_consolidation/artifact_integrity_manifest.json`.

---

## 2. Repairs Implemented

### 2.1 Research Orchestrator (`scripts/reproduce_all.py`)
- Replaced legacy Phase 1 script orchestration with the authoritative Phase 2–4 dependency chain (`audit`, `phase2`, `bodypose`, `phase3a`, `phase3b`, `phase3c`, `phase4`, or `all`).
- Added `--verify-only` to validate all `40` frozen SHA-256 digests offline without recomputing any 20-match model pipeline.
- Added individual phase selection via `--phases` and opt-in inclusion of the `~1.3 GB` two-match pose pipeline via `--include-bodypose`.
- Added explicit preflight checks (`check_phase_prerequisites`) for required raw/cached match inputs (`data_cache/matches.json`, `data_cache/matches/<match_id>/`), Phase 2 cached parquets, and HuggingFace pose parquets (`data_cache/bodypose/`), failing early with actionable guidance when missing unless `--fetch-missing` is specified.
- Added overwrite protection requiring explicit `--allow-overwrite` before regenerating cached frozen outputs.

### 2.2 Exact macOS ARM64 Dependency Lockfile (`requirements-lock-macos-arm64.txt`)
- Generated [`requirements-lock-macos-arm64.txt`](../requirements-lock-macos-arm64.txt) from the verified `.venv` environment (`133` pinned packages across `137` lines):
  - **Python:** `3.14.2`
  - **Platform:** `macOS-27.2.1-arm64-arm-64bit-Mach-O (arm64)`
  - **Core scientific stack:** `numpy==2.5.5`, `pandas==3.1.2`, `polars==2.2.0`, `pyarrow==26.0.1`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `PyYAML==6.0.4`, `requests==2.34.2`, `plotly==7.2.0`, `matplotlib==3.11.2`, `mplsoccer==1.8.1`, `streamlit==1.68.0`, `pytest==9.2.0`, `pytest-cov==7.1.0`.
- Documented explicitly in both [`requirements-lock-macos-arm64.txt`](../requirements-lock-macos-arm64.txt) and [`docs/RELAY_REPRODUCIBILITY_INVENTORY.md`](RELAY_REPRODUCIBILITY_INVENTORY.md) that the lockfile is verified exclusively on `macOS arm64` and is not cross-tested on Linux or Windows.

### 2.3 Canonical HGBT Ordering & Determinism Verification (`relay/evaluation.py`, `scripts/run_phase3a_ablation.py`, `tests/test_evaluation.py`)
- Exported `CANONICAL_PROSPECTIVE_NUMERIC_ORDER` (`17` numeric features) and `CANONICAL_PROSPECTIVE_CATEGORICAL_ORDER = ("landmark_type",)` in [`relay/evaluation.py`](../relay/evaluation.py), matching the Phase 2 `M4`/`M5` (`18`-feature) column layout verbatim.
- Updated `run_prospective_benchmark_suite` in [`relay/evaluation.py`](../relay/evaluation.py) and `CANONICAL_NUMERIC_ORDER` in [`scripts/run_phase3a_ablation.py`](../scripts/run_phase3a_ablation.py) to consume this canonical ordering directly without modifying model hyperparameters or training rows.
- Documented `HistGradientBoostingClassifier` quantile-binning sensitivity (`~±0.003` PR-AUC on `~48k` training rows at `~1.7%` prevalence if row/column order varies) in [`relay/evaluation.py`](../relay/evaluation.py) and [`docs/RELAY_REPRODUCIBILITY_INVENTORY.md`](RELAY_REPRODUCIBILITY_INVENTORY.md).
- Added `test_canonical_prospective_feature_ordering_and_oof_determinism` in [`tests/test_evaluation.py`](../tests/test_evaluation.py) plus reproducibility orchestrator tests in [`tests/test_reproducibility.py`](../tests/test_reproducibility.py), verifying deterministic OOF parity (`atol=1e-12`) across synthetic and frozen `59,792`-row `causal_v2` / `causal_v3_ablation` parquets.

### 2.4 External Data Footprint & Reproduction Modes (`README.md`, Inventories)
Updated [`README.md`](../README.md), [`docs/RELAY_REPRODUCIBILITY_INVENTORY.md`](RELAY_REPRODUCIBILITY_INVENTORY.md), and §5 of [`docs/RELAY_RESEARCH_MASTER_REPORT.md`](RELAY_RESEARCH_MASTER_REPORT.md) with exact `data_cache/` footprints (`data_cache/matches/`: `2.0G`, `20` directories; `data_cache/bodypose/`: `1.3G`; `data_cache/research/`: `66M`; `data_cache/audit/`: `32K`) and three explicit execution modes:
- **Mode A (Raw Fresh Run):** `python scripts/reproduce_all.py --phases all --include-bodypose --fetch-missing` (requires network access to SkillCorner Open Data & HuggingFace body-pose).
- **Mode B (Cached Recompute):** `python scripts/reproduce_all.py --phases all --allow-overwrite` (reuses `data_cache/matches/` & `data_cache/bodypose/` after explicit opt-in).
- **Mode C (Offline Verification):** `pytest` and `python scripts/reproduce_all.py --verify-only` (requires zero external downloads and checks all `40` SHA-256 digests).

---

## 3. Verification Output (Post-Final-Edit)

1. **Frozen Artifact Integrity:**
   - Command: `PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --verify-only`
   - Result: `Verified 40/40 frozen artifacts (missing=0, mismatched=0) against data_cache/research/phase4_consolidation/artifact_integrity_manifest.json.` / `[VERIFY PASS] All frozen SHA-256 digests match.` (Exit code `0`)
2. **Complete Automated Test Suite:**
   - Command: `.venv/bin/pytest`
   - Result: `39 passed` (`0` failed, `0` skipped), including `test_canonical_prospective_feature_ordering_and_oof_determinism` and all `3` tests in [`tests/test_reproducibility.py`](../tests/test_reproducibility.py).

---

## 4. Remaining Constraints Outside Phase 4B Scope

1. **Platform Scope:** [`requirements-lock-macos-arm64.txt`](../requirements-lock-macos-arm64.txt) was captured and verified on `Python 3.14.2` (`macOS-27.2.1-arm64`); Linux CI (`ubuntu-latest`, Python `3.11–3.14`) is configured in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) using `pyproject.toml`, while Windows portability remains unconfigured and untested.
2. **External Data Dependency for Full Regeneration:** Raw clean-room regeneration requires external downloads (`~2.0 GB` SkillCorner tracking/events and `~1.3 GB` HuggingFace body-pose data) not stored in the repository.
3. **External HGBT Permutation Sensitivity:** Direct external callers instantiating `HistGradientBoostingClassifier` on `~48k` rows at `~1.7%` base rate remain subject to `~±0.003` PR-AUC sensitivity unless passing rows and columns in canonical order.
4. **Archived Phase 1 Files:** Legacy pre-Phase-2 outputs (`research_results.json`, `bodypose_results_full.json`, `sensitivity_and_errors.json`, `causal_v1/causal_comparison.json`) remain frozen historical archives verified by SHA-256 rather than outputs regenerated from current `HEAD`.
5. **Preserved Auxiliary Files:** [`docs/PRESENTATION_OUTLINE.md`](PRESENTATION_OUTLINE.md) and [`app.py`](../app.py) were explicitly left unmodified in Phase 4B.
