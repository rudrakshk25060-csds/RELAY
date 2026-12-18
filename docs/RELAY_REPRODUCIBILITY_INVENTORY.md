# RELAY: Reproducibility Inventory & Integrity Manifest (`Phase 4`)

**Manifest File:** `data_cache/research/phase4_consolidation/artifact_integrity_manifest.json`  
**Repository VCS Status:** Git repository initialized (branch `main`, `.gitignore` excludes `data_cache/`, `data/`, `pose_data/`, and `.venv/`).

---

## 1. Environment, Python & Exact macOS ARM64 Lockfile (`requirements-lock-macos-arm64.txt`)

Exact developer runtime lockfile committed at [`requirements-lock-macos-arm64.txt`](../requirements-lock-macos-arm64.txt) (generated via `pip freeze`, `133` pinned packages):
- **Python:** `3.14.2` (constraint in [`pyproject.toml`](../pyproject.toml): `>=3.11`)
- **Verified Platform:** `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`arm64`)
- **Platform Scope:** Cross-platform lower-bound dependencies live in `requirements.txt` and `pyproject.toml` (`requires-python = ">=3.11"`). Linux CI (`ubuntu-latest`, Python `3.11–3.14` offline test suite) is configured in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml). The pinned `requirements-lock-macos-arm64.txt` lockfile is verified exclusively on `macOS arm64` (includes macOS-only `appnope==1.0.0`) and is unsuitable for Linux or Windows; Windows is unconfigured and untested.
- **Installation:**
  - Exact locked environment (macOS `arm64` only): `python3.14 -m venv .venv && .venv/bin/pip install -r requirements-lock-macos-arm64.txt`
  - Unpinned lower-bound fallback: `pip install -r requirements.txt` (see [`pyproject.toml`](../pyproject.toml))
- **Core Scientific Packages (Exact Locked Versions):**
  - `numpy==2.5.5`, `pandas==3.1.2`, `polars==2.2.0`, `pyarrow==26.0.1`
  - `scipy==1.18.1`, `scikit-learn==1.9.1`
  - `PyYAML==6.0.4`, `requests==2.34.2`
  - `plotly==7.2.0`, `matplotlib==3.11.2`, `mplsoccer==1.8.1`, `streamlit==1.68.0`
  - `pytest==9.2.0`, `pytest-cov==7.1.0`

---

## 2. Authoritative Configuration, CV & Seed Specification

* **Preprocessing (`PreprocessingConfig`):** `smoothing_window_frames=5`, `smoothing_polyorder=2` (right-endpoint causal Savitzky–Golay), `max_player_speed_mps=12.5`, `max_ball_speed_mps=40.0`, `max_frame_gap_for_velocity=2`.
* **Coverage (`CoverageConfig`):** `reaction_time_s=0.25`, `defender_max_speed_mps=8.0`, `defender_accel_mps2=5.5`, `ball_pass_speed_mps=18.0`, `interception_margin_s=0.20`, `max_cover_distance_m=12.0`, `lane_corridor_half_width_m=2.5`, `extrapolated_uncertainty_penalty_s=0.15`, `coverage_score_threshold=0.50`, `hysteresis_exit_threshold=0.40`.
* **Handover & Exposure (`HandoverConfig`, `ExposureConfig`):** `min_prior_coverage_s=0.40`, `min_gap_duration_s=0.20`, `max_gap_duration_s=5.00`, `min_restored_coverage_s=0.30`, `min_detected_share=0.50` (enforced in Phase 3C), `exclude_set_plays=True`, `exploitation_horizon_s=2.0`.
* **Models & Validation (`relay/evaluation.py`):**
  * `LogisticRegression(max_iter=1000, C=1.0, random_state=42)`
  * `HistGradientBoostingClassifier(max_depth=3, max_iter=120, learning_rate=0.05, min_samples_leaf=50, l2_regularization=2.0, random_state=42)`
  * **Canonical Ordering (`relay/evaluation.py`):** `CANONICAL_PROSPECTIVE_NUMERIC_ORDER` (`17` numeric features) and `CANONICAL_PROSPECTIVE_CATEGORICAL_ORDER` (`("landmark_type",)`), combined with original `causal_v2/prospective_cohort.parquet` row ordering, enforce exact OOF parity (`atol=1e-12`) because `HistGradientBoostingClassifier` quantile binning is sensitive (~`±0.003` PR-AUC) to row/feature order.
  * CV: `GroupKFold(n_splits=5)` grouped by `match_id` (`20` matches, `4` test matches per fold); fold-local `SimpleImputer` + `StandardScaler` + `OneHotEncoder`; fold-local `90th`-percentile probability threshold.
  * Inference: Match-cluster bootstrap (`n_boot=1000, seed=42`); paired 20-match Wilcoxon signed-rank test; held-out fold permutation importance (`n_repeats=10, seed=42`).

---

## 3. Complete Script Inventory

| Script | Purpose & Status | Required Inputs | Authoritative Outputs | Current HEAD Reproducibility |
| :--- | :--- | :--- | :--- | :--- |
| [`scripts/run_data_audit.py`](../scripts/run_data_audit.py) | 20-match ingestion & sync audit (**Active**) | SkillCorner cache (`data_cache/matches/`) or GitHub fetch | `data_cache/audit/data_quality_report.json`, `data_quality_summary.csv` | Reproducible (`network needed if uncached`) |
| [`scripts/run_research_pipeline.py`](../scripts/run_research_pipeline.py) | Phase 2 causal prospective benchmark (`M1`–`M5`) & descriptive summary (**Active**) | 20 cached matches + dynamic events + phases | `data_cache/research/causal_v2/` (`research_results_v2.json`, `oof_predictions.parquet`, `prospective_cohort.parquet`, `per_fold_metrics.json`, `descriptive_handovers_summary.json`) | Reproducible (`~7 min`) |
| [`scripts/run_bodypose_study.py`](../scripts/run_bodypose_study.py) | Phase 2 `--full --causal-v2` purged pose validation (**Active**) | Matches `1925299`, `1996435` + HuggingFace pose (~1.25 GB) | `data_cache/research/causal_v2/bodypose_results_v2.json`, `pose_windows_v2.parquet` | Reproducible (`~30s` cached; HuggingFace required if uncached) |
| [`scripts/generate_figures_v2.py`](../scripts/generate_figures_v2.py) | Phase 2 benchmark & quantile calibration plots (**Active**) | `causal_v2/research_results_v2.json`, `oof_predictions.parquet` | `assets/fig2_benchmark_comparison_v2.png`, `assets/fig3_calibration_reliability.png` | Reproducible (`~2s`) |
| [`scripts/run_phase3a_ablation.py`](../scripts/run_phase3a_ablation.py) | Phase 3A ablation ladder, strict `[t0-9..t0]` detection, paired 20-match stats, OOF permutation & LOGO (**Active**) | `causal_v2/prospective_cohort.parquet` + 20 cached matches | `data_cache/research/causal_v3_ablation/` (`ablation_results.json`, `oof_predictions.parquet`, `match_level_comparisons.json`, `permutation_importance.json`, `logo_ablation.json`, `figures/`) | Reproducible (`~16 min`, exact row/col order verified) |
| [`scripts/run_phase3b_audit.py`](../scripts/run_phase3b_audit.py) | Phase 3B construct, censoring, match-stability & outcome-label audit (**Active**) | `causal_v2/` + `sensitivity_and_errors.json` + 20 cached matches | `data_cache/research/phase3b_validity/` (`construct_and_event_audit.json`, `outcome_label_audit.json`, `reliability_and_stability_audit.json`, `claim_evidence_matrix.json`, CSVs) | Reproducible (`~2 min`) |
| [`scripts/run_phase3c_measurement_repair.py`](../scripts/run_phase3c_measurement_repair.py) | Phase 3C repaired retrospective descriptive pipeline (**Active**) | 20 cached matches + `causal_v2/retrospective_handovers.parquet` (for old vs new table) | `data_cache/research/phase3c_measurement_repair/` (`corrected_handovers.parquet`, `event_category_counts.json`, `old_vs_new_comparison.json`, `audit_results.json`, `figures/`) | Reproducible (`~2 min`) |
| [`scripts/build_phase4_consolidation.py`](../scripts/build_phase4_consolidation.py) | Phase 4 master JSON & SHA-256 manifest builder (**Active**) | Outputs of Phases 1–3C | `data_cache/research/phase4_consolidation/` (`authoritative_results_summary.json`, `artifact_integrity_manifest.json`) | Reproducible (`~2s`) |
| [`scripts/reproduce_all.py`](../scripts/reproduce_all.py) | Authoritative Phase 2–4 orchestrator & integrity verifier (**Active, Repaired Phase 4B**) | Cached `data_cache/` or `--fetch-missing`; manifest for `--verify-only` | Orchestrates `audit -> phase2 -> bodypose -> phase3a -> phase3b -> phase3c -> phase4` with overwrite protection | **Reproducible** (`--verify-only` offline; full runs gated cleanly) |
| `scripts/run_causal_cohort_check.py` *(Not in repo)* | Phase 1 check (**Historical / Removed**) | `research_results.json` + 20 cached matches | `data_cache/research/causal_v1/` | **Not in repository & not reproducible from HEAD** (historical Phase 1 archive only) |
| `scripts/generate_figures.py`, `run_sensitivity_and_errors.py`, `recompute_cv_only.py` *(Not in repo)* | Phase 1 root artifact consumers (**Historical / Removed**) | Root `research_results.json`, `all_handovers.parquet`, `all_causal_windows.parquet` | Legacy root `assets/fig1..2`, `sensitivity_and_errors.json` | **Not in repository** (`HandoverDetector` repaired in Phase 3C; root Phase 1 files remain frozen historical archives when present in `data_cache/research/`) |

---

## 4. Three Reproduction Modes & External Data Requirements

### Required External Data & Directory Structure (`data_cache/` — Not Committed)
```text
data_cache/
├── matches.json                       # SkillCorner Open Data 20-match index
├── matches/                           # 2.0 GB across 20 match folders (each contains):
│   └── <match_id>/                    #   *_match.json, *_tracking_extrapolated.jsonl,
│                                      #   *_frames.parquet, *_players_tracking.parquet,
│                                      #   *_dynamic_events.csv, *_phases_of_play.csv
├── bodypose/                          # 1.3 GB (optional unless running `bodypose` stage)
│   ├── 1925299.jsonl.zip (595M), 1996435.jsonl.zip (614M), MANIFEST.json
│   └── 1925299_pose_orientation.parquet, 1996435_pose_orientation.parquet
├── audit/                             # 32 KB (Phase 2 ingestion audit outputs)
└── research/                          # 66 MB (causal_v2/, causal_v3_ablation/, phase3b_validity/,
                                       #         phase3c_measurement_repair/, phase4_consolidation/)
```
- **Offline Without External Data:** `.venv/bin/pytest` (synthetic tests + manifest check) and `python scripts/reproduce_all.py --verify-only` (verifies frozen SHA-256 digests against cached files).
- **Requires External URLs If Uncached:** SkillCorner Open Data GitHub (`SkillCorner/opendata`) for the `20` A-League matches (`~2.0 GB`) and HuggingFace (`SkillCorner/opendata-bodypose`) for `1925299` & `1996435` skeletal pose archives (`~1.25 GB`).

### Mode A — Full Reproduction From Raw Data (Clean Cache + External Network)
```bash
PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --phases all --include-bodypose --fetch-missing
```

### Mode B — Reproduction Using Existing Local Caches (`data_cache/matches/` & `data_cache/bodypose/`)
```bash
# Single phase or full cached rebuild (requires explicit --allow-overwrite if frozen outputs already exist):
PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --phases phase3a --allow-overwrite
# Or rebuild all Phases 2-4 cleanly from cached tracking/pose parquets:
PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --phases all --include-bodypose --allow-overwrite
```

### Mode C — Verification Only of Frozen Artifact Integrity (Offline, Non-Destructive)
```bash
.venv/bin/pytest
PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --verify-only
```

---

## 5. Frozen Artifact SHA-256 Integrity Manifest (`40` Tracked Files)

Exact SHA-256 hashes verified in `data_cache/research/phase4_consolidation/artifact_integrity_manifest.json`:

| Artifact Path | Size (Bytes) | SHA-256 Digest |
| :--- | :---: | :--- |
| `data_cache/research/research_results.json` *(Archived Baseline)* | `17,465` | `69dac08497aae49d472db98f6b8a863de8e2a39df898a0d224393f307fcd58fc` |
| `data_cache/research/bodypose_results_full.json` *(Archived Baseline)* | `2,217` | `cb4366d9edd82795ade89e6c4d3fadd4d52e09875a979dc19cdc751b1bc02129` |
| `data_cache/research/sensitivity_and_errors.json` *(Archived Baseline)* | `11,397` | `f3d7915727c7d1e0ca3a13cf776c2bab351abaa79d9e8ae0739a637daecb2262` |
| `data_cache/research/causal_v1/causal_comparison.json` *(Phase 1)* | `3,092` | `177776b0d380efdc36eef4392ce63e6d0b5b27d65111c19e7108651d379b89bf` |
| `data_cache/research/causal_v2/research_results_v2.json` | `123,606` | `4890d59bc5cf8b6674cbe75146baac9f889b79ce77d2cdf6342eb109109501ad` |
| `data_cache/research/causal_v2/oof_predictions.parquet` | `2,545,027` | `4e22ca6967504ad3c8ef48749bec4ba4b4b030db94e86c462f557754026a7d34` |
| `data_cache/research/causal_v2/prospective_cohort.parquet` | `11,968,994` | `bfde9277853ac2536d1d47fb1c039be1e91fb497d0ce071d92054dfed87d4ff7` |
| `data_cache/research/causal_v2/per_fold_metrics.json` | `43,990` | `14dbe253219f378c3d2c2e511f827cd275a97220b3598ed8124ba7b52ffd062e` |
| `data_cache/research/causal_v2/bodypose_results_v2.json` | `2,369` | `020f78c0149f4611ef8fb698b45f382a68546d401949183f543b405255b7f5f9` |
| `data_cache/research/causal_v2/retrospective_handovers.parquet` | `4,215,436` | `443ab0dcfab0b59c28464bc5f4c607f2b2abdd56407898963868ec5933e147e2` |
| `data_cache/research/causal_v3_ablation/ablation_results.json` | `227,468` | `4d1376b4d3594ea63b154845d8b063b3443098a1a9e5cb2e61e07439b59f2136` |
| `data_cache/research/causal_v3_ablation/oof_predictions.parquet` | `6,368,960` | `89697f5a447c57b5080ef96b10a6a6451b671936c1b11e9a6203df17b52271fd` |
| `data_cache/research/causal_v3_ablation/match_level_comparisons.json` | `121,150` | `7a9d172121f6e0111d84b556fade5c433c8461aa61766eab38e4f9646f56dd3e` |
| `data_cache/research/causal_v3_ablation/permutation_importance.json` | `29,621` | `d177f91931e18be378a5c006642f84523aa8ce881fe180b56dbc60968964a572` |
| `data_cache/research/causal_v3_ablation/logo_ablation.json` | `52,671` | `ef1bb77f8d5764fd96b36251afd22e9f24fa600bff1706b486c8e3d8b631a296` |
| `data_cache/research/phase3b_validity/construct_and_event_audit.json` | `4,511` | `3dbc4a8b440d074d89abc34964567f7fd22fd53a066534073a0870e86247f99e` |
| `data_cache/research/phase3b_validity/claim_evidence_matrix.json` | `4,316` | `36b9d5dd1fbc4ccb85764a110413a6416c9e9e3da92cc3753330c8df7555abc6` |
| `data_cache/research/phase3c_measurement_repair/corrected_handovers.parquet` | `3,984,631` | `d94c3790bb52db47666bc5f15b106ab93d79849e8da213f6a583f2b67e4fa8cb` |
| `data_cache/research/phase3c_measurement_repair/event_category_counts.json` | `3,814` | `caa24693e5b93d8855fab01c76915db890956936cbfe6eae1bd00ee8b94f84b3` |
| `data_cache/research/phase3c_measurement_repair/old_vs_new_comparison.json` | `6,028` | `661c1639bb40777f53477f6ca171dda576a0226542c96690a0df2a2ff1ac7ed3` |

*(Full 40-file SHA-256 list including figures & per-fold JSONs is stored in `data_cache/research/phase4_consolidation/artifact_integrity_manifest.json`.)*

---

## 6. Non-Reproducible / Offline-Constrained Experiments

1. **Archived Pre-Phase-2/3C Results:** `data_cache/research/research_results.json`, `all_handovers.parquet`, `causal_v1/causal_comparison.json`, `causal_v2/retrospective_handovers.parquet`, and `bodypose_results_full.json` reflect earlier definitions (pre-causal kinematics / pre-Phase-3C `HandoverDetector` repair) and **cannot be re-generated identically from current `HEAD` code**.
2. **Offline Fresh Environment:** Without local `data_cache/matches/` and `data_cache/bodypose/`, fresh regeneration via `python scripts/reproduce_all.py --phases all --include-bodypose --fetch-missing` depends on external SkillCorner GitHub Open Data and HuggingFace repositories remaining publicly accessible; offline users can still run `.venv/bin/pytest` and `PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --verify-only` against the `40`-file SHA-256 manifest.
