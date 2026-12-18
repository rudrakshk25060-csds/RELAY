# RELAY — Submission Readiness Report

**Project:** RELAY: The Defensive Handover Clock (`PySport Analytics Cup 2.0` — Football)

**Audit Date:** 2026-12-18

**Repository:** `https://github.com/rudrakshk25060-csds/RELAY.git`

---

## 1. Repository Commit, Branch, and Synchronization History

- **Final Release Branch:** `main`
- **Original Audit Baseline:** `d169a2a` (`Initial public release: RELAY defensive handover analytics`)
- **Earlier Release Commit:** `1cbf7afba00a445e8c89c920f24cb600166ee41e` (`1cbf7af`, `Finalize RELAY for Analytics Cup 2.0 submission` — passed GitHub Actions `Run 2`, ID `50266858682`, `4 jobs completed`)
- **Latest Published Release Commit:** `8a784c25444f02ea2cda3c9e7a9ed8341eb20fd0` (`8a784c2`, `Polish RELAY release report, CI workflow, offline UI fallbacks, and presentation guide`)
- **Verified Post-Push State (at `8a784c2`):** Synchronized with `origin/main` (`0` ahead / `0` behind) with a clean working tree prior to this documentation-only report update, and a passing GitHub Actions CI run (`Run 3`, ID `50269952488`, `completed successfully`, `4 jobs completed` across Python `3.11–3.14` on `ubuntu-latest`). No SkillCorner datasets, `data_cache/`, or credentials are tracked.

---

## 2. Complete Project Inventory

| Category | Tracked Files | Role |
| :--- | :--- | :--- |
| **Package (`relay/`)** | `__init__.py`, `config.py`, `tracking.py`, `events.py`, `preprocessing.py`, `coverage.py`, `handovers.py`, `exposure.py`, `bodypose.py`, `evaluation.py`, `visualization.py` | Config schema, SkillCorner JSONL/CSV streaming ingestion, causal trailing Savitzky–Golay kinematics, bipartite TTI coverage, Phase 3C handover state machine, spatial danger & pass-release labeling, 25 Hz body-pose ORP, match-disjoint `GroupKFold` evaluation, Plotly figures |
| **Application** | `app.py` | 7-page Streamlit studio (`Overview`, `Match Explorer`, `Handover Lab`, `Tactical Timeline`, `Pose Lab`, `Team Analysis`, `Research Evidence`) |
| **Scripts (`scripts/`)** | `run_data_audit.py`, `run_research_pipeline.py`, `generate_figures_v2.py`, `run_bodypose_study.py`, `run_phase3a_ablation.py`, `run_phase3b_audit.py`, `run_phase3c_measurement_repair.py`, `build_phase4_consolidation.py`, `reproduce_all.py` | Full Phases 2–4 audit, prospective benchmark, body-pose study, controlled ablation, validity audit, retrospective measurement repair, manifest consolidation, and orchestrator |
| **Tests (`tests/`)** | `test_ingestion_and_preprocessing.py`, `test_coverage_and_handovers.py`, `test_bodypose.py`, `test_evaluation.py`, `test_app_and_viz.py`, `test_reproducibility.py` | Unit, causality/leakage-invariance, state-machine, Streamlit `AppTest`, and manifest/preflight tests |
| **Config & CI** | `pyproject.toml`, `requirements.txt`, `requirements-lock-macos-arm64.txt`, `configs/default.yaml`, `.github/workflows/ci.yml`, `.gitignore`, `LICENSE.md` | Packaging, dependencies, default thresholds, Ubuntu Python `3.11–3.14` CI workflow, MIT license |
| **Docs & Assets** | `README.md`, 10 research/audit/presentation docs in `docs/`, 8 PNG figures in `assets/` | Public overview (`821` words, `2` figures, `0` tables), mathematical definitions, Phase 2–4B reports, competition presentation guide, saved benchmark/calibration/ablation/Phase 3C charts |

---

## 3. Initial Audit Findings (Baseline Before Edits)

### Baseline Environment & Checks
- **Environment:** macOS `27.3` (`arm64`), Git `2.54.0`, Python `3.14.2` (`.venv` built from `pyproject.toml` `.[dev]`), plus Python `3.13.9` and `3.12.14` available locally.
- **Baseline Syntax / Imports / Dependencies:** `compileall`, `pip check`, and module imports all passed.
- **Baseline Pytest (`pytest --cov=relay`):** `39 passed, 1 skipped` (`test_verify_frozen_artifacts_passes_on_workspace_manifest` skipped because `data_cache/research/phase4_consolidation/artifact_integrity_manifest.json` is excluded from Git), `87%` coverage, with **93 `FutureWarning`s** from `LogisticRegression(..., C=1.0)` under `scikit-learn 1.10.0`.

### Confirmed Code, Reproducibility, & UI Defects Found
1. **Phase 3B Fresh-Run Crash (`scripts/run_phase3b_audit.py`):** Unconditionally read archived Phase 1 `data_cache/research/sensitivity_and_errors.json`, which would raise `FileNotFoundError` during a clean-checkout `--phases all --fetch-missing` run.
2. **Stale Phase 4 Issue (`scripts/build_phase4_consolidation.py`):** `unresolved_reproducibility_issues` still emitted a stale `R1` entry claiming `scripts/reproduce_all.py` invoked legacy Phase 1 scripts.
3. **Offline / Clean-Checkout Crashes in `app.py`:** Without `data_cache/matches.json` or cached match tracking, an offline environment caused `load_matches_catalog()` / `_setup_sidebar()` / `_match_detection_bundle()` to raise uncaught `requests.RequestException` or `TypeError: int(None)`; `Overview` silently omitted metrics without guidance; `Team Analysis` formatted `NaN` medians as `"nans"`.
4. **Hover-Text `None` Safety (`relay/visualization.py`):** `plot_coverage_frame` threw `TypeError` if `speed` or `delta_t_s` contained `None`/`null`.
5. **Documentation Inconsistencies (Phase 4A):**
   - `docs/RELAY_REPRODUCIBILITY_INVENTORY.md` and `docs/RELAY_RESEARCH_MASTER_REPORT.md` falsely stated no `.git` repository was initialized, and listed legacy Phase 1 scripts without noting they are absent from the public repository.
   - `docs/METRICS_MATHEMATICS.md` still described pre-Phase-3C `relay/handovers.py` behavior (`min_detected_share = 0.50` unapplied, `>5.0s` gaps discarded, `0.0s` swaps inside `overlap_handover`, non-contiguous `COT`).
   - `docs/CAUSAL_EVALUATION_REPORT_V2.md` still claimed `M3 -> M4` confirmed temporal handover history signal without noting the Phase 3A negative finding (`Exp F2 -> Exp E`: `ΔPR = -0.0010, p = 0.9563`), and labeled `1,007` positives as `"pass received"` instead of completed-pass releases.
   - `docs/RELAY_PHASE4B_REPRODUCIBILITY_REPAIR.md` contained a `data_cache/matches/matches.json` path typo and omitted `.github/workflows/ci.yml` when discussing Linux CI.
   - Minor comment/docstring drift in `relay/handovers.py`, `relay/exposure.py`, and `scripts/run_research_pipeline.py` referred to `"pass reception"` instead of completed-pass release (`frame_end`).

---

## 4. Every Modification Made

| File | Modification | Priority |
| :--- | :--- | :--- |
| `scripts/run_phase3b_audit.py` | Made `sensitivity_and_errors.json` loading optional (`if sens_path.exists() else {}`) so clean-room Phase 3B runs do not crash. | P0 / P1 |
| `scripts/build_phase4_consolidation.py` | Removed stale `R1` issue about `reproduce_all.py`; aligned `unresolved_reproducibility_issues` (`R1–R3`) with current `HEAD`. | P1 |
| `app.py` | Added offline/network exception handling in `load_matches_catalog`, `_setup_sidebar`, and `_match_detection_bundle`; added clean-checkout banner + saved PNG display on `Overview`; guarded `Pose Lab` keys and `Team Analysis` `NaN` median formatting. | P0 / P1 |
| `relay/visualization.py` | Guarded `None`/`NaN` values in `speed` and `delta_t_s` hover strings inside `plot_coverage_frame`. | P0 |
| `relay/evaluation.py` | Removed redundant `C=1.0` argument from `LogisticRegression(max_iter=1000, random_state=random_state)` (exact `0.0` numerical diff; eliminates 93 `scikit-learn 1.10.0` `FutureWarning`s). | P2 |
| `relay/handovers.py`, `relay/exposure.py`, `scripts/run_research_pipeline.py` | Clarified comments/docstrings/metadata strings to specify **completed-pass release** (`player_possession.frame_end`) while preserving frozen column name `pass_received_within_horizon`. | P1 |
| `docs/METRICS_MATHEMATICS.md` | Updated §2–3 to match Phase 3C `relay/handovers.py` (`min_detected_share = 0.50` enforced, `>5.0s` censoring flags retained, `instant_handover` separated, contiguous `COT`). | P1 |
| `docs/CAUSAL_EVALUATION_REPORT_V2.md` | Updated `"pass received"` -> `"completed-pass releases"` and added Phase 3A negative-finding clarification on `M3 -> M4` vs `Exp F2 -> Exp E`. | P1 |
| `docs/RELAY_REPRODUCIBILITY_INVENTORY.md`, `docs/RELAY_RESEARCH_MASTER_REPORT.md`, `docs/RELAY_PHASE4B_REPRODUCIBILITY_REPAIR.md` | Corrected Git VCS status, removed `matches/matches.json` typo, clarified `.github/workflows/ci.yml` Linux CI vs macOS-only lockfile vs untested Windows, and marked legacy Phase 1 scripts as absent from repository. | P1 |
| `tests/test_app_and_viz.py`, `tests/test_reproducibility.py` | Added tests for `None` hover values, offline clean-checkout rendering across all 7 Streamlit pages without network, synthetic match detection rendering of Pages 2–4, and Phase 3B/4 clean-room script guards (`1cbf7af`). | P1 |
| `.github/workflows/ci.yml`, `README.md`, `app.py`, `docs/METRICS_MATHEMATICS.md`, `docs/FINAL_PRESENTATION_GUIDE.md` | Release polish (`8a784c2`): added `workflow_dispatch` and `actions/checkout@v7` / `actions/setup-python@v7` in CI, updated `README.md` install command to `pip install -e ".[dev]"`, added offline chart fallbacks in `app.py` (`Team Analysis` & `Research Evidence`) and heuristic `DWE` clarification, documented full TTI assumptions and heuristic `DWE` definition in `METRICS_MATHEMATICS.md`, and created `docs/FINAL_PRESENTATION_GUIDE.md`. | P1 |

---

## 5. Tests Executed and Actual Results

| Check | Outcome | Exact Result |
| :--- | :--- | :--- |
| **Syntax / Bytecode Compilation** (`Python 3.14.2`, `3.13.9`, `3.12.14`) | **PASSED** | `python -m compileall -q relay scripts tests app.py` exited `0` on all three Python versions. |
| **Dependency Consistency** (`pip check`) | **PASSED** | `No broken requirements found.` |
| **Module Import Checks** (`relay.*`, `app`, `scripts.*`) | **PASSED** | All `11` `relay` modules, `app`, and all `9` scripts imported cleanly (`ALL_IMPORTS_OK`). |
| **Automated Test Suite** (`.venv/bin/pytest --cov=relay --cov-report=term-missing`) | **42 PASSED, 1 SKIPPED** | `42 passed, 1 skipped, 0 warnings` in `14.13s`; `88%` statement coverage (`2025` statements, `244` missed). |
| **Frozen Manifest Test** (`test_verify_frozen_artifacts_passes_on_workspace_manifest`) | **SKIPPED / BLOCKED** | Skipped automatically because `data_cache/research/phase4_consolidation/artifact_integrity_manifest.json` is not in the clean Git checkout. |
| **Reproducibility CLI (`--verify-only`)** | **BLOCKED (Expected)** | Exits `1` with `[VERIFY FAIL] Integrity manifest not found...` in clean checkout without `data_cache/`. |
| **Reproducibility CLI (`--phases phase2`)** | **BLOCKED (Expected)** | Exits `1` with `[REPRODUCE BLOCKED] Missing local SkillCorner match cache...` unless `--fetch-missing` or cached `data_cache/` is provided. |
| **Configured Linting (`ruff` / `flake8`)** | **NOT RUN** | No linter is configured in `pyproject.toml` or `.github/workflows/ci.yml`. |
| **GitHub Actions CI (`8a784c2`, Run 3 `50269952488`)** | **PASSED** | `completed successfully` (`4 jobs completed` on `ubuntu-latest`: `test (3.11)` `1m 9s`, `test (3.12)` `2m 19s`, `test (3.13)` `1m 11s`, `test (3.14)` `1m 7s`) running `pip install -e ".[dev]"` and `pytest --cov=relay --cov-report=term-missing` without `data_cache/` (superseding `1cbf7af` `Run 2` `50266858682`, which also passed). |
| **Full 20-Match Pipeline & 2-Match Body-Pose Run** | **NOT RUN (Clean Checkout)** | Excluded `~3.3 GB` SkillCorner & HuggingFace datasets are not stored in Git, and full 20-match raw recomputation was not performed in this clean checkout; reported empirical metrics come from the pre-existing saved research outputs and committed `assets/*.png` figures. |

---

## 6. Streamlit Application Verification

- **Server Startup (`streamlit run app.py` headless):** **PASSED** — Streamlit server started successfully and returned HTTP/1.1 200 OK. Verified on port `8501` and post-polish on port `8502`, stopped cleanly after verification.
- **Headless Application & 7-Page Coverage (`tests/test_app_and_viz.py`):** **PASSED**
  - `test_streamlit_app_all_pages_boot_cleanly`: Verifies app boot and Pages 1, 5, 6, 7.
  - `test_clean_checkout_app_and_pages_make_no_network_calls`: Verifies zero HTTP requests during clean-checkout boot.
  - `test_offline_clean_checkout_all_7_pages_graceful_without_network`: Simulates `requests.ConnectionError` with no `data_cache/` and verifies all 7 pages (`Overview`, `Match Explorer`, `Handover Lab`, `Tactical Timeline`, `Pose Lab`, `Team Analysis`, `Research Evidence`) render without exceptions.
  - `test_match_pages_2_to_4_render_with_synthetic_detection`: Exercises Pages 2, 3, and 4 end-to-end using a real `HandoverDetector` run on synthetic tracking data (`4` KPI metrics + dataframe on Handover Lab, `3` metrics on Tactical Timeline, frame slider on Match Explorer).
- **Live Chrome Browser Visual / DOM Inspection:** **BLOCKED** — Chrome DevTools remote debugging was unavailable (`DevToolsActivePort` not found because Google Chrome was not running with remote debugging enabled). Visual styling and layout were not inspected in a live Chrome window.

---

## 7. Reproducibility & Research Artifact Audit

- **Saved Figures Verified (`assets/*.png`):** Visually inspected all `8` committed PNG charts (`fig2_benchmark_comparison_v2.png`, `fig3_calibration_reliability.png`, `phase3a_fig1`–`fig4`, `phase3c_fig1`–`fig2`). Every plotted metric matches `README.md`, `app.py`, and `docs/`:
  - **Prospective Benchmark (`n = 59,792` landmarks, `1,007` completed-pass releases, `1.684%` base rate):** `M1 = 0.0179`, `M2 = 0.0306`, `M3 = 0.0486`, `M4 = 0.0559` (`qECE = 0.00106`), `M5 = 0.0593` (`ROC-AUC = 0.7796`, `BSS = +0.0220`, `precision@top10 = 6.31%`). `M5 > M2` in `19/20` matches (`p < 0.0001`), while `M5 vs M4` (`+0.0034`, `10/20` wins, `p = 0.277`) is not statistically significant. Replicates on strict unextrapolated `[t0-9..t0]` tracking (`n = 30,873`, `665` releases, `M5 = 0.0620` vs `M2 = 0.0369`).
  - **Negative Predictive Findings Confirmed Honestly:** Removing temporal handover-history covariates (`Exp F2 -> Exp E`) gives HGBT `0.0603 -> 0.0593` (`ΔPR = -0.0010`, `p = 0.9563`); body-pose `XY + ORP` (`0.0971`) does not outperform `XY` alone (`0.0970`) across `1925299` & `1996435` (`n = 4,033`, `~62–69%` missing skeleton joints).
  - **Retrospective Taxonomy (`41,788` valid open-play `detected_share >= 0.50` events of `68,650` unfiltered):** `overlap_handover` (`11,794`, `ER = 0.72%`), `instant_handover` (`492`, `ER = 1.02%`), `gapped_handover` (`9,653`, median `HGT = 2.8 s`, `ER = 2.59%`, non-monotonic sub-2s ER), `self_recovery` (`7,420`, `ER = 2.39%`), `unrestored_exposure` (`12,429`, `ER = 4.11%`).
- **README Compliance:** `README.md` is `821` words (`<= 1,000`-word limit) with `2` figures and `0` tables (`<= 2`-figure/table limit), zero local paths, and zero credentials.

---

## 8. Unavailable Data & Skipped / Blocked Checks

1. **External SkillCorner & Body-Pose Data (`~3.3 GB`):** Excluded from Git (`data_cache/` is gitignored). Consequently, the 20-match raw recomputation, `--verify-only` against the `40`-file SHA-256 manifest, and `test_verify_frozen_artifacts_passes_on_workspace_manifest` could not execute offline in this clean checkout.
2. **Live Chrome Browser Verification:** Blocked by missing Chrome DevTools remote debugging session (`DevToolsActivePort`).
3. **Linux GitHub Actions & Windows:** Linux CI (`ubuntu-latest`, Python `3.11–3.14`) ran and passed on `8a784c2` (`Run 3`, ID `50269952488`, all 4 matrix jobs succeeded), while local checks ran on macOS `arm64`; Windows remains unconfigured and untested. Any subsequent commit triggers a new CI run on push.

---

## 9. Remaining Scientific & Operational Limitations

- `ER` tracks **completed-pass release** (`player_possession.frame_end`, median `1.3 s` before receiver `frame_start`), retaining legacy column name `pass_received_within_horizon` for Parquet compatibility.
- `43.3%` of player-frames (`42.0%` at prospective `t0`) rely on SkillCorner offline broadcast extrapolation; open-play filtering uses post-match `phases_of_play`; top-decile precision is `6.31%` (`BSS +0.0220`). Thus **live real-time deployment is not validated**.
- SkillCorner Open Data lacks coaching assignment labels (man-marking vs. zonal), so `is_transfer` reflects geometric bipartite TTI transitions rather than tactical intent.
- `HistGradientBoostingClassifier` exhibits `~±0.003` PR-AUC sensitivity if input row/feature order is altered outside `CANONICAL_PROSPECTIVE_NUMERIC_ORDER`.

---

## 10. Final Submission Readiness Verdict

**SUBMISSION-READY (Code, Tests, Scientific Integrity, & Documentation Verified; External Data & Live Chrome Inspection Documented)**

From a clean GitHub checkout, the `relay` package, scripts, documentation, and 7-page Streamlit application compile cleanly across Python `3.12–3.14`, pass `42/42` executed tests (`1` manifest test skipped cleanly without `data_cache/`), boot the Streamlit server cleanly (`HTTP 200`), handle missing/offline caches without crashing, and present scientifically honest, internally consistent results (including null findings for temporal handover history and body-pose ORP). The only unexecuted checks are live Chrome visual inspection (blocked by unavailable remote debugging) and full 20-match raw-data regeneration (requires downloading the excluded `~3.3 GB` external SkillCorner/HuggingFace datasets).
