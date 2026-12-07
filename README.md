# RELAY: The Defensive Handover Clock

*Every defensive gap has a clock.*  
**SkillCorner × PySport Analytics Cup 2.0 · Football · Defensive Positioning**

---

## 1. Purpose & Research Regimes

Static defensive metrics—nearest-defender distance or block compactness—ignore **passing-lane interception geometry** and **coverage transitions** between defenders. **RELAY** separates three analytical regimes (math in [`docs/METRICS_MATHEMATICS.md`](docs/METRICS_MATHEMATICS.md); consolidated record in [`docs/RELAY_RESEARCH_MASTER_REPORT.md`](docs/RELAY_RESEARCH_MASTER_REPORT.md)):

- **Regime A — Prospective Prediction (`causal_v2`):** Forecasts 2.0s completed-pass releases (`player_possession.frame_end`) from causal (`t <= t0`) features at transition landmarks.
- **Regime B — Controlled Feature Attribution (`causal_v3_ablation`):** Isolates geometric, kinematic, and temporal feature groups under identical 5-fold match-disjoint `GroupKFold` splits.
- **Regime C — Retrospective Handover Measurement (`phase3c_measurement_repair`):** Post-hoc classification of completed open-play tracking sequences using observed endpoints (non-predictive).

---

## 2. Dataset & Methodology

Across **20 SkillCorner Open Data A-League matches** (`1,244,814` frames; `19,334,986` player-frame rows; `56.7%` computer-vision detected vs `43.3%` offline extrapolated; `2` body-pose matches `1925299` & `1996435`), RELAY builds:

1. **Causal Kinematics (`relay.preprocessing`):** Streams raw JSONL tracking into Parquet caches and estimates velocity/acceleration via strictly causal right-endpoint Savitzky–Golay smoothing (`[t-4..t]`) before possession-based `+x` normalization.
2. **Bipartite Time-to-Intercept (`relay.coverage`):** Combines directional kinematic TTI toward an attacker's projected `0.6 s` reception point or passing-lane shadow against an `18 m/s` pass—adding a `+0.15 s` extrapolation uncertainty penalty—into smooth coverage `C(d, a)` with hysteresis (`0.50` enter / `0.40` exit, `<= 12 m`).
3. **Evaluation & Handovers (`relay.evaluation`, `relay.handovers`, `relay.exposure`, `relay.bodypose`):** Evaluates `59,792` causal transition landmarks (`>= 0.40 s` prior cover, `2.0 s` forward cooldown) separately from repaired retrospective events and exploratory *Orientation Readiness Penalty* (`ORP`).

---

## 3. Empirical Results & Negative Findings

### Prospective Benchmark (`n = 59,792` landmarks, `1,007` pass releases, `1.684%` base rate)
- **M1 Nearest Defender (`logistic`):** `PR-AUC = 0.0179 [0.0166, 0.0198]`, `ROC-AUC = 0.5257`, `BSS = +0.0001`.
- **M2 Spatial/Kinematic (`logistic`, `6` features):** `PR-AUC = 0.0306 [0.0267, 0.0364]`, `ROC-AUC = 0.6368`, `BSS = +0.0044`.
- **M3 RELAY Static (`logistic`, `13` features):** `PR-AUC = 0.0486 [0.0429, 0.0572]`, `ROC-AUC = 0.7580`, `BSS = +0.0162`.
- **M4 RELAY Logistic (`18` features):** `PR-AUC = 0.0559 [0.0488, 0.0691]`, `ROC-AUC = 0.7745`, `BSS = +0.0188`, `qECE = 0.00106`.
- **M5 RELAY HGBT (`18` features):** `PR-AUC = 0.0593 [0.0517, 0.0708]`, `ROC-AUC = 0.7796`, `BSS = +0.0220`, `precision@top10 = 6.31%`.

`M5` outperforms `M2` in `19/20` matches (`ΔPR-AUC = +0.0287`, Wilcoxon `p < 0.0001`), while `M5` vs `M4` is not statistically significant (`+0.0034`, `10/20` wins, `p = 0.277`). On unextrapolated `[t0-9..t0]` tracking (`n = 30,873`, `665` releases, `2.154%`), `M5` holds at `0.0620` vs `M2 = 0.0369`.

![Prospective Benchmark Comparison](assets/fig2_benchmark_comparison_v2.png)

![Calibration Reliability](assets/fig3_calibration_reliability.png)

### Key Negative Predictive Findings
- **Temporal Handover History:** Removing handover-history variables (`Exp F2 -> Exp E`) yields no statistically distinguishable loss (HGBT `0.0603 -> 0.0593`, `ΔPR = -0.0010`, `p = 0.9563`); gains come from pass-lane distance (`ball_to_att_dist_m`, `dx_ahead_of_ball_m`), TTI coverage (`best_delta_t_start_s`), and speed.
- **Body Pose (`1925299` & `1996435`, `n = 4,033`):** `XY + ORP` (`0.0971`) does not outperform `XY` alone (`0.0970`), limited by `~62–69%` missing skeleton joints.

### Retrospective Taxonomy (`41,788` open-play `det >= 0.50` events of `68,650` unfiltered)
- **`overlap_handover` (`11,794`, `28.2%`):** median `COT = 0.5 s`, 2s pass-release rate (`ER`) = `0.72%`.
- **`instant_handover` (`492`, `1.2%`):** same-frame `0.0 s` swap, `ER = 1.02%`.
- **`gapped_handover` (`9,653`, `23.1%`):** median `HGT = 2.8 s`, `ER = 2.59%`. Sub-2s `gapped_handover` ER is **non-monotonic** (`1.24%` at `0.2–0.5s`, `0.51%` at `0.5–1.0s`, `0.46%` at `1.0–2.0s`), rising in prolonged gaps (`2.06%` at `2.0–5.0s`, `5.54%` at `>5.0s`).
- **`self_recovery` (`7,420`, `17.8%`):** non-transfer recovery (`ER = 2.39%`).
- **`unrestored_exposure` (`12,429`, `29.7%`):** right-censored interval end (`ER = 4.11%`).

---

## 4. Limitations, Installation & Open-Source Usage

- **Scientific Limits:** Outcome `ER` tracks **completed-pass release** (`frame_end`, median `1.3 s` before receiver `frame_start`); `43.3%` offline extrapolated tracking (`42.0%` at `t0`), post-match `phases_of_play`, and `6.31%` top-decile precision mean **live real-time deployment has not been validated**; SkillCorner lacks coaching assignment labels, so results reflect observational geometric transitions rather than causal intent.
- **No Competition Data Included:** Zero SkillCorner tracking or body-pose files are stored in Git (`data_cache/` is gitignored).
- **Platform Scope:** Cross-platform dependencies live in `pyproject.toml` / `requirements.txt`; local validation ran on `macOS arm64` (`Python 3.14.2`, pinned dev lockfile `requirements-lock-macos-arm64.txt` is macOS-only and unsuitable for Linux). Linux CI (`ubuntu-latest`, Python `3.11–3.14`) is configured in `.github/workflows/ci.yml`.
- **Clean-Checkout & Reproduction:** Offline unit/UI tests run without external data; full pipeline regeneration requires separately authorized network downloads (`~2.0 GB` SkillCorner Open Data + `~1.3 GB` HuggingFace body-pose); `--verify-only` requires the local Phase 4 manifest and its `40` artifacts in `data_cache/research/`.

```bash
# 1. Clean checkout: install package + run offline tests (no data_cache required)
python -m venv .venv && .venv/bin/pip install -r requirements.txt pytest pytest-cov
.venv/bin/pytest

# 2. Full authorized reproduction (downloads ~3.3 GB external SkillCorner/HF datasets)
PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --phases all --include-bodypose --fetch-missing

# 3. Verify frozen SHA-256 manifest (only after local data_cache/research/ exists)
PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --verify-only

# 4. Launch 7-page RELAY Studio (offline audit UI)
.venv/bin/streamlit run app.py
```

Modular MIT-licensed `relay-analytics` package ([`LICENSE.md`](LICENSE.md)) with YAML config (`configs/default.yaml`), `HandoverDetector` Python API, `40`-artifact integrity checks, and interactive Streamlit studio.
