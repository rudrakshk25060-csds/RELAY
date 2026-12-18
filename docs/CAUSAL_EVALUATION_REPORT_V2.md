# RELAY — Causal Prospective Evaluation Report (`causal_v2`)

**Scope:** Phase 2 Prospective Causal Migration, Rare-Event Calibration, Match-Cluster Inference & Tracking-Quality Stratification across all 20 cached SkillCorner matches.  
**Preservation Guarantee:** Original baseline outputs in `data_cache/research/research_results.json` and retrospective descriptive analytics remain preserved untouched. All Phase 2 outputs reside in `data_cache/research/causal_v2/`.

---

## 1. Analytical Regime Separation & Temporal Contract

RELAY enforces a strict boundary between **retrospective descriptive analytics** and **prospective causal prediction**:

| Component | Regime | Inclusion Condition | Saved Artifact |
| :--- | :--- | :--- | :--- |
| **HGT, COT, DWE, ER** (`HandoverDetector`) | Retrospective Descriptive | Completed handover sequences conditioned on restoration (`frame_end`) | `causal_v2/descriptive_handovers_summary.json`, `causal_v2/retrospective_handovers.parquet` |
| **M1–M5 Predictive Benchmark** (`build_causal_prediction_cohort`) | Prospective Causal Prediction | Landmarks triggered strictly from history `<= t0`, de-duplicated via `2.0s` forward cooldown | `causal_v2/prospective_cohort.parquet`, `causal_v2/research_results_v2.json` |

### Prospective Prediction Horizon Contract
- **Prediction Timestamp ($t_0 = \text{frame\_start}$):** Frame where a causal defensive transition occurs after at least `0.40s` (`4` frames, `min_prior_coverage_s=0.40`) of sustained prior effective coverage (`coverage_release`, `overlap_onset`, or `covered_switch`).
- **Observation Horizon ($t \le t_0$):** Strictly trailing Savitzky–Golay polynomial velocity/acceleration estimation over `[t-4..t]` (`compute_player_kinematics`, `compute_ball_kinematics`), instantaneous geometry at `t0`, and `0.5s` causal coverage drop (`max_cov_score[t0-5] - max_cov_score[t0]`). SkillCorner post-match `phases_of_play` labels (`defending_phase`) are **excluded** from all `M1`–`M5` model inputs.
- **Outcome Horizon ($[t_0, t_0 + 2.0\,\text{s}]$):** Forward completed-pass release (`pass_received_within_horizon`, checking `frame_end` of a subsequently completed `player_possession` pass within `20` frames at `10 Hz`) attached exclusively as target label after cohort & feature construction.
- **Anti-Duplication Cooldown:** Minimum `20`-frame (`2.0s`) forward spacing per `(match_id, attacker_id)`. Across `59,792` prospective landmarks and `1,007` positives, the minimum spacing between consecutive positive landmarks is `37` frames (`positives_within_horizon_overlap = 0`).

---

## 2. Cohort Comparison: Legacy Retrospective vs. Prospective `causal_v2`

| Cohort Property | Legacy (`research_results.json`) | Causal V2 (`research_results_v2.json`) |
| :--- | :---: | :---: |
| **Matches** | 20 | 20 |
| **Eligible Samples** | `47,749` retrospective exposure windows | `59,792` causal transition landmarks |
| **Positive Exploitations (2.0s completed-pass release)** | `601` | `1,007` |
| **Base Prevalence ($\bar{p}$)** | `1.26%` | `1.68%` (`0.01684`) |
| **Future-Conditioned Inclusion** | Yes (gap/restoration filters; back-dated overlaps) | **Removed** (`<= t0` only) |
| **Post-Match Phase Feature in Models** | Yes (`defending_phase` in B4/B4b/B4c) | **Removed** (0 phase features in M1–M5) |
| **Threshold Selection** | Pooled OOF 90th percentile | **Strictly In-Fold** train 90th percentile |
| **Bootstrap Resampling** | Row-level i.i.d. (`n_boot=400`) | **Match-Cluster** (`n_matches=20, n_boot=1000, seed=42`) |
| **Primary Calibration Metric** | Equal-width ECE (`10` `[0,1]` bins) | **Quantile-Binned ECE (`qECE`, 10 deciles)** + **BSS** |

Landmark composition in `causal_v2` (`59,792` total):
- `coverage_release`: `29,960` landmarks, `808` positives (`2.70%` base rate, `63.7%` both detected at $t_0$)
- `overlap_onset`: `20,511` landmarks, `117` positives (`0.57%` base rate, `53.5%` both detected at $t_0$)
- `covered_switch`: `9,321` landmarks, `82` positives (`0.88%` base rate, `49.8%` both detected at $t_0$)

Retrospective descriptive analytics remains preserved separately (`52,691` total events across 20 matches: `21,840` overlap handovers, `12,533` unrestored exposures, `10,097` gapped handovers, `8,221` self-recoveries).

---

## 3. Prospective 5-Model Benchmark (All Landmarks, $n = 59,792$, $1,007$ Positives)

Evaluated on identical 5-fold match-disjoint `GroupKFold` splits saved in `data_cache/research/causal_v2/oof_predictions.parquet` and `per_fold_metrics.json`:

| Model | Features | PR-AUC [95% Cluster CI] | ROC-AUC [95% Cluster CI] | Brier Score | BSS [95% Cluster CI] | qECE (10 Quantiles) | Precision / Recall @Top10% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1: Nearest Defender** (`logistic`) | Nearest defender dist | `0.0179` `[0.0166, 0.0198]` | `0.5257` `[0.5081, 0.5426]` | `0.01656` | `+0.0001` `[-0.0002, +0.0002]` | `0.00202` | `1.84%` / `10.92%` |
| **M2: Standard Spatial/Kinematic** (`logistic`) | 1st/2nd def dist, closing speed, ball pressure, goal dist, att speed | `0.0306` `[0.0267, 0.0364]` | `0.6368` `[0.6181, 0.6554]` | `0.01649` | `+0.0044` `[+0.0026, +0.0062]` | `0.00154` | `3.74%` / `22.05%` |
| **M3: RELAY (No Temporal Dynamics)** (`logistic`) | Static RELAY geometry (`best_delta_t`, `best_tti`, `backup_tti`, `danger`, etc.) | `0.0486` `[0.0429, 0.0572]` | `0.7580` `[0.7429, 0.7733]` | `0.01629` | `+0.0162` `[+0.0129, +0.0199]` | `0.00108` | `5.67%` / `33.57%` |
| **M4: RELAY Logistic** (`logistic`) | Full causal RELAY + temporal dynamics (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) | `0.0559` `[0.0488, 0.0691]` | `0.7745` `[0.7600, 0.7884]` | `0.01625` | `+0.0188` `[+0.0140, +0.0247]` | **`0.00106`** | `6.03%` / `35.75%` |
| **M5: RELAY HGBT** (`hgbt`) | Same full causal RELAY feature set | **`0.0593`** `[0.0517, 0.0708]` | **`0.7796`** `[0.7655, 0.7936]` | **`0.01619`** | **`+0.0220`** `[+0.0183, +0.0258]` | `0.00165` | **`6.31%`** / **`37.54%`** |

### Key Takeaways
1. **Substantial Gain Over Strong Spatial/Kinematic Baseline (`M2 -> M4/M5`):** Relative to `M2` (which already includes nearest/2nd-nearest defender distance, closing speed, ball pressure distance, goal distance, and attacker speed), `M4 RELAY Logistic` raises PR-AUC from `0.0306` to `0.0559` (`+82.7%` relative), ROC-AUC from `0.6368` to `0.7745`, and BSS from `+0.0044` to `+0.0188`; `M5 RELAY HGBT` reaches `PR-AUC = 0.0593` (`3.52x` base prevalence), `ROC-AUC = 0.7796`, and `BSS = +0.0220`.
2. **Temporal Dynamics vs. Trailing Velocity Kinematics (`M3 -> M4/M5`, clarified in Phase 3A):** Adding `coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`, `attacker_speed_start`, and `nearest_def_closing_speed_mps` improves `M3 -> M4` from PR-AUC `0.0486` to `0.0559` (`ROC-AUC 0.7580 -> 0.7745`, `BSS +0.0162 -> +0.0188`). However, controlled Phase 3A ablation (`docs/RELAY_FEATURE_ABLATION_REPORT.md`, `Exp F2 -> Exp E`) proved that when trailing velocity kinematics (`attacker_speed_start`, `nearest_def_closing_speed_mps`) are held fixed, removing the three explicit handover-history variables (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) causes no statistically distinguishable loss (`HGBT 0.0603 -> 0.0593`, `ΔPR = -0.0010`, Wilcoxon `p = 0.9563`). Thus, the `M3 -> M4` gain reflects instantaneous kinematics and pass-lane geometry rather than handover-clock history.
3. **Why Equal-Width ECE Was Replaced (`qECE` vs. `equal_width_ece`):** For `M1`, equal-width `[0, 1]` binning collapsed 100% of predictions into `[0, 0.1)`, producing an uninformative `equal_width_ece = 0.000018`, whereas 10 equal-count quantile bins resolve calibration errors across probability deciles (`qECE = 0.00202` for `M1`, falling to `0.00106` for `M4`).

![RELAY Causal V2 Prospective Benchmark](../assets/fig2_benchmark_comparison_v2.png)

![Zoomed Quantile Reliability & Calibration](../assets/fig3_calibration_reliability.png)

---

## 4. Per-Fold Cross-Validation Stability (`M4` & `M5`)

| Fold | Samples | Positives | `M4` PR-AUC | `M4` ROC-AUC | `M4` BSS | `M4` qECE | `M5` PR-AUC | `M5` ROC-AUC | `M5` BSS | `M5` qECE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 11,952 | 204 | `0.0473` | `0.7568` | `+0.0123` | `0.00415` | `0.0534` | `0.7703` | `+0.0184` | `0.00205` |
| 1 | 12,114 | 181 | `0.0515` | `0.7622` | `+0.0129` | `0.00339` | `0.0556` | `0.7712` | `+0.0187` | `0.00248` |
| 2 | 11,879 | 207 | `0.0741` | `0.8033` | `+0.0270` | `0.00329` | `0.0676` | `0.8071` | `+0.0253` | `0.00365` |
| 3 | 11,921 | 216 | `0.0698` | `0.7846` | `+0.0244` | `0.00222` | `0.0676` | `0.7859` | `+0.0242` | `0.00353` |
| 4 | 11,926 | 199 | `0.0535` | `0.7662` | `+0.0158` | `0.00319` | `0.0665` | `0.7664` | `+0.0224` | `0.00392` |

Both `M4` and `M5` remain consistently positive in BSS (`+0.0123` to `+0.0270` for `M4`; `+0.0184` to `+0.0253` for `M5`) across every held-out match fold.

---

## 5. Tracking Quality Stratification & Extrapolation Caveat

SkillCorner tracking labels `is_detected == True` when an individual player trajectory point is observed in broadcast camera detections rather than filled via offline broadcast optical extrapolation (`is_detected == False`). `both_detected_start` is `True` when both the target attacker and primary defender at $t_0$ have `is_detected == True`.

| Cohort Subset | `n` | Positives (Rate) | `M1` PR / ROC | `M2` PR / ROC | `M4` PR / ROC (BSS) | `M5` PR / ROC (BSS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Landmarks** | `59,792` | `1,007` (`1.68%`) | `0.0179` / `0.5257` | `0.0306` / `0.6368` | `0.0559` / `0.7745` (`+0.0188`) | `0.0593` / `0.7796` (`+0.0220`) |
| **Detected-Only (`both_detected_start == True`)** | `34,702` | `722` (`2.08%`) | `0.0197` / `0.4755` | `0.0350` / `0.6187` | `0.0602` / `0.7502` (`+0.0185`) | `0.0620` / `0.7602` (`+0.0209`) |
| **Extrapolated (`both_detected_start == False`)** | `25,090` | `285` (`1.14%`) | `0.0138` / `0.5655` | `0.0227` / `0.6508` | `0.0511` / `0.8040` (`+0.0184`) | `0.0509` / `0.7950` (`+0.0208`) |

**Historical Window Extrapolation Caveat:** Even within the `both_detected_start == True` subset (`34,702` landmarks), **`1,511` landmarks (`4.4%`)** still contain at least one `is_detected == False` frame in the trailing `[t0-4..t0-1]` causal velocity/coverage window (`both_detected_hist5 == False`), and SkillCorner's offline extrapolated trajectories themselves originate from broadcast tracking models.

---

## 6. Body Pose Validation (`causal_v2`, Matches `1925299` & `1996435`)

Re-run via `scripts/run_bodypose_study.py --full --causal-v2` using `build_causal_prediction_cohort`, strict detection gating (`attacker_detected == True` and `out_def_is_detected == True`), removal of `defending_phase`, and `20`-frame embargoed chronological blocks (`n = 4,033` samples, `96` positives):
- **Model A (RELAY XY Causal Features Only):** `PR-AUC = 0.0970 [0.0699, 0.1495]`, `ROC-AUC = 0.8000`, `BSS = +0.0347`, `qECE = 0.00559`
- **Model B (RELAY XY + Body Orientation ORP):** `PR-AUC = 0.0971 [0.0675, 0.1587]`, `ROC-AUC = 0.7989`, `BSS = +0.0338`, `qECE = 0.00435`

**Interpretation:** Once phase leakage and future boundary leakage are removed, static `t0` body-orientation features do not yield a statistically distinguishable discrimination improvement over XY kinematics (`PR-AUC 0.0971 vs 0.0970`, overlapping CIs), though back-turned defenders (`135–180°`, `n = 1,995`) exhibit higher descriptive pass exploitation (`2.71%` received, `3.51%` targeted) than attacker-facing defenders (`0–45°`, `n = 411`, `1.70%` received/targeted).

---

## 7. Remaining Limitations

1. **Modest Absolute Probability Skill (`BSS ≈ +0.022`):** While `M5` achieves `3.52x` prevalence PR-AUC (`0.0593` vs `0.0168`), most off-ball defensive gaps are never exploited (`~98.3%` negative rate), leaving absolute precision at top-10% operating alert rate at `6.31%`.
2. **Upstream Tracking Smoothing:** Extrapolated tracks (`42.0%` of landmarks at $t_0$ and `4.4%` of trailing 5-frame histories inside `both_detected_start`) originate from SkillCorner's offline optical reconstruction rather than strictly causal real-time broadcast detections.
3. **Uniform Kinematic Assumptions & Open-Play Set-Play Filter:** Uniform physical TTI thresholds (`vmax=8.0 m/s`, `amax=5.5 m/s^2`) are not player-specific, and `build_causal_prediction_cohort` filters `defending_set_play` at $t_0$ using SkillCorner's `phases_of_play` table.
