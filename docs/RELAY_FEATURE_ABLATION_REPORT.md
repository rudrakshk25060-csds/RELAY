# RELAY — Phase 3A: Feature Ablation and Scientific Contribution Audit

**Output Directory:** `data_cache/research/causal_v3_ablation/`  
**Cohort Preserved:** `59,792` strictly causal prospective landmarks (`1,007` positives, `1.684%` base rate) across `20` cached SkillCorner matches (`data_cache/research/causal_v2/prospective_cohort.parquet`).  
**Evaluation Protocol:** Match-level 5-fold `GroupKFold` (`random_state=42`), fold-local preprocessing (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`), match-cluster paired bootstrap (`n_boot=1000, seed=42`), paired 20-match Wilcoxon signed-rank tests, and held-out out-of-fold permutation importance (`n_repeats=10`).

---

## 1. Research Question

> **Does the RELAY temporal defensive handover framework provide measurable predictive information beyond conventional spatial and kinematic features?**

**Short Answer:**  
Yes for **RELAY's combined geometric pass-lane and kinematic Time-to-Intercept representation**, which nearly doubles PR-AUC over conventional spatial/kinematic baselines (`0.0306 -> 0.0559` Logistic, `0.0593` HGBT; `19/20` matches improved, Wilcoxon $p < 0.0001$). However, controlled ablation proves this gain is driven primarily by **instantaneous pass-lane feasibility and kinematic coverage geometry at $t_0$** (`ball_to_att_dist_m`, `dx_ahead_of_ball_m`, `best_delta_t_start_s`, `attacker_speed_start`), whereas **explicit temporal handover-history features (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) add virtually zero incremental predictive signal once instantaneous kinematics are included** (HGBT `ΔPR = -0.0010`, CI `[-0.0035, +0.0009]`, Wilcoxon $p = 0.956$).

---

## 2. Methodology & Feature Taxonomy (Part A)

All `18` active features in `M4`/`M5` (plus experimental orientation and tracking-quality metadata) map onto six analytical groups computed strictly from observations at $t \le t_0$:

| Group | Features (`p`) | Mathematical Definition & Origin |
| :--- | :--- | :--- |
| **1a. Static Spatial / Kinematic Baseline (`M2`)** | `nearest_dist_start_m_exact`, `second_nearest_dist_start_m`, `nearest_def_closing_speed_mps`, `ball_pressure_dist_m`, `att_dist_to_goal_m`, `attacker_speed_start` (`6`) | Exact Euclidean nearest & 2nd-nearest defending outfielder distance to attacker at $t_0$; closing velocity projection `(v_d - v_a) · u_{d→a}` using causal trailing 5-frame SG velocities; nearest defender distance to ball; Euclidean distance to goal center `(+L/2, 0)`; causal SG attacker speed (`relay/evaluation.py`, `relay/preprocessing.py`). |
| **1b. Extended RELAY Spatial Context** | `ball_to_att_dist_m`, `dx_ahead_of_ball_m`, `def_width_m`, `def_length_m` (`4`) | Euclidean pass distance from ball to attacker `||p_a - p_b||_2`; downfield ball-to-attacker progression `x_a - x_b` along attacking `+x`; cross-pitch and longitudinal defending outfielder spread (`relay/evaluation.py`). |
| **2. Defensive Coverage Geometry** | `best_delta_t_start_s`, `best_tti_start_s`, `backup_tti_start_s`, `is_exposed_at_start` (`4`) | Best defender interception time margin `max(T_ball - T_def)` across direct marking of `0.6s` projected reception and passing-lane shadow (`relay/coverage.py`); fastest & 2nd-best stored defender kinematic TTI (reaction time + directional turning penalty + trapezoidal sprint + `+0.15s` extrapolation penalty); binary zero-cover flag `n_covering_at_start == 0` (`score >= 0.50`). |
| **3. Temporal Handover Dynamics** | `coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type` (`3`) | `0.5s` causal coverage change `max_cov_score[t0-5] - max_cov_score[t0]`; continuous prior effective hysteretic coverage duration `[t0-L..t0-1]`; categorical causal trigger (`coverage_release`, `overlap_onset`, `covered_switch`) (`relay/evaluation.py`, `relay/handovers.py`). |
| **4. Exposure / Spatial Danger** | `danger_score_start` (`1`) | Convex danger index in `[0, 1]` combining goal-x logistic progression (`0.45`), central y-corridor Gaussian (`0.20`), and passing-lane openness sigmoid on `best_delta_t_start_s` & `dx_ahead_of_ball_m` (`0.35`) (`relay/exposure.py`). |
| **5. Orientation / Readiness (Experimental)** | `def_heading_misalign_deg`, `def_orp_s`, `def_torso_twist_deg` (`0` in 20-match M3–M5) | Quality-gated shoulder/hip orientation relative to attacker vector and Orientation Readiness Penalty `0.25*(1-cos θ)/2`. Evaluated only in `bodypose_results_v2.json` on matches `1925299` & `1996435`. |
| **6. Tracking-Quality Metadata** | `attacker_detected`, `primary_defender_detected`, `both_detected_start`, `both_detected_hist5`, `strict_hist_detected` | Broadcast detection indicators used for cohort stratification and internal `+0.15s` TTI uncertainty penalty (`coverage.py`); not passed as raw columns to `M3`–`M5`. |

---

## 3. Controlled Ablation Experiments (`n = 59,792`, `20` Matches)

Experiments `A`–`F` (plus `F2`, isolating ONLY the `3` temporal handover features while retaining `attacker_speed_start` and `nearest_def_closing_speed_mps`) were evaluated under **both** Logistic Regression and `HistGradientBoostingClassifier` (`HGBT`) on exact `causal_v2` row/feature order (verifying exact `1e-12` OOF probability parity with Phase 2 `M2`, `M3`, `M4`, and `M5`).

### 3.1 Logistic Regression Ablation Ladder

| Experiment | `p` | PR-AUC [95% CI] | ROC-AUC [95% CI] | Brier | BSS [95% CI] | qECE | Fold PR-AUCs (`0..4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Exp A:** Spatial/Kinematic Baseline (`M2`) | `6` | `0.0306` `[0.0267, 0.0364]` | `0.6368` `[0.6181, 0.6554]` | `0.01649` | `+0.0044` `[+0.0026, +0.0062]` | `0.00154` | `0.0313, 0.0229, 0.0367, 0.0329, 0.0380` |
| **Exp B:** Spatial + Coverage | `10` | `0.0445` `[0.0376, 0.0549]` | `0.7318` `[0.7148, 0.7469]` | `0.01634` | `+0.0129` `[+0.0092, +0.0164]` | `0.00185` | `0.0439, 0.0364, 0.0550, 0.0482, 0.0515` |
| **Exp C:** + Temporal Handover | `13` | `0.0453` `[0.0387, 0.0551]` | `0.7378` `[0.7206, 0.7532]` | `0.01634` | `+0.0132` `[+0.0096, +0.0169]` | `0.00203` | `0.0474, 0.0371, 0.0573, 0.0512, 0.0452` |
| **Exp D:** + Exposure Danger | `14` | `0.0453` `[0.0387, 0.0550]` | `0.7376` `[0.7204, 0.7530]` | `0.01634` | `+0.0132` `[+0.0096, +0.0171]` | `0.00225` | `0.0477, 0.0371, 0.0571, 0.0516, 0.0451` |
| **Exp E:** Full RELAY (`M4`) | `18` | **`0.0559`** `[0.0488, 0.0691]` | **`0.7745`** `[0.7600, 0.7884]` | **`0.01625`** | **`+0.0188`** `[+0.0140, +0.0247]` | **`0.00106`** | `0.0473, 0.0515, 0.0741, 0.0698, 0.0535` |
| **Exp F:** Full RELAY No Dynamics (`M3`) | `13` | `0.0486` `[0.0429, 0.0572]` | `0.7580` `[0.7429, 0.7733]` | `0.01629` | `+0.0162` `[+0.0129, +0.0199]` | `0.00108` | `0.0446, 0.0449, 0.0586, 0.0599, 0.0443` |
| **Exp F2:** Full Minus Handover Only | `15` | `0.0549` `[0.0482, 0.0673]` | `0.7723` `[0.7579, 0.7858]` | `0.01625` | `+0.0187` `[+0.0140, +0.0242]` | `0.00144` | `0.0470, 0.0510, 0.0728, 0.0647, 0.0559` |

### 3.2 HistGradientBoosting (`HGBT`) Ablation Ladder

| Experiment | `p` | PR-AUC [95% CI] | ROC-AUC [95% CI] | Brier | BSS [95% CI] | qECE | Fold PR-AUCs (`0..4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Exp A:** Spatial/Kinematic Baseline | `6` | `0.0329` `[0.0295, 0.0381]` | `0.6556` `[0.6411, 0.6703]` | `0.01646` | `+0.0060` `[+0.0047, +0.0073]` | **`0.00130`** | `0.0370, 0.0288, 0.0354, 0.0346, 0.0351` |
| **Exp B:** Spatial + Coverage | `10` | `0.0460` `[0.0417, 0.0518]` | `0.7453` `[0.7302, 0.7599]` | `0.01631` | `+0.0147` `[+0.0125, +0.0168]` | `0.00164` | `0.0459, 0.0411, 0.0535, 0.0517, 0.0465` |
| **Exp C:** + Temporal Handover | `13` | `0.0461` `[0.0416, 0.0526]` | `0.7469` `[0.7320, 0.7616]` | `0.01631` | `+0.0147` `[+0.0124, +0.0169]` | `0.00200` | `0.0465, 0.0445, 0.0546, 0.0497, 0.0465` |
| **Exp D:** + Exposure Danger | `14` | `0.0462` `[0.0416, 0.0527]` | `0.7495` `[0.7353, 0.7632]` | `0.01631` | `+0.0150` `[+0.0126, +0.0172]` | `0.00205` | `0.0458, 0.0440, 0.0554, 0.0522, 0.0472` |
| **Exp E:** Full RELAY (`M5`) | `18` | `0.0593` `[0.0517, 0.0708]` | `0.7796` `[0.7655, 0.7936]` | **`0.01619`** | `+0.0220` `[+0.0183, +0.0258]` | `0.00165` | `0.0534, 0.0556, 0.0676, 0.0676, 0.0665` |
| **Exp F:** Full RELAY No Dynamics | `13` | `0.0568` `[0.0500, 0.0659]` | `0.7714` `[0.7577, 0.7866]` | `0.01623` | `+0.0198` `[+0.0168, +0.0230]` | `0.00186` | `0.0593, 0.0623, 0.0590, 0.0681, 0.0624` |
| **Exp F2:** Full Minus Handover Only | `15` | **`0.0603`** `[0.0528, 0.0712]` | **`0.7805`** `[0.7672, 0.7939]` | **`0.01619`** | **`+0.0224`** `[+0.0188, +0.0258]` | `0.00150` | `0.0556, 0.0599, 0.0680, 0.0673, 0.0736` |

![Controlled Ablation Ladder](../assets/phase3a_fig1_ablation_ladder.png)

---

## 4. Strict Detection-History Audit (Part C)

### Exact Historical Window Audit
Every feature's exact lookback depth was verified against `relay/preprocessing.py` and `relay/coverage.py`:
- Trailing Savitzky–Golay velocity/acceleration (`attacker_speed_start`, `nearest_def_closing_speed_mps`, `best_tti_start_s`, `best_delta_t_start_s`) uses `[t0 - 4 .. t0]` (`5` frames).
- `coverage_drop_05s` (`max_cov_score[t0 - 5] - max_cov_score[t0]`) evaluates `max_cov_score` at `t0 - 5`, whose SG velocity uses `[t0 - 9 .. t0 - 5]`. Therefore, full causal history for the focal actors (`attacker_id`, `outgoing_defender_id`, `ball`, plus `both_detected_hist5` for `primary_defender`) spans a **contiguous 10-frame (`1.0s`) window `[t0 - 9 .. t0]`**.
- **Pitch-wide broadcast caveat:** Requiring *every* defending outfielder on the pitch (`def_width_m`, `def_length_m`) to have `is_detected == True` over `[t0-5..t0]` yields **`0 / 59,792` samples**, because wide broadcast cameras routinely leave far-side defenders out of view (`is_detected == False`).

### Three-Regime Tracking Comparison

| Tracking Regime | `n` (Pos, Base Rate) | `M2` PR / ROC / BSS | `M3` PR / ROC / BSS | `M4` PR / ROC / BSS | `M5` PR / ROC / BSS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. All Observations** | `59,792` (`1,007`, `1.684%`) | `0.0306` / `0.6368` / `+0.0044` | `0.0486` / `0.7580` / `+0.0162` | `0.0559` / `0.7745` / `+0.0188` | `0.0593` / `0.7796` / `+0.0220` |
| **2. Detected at $t_0$ Only (Partial History)**\* | `34,702` (`722`, `2.081%`) | `0.0350` / `0.6187` / `+0.0042` | `0.0559` / `0.7370` / `+0.0169` | `0.0602` / `0.7502` / `+0.0185` | `0.0620` / `0.7602` / `+0.0209` |
| **3. Strict Complete Focal History `[t0-9..t0]`** | `30,873` (`665`, `2.154%`) | `0.0369` / `0.6231` / `+0.0048` | `0.0572` / `0.7386` / `+0.0171` | `0.0612` / `0.7554` / `+0.0188` | `0.0620` / `0.7558` / `+0.0201` |

\* *Regime 2 (`both_detected_start == True`) is **not** a clean detected-only cohort: `1,511 / 34,702` (`4.4%`) contain extrapolated attacker/primary-defender frames in `[t0-4..t0-1]`, and `3,829 / 34,702` (`11.0%`) fail contiguous 10-frame focal/ball detection in `[t0-9..t0]`. Intermediate subsets: `34,244` (`t0` both + ball) and `32,206` (`6`-frame `[t0-5..t0]` focal + ball).*  
Crucially, under **Regime 3 (`30,873` completely unextrapolated `[t0-9..t0]` focal/ball sequences)**, `M4` and `M5` maintain nearly identical gains over `M2` (`PR-AUC 0.0612 / 0.0620 vs 0.0369`, `BSS +0.0188 / +0.0201 vs +0.0048`).

![Detection History Stratification](../assets/phase3a_fig4_detection_history_comparison.png)

---

## 5. Paired Match-Level Statistical Comparisons & Uncertainty (Part D)

Evaluated across `20` paired matches (`match_level_comparisons.json`):

| Comparison (`A vs B`) | Pooled `ΔPR-AUC` [Cluster 95% CI] | Boot $p$ | Match Wins (`B > A`) | Wilcoxon $p$ (`ΔPR`) | Pooled `ΔROC` [95% CI] (Wilcoxon $p$) | Pooled `ΔBSS` [95% CI] (Wilcoxon $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M2 -> M4`** (Spatial -> Full Log.) | **`+0.0253`** `[+0.0197, +0.0338]` | `<0.0001` | `19 / 20` | `<0.0001` | `+0.1377` `[+0.1178, +0.1573]` (`<0.0001`) | `+0.0144` `[+0.0103, +0.0191]` (`<0.0001`) |
| **`M2 -> M5`** (Spatial -> Full HGBT) | **`+0.0287`** `[+0.0230, +0.0358]` | `<0.0001` | `19 / 20` | `<0.0001` | `+0.1428` `[+0.1222, +0.1628]` (`<0.0001`) | `+0.0176` `[+0.0146, +0.0205]` (`<0.0001`) |
| **`Exp A -> Exp E` (HGBT)** | **`+0.0264`** `[+0.0203, +0.0347]` | `<0.0001` | `20 / 20` | `<0.0001` | `+0.1240` `[+0.1071, +0.1394]` (`<0.0001`) | `+0.0160` `[+0.0130, +0.0194]` (`<0.0001`) |
| **`M3 -> M4`** (No Dyn. -> Full Log.) | **`+0.0072`** `[+0.0038, +0.0132]` | `<0.0001` | `16 / 20` | `0.0012` | `+0.0165` `[+0.0109, +0.0218]` (`0.0001`) | `+0.0026` `[+0.0000, +0.0055]` (`0.0826`) |
| **`M4 -> M5`** (Log. -> HGBT) | `+0.0034` `[-0.0017, +0.0080]` | `0.1740` | `10 / 20` | `0.2774` | `+0.0051` `[-0.0019, +0.0114]` (`0.1140`) | **`+0.0032`** `[+0.0003, +0.0060]` (`0.0328`) |
| **`Exp B -> Exp C` (HGBT)** (+Handover) | `+0.0001` `[-0.0011, +0.0013]` | `0.8960` | `12 / 20` | `0.2774` | `+0.0016` `[-0.0023, +0.0054]` (`0.5217`) | `+0.0000` `[-0.0006, +0.0005]` (`0.9273`) |
| **`Exp F -> Exp E` (HGBT)** | `+0.0025` `[-0.0032, +0.0087]` | `0.4380` | `9 / 20` | `0.6742` | `+0.0082` `[+0.0023, +0.0138]` (`0.0328`) | `+0.0021` `[+0.0001, +0.0044]` (`0.1140`) |
| **`Exp F2 -> Exp E` (HGBT)** (-Handover only) | `-0.0010` `[-0.0035, +0.0009]` | `0.2120` | `9 / 20` | `0.9563` | `-0.0008` `[-0.0037, +0.0022]` (`0.5459`) | `-0.0004` `[-0.0010, +0.0003]` (`0.1429`) |

![Paired 20-Match Deltas](../assets/phase3a_fig3_paired_match_deltas.png)

---

## 6. Interpretation: Held-Out Permutation Importance & LOGO Ablation (Part E)

Evaluated strictly on held-out folds (`permutation_importance.json`, `logo_ablation.json`):

### Held-Out Group Permutation & Leave-One-Group-Out (`M5 HGBT` / `M4 Logistic`)

| Feature Group | HGBT Group Perm `ΔPR` (Folds `+`) | HGBT LOGO Retrain `ΔPR` | Logistic Group Perm `ΔPR` | Logistic LOGO Retrain `ΔPR` |
| :--- | :---: | :---: | :---: | :---: |
| **`extended_relay_spatial`** (`ball_to_att`, `dx_ahead`, `def_width/length`) | **`+0.03138`** (`5/5`) | **`-0.01308`** | **`+0.03680`** (`5/5`) | `-0.01059` |
| **`static_spatial_standard`** (`M2` baseline 6) | **`+0.02563`** (`5/5`) | **`-0.01288`** | **`+0.02768`** (`5/5`) | **`-0.01469`** |
| **`defensive_coverage`** (`best_delta_t`, `tti`, `backup_tti`, `is_exposed`) | **`+0.01451`** (`5/5`) | `-0.00129` | **`+0.01531`** (`5/5`) | `-0.00218` |
| **`exposure_danger`** (`danger_score_start`) | `+0.00033` (`3/5`) | `-0.00070` | `+0.00813` (`5/5`) | `-0.00156` |
| **`temporal_handover`** (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) | `+0.00066` (`3/5`) | `+0.00105` *(gain when dropped)* | `+0.00302` (`4/5`) | `-0.00097` |

### Top & Bottom Individual Features (`M5 HGBT` Held-Out Permutation, 10 Repeats × 5 Folds)
* **High-value predictors (all positive in `5/5` folds):** `ball_to_att_dist_m` (`ΔPR = +0.02529`, `ΔROC = +0.07031`), `nearest_dist_start_m_exact` (`+0.01493`), `dx_ahead_of_ball_m` (`+0.01375`, `ΔROC = +0.06047`), `best_delta_t_start_s` (`+0.01302`, `ΔROC = +0.04407`), `attacker_speed_start` (`+0.00983`), and `ball_pressure_dist_m` (`+0.00618`).
* **Low / redundant contributors:** `coverage_drop_05s` (`-0.00040`, `2/5` folds), `is_exposed_at_start` (`0.00000`, `0/5` folds — redundant with continuous `best_delta_t_start_s`), `landmark_type` (`+0.00023`), `backup_tti_start_s` (`+0.00045` — missing in `25,860 / 59,792` rows where `< 2` defenders reach `score >= 0.25`), `def_length_m` (`+0.00055`), `danger_score_start` (`+0.00071`), `best_tti_start_s` (`+0.00088`), `prior_cover_duration_s` (`+0.00097`).

![Held-Out Permutation & LOGO](../assets/phase3a_fig2_oof_permutation_and_logo.png)

### Tactical & Statistical Synthesis
1. **Why RELAY beats standard marking distance (`M2 -> M4/M5`):** `M2` knows how close the nearest defenders are to the attacker and ball, but ignores **whether a forward pass from the ball carrier to the attacker is geometrically and kinematically feasible** (`ball_to_att_dist_m`, `dx_ahead_of_ball_m`, `best_delta_t_start_s`). Adding `defensive_coverage` raises PR-AUC by `+0.013` to `+0.014` in both Logistic and HGBT, and adding pass distance/progression lifts it another `+0.011` to `+0.013`.
2. **Why `M3 -> M4` overstated "temporal handover dynamics":** In Phase 2, `M3` dropped BOTH temporal handover features (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) **and** trailing 5-frame velocity (`attacker_speed_start`, `nearest_def_closing_speed_mps`). Holding kinematics fixed (`Exp F2 -> Exp E`), the three temporal handover features contribute **`+0.0010` PR-AUC in Logistic** and **`-0.0010` in HGBT**.
3. **Why `M4` vs `M5` PR-AUC is inconclusive:** `M5 (HGBT)` improves calibrated BSS over `M4 (Logistic)` (`+0.0032`, Wilcoxon $p=0.0328$), but wins PR-AUC in only `10/20` matches (`p = 0.2774`). Additionally, scikit-learn `HGBT` displays `~±0.003` PR-AUC variance purely from row/column ordering via quantile-binning subsampling (moving from `0.0593` on `causal_v2` row/column order to `0.0627` when sorted by `match_id` and feature group).

---

## 7. Limitations

1. **Conditioning Role of Landmark Generation:** While explicit temporal features (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) do not add significant marginal skill given $t_0$ state, the prospective cohort itself only samples causal defensive transition frames after `>= 0.40s` (`4` frames) prior coverage (`coverage_release` base rate `2.70%` vs `overlap_onset` `0.57%`).
2. **Collinearity & Missingness in Sparse `edges_df`:** `backup_tti_start_s` is `null` in `43.2%` (`25,860 / 59,792`) of rows because edges below `min_score_to_store = 0.25` are pruned, diluting its utility relative to continuous `second_nearest_dist_start_m`.
3. **Broadcast FOV Constraints:** Full pitch-wide `[t0-5..t0]` detection of all 22 players yields zero samples; strict historical detection (`n = 30,873`) guarantees unextrapolated `[t0-9..t0]` focal attacker, outgoing defender, primary defender, and ball tracks, while team compactness (`def_width_m`, `def_length_m`) still relies on broadcast-reconstructed far-side positions.

---

## 8. Conclusions

1. **Keep and Highlight:** `ball_to_att_dist_m`, `dx_ahead_of_ball_m`, `best_delta_t_start_s`, `nearest_dist_start_m_exact`, `attacker_speed_start`, and `ball_pressure_dist_m` — together they drive nearly all predictive skill (`M5 PR-AUC = 0.0593`, `ROC-AUC = 0.7796`, `BSS = +0.0220`; statistically robust in `19–20/20` matches vs. `M2`, $p < 0.0001$) and hold unchanged under strict complete 10-frame detection history (`n = 30,873`).
2. **Do Not Overclaim:** Explicit handover-history variables (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`), `danger_score_start`, `is_exposed_at_start`, and tree non-linearity (`M5` over `M4` in PR-AUC) do **not** provide statistically significant marginal PR-AUC gains over instantaneous causal pass-lane geometry + 5-frame kinematics.
3. **Reproducibility:** All artifacts are persisted in `data_cache/research/causal_v3_ablation/` (`ablation_results.json`, `per_fold_metrics.json`, `match_level_comparisons.json`, `match_by_match_metrics.csv`, `oof_predictions.parquet`, `feature_groups.json`, `permutation_importance.json`, `logo_ablation.json`, and `figures/`).
