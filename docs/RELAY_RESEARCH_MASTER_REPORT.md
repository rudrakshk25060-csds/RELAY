# RELAY: Authoritative Master Research Report (`Phase 4 Consolidation`)

**Full Title:** RELAY: The Defensive Handover Clock  
**Machine-Readable Summary:** `data_cache/research/phase4_consolidation/authoritative_results_summary.json`  
**Integrity Manifest:** `data_cache/research/phase4_consolidation/artifact_integrity_manifest.json`  
**Reproducibility Inventory:** [`docs/RELAY_REPRODUCIBILITY_INVENTORY.md`](./RELAY_REPRODUCIBILITY_INVENTORY.md)

---

## Executive Verdict: **PARTIAL PASS**

Across Phases 1–3C, RELAY achieves a verified, strictly causal prospective predictive benchmark (`n = 59,792` landmarks across `20` SkillCorner matches; `M5 HGBT PR-AUC = 0.0593` vs. `M2 = 0.0306`, `19/20` match wins, Wilcoxon $p < 0.0001$), replicates on completely unextrapolated 10-frame focal tracking histories (`n = 30,873`, `M5 PR-AUC = 0.0620` vs. `0.0369`), and repairs all five retrospective measurement defects (`instant_handover`, contiguous `COT`, retained `> 5.0 s` spells, enforced `min_detected_share = 0.50`, separated summaries).

**Why `PARTIAL PASS` rather than unqualified `PASS`:**
1. **Reproducibility & Scope Constraints (updated in §5 post-Phase 4B):** Authoritative orchestration (`scripts/reproduce_all.py`) and macOS `arm64` lockfile (`requirements-lock-macos-arm64.txt`) were resolved in Phase 4B; remaining scope constraints are live external GitHub/HuggingFace SkillCorner downloads (~3.3 GB total) for fresh uncached runs, `macOS arm64`-only local lockfile verification (Linux CI configured in `.github/workflows/ci.yml`), and `HistGradientBoostingClassifier` `~±0.003` PR-AUC sensitivity if callers alter canonical row/column order.
2. **Scientific Negative Findings & Absent Tactical Ground Truth:** Explicit temporal handover covariates (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) and experimental body orientation (`ORP`) do **not** add significant marginal predictive skill over instantaneous bipartite pass-lane geometry and 5-frame causal kinematics, and SkillCorner tracking lacks coaching defensive-assignment labels.

---

## 1. Analytical Regime Separation

RELAY comprises **three strictly separated regimes** backed by distinct saved artifacts:

| Regime | Purpose | Cohort / Eligibility | Primary Artifacts |
| :--- | :--- | :--- | :--- |
| **A. Prospective Causal Prediction** | Out-of-sample forecasting of 2-second completed-pass release at transition landmarks $t_0$ (`t <= t0` features only) | `59,792` causal landmarks (`1,007` positives, `1.684%`) with `>= 0.40 s` prior coverage & `2.0 s` cooldown (`0` duplicate events) | `data_cache/research/causal_v2/`, `docs/CAUSAL_EVALUATION_REPORT_V2.md` |
| **B. Controlled Feature Ablation** | Isolating individual and grouped feature contributions under identical cohort, folds, seeds & match pairing | Exact same `59,792` landmarks + `strict_complete_history_w9` (`30,873` landmarks, `665` positives) | `data_cache/research/causal_v3_ablation/`, `docs/RELAY_FEATURE_ABLATION_REPORT.md` |
| **C. Retrospective Descriptive Measurement** | Post-hoc quantification of completed defensive handover & exposure intervals (`HGT`, `COT`, `DWE`, `ER`) | `41,788` open-play events (`detected_share >= 0.50` out of `68,650` unfiltered windows); future `frame_end` used | `data_cache/research/phase3c_measurement_repair/`, `docs/RELAY_PHASE3C_MEASUREMENT_REPAIR.md` |

> [!IMPORTANT]
> Prospective predictive results (**§2A–2B**) and retrospective descriptive metrics (**§2C**) quantify fundamentally different statistical objects and must never be pooled or substituted for one another.

---

## 2. Authoritative Results Tables

### 2A. Prospective Predictive Results (`causal_v2` & `causal_v3_ablation`)

Cohort: `59,792` prospective landmarks across `20` matches (`1,007` positives, prevalence `0.01684`; match-level landmarks `[2,435, 3,034, 3,559]`, base rate `[1.30%, 1.64%, 2.45%]`), evaluated via 5-fold match-disjoint `GroupKFold`, fold-local preprocessing/thresholds, 10-decile quantile ECE (`qECE`), Brier Skill Score (`BSS`), and 1,000-draw match-cluster bootstrap CIs (`seed=42`).

| Model | PR-AUC [Cluster 95% CI] | ROC-AUC [Cluster 95% CI] | Brier Score | BSS [Cluster 95% CI] | qECE (10 Deciles) | Strict Complete History `[t0-9..t0]` (`n=30,873`, `665` pos) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **M1: Nearest Defender** (`logistic`) | `0.0179` `[0.0166, 0.0198]` | `0.5257` `[0.5081, 0.5426]` | `0.01656` | `+0.0001` `[-0.0002, +0.0002]` | `0.00202` | `PR=0.0215`, `ROC=0.4718`, `BSS=-0.0001` |
| **M2: Standard Spatial/Kinematic** (`logistic`) | `0.0306` `[0.0267, 0.0364]` | `0.6368` `[0.6181, 0.6554]` | `0.01649` | `+0.0044` `[+0.0026, +0.0062]` | `0.00154` | `PR=0.0369`, `ROC=0.6231`, `BSS=+0.0048` |
| **M3: RELAY Static (No Dynamics)** (`logistic`) | `0.0486` `[0.0429, 0.0572]` | `0.7580` `[0.7429, 0.7733]` | `0.01629` | `+0.0162` `[+0.0129, +0.0199]` | `0.00108` | `PR=0.0572`, `ROC=0.7386`, `BSS=+0.0171` |
| **M4: RELAY Logistic** (`18` features) | `0.0559` `[0.0488, 0.0691]` | `0.7745` `[0.7600, 0.7884]` | `0.01625` | `+0.0188` `[+0.0140, +0.0247]` | **`0.00106`** | `PR=0.0612`, `ROC=0.7554`, `BSS=+0.0188` |
| **M5: RELAY HGBT** (`18` features) | **`0.0593`** `[0.0517, 0.0708]` | **`0.7796`** `[0.7655, 0.7936]` | **`0.01619`** | **`+0.0220`** `[+0.0183, +0.0258]` | `0.00165` | `PR=0.0620`, `ROC=0.7558`, `BSS=+0.0201` |

*Note on $t_0$-detected subset (`both_detected_start == True`, `n = 34,702`, `722` pos): `1,511` (`4.4%`) contain extrapolated `[t0-4..t0-1]` frames and `3,829` (`11.0%`) fail contiguous `[t0-9..t0]` focal/ball detection (`M5 PR=0.0620`, `ROC=0.7602`, `BSS=+0.0209`). Only `strict_complete_history_w9` (`n = 30,873`) guarantees unextrapolated focal & ball history across the full 10-frame support.*

#### Paired Match-Level Comparisons (`20` Matches)

| Pair (`A -> B`) | Pooled `ΔPR-AUC` [95% CI] | Boot $p$ | Match Wins | Wilcoxon $p$ (`ΔPR`) | Pooled `ΔBSS` [95% CI] (Wilcoxon $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`M2 -> M4`** | `+0.0253` `[+0.0197, +0.0338]` | `<0.0001` | `19 / 20` | `<0.0001` | `+0.0144` `[+0.0103, +0.0191]` (`<0.0001`) |
| **`M2 -> M5`** | `+0.0287` `[+0.0230, +0.0358]` | `<0.0001` | `19 / 20` | `<0.0001` | `+0.0176` `[+0.0146, +0.0205]` (`<0.0001`) |
| **`Exp A -> Exp E` (HGBT)** | `+0.0264` `[+0.0203, +0.0347]` | `<0.0001` | `20 / 20` | `<0.0001` | `+0.0160` `[+0.0130, +0.0194]` (`<0.0001`) |
| **`M3 -> M4`** | `+0.0072` `[+0.0038, +0.0132]` | `<0.0001` | `16 / 20` | `0.0012` | `+0.0026` `[+0.0000, +0.0055]` (`0.0826`) |
| **`M4 -> M5`** | `+0.0034` `[-0.0017, +0.0080]` | `0.1740` | `10 / 20` | `0.2774` | `+0.0032` `[+0.0003, +0.0060]` (`0.0328`) |
| **`Exp F2 -> Exp E` (HGBT, -Handover only)** | `-0.0010` `[-0.0035, +0.0009]` | `0.2120` | `9 / 20` | `0.9563` | `-0.0004` `[-0.0010, +0.0003]` (`0.1429`) |

#### Purged Body-Pose Subset (`causal_v2`, Matches `1925299` & `1996435`, `n = 4,033`, `96` pos)
* **Model A (Causal XY Only):** `PR-AUC = 0.0970` `[0.0699, 0.1495]`, `ROC-AUC = 0.8000`, `BSS = +0.0347`, `qECE = 0.00559`
* **Model B (Causal XY + ORP):** `PR-AUC = 0.0971` `[0.0675, 0.1587]`, `ROC-AUC = 0.7989`, `BSS = +0.0338`, `qECE = 0.00435`

---

### 2B. Feature Contribution & Controlled Ablation (`causal_v3_ablation`, `n = 59,792`)

| Experiment (`p`) | Logistic PR / ROC / BSS | HGBT PR / ROC / BSS | Interpretation |
| :--- | :---: | :---: | :--- |
| **Exp A:** Spatial/Kinematic Baseline (`6`) | `0.0306` / `0.6368` / `+0.0044` | `0.0329` / `0.6556` / `+0.0060` | Nearest/2nd distance, closing speed, ball pressure, goal dist, att speed. |
| **Exp B:** + Defensive Coverage (`10`) | `0.0445` / `0.7318` / `+0.0129` | `0.0460` / `0.7453` / `+0.0147` | **Large jump (`+0.013`–`+0.014` PR)** from bipartite TTI margin `best_delta_t_start_s`. |
| **Exp C:** + Temporal Handover (`13`) | `0.0453` / `0.7378` / `+0.0132` | `0.0461` / `0.7469` / `+0.0147` | Negligible gain from `coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`. |
| **Exp D:** + Exposure Danger (`14`) | `0.0453` / `0.7376` / `+0.0132` | `0.0462` / `0.7495` / `+0.0150` | `danger_score_start` is largely collinear with underlying geometry. |
| **Exp E:** Full RELAY (`18`) | **`0.0559`** / **`0.7745`** / **`+0.0188`** | `0.0593` / `0.7796` / `+0.0220` | **Largest jump (`+0.011`–`+0.013` PR)** from pass distance `ball_to_att_dist_m` & `dx_ahead_of_ball_m`. |
| **Exp F:** Full Minus All Temporal & Vel. (`13`) | `0.0486` / `0.7580` / `+0.0162` | `0.0568` / `0.7714` / `+0.0198` | Drops both handover history AND velocity kinematics (`attacker_speed_start`). |
| **Exp F2:** Full Minus Handover Only (`15`) | `0.0549` / `0.7723` / `+0.0187` | **`0.0603`** / **`0.7805`** / **`+0.0224`** | Isolates handover history: **dropping temporal handover features does not degrade HGBT (`p = 0.956`)**. |

* **Held-Out Fold Permutation Importance (`M5 HGBT`, 10 Repeats × 5 Folds):**
  * **Group drops (`ΔPR-AUC`, positive folds):** `extended_relay_spatial` (`+0.03138`, `5/5`), `static_spatial_standard` (`+0.02563`, `5/5`), `defensive_coverage` (`+0.01451`, `5/5`), `temporal_handover` (`+0.00066`, `3/5`; LOGO retrain `+0.00105`), `exposure_danger` (`+0.00033`, `3/5`; LOGO `-0.00070`).
  * **Top individual features (`5/5` folds positive):** `ball_to_att_dist_m` (`+0.02529`), `nearest_dist_start_m_exact` (`+0.01493`), `dx_ahead_of_ball_m` (`+0.01375`), `best_delta_t_start_s` (`+0.01302`), `attacker_speed_start` (`+0.00983`), `ball_pressure_dist_m` (`+0.00618`).
  * **Zero/negative marginal features:** `coverage_drop_05s` (`-0.00040`, `2/5`), `is_exposed_at_start` (`0.00000`, `0/5`), `landmark_type` (`+0.00023`), `backup_tti_start_s` (`+0.00045`, `43.2%` missing due to sparse edge threshold `0.25`).

---

### 2C. Retrospective Descriptive Results (`phase3c_measurement_repair`, `20` Matches)

Eligible population: `41,788` open-play events passing `detected_share >= 0.50` (out of `68,650` unfiltered windows; `4,744` set plays + `22,118` low-detection spells removed; `58,099` left-censored starts, `14,256` `< 0.40s` prior drops, and `1,195` `< 0.20s` flickers logged separately in `censoring_diagnostics`).

| Event Category (`is_transfer`) | Count (Share) | Duration Metric (Median / Mean) | Bounded `<= 5.0 s` (`n`, Med, ER) | Long `> 5.0 s` (`n`, Med, ER) | DWE Uncapped (`%`) / Capped (`%`) | Repaired ER (`Num / Denom`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`overlap_handover`** (`True`) | `11,794` (`28.2%`) | COT: `0.5 s` / `0.98 s` | `11,794` (`0.5 s`, `0.72%`) | `0` | `0.0` / `0.0` | **`0.72%`** (`85 / 11,794`) |
| **`instant_handover`** (`True`) | `492` (`1.2%`) | COT: `0.0 s` / `0.0 s` | `492` (`0.0 s`, `1.02%`) | `0` | `0.0` / `0.0` | **`1.02%`** (`5 / 492`) |
| **`gapped_handover`** (`True`) | `9,653` (`23.1%`) | HGT: `2.8 s` / `4.52 s` | `6,656` (`1.7 s`, `1.26%`) | `2,997` (`8.5 s`, `5.54%`) | `26,236.8` (`33.8%`) / `17,184.0` (`33.4%`) | **`2.59%`** (`250 / 9,653`) |
| **`self_recovery`** (`False`) | `7,420` (`17.8%`) | Gap: `2.4 s` / `4.20 s` | `5,423` (`1.7 s`, `1.12%`) | `1,997` (`8.6 s`, `5.81%`) | `17,691.8` (`22.8%`) / `11,890.1` (`23.1%`) | **`2.39%`** (`177 / 7,420`) |
| **`unrestored_exposure`** (`False`) | `12,429` (`29.7%`) | Gap: `3.1 s` / `4.59 s` | `8,501` (`1.9 s`, `3.28%`) | `3,928` (`8.2 s`, `5.91%`) | `33,604.7` (`43.3%`) / `22,377.4` (`43.5%`) | **`4.11%`** (`511 / 12,429`) |

#### Repaired Duration-Stratified ER (`detected_share >= 0.50`)

| Duration Bin | All Exposed (`n`, Positives, ER) | Genuine `gapped_handover` (`n`, Positives, ER) |
| :--- | :---: | :---: |
| **`0.2–0.5 s`** | `2,115` (`26`, `1.23%`) | `808` (`10`, `1.24%`) |
| **`0.5–1.0 s`** | `3,569` (`43`, `1.20%`) | `1,178` (`6`, `0.51%`) |
| **`1.0–2.0 s`** | `5,493` (`90`, `1.64%`) | `1,758` (`8`, `0.46%`) |
| **`2.0–5.0 s`** | `9,403` (`265`, `2.82%`) | `2,912` (`60`, `2.06%`) |
| **`> 5.0 s` (long)** | `8,922` (`514`, `5.76%`) | `2,997` (`166`, `5.54%`) |

*Notice sub-2s `gapped_handover` ER is non-monotonic (`1.24%` at `0.2–0.5s` vs `0.46%` at `1.0–2.0s`); higher ER concentrates strongly in long `>= 2.0 s` uncovered intervals (`2.06%` to `5.54%`).*

---

## 3. Terminology & Interpretation Audit

| Audit Item | Prior Problem Observed in Legacy Docs | Resolved Master Standard & Rationale |
| :--- | :--- | :--- |
| **Pass reception vs. release** | `METRICS_MATHEMATICS.md` (pre-3B), `README.md`, & `PRESENTATION_OUTLINE.md` described ER as *"receives a completed pass within 2.0 s"*. | `match_exploitation_labels` checks SkillCorner passer `player_possession.frame_end` (**pass release**, preceding receiver `frame_start` by median `1.3 s`, `0 / 12,658` zero-lag passes). Standardized wording: **2-second completed-pass release rate** (frozen Parquet column `pass_received_within_horizon` retained untouched). |
| **Real-time suitability** | Implicit live-clock framing without flagging offline broadcast dependencies. | Explicitly **NOT supported for live real-time deployment**: `43.3%` of player-frames (`42.0%` at $t_0$) come from offline broadcast extrapolation, open-play filtering uses post-match `phases_of_play`, and top-decile precision is `6.31%`. |
| **Human defensive intent** | Risk of interpreting `is_transfer` / `outgoing_defender` as coaching-verified responsibility. | SkillCorner provides zero man/zonal assignment labels; transfers reflect **geometric bipartite TTI transitions** only. |
| **Temporal handover predictors** | Phase 2 `M3 -> M4` interpreted as proving temporal handover dynamics drove predictive gain. | Phase 3A proved `M3` also lacked instantaneous velocities (`attacker_speed_start`, `nearest_def_closing_speed_mps`). Holding kinematics fixed (`Exp F2 -> Exp E`), temporal handover features yield `ΔPR = -0.0010` (`p = 0.956`). Predictive value lies in **bipartite pass-lane geometry & TTI kinematics**. |
| **Unqualified 20/20 match wins** | Legacy claims reported `20/20` exposed-over-overlap match wins as handover transfer proof. | In legacy unfiltered data, `20/20` held only by pooling right-censored `unrestored_exposure` (`42.3%` DWE); isolated `gapped_handover > overlap` was `14/20` pre-repair (`20/20` post-Phase-3C repair after retaining `>5.0s` spells and enforcing `min_detected_share >= 0.50`). |
| **Detection eligibility** | `HandoverConfig.min_detected_share = 0.50` was unapplied (`37.8%` low-detection events in `52,691`). | Phase 3C enforces `detected_share >= 0.50` on `handovers_df` and logs `22,118` filtered low-visibility events cleanly. Prospective prediction validates separately on `strict_complete_history_w9` (`n = 30,873`). |
| **Censoring & prior tenure** | `[0.20, 5.00] s` discarded `11,647` spells `> 5.0 s`; `CAUSAL_EVALUATION_REPORT_V2.md` misstated `0.3s` prior tenure (`actual = 0.40 s`). | Phase 3C retains `> 5.0 s` spells explicitly with `censoring_status` and `gap_duration_capped_s = 5.0`; docs updated to `0.40 s` (`4` frames). |
| **Synced submission docs** | Legacy pre-Phase-4 drafts of `README.md` & `PRESENTATION_OUTLINE.md` quoted Phase 1 numbers (`52,096`, `47,749`, `0.0327`). | Preserved during Phase 3C/4, then synchronized post-Phase 4 to authoritative Phase 2–3C figures and terminology (`Final Doc Sync` & `Release Prep`). |

---

## 4. Final Scientific Narrative

1. **What problem does RELAY investigate?** Conventional defensive metrics measure proximity to an attacker or team block dimensions at one snapshot, ignoring **pass-lane interception feasibility** and **coverage transitions** when defenders step out or rotate.
2. **What does a defensive coverage transition mean operationally?** An effective bipartite coverage edge `C_t(d, a) >= 0.50` (`0.40` hysteresis exit, within `12 m`) arises when defender $d$ can intercept either a direct `18 m/s` pass to $a$'s projected `0.6 s` reception point or its passing-lane shadow faster than nominal ball arrival minus a `-0.20 s` margin. Transitions occur when effective coverage drops (`coverage_release`), a second defender joins (`overlap_onset`), or the primary defender switches (`covered_switch`).
3. **How are retrospective events measured?** `HandoverDetector` (`relay/handovers.py`) segments contiguous defending sequences and classifies completed/end-of-sequence events into five distinct categories (`overlap_handover`, `instant_handover`, `gapped_handover`, `self_recovery`, `unrestored_exposure`) with explicit `censoring_status`, enforcing `detected_share >= 0.50` and logging left-censored/short spells in diagnostics.
4. **How is prospective prediction constructed?** `build_causal_prediction_cohort` samples `59,792` causal transition landmarks triggered strictly at $t_0$ after `>= 0.40 s` prior effective coverage, computes all features using `t <= t0` observations only (trailing Savitzky–Golay kinematics over `[t-4..t]`, instantaneous geometry, zero `defending_phase` covariates), and prevents overlapping target horizons via a `20`-frame (`2.0 s`) forward cooldown.
5. **What does the model predict?** Out-of-sample probability that a teammate releases a pass targeting attacker $a$ (`player_possession.frame_end`) within `[t0, t0 + 2.0 s]` that is subsequently completed (`pass_outcome == "successful"`), with rare baseline prevalence `1.684%`.
6. **What does the feature ablation establish?** Switching from standard spatial/kinematic baselines (`M2`, `PR-AUC 0.0306`) to Full RELAY (`M5 HGBT 0.0593`, `M4 Logistic 0.0559`) yields large, match-consistent improvements (`19/20` matches, Wilcoxon $p < 0.0001$), driven by **instantaneous pass-lane distance/progression (`ball_to_att_dist_m`, `dx_ahead_of_ball_m`), coverage TTI margin (`best_delta_t_start_s`), and attacker/ball kinematics**.
7. **What are the most important negative findings?** (a) Explicit temporal handover-history covariates (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) add zero statistically significant marginal PR-AUC (`-0.0010`, $p = 0.956$) once instantaneous kinematics are present; (b) `M5 HGBT` does not significantly outperform `M4 Logistic` on PR-AUC (`p = 0.2774`); and (c) experimental 3D body-pose orientation (`ORP`) fails to improve prediction (`0.0971` vs `0.0970` on `n = 4,033`).
8. **What limitations remain?** `43.3%` offline extrapolated broadcast tracking; absence of coaching man-vs-zonal intent ground truth; low rare-event precision ceiling (`6.31%` @ top 10%, `BSS +0.0220`); post-match `phases_of_play` open-play filter; and external-data / single-platform (`macOS arm64`) lockfile constraints documented in §5.
9. **What is the actual contribution to defensive-positioning analysis?** **Prospective predictive contribution:** Bipartite kinematic passing-lane modeling (`best_delta_t_start_s` combined with ball-to-attacker separation and progression) nearly doubles off-ball pass-exploitation PR-AUC over standard nearest-defender and compactness baselines, even on strictly unextrapolated `[t0-9..t0]` tracking. **Descriptive analytical contribution:** A transparent, censoring-aware event taxonomy that cleanly distinguishes contiguous overlap handovers, same-frame swaps, inter-defender gapped transfers, self-recoveries, and right-censored exposures.

---

## 5. Reproducibility Status & Remaining Limitations

Resolved in Phase 4B ([`docs/RELAY_PHASE4B_REPRODUCIBILITY_REPAIR.md`](./RELAY_PHASE4B_REPRODUCIBILITY_REPAIR.md)):
- [`scripts/reproduce_all.py`](../scripts/reproduce_all.py) now orchestrates Phases 2–4 cleanly with `--verify-only`, `--phases`, `--fetch-missing`, and `--allow-overwrite` safety guards (obsolete Phase 1 calls removed).
- Exact macOS `arm64` developer environment pinned in [`requirements-lock-macos-arm64.txt`](../requirements-lock-macos-arm64.txt) (`Python 3.14.2`, macOS-only).
- Canonical `M4`/`M5` column order exported via `CANONICAL_PROSPECTIVE_NUMERIC_ORDER` in [`relay/evaluation.py`](../relay/evaluation.py).

Remaining unresolved constraints:
1. **External data dependency:** Zero competition tracking (`2.0 GB`) or HuggingFace body-pose (`1.3 GB`) files are committed to the Git repository (`data_cache/` is gitignored); fresh uncached runs require external network URLs (`--fetch-missing`).
2. **macOS `arm64`-only lockfile verification:** `requirements-lock-macos-arm64.txt` is tested only on `macOS-27.2.1-arm64`; Linux/Windows wheel builds are untested (cross-platform bounds live in `pyproject.toml` / `requirements.txt`).
3. **`HGBT` order sensitivity & archived Phase 1 files:** `HistGradientBoostingClassifier` remains sensitive (`~±0.003` PR-AUC) if external callers permute canonical row/column order, and pre-Phase-2/3C archived root outputs (`research_results.json`, `causal_v1/`) cannot be regenerated identically from current HEAD code.
4. **Submission presentation outline:** [`docs/PRESENTATION_OUTLINE.md`](./PRESENTATION_OUTLINE.md) was subsequently synchronized post-Phase 4B with `causal_v2`, Phase 3A ablation, and repaired Phase 3C taxonomy numbers.
