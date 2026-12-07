# RELAY — Phase 3B: Scientific Validity, Construct Validation & Research Claim Audit

**Audit Scope:** Complete construct, event-definition, retrospective-vs-prospective separation, measurement reliability, outcome-label, and claim-evidence audit of RELAY across all 20 cached SkillCorner matches (`52,691` retrospective handover/exposure events; `59,792` prospective causal landmarks; `30,873` strictly unextrapolated historical sequences).  
**Machine-Readable Audit Outputs:** `data_cache/research/phase3b_validity/` (`construct_and_event_audit.json`, `reliability_and_stability_audit.json`, `outcome_label_audit.json`, `claim_evidence_matrix.json`, `match_stability_retrospective.csv`, `match_stability_prospective.csv`).

---

## Executive Verdict: **PARTIAL PASS**

RELAY's **prospective predictive evaluation (`causal_v2` and `causal_v3_ablation`)** satisfies strict temporal causality (`t <= t0`), match-level cross-validation integrity, zero duplicate outcome events (`1,007 / 1,007` unique), rare-event calibration (`qECE`, `BSS`), and survival on complete unextrapolated 10-frame history (`n = 30,873`, `M5 PR-AUC = 0.0620` vs `M2 = 0.0369`).

However, RELAY's **retrospective descriptive measurement layer (`HandoverDetector`) and original documentation (`README.md`, `PRESENTATION_OUTLINE.md`, pre-audit `METRICS_MATHEMATICS.md`)** fail full construct validity in three material ways:
1. **Construct contamination in `HGT`, `DWE`, and `COT`:** Only `19.2%` (`10,097 / 52,691`) of "handover" rows are genuine gapped inter-defender transfers (`gapped_handover`). Another `39.4%` are non-transfer spells (`15.6%` `self_recovery`, `23.8%` right-censored `unrestored_exposure`) that supply **`67.2%` of total DWE**, while `2.94%` (`642 / 21,840`) of `overlap_handover` events have **`overlap_duration == 0.0 s`**.
2. **Retrospective vs. prospective conflation & label/metric precision:** `match_exploitation_labels` labels SkillCorner **pass release (`frame_end`)**, which precedes receiver control (`frame_start`) by a median **`1.3 s` (`0` zero-lag passes)**. Retrospective ER double-counts **`52 / 620` (`8.4%`)** duplicate positive pass events and mixes `is_conceded_space == True` (`8.3%`), inflating the "all 20 matches" win claim (`exposed > overlap` holds in `20/20` matches only when including `unrestored_exposure`, whereas `gapped_handover > overlap` holds in `14/20` matches).
3. **Lack of tactical ground truth & non-significance of temporal handover covariates:** `M5`'s predictive lift over `M2` (`19/20` matches, $p < 0.0001$) is driven by instantaneous pass-lane/coverage geometry at $t_0$, whereas explicit temporal handover features (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) add `-0.0010` PR-AUC (`p = 0.956`) once kinematics are present, and no ground-truth coaching defensive-assignment labels exist.

---

## 1. Metric-by-Metric Construct Audit

### 1.1 HGT — Handover Gap Time (`gap_duration`)
1. **Exact Mathematical Definition:** Index count of consecutive uncovered frames $|D_t(a)| = 0$ divided by tracking rate (`gap_f * 0.1 s`), emitted only inside $[0.20\,\text{s}, 5.00\,\text{s}]$ (`2 <= gap_f <= 50`) following `>= 4` frames (`0.40 s`) of prior team coverage (`relay/handovers.py:429-472`).
2. **Required Tracking Inputs:** Normalized player positions/velocities, ball positions, `is_detected`, and `is_in_play_phase` across defenders and attackers (`coverage.py`).
3. **Temporal Interval Used:** Strictly future-bounded `[idx_start, restore_start_idx - 1]` (or sequence end `seg[-1]` for unrestored).
4. **Future Observations Required?** **Yes** (requires `frame_end` / restoration streak `>= 3` frames `0.30 s` or sequence break).
5. **Analytical Regime:** Strictly **retrospective descriptive**.
6. **Edge Cases & Missing Data:**
   - **Interval censoring:** `1,195` gaps `< 0.2 s` and **`11,647` gaps `> 5.0 s`** (`6,395` restored + `5,252` unrestored) are silently dropped across 20 matches.
   - **1-frame interruption undercount:** In `24 / 30,851` events with `gap_duration > 0`, `frame_end - frame_start + 1` exceeds `gap_duration * 10` due to 1-frame missing tracking steps (`max_interruption_gap_s = 0.20`).
   - **`cover_frames` vs `primary_def_frames` mismatch:** `1,322` gapped events entered exposure after `< 0.40 s` tenure by the *last* primary defender (`exp_pdef_frames < 4`).
   - **Unused visibility filter:** `HandoverConfig.min_detected_share = 0.50` (`relay/config.py:75`) is **never enforced**; `37.8%` (`19,917 / 52,691`) of events fall below `0.50`.
7. **Doc-to-Code Agreement:** **Disagreed prior to Phase 3B.** `METRICS_MATHEMATICS.md` described HGT as an inter-defender gap `>= 0.4s -> >= 0.3s` without documenting the `[0.2s, 5.0s]` censoring band, `24` tracking-step mismatches, or inclusion of non-transfer `self_recovery` (`8,221`) and `unrestored_exposure` (`12,533`) inside `gap_duration > 0`. *(Documentation updated in `METRICS_MATHEMATICS.md` §2.)*
8. **Construct Validity:** Valid as *uncovered exposure duration* for `gapped_handover` (`10,097`), but misnamed when pooled across `self_recovery` (`is_transfer=False`) and right-censored `unrestored_exposure` (`restored=False`).

### 1.2 COT — Coverage Overlap Time (`overlap_duration`)
1. **Exact Definition:** Accumulated frames `overlap_f * 0.1 s` where both `primary_def` and `best_def` are simultaneously in `eff_defs` prior to takeover (`best_score - old_score > 0.10`) or `primary_def` drop (`relay/handovers.py:358-408`).
2. **Required Tracking Inputs:** Normalized player/ball kinematics + `coverage_score` hysteresis edges (`>= 0.50` enter, `>= 0.40` exit).
3. **Temporal Interval Used:** `[max(0, idx - max(overlap_f, 1)), idx]`. Note span is `(frame_end - frame_start + 1) * 0.1 = overlap_duration + 0.1 s` when contiguous.
4. **Future Observations Required?** **Yes** (`overlap_handover` triggers only when the takeover/drop event completes at `idx`, and back-dates `idx_start`).
5. **Analytical Regime:** Strictly **retrospective descriptive**.
6. **Edge Cases & Bugs Verified:**
   - **Zero-overlap swaps:** **`642 / 21,840` (`2.94%`)** of `overlap_handover` rows have **`overlap_duration == 0.0 s`** (`676 / 23,797` before set-play filtering) because `best_def` entered on the exact frame `primary_def` exited without 1 frame of simultaneous overlap.
   - **Non-contiguous overlap accumulation:** `overlap_pairs` does not reset when `other_d` temporarily exits coverage and re-enters during the same `primary_def` stint; this distorts **`2,094 / 23,797` (`8.8%`)** pre-filter overlap events.
7. **Doc-to-Code Agreement:** **Partial disagreement** (`METRICS_MATHEMATICS.md` implied strictly simultaneous contiguous overlap, omitting zero-overlap swaps and non-contiguous pair counters; updated in `METRICS_MATHEMATICS.md` §2).
8. **Construct Validity:** Measures simultaneous multi-defender coverage during transitions in `97.1%` of `overlap_handover` rows, blurred by `2.94%` instantaneous swaps (`COT = 0.0`) and `8.8%` non-contiguous accumulation.

### 1.3 DWE — Danger-Weighted Exposure (`danger_weighted_exposure`)
1. **Exact Definition:** `DWE = gap_duration * mean(frame_danger)` over event slice `sl`, where `D_spatial = 0.45 * goal_x_score + 0.20 * centrality_score + 0.35 * open_lane_score` (`relay/exposure.py:12-77`, `handovers.py:289`).
2. **Required Inputs:** Event `gap_duration`, attacker/ball positions, `best_delta_t_s`, pitch dimensions.
3. **Temporal Interval Used:** Event span `[frame_start, frame_end]`.
4. **Future Observations Required?** **Yes** (multiplies retrospective `gap_duration` by mean danger over `[frame_start, frame_end]`).
5. **Analytical Regime:** Strictly **retrospective descriptive** (causal counterpart in `M4`/`M5` uses `danger_score_start` at $t_0$ alone).
6. **Edge Cases:** Strictly `0.0` for all `overlap_handover` (`gap_duration = 0`), even though SkillCorner assigns higher `xthreat` (`0.0341`) and `dangerous` rate (`44.0%`) to `overlap_handover` passing options! Furthermore, linear multiplication by `gap_duration` causes low-threat `5.0 s` wide exposures to outscore brief penalty-box breakdowns.
7. **Doc-to-Code Agreement:** Formula matches code; **conceptual mismatch** in reporting `dwe_total` (`35,697.3` danger-s) as handover exposure when `42.3%` (`15,105.1`) comes from `unrestored_exposure` and `24.9%` (`8,891.4`) comes from `self_recovery`.
8. **Construct Validity:** Heuristic geometric exposure-seconds weight; empirically dominated by right-censored/non-transfer durations (`67.2%`) and uncalibrated hand weights.

### 1.4 ER — Exploitation Rate (`pass_received_within_horizon`, `compute_exploitation_rate`)
1. **Exact Definition:** Mean of `match_exploitation_labels` boolean indicator: whether `events_df` contains a `player_possession` event (`end_type == "pass"`, `player_targeted_id == attacker_id`, `pass_outcome == "successful"`) whose **`frame_end` (pass release)** falls inside `[frame_start, frame_start + 20]` (`relay/exposure.py:80-190`).
2. **Required Inputs:** Window/landmark `(frame_start, attacker_id)` + SkillCorner `dynamic_events`.
3. **Temporal Interval Used:** `[t0, t0 + 2.0 s]`.
4. **Future Observations Required?** Outcome label uses `[t0, t0 + 2.0 s]` **only as label**; however, retrospective `all_handovers.parquet` conditions window *inclusion* on future event end.
5. **Analytical Regime:** **Hybrid/contaminated** in `all_handovers.parquet` (`retrospective`); clean conditional probability **only** in `causal_v2` / `causal_v3_ablation` (`prospective`).
6. **Edge Cases:** In retrospective events, `52 / 620` (`8.4%`) positive rows are duplicate hits on the same `exploiting_event_id`; in `causal_v2`, cooldown enforces `0 / 1,007` duplicates.
7. **Doc-to-Code Agreement:** **Disagreed prior to Phase 3B.** `METRICS_MATHEMATICS.md` & `README.md` called it *"receives a completed pass within 2.0 s"*, whereas `frame_end` is **pass release** (median `1.3 s` prior to receiver possession `frame_start`, `0 / 12,658` zero-lag passes). *(Updated in `METRICS_MATHEMATICS.md` §2 and `CAUSAL_EVALUATION_REPORT_V2.md`.)*
8. **Construct Validity:** Measures 2-second **pass-release rate** of subsequently completed passes targeting `attacker_id`—tactically meaningful, though confounded by tactical role (passer decision, decoy runs) and retrospective window selection in `HandoverDetector`.

### 1.5 ORP — Orientation Readiness Penalty (`def_orp_s`)
1. **Exact Definition:** `ORP(d, a) = 0.25 * (1 - cos(theta_misalign)) / 2` in `[0, 0.25 s]`, where `theta_misalign` is ground-plane angular difference between defender quality-gated torso normal vector (`flip_sign`-corrected) and defender-to-attacker vector (`relay/bodypose.py:309-397`).
2. **Required Inputs:** 25 Hz SkillCorner skeletal keypoints (`max_joint_mae_cm <= 15`, anatomical shoulder/hip width gates) + tracking positions + `flip_sign`.
3. **Temporal Interval Used:** Instantaneous at `frame_start = t0`.
4. **Future Observations Required?** **No** (causal at `t0`; 25 Hz -> 10 Hz folding chooses exact sync or nearest record per frame within frame).
5. **Analytical Regime:** Experimental causal covariate (tested only on 2 matches `1925299` & `1996435`; **not** integrated into `coverage.py` TTI).
6. **Edge Cases:** `62–69%` of player-frames lack usable joints (`no_joints`); remaining frames may reflect broadcast camera occlusion bias.
7. **Doc-to-Code Agreement:** Formula & parameters match code; clearly labeled experimental in `METRICS_MATHEMATICS.md` & `README.md`.
8. **Construct Validity:** Mathematically sound torso-facing proxy, **not validated** as a predictive improvement (`causal_v2` `Model B PR-AUC = 0.0971` vs `Model A = 0.0970`, $n=4,033, p_{\text{pos}}=96$).

---

## 2. Event-Definition Audit (`relay/handovers.py` vs `relay/evaluation.py`)

* **Outgoing & Incoming Defender Identification:** In both modules, `primary_def` is initialized to the highest-`coverage_score` effective defender (`>= 0.50` enter, `>= 0.40` hysteresis exit). In `HandoverDetector`, `primary_def` transfers immediately when another defender exceeds `primary_def` by `> 0.10` (`overlap_handover`), or when `primary_def` drops out while another effective defender remains (`overlap_handover`, including `642` zero-overlap swaps!). In `EXPOSED`, `in_def` is the first candidate achieving `>= 3` consecutive frames (`0.30 s`) of effective coverage (if `best_def` stays in `eff_defs`).
* **Prospective Landmarks (`build_causal_prediction_cohort`):** Uses strictly trailing check (`cover_frames >= 4` -> `0.40 s`, NOT `0.30 s`) before classifying `t0` into `coverage_release` (`n_eff == 0`, `29,960` rows, `2.70%` ER), `overlap_onset` (`n_eff >= 2` & `prev == 1`, `20,511` rows, `0.57%` ER), or `covered_switch` (`primary` changed while `n_eff >= 1`, `9,321` rows, `0.88%` ER), spaced by `>= 20` frames per `(match_id, attacker_id)`.
* **Can Events Emit Without Genuine Responsibility Transition?** **Yes.** `self_recovery` (`8,221`) and `unrestored_exposure` (`12,533`) emit with `is_transfer=False` (`39.4%` of all rows). Even `gapped_handover` (`1,322` rows with `primary_def_frames < 4`) and `overlap_onset` can trigger from transient off-ball drifting across `12 m` tactical reach rather than coordinated zonal/man-marking communication.
* **Duplicate Representation of Same Transition:** In retrospective `handovers_df`, `52 / 620` positive rows (`8.4%`) and `114 / 1,093` targeted rows (`10.4%`) share the same `(match_id, exploiting_event_id)` because brief `overlap` + subsequent `gapped` transitions emit overlapping windows for one attack. Eliminated (`0` duplicates) in `causal_v2` via `20`-frame cooldown.
* **Truncation & Censoring:** Across 20 matches: `14,256` drops excluded for `< 0.40 s` prior coverage; `1,195` brief `< 0.20 s` gaps excluded; **`11,647` gaps `> 5.0 s`** (`6,395` restored, `5,252` unrestored) silently dropped; and `13,730` unrestored exposures truncated at segment break (`13,115`) or `< 0.30 s` incomplete end-restoration (`615`).
* **Dead Config Branch:** `relay/handovers.py:345` contains `state = "INIT" if cfg.handover.ignore_already_uncovered else "INIT"` (no-op), and `cfg.handover.min_detected_share = 0.50` is unapplied.
* **Extrapolation Sensitivity (`detected_share`):** Events with `detected_share < 0.50` (`37.8%` of `52,691`) show `2.7–3.4×` lower ER (`gapped`: `0.46%` vs `1.26%`; `unrestored`: `0.97%` vs `3.28%`), largely because off-camera players far from the ball are rarely targeted by passes.

---

## 3. Separation of Retrospective, Prospective, and Outcome Regimes

| Artifact / Pipeline | A. Retrospective Descriptive | B. Prospective Features (`<= t0`) | C. Outcome Labels (`> t0`) | Mixing / Leakage Status |
| :--- | :--- | :--- | :--- | :--- |
| `data_cache/research/research_results.json` *(Legacy Phase 1)* | `all_handovers` (`52,096`) | `47,749` windows included `defending_phase` + back-dated overlaps + centered SG | Pooled OOF `90th` threshold | **Mixed (Archived baseline only; preserved untouched)** |
| `README.md` & `docs/PRESENTATION_OUTLINE.md` | Cites `52,096` events (`1.02%` gapped vs `0.57%` overlap, `20/20` matches) | Cites legacy `47,749` CV (`0.0327` / `0.0340` PR-AUC) & bodypose `3,516` (`0.0562`) | Calls `pass_received` "completed passes within 2.0s" | **[Historical Phase 3B snapshot]:** Left untouched during Phase 3B; subsequently updated in `Final Doc Sync` / `Release Prep`. |
| `data_cache/research/causal_v2/` (`scripts/run_research_pipeline.py`) | `descriptive_handovers_summary.json` (`52,691` events) saved separately | `prospective_cohort.parquet` (`59,792` landmarks), zero `defending_phase` in M1–M5, in-fold thresholds | `pass_received_within_horizon` (`1,007` unique pass releases) | **Cleanly Separated.** *(Open-play `defending_set_play` exclusion at $t_0$ uses SkillCorner `phases_of_play` table.)* |
| `data_cache/research/causal_v3_ablation/` (`scripts/run_phase3a_ablation.py`) | None mixed into modeling | Identical `59,792` landmarks + `strict_complete_history_w9` (`30,873`) | Identical `1,007` unique pass releases | **Cleanly Separated.** |

---

## 4. Measurement Reliability Analysis

* **Threshold Sensitivity (4-Match Grid, `sensitivity_and_errors.json`):** Varying `coverage_score_threshold ∈ {0.40, 0.50, 0.60}` and `min_gap ∈ {0.20s, 0.40s}` alters event counts strongly (`n_gapped` falls `38%` from `2,603` to `1,613`; `n_overlap` falls `41%` from `5,770` to `3,387`), while median HGT stays stable (`1.5–1.8 s`) and exposed ER consistently exceeds overlap ER (`3.7–5.1×`).
* **Match-to-Match Stability (`n = 20` Matches):** Neither counts nor DWE are dominated by outlier matches:
  * **Retrospective (`match_stability_retrospective.csv`):** Events/match `[2,223, 2,614.5, 3,178]` (top-3 share `17.5%`); DWE/match top-3 share `17.1%`; median gapped HGT `[1.4, 1.8] s`; median overlap COT `[0.6, 0.8] s`.
  * **Exposed vs. Overlap Across Matches:** Aggregate `exposed > overlap` (`gap_duration > 0` vs `overlap_handover`) holds in **`20 / 20` matches**, **driven primarily by `unrestored_exposure` (`2.54%` ER, `318` positives)**; isolated `gapped_handover > overlap` holds in **`14 / 20` matches** (`0.99%` vs `0.57%`).
  * **Prospective (`match_stability_prospective.csv`):** Landmarks/match `[2,435, 3,034, 3,559]`; positives `[35, 48, 76]`; base rate `[1.30%, 1.64%, 2.45%]`.
* **Category Dependence:** Excluding `unrestored_exposure` (`23.8%` of events) drops retrospective total DWE by `42.3%` and cuts exposed ER from `1.61%` (`exposed_all_er`) down to `0.97%` (`gapped + self_recovery`).
* **Missing Additional Validation Data Needed:** Evaluating true construct sensitivity vs. tactical marking intent requires **team defensive scheme labels** (man-oriented vs zonal reference points), **passer gaze/body-openness annotations**, and **full-pitch stationary multi-camera tracking** (eliminating the `43.3%` extrapolated player-frames).

---

## 5. Outcome-Label Audit (`ER` & `pass_received_within_horizon`)

1. **What the Outcome Actually Measures:** Across `12,658` matched successful passes in SkillCorner `dynamic_events`, `player_possession.frame_end` precedes the receiver's next possession `frame_start` in **`100%` (`12,658 / 12,658`)** of passes (**median `1.3 s`**, `IQR [1.0, 1.7] s`, `mean 1.41 s`, `p90 2.1 s`, `0` zero-lag passes). Therefore, `pass_received_within_horizon` tests whether a teammate **released** a pass targeting `attacker_id` within `[t0, t0 + 2.0 s]` whose post-hoc `pass_outcome` was `"successful"`.
2. **Duplicate Outcomes & Cooldown:** Retrospective `all_handovers` inflates positive events by **`52` duplicates (`620` rows / `568` unique events)** and targeted passes by **`114` duplicates (`1,093 / 979`)**. Prospective `causal_v2` has **`0` duplicates** (`1,007 / 1,007` received; `1,522 / 1,522` targeted).
3. **Horizon & Timing Consistency:** Distribution of `time_to_pass_s` inside `causal_v2` positives (`n = 1,007`, `mean 1.157 s`, `median 1.20 s`) rises smoothly across `[0, 0.5] s` (`190`), `(0.5, 1.0] s` (`227`), `(1.0, 1.5] s` (`284`), `(1.5, 2.0] s` (`306`), consistent with attackers opening lanes shortly before pass release.
4. **Selection Bias Across Regimes:** Retrospective `handovers` excludes `is_conceded_space == True` only during downstream modeling, whereas descriptive `ER` includes `4,386` conceded-space windows (`ER = 0.14%`), and includes `unrestored_exposure` where possession ended immediately upon the exploiting pass (`ER = 2.54%`), creating reverse-temporal selection coupling between *gap persistence* and *exploitation*. Prospective `causal_v2` (`1.684%`) eliminates future selection bias completely.
5. **Exact Formal Quantity:** In `causal_v2`, `ER` is the **prospective conditional 2-second pass-release probability of a subsequently completed pass targeting attacker $a$**, conditioned on a causal transition landmark at $t_0$ (`P(pass_release(t_pass ∈ [t0, t0+2s], outcome=ok) | landmark at t0)`).

---

## 6. Claim-Evidence Matrix

| Proposed Research Claim | Classification | Evidence & Exact Metrics | Source Location |
| :--- | :---: | :--- | :--- |
| **RELAY identifies defensive handover events** | **PARTIALLY SUPPORTED** | Detects `52,691` coverage-transition/exposure spells using kinematic TTI + hysteresis, but `39.4%` are non-transfers (`self_recovery` + `unrestored_exposure`), `2.94%` of overlaps have `0.0 s` overlap, and no human tactical assignment labels exist. | `relay/handovers.py`, `construct_and_event_audit.json` |
| **RELAY measures defensive exposure during transitions (HGT, COT, DWE)** | **PARTIALLY SUPPORTED** | Gaps show higher SkillCorner `xpass_completion` (`0.723` gapped vs `0.538` overlap) and higher ER (`20/20` matches when pooling all exposed spells, `14/20` for `gapped_handover` alone). Compromised by `[0.2, 5.0] s` censoring (`11,647` dropped `>5s`), `67.2%` non-transfer DWE share, and `37.8%` low-detection (`<0.5`) events. | `relay/handovers.py`, `reliability_and_stability_audit.json` |
| **RELAY provides predictive value beyond conventional spatial/kinematic baselines** | **SUPPORTED** | On `59,792` causal landmarks (`20` matches, 5-fold match CV), `M5` achieves `PR-AUC 0.0593 [0.0517, 0.0708]` (`BSS +0.0220`) and `M4` `0.0559` vs `M2` `0.0306` (`19/20` match wins, Wilcoxon $p < 0.0001$). Replicated on strict unextrapolated `[t0-9..t0]` tracking (`n = 30,873`: `0.0620` vs `0.0369`). | `data_cache/research/causal_v2/`, `causal_v3_ablation/` |
| **Explicit temporal handover-history variables independently improve prediction** | **NOT SUPPORTED** | Adding `coverage_drop_05s`, `prior_cover_duration_s`, and `landmark_type` on top of instantaneous geometry + 5-frame velocity (`Exp F2 -> Exp E`) gives HGBT `ΔPR = -0.0010` (`p = 0.956`, `9/20` wins) and Logistic `ΔPR = +0.0010`. | `causal_v3_ablation/match_level_comparisons.json` |
| **Body orientation (ORP) improves out-of-sample exploitation prediction** | **NOT SUPPORTED** | On `4,033` embargo-purged detected samples (`96` positives, `1925299` & `1996435`), XY+ORP (`PR-AUC 0.0971`, `ROC 0.7989`) fails to beat XY-only (`0.0970`, `0.8000`); ~`62–69%` player-frames lack skeleton joints. | `data_cache/research/causal_v2/bodypose_results_v2.json` |
| **RELAY is ready for live real-time deployment** | **NOT SUPPORTED** | `43.3%` of tracking rows (`42.0%` of $t_0$ landmarks) rely on SkillCorner offline broadcast extrapolation; open-play eligibility filters against post-match `phases_of_play`; top-decile precision is `6.31%` (`BSS +0.0220`). | `causal_v2/research_results_v2.json` |
| **Attribution accuracy vs. human coaching intent (zonal vs man-marking)** | **NOT TESTED** | SkillCorner Open Data lacks ground-truth coaching assignment annotations; convergent check uses only automated `passing_option` events. | `docs/METRICS_MATHEMATICS.md` |

---

## 7. Top Three Remaining Scientific Weaknesses & Prioritized Recommendations

### Top 3 Remaining Scientific Weaknesses
1. **Retrospective Descriptive Taxonomy vs. Construct Fidelity:** `HandoverDetector` pools inter-defender transfers (`gapped_handover`, `19.2%`), non-transfer self-recoveries (`15.6%`), zero-overlap instant swaps (`2.94%` of overlaps), and right-censored sequences (`unrestored_exposure`, `23.8%`, driving `42.3%` of DWE and `20/20` win inflation) under one "handover" umbrella, while censoring all gaps `> 5.0 s` (`11,647` spells).
2. **Negligible Marginal Signal of Temporal Handover Features vs. Snapshot Pass-Lane Kinematics:** Phase 3A demonstrated that `coverage_drop_05s`, `prior_cover_duration_s`, and `landmark_type` add `~0` predictive value once instantaneous ball-to-attacker geometry (`ball_to_att_dist_m`, `dx_ahead_of_ball_m`, `best_delta_t_start_s`, `attacker_speed_start`) is known. Thus, the predictive power belongs to *bipartite pass-lane TTI kinematics*, not *handover-clock history*.
3. **Broadcast Tracking Extrapolation & Offline `phases_of_play` Dependency:** Requiring pitch-wide `[t0-5..t0]` detection of all `22` players leaves `0` samples due to fixed camera FOV; `42.0%` of $t_0$ landmarks involve extrapolated focal actors; and open-play filtering (`defending_set_play`) depends on SkillCorner post-match phase intervals.

### Prioritized Recommendations
1. **Update Submission Framing & `README.md` (when authorized):** Replace legacy retrospective baseline metrics (`47,749`, `0.0327`) with `causal_v2` / `causal_v3_ablation` results (`59,792`, `0.0593` HGBT, `qECE`, `BSS`), explicitly credit **ball-relative bipartite TTI geometry** rather than temporal handover-history features for the predictive gain, and separate `gapped_handover` (`14/20` wins) from right-censored `unrestored_exposure` in descriptive tables.
2. **Refactor `HandoverDetector` in Future Release (v3):** Split `overlap_handover` zero-overlap swaps (`overlap_f == 0`) into a separate `"instant_switch"` label, reset `overlap_pairs` on non-contiguous coverage interruptions, track uncensored exposure survival curves (`Kaplan–Meier`) for `> 5.0 s` gaps, and honor `HandoverConfig.min_detected_share` (or remove the dead config field).
3. **Align Label Naming:** Rename `pass_received_within_horizon` -> `completed_pass_released_within_horizon` (or test true receiver `frame_start` onset as an alternative horizon label) so documentation and column naming align `1:1`.

---

## 8. Documentation Fixes Applied in Phase 3B

Per Phase 3B constraints (preserving all frozen datasets, causal cohorts, Phase 2/3A results, and model configs unchanged):
- Fixed verified documentation inaccuracies in [`docs/METRICS_MATHEMATICS.md`](./METRICS_MATHEMATICS.md) (§2–3: added `[0.20s, 5.00s]` HGT censoring band, documented zero-overlap swaps & non-contiguous overlap accumulation, `unrestored_exposure`/`self_recovery` `DWE` inclusion, unapplied `min_detected_share = 0.50`, `frame_end` pass-release semantics with median `1.3s` lag, and corrected `min_prior_coverage_s = 0.40s`).
- Corrected the `0.3s` (`3` frames) -> `0.40s` (`4` frames) and pass-release horizon description in [`docs/CAUSAL_EVALUATION_REPORT_V2.md`](./CAUSAL_EVALUATION_REPORT_V2.md) (§1).
- Zero Python source files or frozen result files were altered; all `31` automated tests in `.venv/bin/pytest` continue to pass.
