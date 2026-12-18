# RELAY — Final Competition Presentation Guide

**Project:** RELAY: The Defensive Handover Clock (`PySport Analytics Cup 2.0` — Football)  
**Target Audience:** Football analytics researchers, club performance analysts, and technical competition judges

---

## 1. Central Research Question

> **Beyond nearest-defender distance and block compactness, does modeling bipartite Time-to-Intercept (TTI) passing-lane geometry and coverage transitions at off-ball defensive landmarks improve out-of-sample prediction of 2-second completed-pass releases—and how do retrospective coverage handovers stratify by gap duration and censoring?**

---

## 2. The Football Problem RELAY Solves

Standard off-ball defensive metrics evaluate a single snapshot of **Euclidean proximity** (distance to nearest defender) or **team compactness** (block length/width). In real matches, an attacker 4 meters from a defender can still be effectively shut down if the defender is accelerating into the passing lane, whereas an attacker 1.5 meters from a stationary, wrong-footed defender can receive a forward pass cleanly. Moreover, defensive breakdowns happen during **coverage transitions** when one defender releases responsibility and a teammate either steps in seamlessly (overlap), swaps simultaneously, or leaves an uncovered gap.

RELAY addresses this by separating two distinct analytical workflows on SkillCorner tracking data:
1. **Prospective Causal Prediction (`causal_v2` / `causal_v3_ablation`):** Evaluates whether strictly causal (`t <= t0`) bipartite TTI geometry and kinematics at defensive transition landmarks forecast 2-second completed-pass releases (`player_possession.frame_end`).
2. **Retrospective Descriptive Auditing (`phase3c_measurement_repair`):** Classifies completed open-play tracking intervals into five censoring-aware handover and exposure outcomes (`overlap_handover`, `instant_handover`, `gapped_handover`, `self_recovery`, `unrestored_exposure`) for post-match coaching review.

---

## 3. Three Strongest Validated Contributions

1. **Bipartite Passing-Lane & Kinematic TTI Modeling Nearly Doubles Predictive PR-AUC Over Standard Spatial Baselines:**  
   Across `59,792` causal landmarks (`20` SkillCorner A-League matches, match-disjoint 5-fold `GroupKFold`), `M5 RELAY HGBT` raises out-of-fold PR-AUC from `0.0306` (`M2` spatial/kinematic baseline) to `0.0593` (`19/20` match wins, Wilcoxon `p < 0.0001`), with calibrated rare-event probability skill (`BSS = +0.0220`, `qECE = 0.00165`; `M4 RELAY Logistic` `PR-AUC = 0.0559`, `qECE = 0.00106`). The effect replicates cleanly on completely unextrapolated `[t0-9..t0]` focal tracking histories (`n = 30,873`: `0.0620` vs `0.0369`).
2. **Rigorous Controlled Ablation Separating True Geometric Signal from Non-Significant Covariates:**  
   Hold-out ablation and permutation importance prove that predictive lift is driven by instantaneous pass-lane distance/progression (`ball_to_att_dist_m`, `dx_ahead_of_ball_m`), TTI interception margin (`best_delta_t_start_s`), and attacker speed—while explicitly falsifying two appealing hypotheses: neither temporal handover-history variables (`Exp F2 -> Exp E`: `ΔPR = -0.0010`, `p = 0.9563`) nor 25 Hz body-pose Orientation Readiness Penalty (`ORP` on 2 pose matches: `0.0971` vs `0.0970`) add statistically meaningful predictive value.
3. **Censoring-Aware Retrospective Handover Taxonomy & Open-Source Reproducible Toolkit:**  
   Phase 3C replaces confounded legacy handover counts with a clean 5-category taxonomy (`41,788` valid `detected_share >= 0.50` open-play events out of `68,650` unfiltered), isolating zero-overlap `instant_handover` swaps (`0.0 s`), enforcing contiguous `COT`, retaining `> 5.0 s` spells with explicit `censoring_status` and `5.0 s` capped sensitivity columns, and packaging the entire pipeline as an MIT-licensed Python library (`relay-analytics`) with a 7-page Streamlit audit studio.

---

## 4. Most Convincing Numerical Findings

- **Corpus Scale:** `20` SkillCorner Open Data matches (`1,244,814` frames; `19,334,986` player-frame rows; `56.7%` detected vs `43.3%` offline extrapolated; `2` body-pose matches `1925299` & `1996435`).
- **Prospective Benchmark (`n = 59,792` landmarks, `1,007` completed-pass releases, `1.684%` base rate):**
  - `M1 Nearest Defender (logistic)`: `PR-AUC = 0.0179`, `ROC-AUC = 0.5257`, `BSS = +0.0001`.
  - `M2 Spatial/Kinematic (logistic, 6 features)`: `PR-AUC = 0.0306`, `ROC-AUC = 0.6368`, `BSS = +0.0044`.
  - `M3 RELAY Static (logistic, 13 features)`: `PR-AUC = 0.0486`, `ROC-AUC = 0.7580`, `BSS = +0.0162`.
  - `M4 RELAY Logistic (18 features)`: `PR-AUC = 0.0559`, `ROC-AUC = 0.7745`, `BSS = +0.0188`, `qECE = 0.00106`.
  - `M5 RELAY HGBT (18 features)`: `PR-AUC = 0.0593`, `ROC-AUC = 0.7796`, `BSS = +0.0220`, `precision@top10 = 6.31%` (`3.75x` base rate).
- **Paired Inference (`20` matches):** `M5 > M2` in `19/20` matches (`ΔPR-AUC = +0.0287`, Wilcoxon `p < 0.0001`); `M5 vs M4` is **not** statistically significant (`+0.0034`, `10/20` wins, `p = 0.277`).
- **Strict Unextrapolated Tracking (`[t0-9..t0]`, `n = 30,873`, `665` releases, `2.154%`):** `M5 = 0.0620`, `M4 = 0.0612` vs `M2 = 0.0369`.
- **Negative Findings (Disclosed Openly):**
  - Temporal handover history (`Exp F2 -> Exp E`, HGBT): `0.0603 -> 0.0593` (`ΔPR = -0.0010`, `p = 0.9563`).
  - Body-pose ORP (`1925299` & `1996435`, `n = 4,033`, `96` positives): `XY + ORP = 0.0971` vs `XY = 0.0970` (`~62–69%` missing skeleton joints).
- **Retrospective Taxonomy (`41,788` open-play `detected_share >= 0.50` events):**
  - `overlap_handover`: `11,794` (`28.2%`), median `COT = 0.5 s`, `ER = 0.72%`.
  - `instant_handover`: `492` (`1.2%`), `0.0 s` swap, `ER = 1.02%`.
  - `gapped_handover`: `9,653` (`23.1%`), median `HGT = 2.8 s`, `ER = 2.59%` (non-monotonic sub-2s ER: `1.24%` at `0.2–0.5 s`, `0.51%` at `0.5–1.0 s`, `0.46%` at `1.0–2.0 s`, rising to `2.06%` at `2.0–5.0 s` and `5.54%` at `> 5.0 s`).
  - `self_recovery`: `7,420` (`17.8%`), `ER = 2.39%`.
  - `unrestored_exposure`: `12,429` (`29.7%`), right-censored, `ER = 4.11%`.

---

## 5. Limitations Judges Are Likely to Question

1. **Modest absolute precision (`6.31%` @ top 10%, `PR-AUC = 0.0593`, `BSS = +0.0220`).**
2. **Outcome label semantics:** `pass_received_within_horizon` checks SkillCorner **pass release** (`player_possession.frame_end`, median `1.3 s` before receiver `frame_start`), not receiver ball control.
3. **Offline broadcast tracking & post-match phases:** `43.3%` of player-frames (`42.0%` at `t0`) are offline extrapolated, and open-play filtering uses post-match `phases_of_play`.
4. **Absence of coaching ground truth:** SkillCorner lacks man-marking vs. zonal assignment annotations.
5. **Non-significant `M5` vs `M4`, null temporal handover covariates, and null `ORP` pose results.**
6. **Uniform TTI physics & heuristic `DWE`:** Assumes uniform `v_max = 8.0 m/s`, `a_max = 5.5 m/s^2`, `v_pass = 18.0 m/s`, and `DWE` uses hand-weighted spatial danger rather than calibrated `xG`/`xT`.

---

## 6. Concise, Scientifically Honest Responses to Likely Judge Questions

- **Q1: "If `PR-AUC` is `0.0593` and top-decile precision is `6.31%`, is this model actually useful?"**  
  *Response:* Off-ball pass release within 2 seconds is a rare event (`1.684%` base rate—over `98%` of off-ball attacker transitions never receive a pass). Against that baseline, RELAY nearly doubles spatial/kinematic `M2` (`0.0306 -> 0.0593`, `19/20` matches, `p < 0.0001`) and lifts precision `3.75x` over base prevalence with calibrated probabilities (`qECE = 0.00106` for `M4`). We frame it explicitly as an **analytical risk-ranking and post-match audit tool**, not a live real-time decision system.

- **Q2: "Why did temporal handover history fail to add lift in Phase 3A if the project is called 'The Defensive Handover Clock'?"**  
  *Response:* We tested that exact question via controlled ablation (`Exp F2 -> Exp E`, `p = 0.9563`). Once instantaneous bipartite pass-lane distance, progression, TTI margin, and trailing 5-frame speed at `t0` are known, prior gap/drop history adds negligible marginal predictive power. Rather than hiding this, we split RELAY cleanly into two honest contributions: **bipartite passing-lane TTI geometry** for prospective prediction, and the **censoring-aware Handover Clock taxonomy** for retrospective post-match diagnosis of how teams manage transitions (`COT`, `HGT`, `self_recovery`, `unrestored_exposure`).

- **Q3: "Why didn't 3D body-pose (`ORP`) help?"**  
  *Response:* Broadcast skeletal pose was available for only `2` matches and failed quality/joint-presence gates in `~62–69%` of player-frames, leaving `4,033` modeled landmarks (`96` positives). While back-turned defenders (`135–180°`) had higher descriptive pass-release rates (`2.71%` vs `1.70%` facing), `XY + ORP` (`0.0971`) added zero out-of-sample lift over `XY` alone (`0.0970`). We report it transparently as an exploratory null result.

- **Q4: "Can you prove `is_transfer` reflects real coaching switches rather than geometric artifacts?"**  
  *Response:* No—SkillCorner Open Data contains zero man/zonal coaching assignment labels. Every transfer label in RELAY explicitly denotes a **geometric bipartite TTI coverage transition** (`C_t >= 0.50` enter, `0.40` exit), and multi-defender line shifts (`>= 4` simultaneous releases) are flagged separately (`is_line_shift`) so analysts can isolate individual transitions.

- **Q5: "Is there any future leakage from Savitzky–Golay smoothing, `phases_of_play`, or retrospective `frame_end`?"**  
  *Response:* Retrospective metrics (`HGT`, `COT`, `DWE`) intentionally use `frame_end` and are strictly quarantined in Regime C (`phase3c_measurement_repair`). All prospective features (`M1–M5`) use strictly causal trailing Savitzky–Golay filters (`[t-4..t]`) computed before possession flips, `t <= t0` landmarks with a `2.0 s` forward cooldown, zero `defending_phase` inputs, and match-disjoint `GroupKFold` splits—verified by automated future-invariance unit tests (`test_player_and_ball_kinematics_are_strictly_future_invariant`, `test_causal_prediction_cohort_is_strictly_future_invariant`). Two structural caveats remain honestly disclosed: `42.0%` of `t0` landmarks rely on SkillCorner's offline broadcast extrapolation (addressed by replicating on `n = 30,873` unextrapolated `[t0-9..t0]` sequences), and open-play filtering uses post-match `phases_of_play`.

---

## 7. Three-Minute Video Structure (`180 s`)

| Segment | Timing | Key Visuals | Core Message |
| :--- | :---: | :--- | :--- |
| **1. Hook & Problem** | `0:00–0:30` | Match Explorer pitch frame (or schematic) showing two defenders flanking an off-ball attacker | Distance alone misses passing-lane interception geometry and coverage transitions (`frame_end` pass-release framing). |
| **2. Methodology & Regime Split** | `0:30–1:15` | Bipartite TTI diagram + Tactical Timeline + 3-regime slide | Strictly separate causal prospective forecasting (`t <= t0`, `59,792` landmarks) from retrospective 5-category Handover Clock auditing (`41,788` open-play events). |
| **3. Honest Empirical Evidence** | `1:15–2:15` | `assets/fig2_benchmark_comparison_v2.png`, `fig3_calibration_reliability.png`, `phase3a_fig1`, `phase3c_fig1`, Pose Lab chart | `M5` nearly doubles `M2` (`0.0593 vs 0.0306`, `19/20`, `p < 0.0001`), holds on unextrapolated `[t0-9..t0]` (`0.0620 vs 0.0369`); openly report null handover-history (`p = 0.9563`) and null pose ORP (`0.0971 vs 0.0970`); show Phase 3C taxonomy & non-monotonic sub-2s ER. |
| **4. Studio Demo, Limits & Open-Source** | `2:15–3:00` | RELAY Studio walkthrough + CLI verification snippet | Post-match audit utility, explicit non-real-time disclosure, MIT-licensed `relay-analytics` package, `42` passing tests, and `40`-artifact SHA-256 verification. |

---

## 8. Suggested Dashboard Screens to Demonstrate

1. **`1. Overview`:** Highlights the 3 separated research regimes, `M5 vs M2 vs M4` comparison, Phase 3C taxonomy table, and explicit limitations banner (also falls back cleanly to saved benchmark/calibration figures when `data_cache/` is absent).
2. **`2. Match Explorer` & `4. Tactical Timeline`** *(with cached match data)*: Shows frame-level bipartite TTI coverage vectors, detected vs. extrapolated player markers, and the retrospective Handover Clock trace (`obs` vs `<= 5.0 s` capped duration and censoring status).
3. **`3. Handover Lab`** *(with cached match data)*: Demonstrates filtering by Phase 3C category, excluding defensive line shifts, and inspecting `DWE` (clearly framed as an interpretable heuristic score) alongside `2s` pass-release status.
4. **`5. Pose Lab`:** Showcases the transparent two-match null result (`0.0971 vs 0.0970`) and missing-joint gating breakdown (`~62–69%` missing joints).
5. **`7. Research Evidence`:** Displays the `M1–M5` benchmark, quantile reliability diagram (`qECE`), Phase 3A controlled ablation ladder, and tracking-history sensitivity comparison (`All` vs `t0-detected` vs `[t0-9..t0]`).

---

## 9. Open-Source Package Potential

RELAY is structured as a reusable, modular MIT-licensed Python package (`relay-analytics` in `pyproject.toml`) rather than a one-off competition notebook:
- **Public API:** `HandoverDetector`, `RelayConfig` (YAML-configurable via `configs/default.yaml`), `compute_kinematic_tti`, `evaluate_frame_coverage`, `build_causal_prediction_cohort`, `evaluate_group_cv_model`, `match_cluster_bootstrap_ci`, and `compute_quantile_calibration_stats`.
- **Engineering Hygiene:** Zero committed tracking data, streaming JSONL-to-Parquet ingestion (`relay.tracking`), `42` passing offline unit/UI tests (`pytest --cov=relay`), cross-platform bounds (`pyproject.toml` / `requirements.txt`), and GitHub Actions CI across Python `3.11–3.14`.
- **Extensibility:** Any tracking provider with `(frame, period, player_id, x, y, is_detected)` and ball/possession tables can reuse `preprocess_match`, `HandoverDetector`, and the leakage-free `GroupKFold` evaluation suite.

---

## 10. Conclusion: Why This Research Matters to Football Analysts

Football clubs increasingly collect tracking data, yet defensive evaluation still relies heavily on static nearest-defender distance or team compactness—metrics that cannot tell whether a defender can actually intercept a pass or how a unit behaves during transitions. RELAY demonstrates quantitatively across `20` matches that **kinematic passing-lane TTI geometry** carries nearly twice the predictive signal of standard proximity baselines, while showing with equal rigor *what does not work* (handover-history lag features and sparse broadcast body pose). For analysts, that combination—a validated geometric passing-lane risk signal paired with a transparent, censoring-aware post-match transition taxonomy and open-source code—provides a trustworthy foundation for scouting, opposition video review, and future tracking research without overclaiming causality or real-time readiness.
