# RELAY — Mathematical Definitions & Assumptions

This document defines the five core RELAY metrics formally and states every modeling assumption transparently.

---

## 1. Kinematic Defensive Coverage Model

At each in-play frame $t$, raw tracking coordinates are normalized so the team in possession attacks left-to-right ($+x$), with opponent goal at $(+L/2, 0)$ where $L$ is the per-match `pitch_length`. Velocities $(\mathbf{v}_d, \mathbf{v}_a)$ are computed via gap-aware Savitzky-Golay differentiation in raw pitch coordinates **before** possession-based flipping.

For defender $d$ and off-ball attacker $a$:

1. **Ball arrival time** (nominal pass speed $v_{\text{pass}} = 18.0\,\text{m/s}$):
   $$T_{\text{ball}}(a) = \frac{\|\mathbf{p}_a - \mathbf{p}_b\|_2}{v_{\text{pass}}}$$
2. **Projected reception point** ($\tau_{\text{proj}} = \min(T_{\text{ball}}(a), 0.60\,\text{s})$):
   $$\mathbf{r}_a = \mathbf{p}_a + \mathbf{v}_a \tau_{\text{proj}}$$
3. **Directional kinematic Time-to-Intercept** to target $\mathbf{q} \in \{\mathbf{r}_a, \mathbf{q}^*_{\text{lane}}\}$:
   Decompose defender velocity $\mathbf{v}_d$ into closing ($v_\parallel = \mathbf{v}_d \cdot \mathbf{u}_{d\to q}$) and lateral ($v_\perp$) components:
   $$t_{\text{react,eff}}(d, \mathbf{q}) = t_{\text{react}} + \frac{\max(0, -v_\parallel) + 0.5\,v_\perp}{a_{\max}}$$
   with trapezoidal acceleration-cruise travel time $t_{\text{move}}(\delta_{\text{rem}}; a_{\max}, v_{\max})$ and an extrapolation penalty $\sigma_{\text{ext}} = 0.15\,\text{s}$ whenever either player has `is_detected == False`.
4. **Best-of Marking & Passing-Lane Interception:**
   $$\Delta T_{\text{eff}}(d, a) = \max\Big(T_{\text{ball}}(a) - T_d(d, \mathbf{r}_a),\; T_{\text{ball}}(\mathbf{q}^*_{\text{lane}}) - T_d(d, \mathbf{q}^*_{\text{lane}})\Big)$$
   mapped to a smooth coverage score $C_t(d, a) \in [0, 1]$ with hysteresis thresholds $(\theta_{\text{enter}}=0.50, \theta_{\text{exit}}=0.40)$ within spatial reach $d_{\max} = 12.0\,\text{m}$.

**Key Assumptions:** Constant nominal pass speed ($v_{\text{pass}} = 18.0\,\text{m/s}$), linear attacker velocity projection capped at $\tau_{\text{proj}} \le 0.60\,\text{s}$, reaction latency $t_{\text{react}} = 0.25\,\text{s}$, uniform defender physical capacity ($v_{\max}=8.0\,\text{m/s}, a_{\max}=5.5\,\text{m/s}^2$), isotropic braking/turning penalty, additive extrapolation uncertainty penalty ($\sigma_{\text{ext}} = 0.15\,\text{s}$ whenever either player has `is_detected == False`), passing-lane corridor gate ($2 \times \text{lane\_corridor\_half\_width\_m} = 5.0\,\text{m}$), interception score margin ($0.20\,\text{s}$ centering $\Delta T_{\text{eff}} \ge -0.20\,\text{s} \implies C_t \ge 0.50$), and spatial reach cap $d_{\max} = 12.0\,\text{m}$. All TTI values denote geometric interception approximations rather than player-specific physiological maxima or coaching intent.

---

## 2. Core Metrics

1. **Handover Gap Time (HGT / `gap_duration`, seconds, retrospective):**
   Elapsed uncovered span $\Delta t_{\text{gap}} = (f_{\text{end}} - f_{\text{start}} + 1) / f_s$ during which $|D_t(a)| = 0$ after $\ge 0.40\,\text{s}$ (`4` frames) prior effective team coverage and $\ge 0.20\,\text{s}$ (`2` frames) uncovered duration (gaps $<0.20\,\text{s}$ are excluded as sub-threshold flickers). Following the Phase 3C repair in `relay/handovers.py`, uncovered spells $> 5.00\,\text{s}$ (`max_gap_duration_s`) are **retained** rather than discarded, flagged with `exceeds_max_gap_window = True`, assigned `censoring_status` (`observed_long_complete` if restored, `right_censored_segment_end` if unrestored), and paired with a bounded analytical sensitivity column `gap_duration_capped_s = min(gap_duration, 5.0)`. Across categories, `gap_duration > 0` applies to `gapped_handover` (inter-defender transfer after $\ge 0.30\,\text{s}$ restoration by a different defender; HGT summaries are computed strictly over `gapped_handover`), `self_recovery` (same defender regains coverage, `is_transfer=False`), and right-censored `unrestored_exposure` (sequence ends without restoration). `HandoverConfig.min_detected_share = 0.50` **is enforced** on `handovers_df` (`passes_detection_filter = detected_share >= 0.50`), while unfiltered open-play and low-detection spells remain preserved in `exposure_windows` alongside counts in `censoring_diagnostics`.
2. **Coverage Overlap Time (COT / `overlap_duration`, seconds, retrospective):**
   Strictly contiguous simultaneous co-coverage duration $N_{\text{overlap,contig}} / f_s$ (`COT > 0.0 s`) while both outgoing defender $d_{\text{out}}$ and incoming defender $d_{\text{in}}$ remain simultaneously in $D_t(a)$ immediately culminating in takeover (`best_score - old_score > 0.10`) or $d_{\text{out}}$ exit (`overlap_handover`). Counters reset whenever an accompanying defender exits coverage before returning (`overlap_contiguous`). Same-frame zero-overlap swaps (`overlap_f == 0`) are isolated into a separate `instant_handover` category (`COT = 0.0 s`, `HGT = 0.0 s`, `is_transfer = True`).
3. **Danger-Weighted Exposure (DWE, danger-seconds, retrospective):**
   $$\text{DWE} = \text{gap\_duration} \times \bar{D}_{\text{spatial}}$$
   where $D_{\text{spatial}} \in [0, 1]$ is an **interpretable heuristic spatial-danger index** combining goal proximity ($w=0.45$), central corridor proximity ($w=0.20$), and passing-lane openness ($w=0.35$). `DWE` is designed strictly as a descriptive heuristic prioritization score (scaling uncovered duration by geometric pitch/lane context) and is **not** a calibrated expected-goals (`xG`), expected-threat (`xT`), or causal risk measure. `dwe_total` sums `DWE` across all events with `gap_duration > 0` (`gapped_handover`, `self_recovery`, and right-censored `unrestored_exposure`, alongside 5.0 s-capped `danger_weighted_exposure_capped`).
4. **Exploitation Rate (ER, %):**
   Fraction of eligible windows/landmarks in which an attacking pass targeting `attacker_id` has its SkillCorner pass **release** (`player_possession.frame_end`, where `end_type == "pass"`) inside $[t_0, t_0 + 2.0\,\text{s}]$ and is subsequently classified `pass_outcome == "successful"` (`match_exploitation_labels`). Note that receiver ball-control `frame_start` occurs a median `1.3 s` after pass release.
5. **Orientation Readiness Penalty (ORP, seconds, experimental):**
   $$\text{ORP}(d, a) = \gamma_{\text{orp}} \cdot \frac{1 - \cos(\theta_{\text{misalign}})}{2} \in [0, \gamma_{\text{orp}}]$$
   where $\theta_{\text{misalign}}$ is the ground-plane angle between the defender's quality-gated shoulder/hip forward vector and the vector toward attacker $a$ ($\gamma_{\text{orp}} = 0.25\,\text{s}$); evaluated post-hoc on `outgoing_defender_id` in two pose matches (`1925299`, `1996435`) and not embedded in core `coverage.py` TTI.

---

## 3. Causal Kinematics, Prospective Evaluation & Remaining Limitations (`causal_v2`)

1. **Causal Kinematics Estimator ($t \le t_0$):**
   Player and ball velocities (`vx_norm`, `vy_norm`) and accelerations (`ax_norm`, `ay_norm`) at frame $t$ are estimated strictly causally via right-endpoint Savitzky–Golay trailing polynomial regression (`window=5`, quadratic on full segments of length $\ge 4$, linear on 3-frame segments, backward finite difference on length 2, null at single-frame boundary starts) over contiguous frame-step-1 segments within each period (`compute_player_kinematics`, `compute_ball_kinematics`). No observations at $t' > t$ enter kinematic estimates.
2. **Retrospective Descriptive vs. Prospective Predictive Regimes:**
   - **Retrospective Descriptive Analytics (`phase3c_measurement_repair`, `descriptive_handovers_summary.json`):** HGT, COT, and DWE summarize completed defensive handover/exposure sequences whose boundaries depend on future restoration (`frame_end`), and permit duplicate positive pass labels across adjacent events without cooldown (`~8.4%` in the archived pre-repair Phase 2 snapshot; repaired Phase 3C outputs separate all five categories and enforce `detected_share >= 0.50`).
   - **Prospective Prediction (`build_causal_prediction_cohort`):** Prediction occurs at causal transition landmark $t_0 = \text{frame\_start}$ triggered exclusively by history $\le t_0$ (`coverage_release`, `overlap_onset`, or `covered_switch` after $\ge 0.40\,\text{s}$ (`4` frames) of prior effective coverage), followed by a $2.0\,\text{s}$ (`20`-frame) forward cooldown per `(match_id, attacker_id)` guaranteeing zero duplicate positive pass labels.
3. **Probability Skill & Rare-Event Calibration:**
   - **Brier Skill Score (BSS):** $\text{BSS} = 1 - \text{BS}_{\text{model}} / (\bar{p}(1-\bar{p}))$, measuring skill relative to predicting sample prevalence ($\text{BSS}=0$).
   - **Quantile-Binned ECE (`qECE`):** Equal-count decile binning over OOF predicted probabilities (`compute_quantile_calibration_stats`), avoiding the equal-width `[0, 0.1)` collapse artifact under ~1.7% event prevalence.
4. **Known Limitations:**
   - **Upstream Optical Extrapolation:** SkillCorner broadcast tracking uses an offline Kalman/optical tracker that labels out-of-camera players (`is_detected == False`). Even when filtering to `both_detected_start == True` at $t_0$, `4.4%` (`1,511 / 34,702`) of landmarks contain at least one `is_detected == False` frame in the trailing $[t_0-4, t_0-1]$ velocity/coverage-drop window, and upstream extrapolated tracks may implicitly carry smoothed multi-frame state from broadcast models.
   - **Open-Play Phase Filter:** `build_causal_prediction_cohort` excludes `defending_set_play` frames using SkillCorner's interval-level `phases_of_play` table; however, `defending_phase` is excluded from all `M1`–`M5` predictive model inputs.
   - **Simplified Physics & Small Sample Sizes for Pose:** Kinematic TTI assumes uniform defender speed/acceleration caps without player-specific physical profiles, and full body-pose ORP evaluation remains limited to two cached matches (`1925299`, `1996435`).

