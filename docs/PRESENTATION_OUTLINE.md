# RELAY — 3-Minute YouTube Presentation Outline

**Title:** RELAY: The Defensive Handover Clock  
**Duration Limit:** ≤ 3:00 (180 seconds)

---

## 0:00 – 0:30 | Hook & Problem Statement (30s)
- **Visual:** Match Explorer frame showing an attacker between two defenders as one steps out and a teammate attempts to rotate into passing-lane coverage.
- **Narration:** Football defensive metrics ask *how close* a defender was, or *how compact* the block looked. They miss **passing-lane interception geometry and coverage transitions**—when one defender releases effective coverage and a teammate either overlaps, swaps, or leaves a gap. RELAY separates two questions: **(1) can strictly causal bipartite Time-to-Intercept (TTI) geometry predict 2-second completed-pass releases (`frame_end`) out of sample, and (2) how do repaired retrospective handover categories stratify by gap duration in post-match tracking?**

## 0:30 – 1:15 | Methodology: Bipartite Graph, Causal Prediction & Handover Taxonomy (45s)
- **Visual:** Animated Tactical Timeline + equation overlay for causal trailing Savitzky–Golay Kinematic TTI ($\Delta T_{\text{eff}}$) and the five repaired event categories (`overlap_handover`, `instant_handover`, `gapped_handover`, `self_recovery`, `unrestored_exposure`).
- **Narration:**
  - We build a physics-informed TTI model accounting for trailing causal defender velocity alignment, projected `0.6 s` reception/lane geometry, and a `+0.15 s` penalty for offline broadcast extrapolation (`is_detected=False`).
  - **Strict regime separation:** For prospective forecasting (`t <= t0`, `59,792` landmarks, `1.684%` base rate), features never peek past `t0`. Separately, for retrospective post-match auditing (`41,788` valid open-play events with `detected_share >= 0.50` out of `68,650` unfiltered records), our repaired taxonomy cleanly separates **overlap handovers (`COT`)**, zero-gap **instant handovers**, **gapped handovers (`HGT`)**, **self-recoveries**, and right-censored **unrestored exposures**, evaluated against **2-second completed-pass releases** (`player_possession.frame_end`, distinct from downstream receiver ball control `frame_start` median `1.3 s` later).

## 1:15 – 2:15 | Empirical Evidence & Honest Null Findings (60s)
- **Visual:** Authoritative Phase 2 Benchmark & Calibration Figures (`assets/fig2_benchmark_comparison_v2.png`, `assets/fig3_calibration_reliability.png`) + Phase 3C Taxonomy/Duration Audit (`assets/phase3c_fig1_old_vs_repaired_taxonomy.png`, `assets/phase3c_fig2_censoring_and_duration_audit.png`) + Pose Lab `causal_v2` ORP comparison.
- **Narration:**
  - **Prospective Prediction (`59,792` landmarks, `1,007` completed-pass releases):** Under match-disjoint 5-fold `GroupKFold` CV with zero future leakage, `M5 RELAY HGBT` (`PR-AUC = 0.0593`) and `M4 RELAY Logistic` (`0.0559`) nearly double standard spatial/kinematic baselines (`M2 = 0.0306`, `19/20` match wins, Wilcoxon `p < 0.0001`) and replicate on unextrapolated 10-frame focal histories (`n = 30,873`, `M5 = 0.0620` vs `M2 = 0.0369`). Crucially, controlled ablation proves this predictive lift comes from instantaneous bipartite TTI and pass-lane geometry—**explicit temporal handover-history variables add zero statistically distinguishable marginal gain (`ΔPR-AUC = -0.0010`, `p = 0.9563`)**.
  - **Repaired Retrospective Taxonomy (`41,788` open-play events):** Overlap (`n = 11,794`, `ER = 0.72%`) and instant swaps (`n = 492`, `ER = 1.02%`) exhibit lower 2-second completed-pass release rates than gapped handovers (`n = 9,653`, `ER = 2.59%`), self-recoveries (`n = 7,420`, `ER = 2.39%`), and right-censored unrestored exposures (`n = 12,429`, `ER = 4.11%`). Across duration bins, **sub-2-second `gapped_handover` ER is non-monotonic** (`1.24%` at `0.2–0.5 s`, `0.51%` at `0.5–1.0 s`, `0.46%` at `1.0–2.0 s`), with higher ER emerging only in prolonged `>= 2.0 s` uncovered intervals (`2.06%` at `2.0–5.0 s`, `5.54%` at `> 5.0 s`; all exposed: `1.23%`, `1.20%`, `1.64%`, `2.82%`, `5.76%`).
  - **Body Pose (`1925299` & `1996435`, `n = 4,033` modeled / `96` positives):** Experimental Orientation Readiness Penalty (`Model B XY + ORP PR-AUC = 0.0971`) does not outperform `XY only` (`Model A = 0.0970`), limited by `~62–69%` missing skeleton joints.

## 2:15 – 3:00 | Practical Impact, Operational Scope & Open-Source Release (45s)
- **Visual:** Offline walkthrough of RELAY Studio (Match Explorer + Handover Lab + Research Evidence) and locked reproduction commands (`requirements-lock-macos-arm64.txt`, `scripts/reproduce_all.py --verify-only`).
- **Narration:**
  - As a **post-match offline audit tool**, analysts can stratify geometric coverage breakdowns across defending phases, separate multi-defender line shifts from single-defender geometric drops, and inspect tracking timelines. We explicitly note that **RELAY is not a validated live real-time system** (`43.3%` offline broadcast extrapolation, post-match `phases_of_play`, `6.31%` top-decile precision) and uses **geometric TTI coverage transitions rather than human-verified man/zonal coaching assignments**.
  - Packaged as an MIT-licensed Python library (`relay`) with pinned macOS `arm64` lockfile (`requirements-lock-macos-arm64.txt`), cross-platform bounds (`requirements.txt` / `pyproject.toml`), `40` passing offline tests, `40`-artifact SHA-256 verification, and zero dataset files committed.
