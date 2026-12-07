# RELAY — Phase 3C: Retrospective Handover Measurement Repair Report

**Output Directory:** `data_cache/research/phase3c_measurement_repair/`  
**Scope:** Repair of verified measurement, taxonomy, overlap-counting, censoring, and dead-config defects in [`relay/handovers.py`](../relay/handovers.py) and [`relay/exposure.py`](../relay/exposure.py), plus 20-match retrospective re-evaluation and unit tests in [`tests/test_coverage_and_handovers.py`](../tests/test_coverage_and_handovers.py).  
**Preservation Guarantee:** [`build_causal_prediction_cohort`](../relay/evaluation.py), `causal_v2`, `causal_v3_ablation`, original `data_cache/research/` baselines, `app.py`, `README.md`, and `PRESENTATION_OUTLINE.md` were NOT modified.

---

## Verdict: **PASS**

All five retrospective measurement defects identified in Phase 3B were repaired, verified against 4 new targeted unit tests (`10/10` passing in `tests/test_coverage_and_handovers.py`), and executed cleanly across all `20` SkillCorner matches (`41,788` valid open-play detected events; `68,650` unfiltered records) with zero modification to frozen prospective or baseline research artifacts.

---

## 1. Defects Fixed (`relay/handovers.py`, `relay/exposure.py`)

| Defect Verified in Phase 3B | Repair Implemented in Phase 3C | Code Location |
| :--- | :--- | :--- |
| **1. Zero-duration overlaps (`642` rows) mislabeled `overlap_handover`** | Separated same-frame zero-overlap swaps (`overlap_f == 0`) into distinct `instant_handover` (`COT = 0.0 s`, `HGT = 0.0 s`, `is_transfer = True`). `overlap_handover` now strictly guarantees `overlap_duration > 0.0 s`. | `relay/handovers.py:_detect_handovers_with_diagnostics` |
| **2. Non-contiguous overlap accumulation (`2,094` events)** | Replaced cumulative `overlap_pairs` with `overlap_contiguous`, resetting whenever the accompanying defender exits coverage before returning (`57,886` resets across 20 matches), and fixed endpoint slice alignment so `(frame_end - frame_start + 1) * dt == overlap_duration` (with `4` 1-frame tracking-gap edge cases across `11,794` overlaps). | `relay/handovers.py:_detect_handovers_with_diagnostics` |
| **3. Silent discarding of `> 5.00 s` uncovered spells (`11,647` spells) & `24` tracking-step gap undercounts** | Removed silent drop of `gap_f > max_gap_f`. Retained all uncovered spells `>= 0.20 s` using true elapsed frame span `(f_end - f_start + 1) * dt` (`0` span mismatches on `gapped_handover`), and added explicit `censoring_status`, `exceeds_max_gap_window`, `gap_duration_capped_s`, `restoration_status`, and `censoring_diagnostics`. | `relay/handovers.py:_detect_handovers_with_diagnostics` |
| **4. Dead `min_detected_share = 0.50` config & dead `ignore_already_uncovered` ternary** | Enforced `passes_detection_filter = (detected_share >= cfg.handover.min_detected_share)` on `handovers_df` (`22,118` low-detection events filtered from `handovers_df` and tracked in `exposure_windows` + `censoring_diagnostics`); removed dead ternary at `state = "INIT"`. | `relay/handovers.py`, `HandoverDetector.detect` |
| **5. Conflated summary metrics & label docstring drift** | Separated `summary` metrics by category (`gapped_handovers`, `overlap_handovers`, `instant_handovers`, `self_recoveries`, `unrestored_exposures`, separate `DWE` & `ER` per category, `hgt_*` strictly over `gapped_handover`). Aligned `match_exploitation_labels` docstring to pass release (`frame_end`). | `relay/handovers.py:HandoverDetector.detect`, `relay/exposure.py` |

---

## 2. Repaired Event Taxonomy & Censoring Statuses

Every emitted record carries distinct **`event_category`** (`handover_type`), **`restoration_status`**, and **`censoring_status`** columns:

| `event_category` (`handover_type`) | `is_transfer` | `restored` | `restoration_status` | `censoring_status` Values | Meaning |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`overlap_handover`** | `True` | `True` | `restored_transfer` | `observed_complete` | Contiguous multi-defender overlap (`COT > 0.0 s`, `HGT = 0.0 s`). |
| **`instant_handover`** | `True` | `True` | `restored_transfer` | `observed_complete` | Zero-gap, zero-overlap same-frame defender swap (`COT = 0.0 s`, `HGT = 0.0 s`). |
| **`gapped_handover`** | `True` | `True` | `restored_transfer` | `observed_complete` (`<= 5.0 s`), `observed_long_complete` (`> 5.0 s`) | Outgoing defender drops after `>= 0.40 s` team prior coverage; different defender restores `>= 0.30 s`. |
| **`self_recovery`** | `False` | `True` | `restored_self` | `observed_complete` (`<= 5.0 s`), `observed_long_complete` (`> 5.0 s`) | Same defender loses and regains `>= 0.30 s` coverage (no transfer). |
| **`unrestored_exposure`** | `False` | `False` | `unrestored` | `right_censored_segment_end` | Exposure ends by sequence break / possession change / period end; restoration time never invented. |

Uncounted / non-handover tracking boundary spells are quantified in `censoring_diagnostics`:
- Left-censored already-uncovered spells (`58,099` spells; `2,167,071` frames),
- Short prior coverage `< 0.40 s` (`14,256` drops),
- Sub-threshold brief gaps `< 0.20 s` (`1,195`),
- Filtered set plays (`4,744`),
- Invalid / low-detection tracking `detected_share < 0.50` (`22,118`).

---

## 3. Corrected Metric Definitions & Eligibility

1. **Inter-Defender Handover Gap Time (`HGT`):** Elapsed uncovered duration `(frame_end - frame_start + 1) / 10.0` evaluated strictly over `gapped_handover` (`n = 9,653`, `median = 2.8 s`, `mean = 4.52 s`, `p90 = 10.7 s` uncapped; `<= 5.0 s` subset `n = 6,656`, `median = 1.7 s`).
2. **Contiguous Coverage Overlap Time (`COT`):** Contiguous co-coverage frames `* 0.1 s` immediately preceding transfer, evaluated strictly over `overlap_handover` (`n = 11,794`, `median = 0.5 s`, `mean = 0.98 s`). Zero-duration swaps (`0.0 s`) are isolated in `instant_handover` (`n = 492`).
3. **Danger-Weighted Exposure (`DWE`):** Uncapped `gap_duration * mean(D_spatial)` (and 5.0s-capped `gap_duration_capped_s * mean(D_spatial)`), reported separately across `gapped_handover` (`26,236.8`, `33.8%`), `self_recovery` (`17,691.8`, `22.8%`), and right-censored `unrestored_exposure` (`33,604.7`, `43.3%`) — total uncapped `77,533.2` (capped `51,451.5`).
4. **Exploitation Rate (`ER`):** `n_pass_released_succeeded / n_valid_events` computed per category over open-play events passing `detected_share >= 0.50`, checking SkillCorner pass release `frame_end` in `[frame_start, frame_start + 2.0 s]`.

---

## 4. Old vs. Repaired Counts Across 20 Matches

| Category | Legacy Unfiltered Count (`Phase 1/2`) | Legacy ER | Repaired Valid Count (`det >= 0.50`) | Repaired ER (`Num / Denom`) | Bounded `<= 5.0 s` (`n`, Med, ER) | Long `> 5.0 s` (`n`, Med, ER) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`overlap_handover`** | `21,840` *(incl. `642` at `0.0s`)* | `0.57%` | **`11,794`** *(`0` at `0.0s`)* | **`0.72%`** (`85 / 11,794`) | `11,794` (`0.5s` COT) | `0` |
| **`instant_handover`** | `0` *(merged into overlap)* | — | **`492`** | **`1.02%`** (`5 / 492`) | `492` (`0.0s` COT) | `0` |
| **`gapped_handover`** | `10,097` | `0.99%` | **`9,653`** | **`2.59%`** (`250 / 9,653`) | `6,656` (`1.7s`, `1.26%`) | `2,997` (`8.5s`, `5.54%`) |
| **`self_recovery`** | `8,221` | `0.95%` | **`7,420`** | **`2.39%`** (`177 / 7,420`) | `5,423` (`1.7s`, `1.12%`) | `1,997` (`8.6s`, `5.81%`) |
| **`unrestored_exposure`** | `12,533` | `2.54%` | **`12,429`** | **`4.11%`** (`511 / 12,429`) | `8,501` (`1.9s`, `3.28%`) | `3,928` (`8.2s`, `5.91%`) |
| **Total Eligible** | `52,691` | — | **`41,788`** *(`68,650` all windows)* | — | `32,866` | `8,922` |

Across matches: `exploitation_rate_exposed > exploitation_rate_overlap` in `20/20` matches, and `exploitation_rate_gapped > exploitation_rate_overlap` in **`20/20` matches** (note: in `<= 5.0 s` detected events alone it was lower; retaining `2,997` long `> 5.0 s` uncovered spells at `5.54%` ER + enforcing `min_detected_share >= 0.50` drove both the `2.59%` gapped ER and `20/20` match consistency).

![Old vs Repaired Taxonomy](../assets/phase3c_fig1_old_vs_repaired_taxonomy.png)

![Censoring & DWE Audit](../assets/phase3c_fig2_censoring_and_duration_audit.png)

---

## 5. Automated Tests, Frozen Artifact Integrity & Remaining Limitations

* **New Unit Tests Added (`tests/test_coverage_and_handovers.py`):**
  * `test_zero_overlap_same_frame_swap_emits_instant_handover`
  * `test_overlap_interruption_and_reentry_resets_cot_to_contiguous_span`
  * `test_self_recovery_unrestored_long_short_and_missing_frame_censoring`
  * `test_detection_share_enforcement_left_censoring_and_summary_category_separation`
  * Covers all 12 Phase 3C scenarios; `tests/test_coverage_and_handovers.py` (`10 passed in 1.02 s`) and full `.venv/bin/pytest` verified after all edits.
* **Frozen Artifacts Verified Untouched (`shasum -a 256`):**
  * `data_cache/research/research_results.json`
  * `data_cache/research/bodypose_results_full.json`
  * `data_cache/research/causal_v2/research_results_v2.json`
  * `data_cache/research/causal_v3_ablation/ablation_results.json`
* **Remaining Limitations:**
  1. **No Ground-Truth Defensive Assignment Labels:** SkillCorner tracking data does not provide human coaching annotations (man-marking vs. zonal assignments), so `is_transfer` reflects geometric coverage transitions, not verified tactical intent.
  2. **Retrospective Regime Only:** All repaired `HandoverDetector` durations (`HGT`, `COT`, `DWE`) remain strictly retrospective descriptive metrics conditioned on observed end boundaries (`frame_end`) and must not enter causal prospective prediction.
  3. **Broadcast Tracking Dependence:** `37.8%` (`22,118`) of unfiltered open-play spells fall below `min_detected_share = 0.50` and remain filtered out into `exposure_windows` / `censoring_diagnostics`.
