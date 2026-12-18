"""Phase 3B: Quantitative Scientific Validity, Construct & Outcome Audit (Read-Only).

Reads saved Phase 2 / original research artifacts and cached tracking/event tables
to audit measurement constructs (HGT, COT, DWE, ER, ORP), event-state transitions,
censoring/truncation, match stability, tracking-quality dependence, and pass-label
semantics. Preserves all existing research datasets and results untouched.
Outputs are written strictly to `data_cache/research/phase3b_validity/`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from relay.config import RelayConfig
from relay.coverage import compute_match_coverage_edges
from relay.events import load_dynamic_events, load_phases_of_play
from relay.handovers import _apply_edge_hysteresis
from relay.preprocessing import preprocess_match
from relay.tracking import fetch_matches_index, load_match_metadata, load_tracking_tables

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("relay.phase3b")


def _audit_pass_release_vs_reception_lag(cfg: RelayConfig, match_ids: list[int]) -> dict[str, Any]:
    """Measure lag between SkillCorner pass `frame_end` (release) and receiver `frame_start`."""
    lags_frames: list[int] = []
    durations_frames: list[int] = []
    n_passes = 0

    for mid in match_ids:
        ev = load_dynamic_events(mid, cfg.data)
        pp = (
            ev.filter(pl.col("event_type") == "player_possession")
            .sort(["period", "frame_start", "frame_end"])
            .select(["period", "frame_start", "frame_end", "player_id", "player_targeted_id", "end_type", "pass_outcome"])
        )
        rows = pp.to_dicts()
        for i, r in enumerate(rows):
            if r.get("end_type") == "pass" and r.get("pass_outcome") == "successful" and r.get("player_targeted_id") is not None:
                n_passes += 1
                if r["frame_start"] is not None and r["frame_end"] is not None:
                    durations_frames.append(int(r["frame_end"]) - int(r["frame_start"]))
                # Look ahead to immediate next possession in same period by targeted player
                tgt = int(r["player_targeted_id"])
                per = r["period"]
                fe = r["frame_end"]
                if fe is None:
                    continue
                for j in range(i + 1, min(i + 4, len(rows))):
                    nxt = rows[j]
                    if nxt["period"] != per:
                        break
                    if nxt["player_id"] is not None and int(nxt["player_id"]) == tgt and nxt["frame_start"] is not None:
                        lag = int(nxt["frame_start"]) - int(fe)
                        if 0 <= lag <= 80:
                            lags_frames.append(lag)
                        break

    lags_s = np.asarray(lags_frames, dtype=np.float64) / float(cfg.data.tracking_fps)
    dur_s = np.asarray(durations_frames, dtype=np.float64) / float(cfg.data.tracking_fps)
    return {
        "total_successful_passes_20_matches": n_passes,
        "matched_next_possession_count": int(len(lags_s)),
        "pass_release_to_next_poss_start_s": {
            "mean": float(np.mean(lags_s)) if len(lags_s) else 0.0,
            "median": float(np.median(lags_s)) if len(lags_s) else 0.0,
            "q25": float(np.percentile(lags_s, 25)) if len(lags_s) else 0.0,
            "q75": float(np.percentile(lags_s, 75)) if len(lags_s) else 0.0,
            "p90": float(np.percentile(lags_s, 90)) if len(lags_s) else 0.0,
            "zero_lag_count": int(np.sum(lags_s == 0.0)),
        },
        "passer_possession_duration_s": {
            "mean": float(np.mean(dur_s)) if len(dur_s) else 0.0,
            "median": float(np.median(dur_s)) if len(dur_s) else 0.0,
        },
    }


def _audit_censoring_and_overlap_contiguity(cfg: RelayConfig, match_ids: list[int]) -> dict[str, Any]:
    """Trace exact unemitted gaps, censoring reasons, and non-contiguous overlap accumulation."""
    fps = float(cfg.data.tracking_fps)
    min_prior_f = max(1, int(round(cfg.handover.min_prior_coverage_s * fps)))
    min_gap_f = max(1, int(round(cfg.handover.min_gap_duration_s * fps)))
    max_gap_f = max(min_gap_f, int(round(cfg.handover.max_gap_duration_s * fps)))
    min_restored_f = max(1, int(round(cfg.handover.min_restored_coverage_s * fps)))
    max_interrupt_f = max(1, int(round(cfg.handover.max_interruption_gap_s * fps)))

    dropped_short_gaps = 0      # gap_f == 1 (< min_gap_f=2)
    dropped_long_restored = 0   # gap_f > max_gap_f (restored after >5s)
    dropped_long_unrestored = 0 # gap_f > max_gap_f (unrestored >5s)
    dropped_insufficient_prior_exposure = 0
    gapped_with_short_primary_def_lt_min_prior = 0
    non_contiguous_overlap_events = 0
    zero_overlap_swaps = 0
    total_overlap_events = 0
    unrestored_end_reasons = {"segment_break_or_poss_change": 0, "short_restore_at_end_truncated": 0}

    for mid in match_ids:
        meta = load_match_metadata(mid, cfg.data)
        f_raw, p_raw = load_tracking_tables(mid, cfg.data)
        ph = load_phases_of_play(mid, cfg.data)
        f_norm, p_norm = preprocess_match(f_raw, p_raw, meta, phases_df=ph, fps=fps, config=cfg.preprocessing)
        edges_df, att_df = compute_match_coverage_edges(
            f_norm, p_norm, config=cfg.coverage, exclude_goalkeepers=True, in_play_only=cfg.handover.require_in_play_phase
        )
        if att_df.is_empty():
            continue

        hyst_edges = _apply_edge_hysteresis(
            edges_df,
            enter_threshold=cfg.coverage.coverage_score_threshold,
            exit_threshold=cfg.coverage.hysteresis_exit_threshold,
            max_frame_gap=max_interrupt_f,
        )
        eff_edges = hyst_edges.filter(pl.col("is_effective_hyst") == True)
        eff_map: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for row in eff_edges.iter_rows(named=True):
            eff_map.setdefault((int(row["frame"]), int(row["attacker_id"])), []).append(
                (int(row["defender_id"]), float(row["coverage_score"]))
            )
        for lst in eff_map.values():
            lst.sort(key=lambda item: item[1], reverse=True)

        frame_def = {
            int(r["frame"]): r["defending_team_id"]
            for r in f_norm.select(["frame", "defending_team_id"]).iter_rows(named=True)
        }
        att_sorted = att_df.sort(["attacker_id", "period", "frame"])

        for part in att_sorted.partition_by("attacker_id", maintain_order=True):
            rows = part.to_dicts()
            if not rows:
                continue
            aid = int(rows[0]["attacker_id"])
            segments: list[list[dict[str, Any]]] = []
            cur_seg: list[dict[str, Any]] = []
            prev_fr = prev_per = prev_dtid = None
            for r in rows:
                fr, per, dtid = int(r["frame"]), r["period"], frame_def.get(int(r["frame"]))
                same_seq = prev_fr is not None and per == prev_per and dtid == prev_dtid and (fr - prev_fr) <= max_interrupt_f
                if not same_seq:
                    if cur_seg:
                        segments.append(cur_seg)
                    cur_seg = [r]
                else:
                    cur_seg.append(r)
                prev_fr, prev_per, prev_dtid = fr, per, dtid
            if cur_seg:
                segments.append(cur_seg)

            for seg in segments:
                state = "INIT"
                cover_frames = 0
                primary_def: int | None = None
                primary_def_frames = 0
                overlap_pairs: dict[tuple[int, int], int] = {}
                overlap_contiguous: dict[tuple[int, int], int] = {}
                exp_start_idx: int | None = None
                exp_pdef_frames = 0
                restore_streak = 0
                restore_cand_def: int | None = None
                restore_start_idx: int | None = None

                for idx, r in enumerate(seg):
                    fr = int(r["frame"])
                    eff_list = eff_map.get((fr, aid), [])
                    eff_defs = {d for d, _ in eff_list}

                    if state in ("INIT", "COVERED"):
                        if not eff_list:
                            if state == "COVERED" and cover_frames >= min_prior_f and primary_def is not None:
                                state = "EXPOSED"
                                exp_start_idx = idx
                                exp_pdef_frames = primary_def_frames
                                restore_streak = 0
                                restore_cand_def = None
                                restore_start_idx = None
                            else:
                                if state == "COVERED" and 0 < cover_frames < min_prior_f:
                                    dropped_insufficient_prior_exposure += 1
                                state = "INIT"
                                cover_frames = 0
                                primary_def = None
                                primary_def_frames = 0
                                overlap_pairs.clear()
                                overlap_contiguous.clear()
                        else:
                            best_def, best_score = eff_list[0]
                            if primary_def is None:
                                primary_def = best_def
                                primary_def_frames = 1
                                cover_frames = 1
                                state = "COVERED"
                            elif primary_def in eff_defs:
                                active_others = {od for od, _ in eff_list if od != primary_def}
                                for k in list(overlap_contiguous.keys()):
                                    if k[0] == primary_def and k[1] not in active_others:
                                        overlap_contiguous[k] = 0
                                for od in active_others:
                                    pair = (primary_def, od)
                                    overlap_pairs[pair] = overlap_pairs.get(pair, 0) + 1
                                    overlap_contiguous[pair] = overlap_contiguous.get(pair, 0) + 1
                                old_score = next(s for d, s in eff_list if d == primary_def)
                                if best_def != primary_def and (best_score - old_score) > 0.10:
                                    ov_f = overlap_pairs.get((primary_def, best_def), 1)
                                    ov_c = overlap_contiguous.get((primary_def, best_def), 1)
                                    if primary_def_frames >= min_prior_f:
                                        total_overlap_events += 1
                                        if ov_f != ov_c:
                                            non_contiguous_overlap_events += 1
                                    primary_def = best_def
                                    primary_def_frames = 1
                                    overlap_pairs.clear()
                                    overlap_contiguous.clear()
                                else:
                                    primary_def_frames += 1
                                cover_frames += 1
                                state = "COVERED"
                            else:
                                ov_f = overlap_pairs.get((primary_def, best_def), 0)
                                ov_c = overlap_contiguous.get((primary_def, best_def), 0)
                                if primary_def_frames >= min_prior_f:
                                    total_overlap_events += 1
                                    if ov_f == 0:
                                        zero_overlap_swaps += 1
                                    elif ov_f != ov_c:
                                        non_contiguous_overlap_events += 1
                                primary_def = best_def
                                primary_def_frames = 1
                                cover_frames += 1
                                overlap_pairs.clear()
                                overlap_contiguous.clear()
                                state = "COVERED"

                    elif state == "EXPOSED":
                        if not eff_list:
                            restore_streak = 0
                            restore_cand_def = None
                            restore_start_idx = None
                        else:
                            best_def = eff_list[0][0]
                            if restore_streak == 0:
                                restore_start_idx = idx
                                restore_cand_def = best_def
                                restore_streak = 1
                            elif best_def in eff_defs and restore_cand_def in eff_defs:
                                restore_streak += 1
                            else:
                                restore_cand_def = best_def
                                restore_start_idx = idx
                                restore_streak = 1

                            if restore_streak >= min_restored_f and exp_start_idx is not None and restore_start_idx is not None:
                                gap_f = restore_start_idx - exp_start_idx
                                if gap_f < min_gap_f:
                                    dropped_short_gaps += 1
                                elif gap_f > max_gap_f:
                                    dropped_long_restored += 1
                                elif exp_pdef_frames < min_prior_f:
                                    gapped_with_short_primary_def_lt_min_prior += 1
                                state = "COVERED"
                                primary_def = restore_cand_def
                                primary_def_frames = restore_streak
                                cover_frames = restore_streak
                                overlap_pairs.clear()
                                overlap_contiguous.clear()
                                exp_start_idx = None
                                restore_streak = 0

                if state == "EXPOSED" and exp_start_idx is not None:
                    end_idx = (restore_start_idx - 1) if restore_start_idx is not None else (len(seg) - 1)
                    gap_f = end_idx - exp_start_idx + 1
                    if gap_f < min_gap_f:
                        dropped_short_gaps += 1
                    elif gap_f > max_gap_f:
                        dropped_long_unrestored += 1
                    else:
                        if restore_start_idx is not None:
                            unrestored_end_reasons["short_restore_at_end_truncated"] += 1
                        else:
                            unrestored_end_reasons["segment_break_or_poss_change"] += 1

    return {
        "dropped_short_gaps_lt_0_2s": dropped_short_gaps,
        "dropped_long_restored_gt_5_0s": dropped_long_restored,
        "dropped_long_unrestored_gt_5_0s": dropped_long_unrestored,
        "dropped_insufficient_prior_lt_0_4s": dropped_insufficient_prior_exposure,
        "emitted_gapped_with_primary_def_lt_0_4s": gapped_with_short_primary_def_lt_min_prior,
        "total_overlap_events_rechecked": total_overlap_events,
        "zero_overlap_instant_swaps": zero_overlap_swaps,
        "non_contiguous_overlap_events": non_contiguous_overlap_events,
        "unrestored_truncation_reasons": unrestored_end_reasons,
    }


def main() -> None:
    cfg = RelayConfig()
    out_dir = Path(cfg.data.cache_dir) / "research" / "phase3b_validity"
    out_dir.mkdir(parents=True, exist_ok=True)

    ho = pl.read_parquet(Path(cfg.data.cache_dir) / "research" / "causal_v2" / "retrospective_handovers.parquet")
    pro = pl.read_parquet(Path(cfg.data.cache_dir) / "research" / "causal_v2" / "prospective_cohort.parquet")
    sens_path = Path(cfg.data.cache_dir) / "research" / "sensitivity_and_errors.json"
    sens = json.loads(sens_path.read_text(encoding="utf-8")) if sens_path.exists() else {}
    pose_v2 = json.loads((Path(cfg.data.cache_dir) / "research" / "causal_v2" / "bodypose_results_v2.json").read_text(encoding="utf-8"))

    index = fetch_matches_index(cfg.data)
    match_ids = sorted([int(m["id"]) for m in index])

    # 1. Construct & event breakdown
    by_type_rows = []
    total_dwe = float(ho["danger_weighted_exposure"].sum())
    for t in ("overlap_handover", "gapped_handover", "self_recovery", "unrestored_exposure"):
        sub = ho.filter(pl.col("handover_type") == t)
        d_hi = sub.filter(pl.col("detected_share") >= 0.5)
        d_lo = sub.filter(pl.col("detected_share") < 0.5)
        no_conc = sub.filter(pl.col("is_conceded_space") == False)
        by_type_rows.append(
            {
                "handover_type": t,
                "count": sub.height,
                "share_of_events": float(sub.height / ho.height),
                "is_transfer_count": int(sub.filter(pl.col("is_transfer") == True).height),
                "zero_gap_count": int(sub.filter(pl.col("gap_duration") == 0.0).height),
                "zero_overlap_count": int(sub.filter(pl.col("overlap_duration") == 0.0).height),
                "gap_median_s": float(sub["gap_duration"].median()),
                "gap_mean_s": float(sub["gap_duration"].mean()),
                "gap_p90_s": float(sub["gap_duration"].quantile(0.90)),
                "overlap_median_s": float(sub["overlap_duration"].median()),
                "overlap_mean_s": float(sub["overlap_duration"].mean()),
                "dwe_total": float(sub["danger_weighted_exposure"].sum()),
                "dwe_share": float(sub["danger_weighted_exposure"].sum() / max(total_dwe, 1e-9)),
                "er_received_all": float(sub["pass_received_within_horizon"].mean()),
                "er_received_non_conceded": float(no_conc["pass_received_within_horizon"].mean()),
                "er_targeted_all": float(sub["pass_targeted_within_horizon"].mean()),
                "conceded_space_count": int(sub.filter(pl.col("is_conceded_space") == True).height),
                "conceded_space_share": float(sub.filter(pl.col("is_conceded_space") == True).height / max(sub.height, 1)),
                "detected_ge_0_5_count": d_hi.height,
                "detected_ge_0_5_er": float(d_hi["pass_received_within_horizon"].mean()) if d_hi.height else 0.0,
                "detected_lt_0_5_count": d_lo.height,
                "detected_lt_0_5_er": float(d_lo["pass_received_within_horizon"].mean()) if d_lo.height else 0.0,
            }
        )

    # Frame-span discrepancies
    gap_ev = ho.filter(pl.col("gap_duration") > 0)
    span_mismatch_count = int(
        gap_ev.filter((pl.col("frame_end") - pl.col("frame_start") + 1) != (pl.col("gap_duration") * 10).round(0)).height
    )

    # Run deep match trace on all 20 matches
    logger.info("Tracing censoring, truncation, and overlap contiguity across 20 matches...")
    censor_audit = _audit_censoring_and_overlap_contiguity(cfg, match_ids)

    logger.info("Auditing SkillCorner dynamic_events pass-release vs reception lag across 20 matches...")
    pass_lag_audit = _audit_pass_release_vs_reception_lag(cfg, match_ids)

    # 2. Match-level stability
    m_retro = []
    for mid in match_ids:
        mh = ho.filter(pl.col("match_id") == mid)
        exp = mh.filter(pl.col("gap_duration") > 0)
        ov = mh.filter(pl.col("handover_type") == "overlap_handover")
        gap = mh.filter(pl.col("handover_type") == "gapped_handover")
        unr = mh.filter(pl.col("handover_type") == "unrestored_exposure")
        sr = mh.filter(pl.col("handover_type") == "self_recovery")
        er_exp = float(exp["pass_received_within_horizon"].mean())
        er_ov = float(ov["pass_received_within_horizon"].mean())
        m_retro.append(
            {
                "match_id": mid,
                "n_events": mh.height,
                "n_overlap": ov.height,
                "n_gapped": gap.height,
                "n_self_recovery": sr.height,
                "n_unrestored": unr.height,
                "median_hgt_gapped_s": float(gap["gap_duration"].median()),
                "median_cot_overlap_s": float(ov["overlap_duration"].median()),
                "dwe_total": float(mh["danger_weighted_exposure"].sum()),
                "er_exposed": er_exp,
                "er_overlap": er_ov,
                "exposed_gt_overlap": er_exp > er_ov,
                "er_gapped": float(gap["pass_received_within_horizon"].mean()),
                "gapped_gt_overlap": float(gap["pass_received_within_horizon"].mean()) > er_ov,
                "detected_lt_0_5_share": float(mh.filter(pl.col("detected_share") < 0.5).height / mh.height),
            }
        )
    pl.DataFrame(m_retro).write_csv(out_dir / "match_stability_retrospective.csv")

    m_prosp = (
        pro.group_by("match_id")
        .agg(
            [
                pl.len().alias("n_landmarks"),
                pl.col("pass_received_within_horizon").sum().alias("n_positives"),
                pl.col("pass_received_within_horizon").mean().alias("base_rate"),
                pl.col("both_detected_start").mean().alias("both_detected_start_share"),
            ]
        )
        .sort("match_id")
    )
    m_prosp.write_csv(out_dir / "match_stability_prospective.csv")

    # 3. Outcome label audit (duplicate pass events, time_to_pass_s bins, targeted vs received)
    ho_pos = ho.filter(pl.col("pass_received_within_horizon") == True)
    ho_tgt = ho.filter(pl.col("pass_targeted_within_horizon") == True)
    pro_pos = pro.filter(pl.col("pass_received_within_horizon") == True)
    pro_tgt = pro.filter(pl.col("pass_targeted_within_horizon") == True)

    ttp_pro = pro_pos["time_to_pass_s"].to_numpy()
    ttp_ho = ho_pos["time_to_pass_s"].to_numpy()

    def _ttp_dist(arr: np.ndarray) -> dict[str, Any]:
        return {
            "count": int(len(arr)),
            "mean_s": float(np.mean(arr)),
            "median_s": float(np.median(arr)),
            "zero_s_exact": int(np.sum(arr == 0.0)),
            "bin_0_0_to_0_5s": int(np.sum((arr >= 0.0) & (arr <= 0.5))),
            "bin_0_5_to_1_0s": int(np.sum((arr > 0.5) & (arr <= 1.0))),
            "bin_1_0_to_1_5s": int(np.sum((arr > 1.0) & (arr <= 1.5))),
            "bin_1_5_to_2_0s": int(np.sum((arr > 1.5) & (arr <= 2.0))),
        }

    # Check if any exploiting_event_id hits both a non-conceded AND conceded or different types
    outcome_audit = {
        "retrospective_events": {
            "total_windows": ho.height,
            "pass_received_rows": ho_pos.height,
            "unique_received_event_ids": ho_pos.unique(["match_id", "exploiting_event_id"]).height,
            "duplicate_received_rows": ho_pos.height - ho_pos.unique(["match_id", "exploiting_event_id"]).height,
            "pass_targeted_rows": ho_tgt.height,
            "unique_targeted_event_ids": ho_tgt.unique(["match_id", "exploiting_event_id"]).height,
            "duplicate_targeted_rows": ho_tgt.height - ho_tgt.unique(["match_id", "exploiting_event_id"]).height,
            "completion_rate_given_targeted": float(ho_pos.height / max(ho_tgt.height, 1)),
            "time_to_pass_release_dist": _ttp_dist(ttp_ho),
        },
        "prospective_cohort": {
            "total_landmarks": pro.height,
            "pass_received_rows": pro_pos.height,
            "unique_received_event_ids": pro_pos.unique(["match_id", "exploiting_event_id"]).height,
            "duplicate_received_rows": pro_pos.height - pro_pos.unique(["match_id", "exploiting_event_id"]).height,
            "pass_targeted_rows": pro_tgt.height,
            "unique_targeted_event_ids": pro_tgt.unique(["match_id", "exploiting_event_id"]).height,
            "duplicate_targeted_rows": pro_tgt.height - pro_tgt.unique(["match_id", "exploiting_event_id"]).height,
            "completion_rate_given_targeted": float(pro_pos.height / max(pro_tgt.height, 1)),
            "time_to_pass_release_dist": _ttp_dist(ttp_pro),
        },
        "skillcorner_pass_release_vs_reception_lag": pass_lag_audit,
    }

    construct_report = {
        "retrospective_total_events": ho.height,
        "by_handover_type": by_type_rows,
        "exposed_all_er": float(ho.filter(pl.col("gap_duration") > 0)["pass_received_within_horizon"].mean()),
        "overlap_er": float(ho.filter(pl.col("handover_type") == "overlap_handover")["pass_received_within_horizon"].mean()),
        "gapped_handover_er": float(ho.filter(pl.col("handover_type") == "gapped_handover")["pass_received_within_horizon"].mean()),
        "gap_frame_span_mismatch_count": span_mismatch_count,
        "censoring_and_state_machine_audit": censor_audit,
        "config_min_detected_share_unapplied_events": int(ho.filter(pl.col("detected_share") < cfg.handover.min_detected_share).height),
        "bodypose_v2_summary": {
            "model_a_pr_auc": pose_v2["model_a"]["pr_auc"],
            "model_b_pr_auc": pose_v2["model_b"]["pr_auc"],
            "model_a_roc_auc": pose_v2["model_a"]["roc_auc"],
            "model_b_roc_auc": pose_v2["model_b"]["roc_auc"],
            "equivalent_samples": pose_v2["equivalent_pose_windows"],
            "equivalent_positives": pose_v2["equivalent_positives"],
        },
    }

    reliability_report = {
        "n_matches": len(match_ids),
        "retrospective_match_stability": {
            "n_events_min_median_max": [
                int(min(r["n_events"] for r in m_retro)),
                float(np.median([r["n_events"] for r in m_retro])),
                int(max(r["n_events"] for r in m_retro)),
            ],
            "exposed_gt_overlap_matches": int(sum(1 for r in m_retro if r["exposed_gt_overlap"])),
            "gapped_gt_overlap_matches": int(sum(1 for r in m_retro if r["gapped_gt_overlap"])),
            "top3_event_share": float(sum(sorted([r["n_events"] for r in m_retro], reverse=True)[:3]) / ho.height),
            "top3_dwe_share": float(sum(sorted([r["dwe_total"] for r in m_retro], reverse=True)[:3]) / max(total_dwe, 1e-9)),
            "median_hgt_gapped_range_s": [
                float(min(r["median_hgt_gapped_s"] for r in m_retro)),
                float(max(r["median_hgt_gapped_s"] for r in m_retro)),
            ],
            "median_cot_overlap_range_s": [
                float(min(r["median_cot_overlap_s"] for r in m_retro)),
                float(max(r["median_cot_overlap_s"] for r in m_retro)),
            ],
        },
        "prospective_match_stability": {
            "n_landmarks_min_median_max": [
                int(m_prosp["n_landmarks"].min()),
                float(m_prosp["n_landmarks"].median()),
                int(m_prosp["n_landmarks"].max()),
            ],
            "n_positives_min_median_max": [
                int(m_prosp["n_positives"].min()),
                float(m_prosp["n_positives"].median()),
                int(m_prosp["n_positives"].max()),
            ],
            "base_rate_min_median_max": [
                float(m_prosp["base_rate"].min()),
                float(m_prosp["base_rate"].median()),
                float(m_prosp["base_rate"].max()),
            ],
        },
        "existing_4match_threshold_sensitivity": sens.get("threshold_sensitivity", []),
        "convergent_validity_passing_option": sens.get("convergent_validity", {}),
    }

    claim_matrix = [
        {
            "claim": "RELAY identifies defensive handover events",
            "verdict": "PARTIALLY SUPPORTED",
            "code_locations": ["relay/handovers.py:detect_handovers_from_coverage", "relay/coverage.py:evaluate_frame_coverage"],
            "evidence": "Detects 52,691 transition/exposure windows across 20 matches using physics-informed TTI coverage edges, but 39.4% of 'handovers' are actually self-recoveries (15.6%) or right-censored unrestored exposures (23.8%), 2.94% (642/21,840) of overlap_handover rows have overlap_duration == 0.0s, and no ground-truth defensive-assignment annotations exist in SkillCorner data.",
        },
        {
            "claim": "RELAY measures defensive exposure during transitions (HGT, COT, DWE)",
            "verdict": "PARTIALLY SUPPORTED",
            "code_locations": ["relay/handovers.py:248-473", "relay/exposure.py:12-77"],
            "evidence": "Exposed gaps correlate with SkillCorner independent passing_option xThreat/danger (sensitivity_and_errors.json), and exposed ER exceeds overlap ER in 20/20 matches (1.56% vs 0.57%). However, HGT is strictly retrospective (requires frame_end), right-censored at >5.0s, 67.2% of total DWE derives from non-transfer spells (42.3% unrestored_exposure + 24.9% self_recovery), and 37.8% of retrospective events fall below config.min_detected_share (0.50).",
        },
        {
            "claim": "RELAY provides predictive value beyond conventional spatial/kinematic baselines",
            "verdict": "SUPPORTED",
            "code_locations": ["relay/evaluation.py:build_causal_prediction_cohort", "data_cache/research/causal_v3_ablation/ablation_results.json"],
            "evidence": "Across 59,792 strictly causal prospective landmarks in 20 matches (match-disjoint 5-fold CV), Full RELAY HGBT achieves PR-AUC 0.0593 [0.0517, 0.0708] and BSS +0.0220 vs M2 spatial/kinematic baseline PR-AUC 0.0306 (19/20 match wins, Wilcoxon p < 0.0001). Effect survives on strict 10-frame completely unextrapolated history (n=30,873: PR-AUC 0.0620 vs 0.0369).",
        },
        {
            "claim": "Explicit temporal handover-history variables independently improve prediction",
            "verdict": "NOT SUPPORTED",
            "code_locations": ["scripts/run_phase3a_ablation.py", "data_cache/research/causal_v3_ablation/match_level_comparisons.json"],
            "evidence": "Once instantaneous pass-lane geometry and 5-frame causal velocity kinematics are included (Exp F2), removing coverage_drop_05s, prior_cover_duration_s, and landmark_type yields HGBT PR-AUC 0.0603 vs 0.0593 (ΔPR = -0.0010, 9/20 wins, Wilcoxon p = 0.956) and Logistic ΔPR = +0.0010. Predictive lift stems primarily from ball-to-attacker geometry and coverage kinematics at t0 rather than handover-history covariates.",
        },
        {
            "claim": "Body orientation (ORP) improves out-of-sample pass-exploitation prediction",
            "verdict": "NOT SUPPORTED",
            "code_locations": ["relay/bodypose.py", "data_cache/research/causal_v2/bodypose_results_v2.json"],
            "evidence": "Across 4,033 purged detected-only samples (96 positives) in matches 1925299 & 1996435, XY+ORP Model B (PR-AUC 0.0971 [0.0675, 0.1587], ROC 0.7989) does not beat XY-only Model A (PR-AUC 0.0970 [0.0699, 0.1495], ROC 0.8000), limited by ~62-69% missing skeleton frames and 2-match sample size.",
        },
        {
            "claim": "RELAY is suitable for real-time live deployment",
            "verdict": "NOT SUPPORTED",
            "code_locations": ["relay/preprocessing.py", "relay/evaluation.py:build_causal_prediction_cohort"],
            "evidence": "Although RELAY causal estimators (trailing SG and landmark detection) use <= t0 frames, upstream SkillCorner broadcast tracking uses offline extrapolation (43.3% of player-frames; 42.0% of prospective landmarks extrapolated at t0), open-play eligibility filters against post-match phases_of_play intervals, and absolute top-decile precision is 6.31% (PR-AUC 0.0593, BSS +0.0220).",
        },
        {
            "claim": "Human defender intent / explicit coaching assignment ground-truth validation",
            "verdict": "NOT TESTED",
            "code_locations": ["docs/METRICS_MATHEMATICS.md"],
            "evidence": "SkillCorner Open Data lacks ground-truth coaching assignment labels (zonal vs man-marking duties), so true vs false handover attributions cannot be verified against tactical intent.",
        },
    ]

    (out_dir / "construct_and_event_audit.json").write_text(json.dumps(construct_report, indent=2), encoding="utf-8")
    (out_dir / "reliability_and_stability_audit.json").write_text(json.dumps(reliability_report, indent=2), encoding="utf-8")
    (out_dir / "outcome_label_audit.json").write_text(json.dumps(outcome_audit, indent=2), encoding="utf-8")
    (out_dir / "claim_evidence_matrix.json").write_text(json.dumps(claim_matrix, indent=2), encoding="utf-8")

    print("\n=== PHASE 3B AUDIT SUMMARY ===")
    print("Construct by type:", [(r["handover_type"], r["count"], round(r["dwe_share"], 3), round(r["er_received_all"], 4), r["zero_overlap_count"]) for r in by_type_rows])
    print("Censoring audit:", censor_audit)
    print("Retrospective duplicate positives:", outcome_audit["retrospective_events"]["duplicate_received_rows"], "| Prospective:", outcome_audit["prospective_cohort"]["duplicate_received_rows"])
    print("Pass release-to-next-possession lag (s):", pass_lag_audit["pass_release_to_next_poss_start_s"])
    print("Match wins (exposed > overlap):", reliability_report["retrospective_match_stability"]["exposed_gt_overlap_matches"], "/ 20 | (gapped > overlap):", reliability_report["retrospective_match_stability"]["gapped_gt_overlap_matches"], "/ 20")


if __name__ == "__main__":
    main()
