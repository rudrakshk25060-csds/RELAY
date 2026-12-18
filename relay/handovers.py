"""Temporal handover detection on the dynamic bipartite defensive coverage graph."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from relay.config import RelayConfig
from relay.coverage import compute_match_coverage_edges
from relay.events import load_dynamic_events, load_phases_of_play
from relay.exposure import (
    compute_danger_weighted_exposure,
    compute_exploitation_rate,
    compute_spatial_danger_score,
    match_exploitation_labels,
)
from relay.preprocessing import preprocess_match
from relay.tracking import (
    MatchMetadata,
    load_match_metadata,
    load_tracking_tables,
)

logger = logging.getLogger(__name__)


@dataclass
class HandoverDetectionResult:
    """Structured output returned by `HandoverDetector.detect`."""

    match_id: int | None
    handovers: pl.DataFrame
    exposure_windows: pl.DataFrame
    coverage_edges: pl.DataFrame
    attacker_states: pl.DataFrame
    frames_norm: pl.DataFrame
    players_norm: pl.DataFrame
    summary: dict[str, Any] = field(default_factory=dict)


def _apply_edge_hysteresis(
    edges_df: pl.DataFrame,
    enter_threshold: float,
    exit_threshold: float,
    max_frame_gap: int = 2,
) -> pl.DataFrame:
    """Apply per-(defender, attacker) temporal hysteresis to prevent threshold flicker."""
    if edges_df.is_empty():
        return edges_df.with_columns(pl.lit(False, dtype=pl.Boolean).alias("is_effective_hyst"))

    df = edges_df.sort(["defender_id", "attacker_id", "period", "frame"])
    d_ids = df["defender_id"].to_numpy()
    a_ids = df["attacker_id"].to_numpy()
    periods = df["period"].fill_null(-1).to_numpy()
    frames = df["frame"].to_numpy()
    scores = df["coverage_score"].to_numpy()
    base_eff = df["is_effective"].to_numpy()

    n = len(df)
    out = np.zeros(n, dtype=bool)
    active = False

    for i in range(n):
        same_pair = (
            i > 0
            and d_ids[i] == d_ids[i - 1]
            and a_ids[i] == a_ids[i - 1]
            and periods[i] == periods[i - 1]
            and (frames[i] - frames[i - 1]) <= max_frame_gap
        )
        if not same_pair:
            active = bool(base_eff[i] and scores[i] >= enter_threshold)
        else:
            if active:
                active = bool(scores[i] >= exit_threshold)
            else:
                active = bool(base_eff[i] and scores[i] >= enter_threshold)
        out[i] = active

    return df.with_columns(pl.Series("is_effective_hyst", out, dtype=pl.Boolean))


def _format_timestamp(ts_s: float | None) -> str | None:
    if ts_s is None or not np.isfinite(ts_s):
        return None
    total_ms = int(round(ts_s * 1000))
    hours = total_ms // 3600000
    rem = total_ms % 3600000
    mins = rem // 60000
    secs = (rem % 60000) / 1000.0
    return f"{hours:02d}:{mins:02d}:{secs:05.2f}"


def _empty_handover_df() -> pl.DataFrame:
    """Return an empty handover/exposure DataFrame with canonical repaired schema."""
    return pl.DataFrame(
        schema={
            "match_id": pl.Int64,
            "period": pl.Int8,
            "defending_team_id": pl.Int64,
            "frame_start": pl.Int32,
            "frame_end": pl.Int32,
            "timestamp": pl.String,
            "timestamp_end": pl.String,
            "timestamp_s": pl.Float64,
            "attacker_id": pl.Int64,
            "outgoing_defender_id": pl.Int64,
            "incoming_defender_id": pl.Int64,
            "handover_type": pl.String,
            "event_category": pl.String,
            "restoration_status": pl.String,
            "censoring_status": pl.String,
            "is_transfer": pl.Boolean,
            "restored": pl.Boolean,
            "exceeds_max_gap_window": pl.Boolean,
            "gap_duration": pl.Float64,
            "gap_duration_capped_s": pl.Float64,
            "elapsed_span_s": pl.Float64,
            "overlap_duration": pl.Float64,
            "prior_team_cover_s": pl.Float64,
            "prior_primary_def_cover_s": pl.Float64,
            "danger_score": pl.Float64,
            "danger_peak": pl.Float64,
            "danger_weighted_exposure": pl.Float64,
            "danger_weighted_exposure_capped": pl.Float64,
            "confidence": pl.Float64,
            "detected_share": pl.Float64,
            "passes_detection_filter": pl.Boolean,
            "nearest_dist_start_m": pl.Float64,
            "nearest_dist_min_m": pl.Float64,
            "best_delta_t_mean_s": pl.Float64,
            "defending_phase": pl.String,
            "attacker_x_mean": pl.Float64,
            "attacker_y_mean": pl.Float64,
            "is_conceded_space": pl.Boolean,
            "is_set_play": pl.Boolean,
            "is_line_shift": pl.Boolean,
            "relevant_event_context": pl.String,
        }
    )


def _detect_handovers_with_diagnostics(
    edges_df: pl.DataFrame,
    attacker_states_df: pl.DataFrame,
    frames_norm_df: pl.DataFrame,
    events_df: pl.DataFrame | None = None,
    match_id: int | None = None,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    config: RelayConfig | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
    """Detect handover/exposure events with repaired taxonomy, contiguous COT, and censoring metadata."""
    cfg = config or RelayConfig()
    fps = float(cfg.data.tracking_fps)
    dt = 1.0 / fps

    min_prior_f = max(1, int(round(cfg.handover.min_prior_coverage_s * fps)))
    min_gap_f = max(1, int(round(cfg.handover.min_gap_duration_s * fps)))
    max_gap_s = float(cfg.handover.max_gap_duration_s)
    max_gap_f = max(min_gap_f, int(round(max_gap_s * fps)))
    min_restored_f = max(1, int(round(cfg.handover.min_restored_coverage_s * fps)))
    max_interrupt_f = max(1, int(round(cfg.handover.max_interruption_gap_s * fps)))
    min_det_share = float(cfg.handover.min_detected_share)

    diagnostics: dict[str, int] = {
        "left_censored_already_uncovered_frames": 0,
        "left_censored_already_uncovered_spells": 0,
        "insufficient_prior_coverage_drops": 0,
        "short_gap_below_min_count": 0,
        "long_gap_restored_count": 0,
        "long_gap_unrestored_count": 0,
        "right_censored_segment_end_count": 0,
        "non_contiguous_overlap_resets": 0,
        "instant_zero_overlap_swaps": 0,
        "filtered_set_play_count": 0,
        "filtered_low_detected_share_count": 0,
    }

    if attacker_states_df.is_empty():
        empty_labeled = match_exploitation_labels(
            _empty_handover_df(),
            events_df,
            fps=fps,
            horizon_s=cfg.exposure.exploitation_horizon_s,
        )
        return empty_labeled, empty_labeled, diagnostics

    # Apply edge hysteresis and build frame -> attacker -> effective defenders map
    hyst_edges = _apply_edge_hysteresis(
        edges_df,
        enter_threshold=cfg.coverage.coverage_score_threshold,
        exit_threshold=cfg.coverage.hysteresis_exit_threshold,
        max_frame_gap=max_interrupt_f,
    )

    eff_edges = hyst_edges.filter(pl.col("is_effective_hyst") == True)
    eff_map: dict[tuple[int, int], list[tuple[int, float, bool]]] = {}
    for row in eff_edges.iter_rows(named=True):
        key = (int(row["frame"]), int(row["attacker_id"]))
        eff_map.setdefault(key, []).append(
            (int(row["defender_id"]), float(row["coverage_score"]), bool(row["both_detected"]))
        )
    for lst in eff_map.values():
        lst.sort(key=lambda item: item[1], reverse=True)

    # Map frame -> timestamp_s, attacking_team_id, defending_team_id
    frame_info: dict[int, tuple[float | None, int | None, int | None]] = {}
    for row in frames_norm_df.select(
        ["frame", "timestamp_s", "attacking_team_id", "defending_team_id"]
    ).iter_rows(named=True):
        frame_info[int(row["frame"])] = (
            row["timestamp_s"],
            row["attacking_team_id"],
            row["defending_team_id"],
        )

    # Precompute spatial danger per attacker-frame row
    danger_arr = compute_spatial_danger_score(
        attacker_x=attacker_states_df["attacker_x"].to_numpy(),
        attacker_y=attacker_states_df["attacker_y"].to_numpy(),
        ball_x=attacker_states_df["ball_x"].to_numpy(),
        ball_y=attacker_states_df["ball_y"].to_numpy(),
        best_delta_t_s=attacker_states_df["best_delta_t_s"].to_numpy(),
        pitch_length=pitch_length,
        pitch_width=pitch_width,
        config=cfg.exposure,
    )
    att_df = attacker_states_df.with_columns(pl.Series("frame_danger", danger_arr)).sort(
        ["attacker_id", "period", "frame"]
    )

    records: list[dict[str, Any]] = []

    # Process each attacker trajectory
    for part in att_df.partition_by("attacker_id", maintain_order=True):
        rows = part.to_dicts()
        if not rows:
            continue
        attacker_id = int(rows[0]["attacker_id"])

        # Segment into continuous defending-possession sequences
        segments: list[list[dict[str, Any]]] = []
        cur_seg: list[dict[str, Any]] = []
        prev_fr: int | None = None
        prev_period: int | None = None
        prev_def_team: int | None = None

        for r in rows:
            fr = int(r["frame"])
            per = r["period"]
            _, _, def_tid = frame_info.get(fr, (None, None, None))
            same_seq = (
                prev_fr is not None
                and per == prev_period
                and def_tid == prev_def_team
                and (fr - prev_fr) <= max_interrupt_f
            )
            if not same_seq:
                if cur_seg:
                    segments.append(cur_seg)
                cur_seg = [r]
            else:
                cur_seg.append(r)
            prev_fr = fr
            prev_period = per
            prev_def_team = def_tid
        if cur_seg:
            segments.append(cur_seg)

        for seg in segments:
            # State machine within a continuous defending sequence
            state = "INIT"  # INIT, COVERED, EXPOSED
            cover_frames = 0
            primary_def: int | None = None
            primary_def_frames = 0
            overlap_contiguous: dict[tuple[int, int], int] = {}
            in_left_censored_uncovered = False

            # Exposure tracking state
            exp_start_idx: int | None = None
            exp_out_def: int | None = None
            exp_prior_team_frames = 0
            exp_prior_pdef_frames = 0
            restore_streak = 0
            restore_cand_def: int | None = None
            restore_start_idx: int | None = None

            def _emit_event(
                idx_start: int,
                idx_end: int,
                out_def: int,
                in_def: int | None,
                ho_type: str,
                restoration_status: str,
                censoring_status: str,
                is_transfer: bool,
                restored: bool,
                gap_s: float,
                overlap_s: float,
                prior_team_f: int,
                prior_pdef_f: int,
            ) -> None:
                sl = seg[idx_start : idx_end + 1]
                f0 = int(sl[0]["frame"])
                f1 = int(sl[-1]["frame"])
                per = sl[0]["period"]
                ts0, _, def_tid = frame_info.get(f0, (None, None, None))
                ts1, _, _ = frame_info.get(f1, (None, None, None))
                elapsed_s = float((f1 - f0 + 1) * dt)

                dangers = [float(x["frame_danger"]) for x in sl]
                danger_mean = float(np.mean(dangers))
                danger_peak = float(np.max(dangers))
                det_share = float(
                    np.mean(
                        [
                            1.0
                            if (x["attacker_detected"] and x["primary_defender_detected"])
                            else 0.0
                            for x in sl
                        ]
                    )
                )
                ax_mean = float(np.mean([float(x["attacker_x"]) for x in sl]))
                bx_mean = float(np.mean([float(x["ball_x"]) for x in sl]))
                phase = sl[0].get("defending_phase")
                is_set_play = phase == "defending_set_play"
                is_conceded = (ax_mean < -10.0) and (ax_mean < bx_mean - 8.0)

                prior_factor = min(1.0, prior_team_f / max(min_prior_f * 2.0, 1.0))
                conf = float(np.clip(0.65 * det_share + 0.35 * prior_factor, 0.0, 1.0))

                gap_capped_s = float(min(gap_s, max_gap_s)) if gap_s > 0.0 else 0.0
                dwe = float(compute_danger_weighted_exposure(np.array([gap_s]), np.array([danger_mean]))[0])
                dwe_capped = float(
                    compute_danger_weighted_exposure(np.array([gap_capped_s]), np.array([danger_mean]))[0]
                )
                passes_det = bool(det_share >= min_det_share) if min_det_share > 0.0 else True

                records.append(
                    {
                        "match_id": match_id,
                        "period": per,
                        "defending_team_id": def_tid,
                        "frame_start": f0,
                        "frame_end": f1,
                        "timestamp": _format_timestamp(ts0),
                        "timestamp_end": _format_timestamp(ts1),
                        "timestamp_s": ts0,
                        "attacker_id": attacker_id,
                        "outgoing_defender_id": out_def,
                        "incoming_defender_id": in_def,
                        "handover_type": ho_type,
                        "event_category": ho_type,
                        "restoration_status": restoration_status,
                        "censoring_status": censoring_status,
                        "is_transfer": is_transfer,
                        "restored": restored,
                        "exceeds_max_gap_window": bool(gap_s > max_gap_s + 1e-9),
                        "gap_duration": float(gap_s),
                        "gap_duration_capped_s": gap_capped_s,
                        "elapsed_span_s": elapsed_s,
                        "overlap_duration": float(overlap_s),
                        "prior_team_cover_s": float(prior_team_f * dt),
                        "prior_primary_def_cover_s": float(prior_pdef_f * dt),
                        "danger_score": danger_mean,
                        "danger_peak": danger_peak,
                        "danger_weighted_exposure": dwe,
                        "danger_weighted_exposure_capped": dwe_capped,
                        "confidence": conf,
                        "detected_share": det_share,
                        "passes_detection_filter": passes_det,
                        "nearest_dist_start_m": float(sl[0]["nearest_defender_dist_m"]),
                        "nearest_dist_min_m": float(min(float(x["nearest_defender_dist_m"]) for x in sl)),
                        "best_delta_t_mean_s": float(np.mean([float(x["best_delta_t_s"]) for x in sl])),
                        "defending_phase": phase,
                        "attacker_x_mean": ax_mean,
                        "attacker_y_mean": float(np.mean([float(x["attacker_y"]) for x in sl])),
                        "is_conceded_space": bool(is_conceded),
                        "is_set_play": bool(is_set_play),
                        "is_line_shift": False,
                        "relevant_event_context": None,
                    }
                )

            for idx, r in enumerate(seg):
                fr = int(r["frame"])
                eff_list = eff_map.get((fr, attacker_id), [])
                eff_defs = {d for d, _, _ in eff_list}

                if state in ("INIT", "COVERED"):
                    if not eff_list:
                        if state == "COVERED" and cover_frames >= min_prior_f and primary_def is not None:
                            # Transition COVERED -> EXPOSED: start Handover Clock
                            state = "EXPOSED"
                            exp_start_idx = idx
                            exp_out_def = primary_def
                            exp_prior_team_frames = cover_frames
                            exp_prior_pdef_frames = primary_def_frames
                            restore_streak = 0
                            restore_cand_def = None
                            restore_start_idx = None
                            in_left_censored_uncovered = False
                        else:
                            if state == "COVERED" and 0 < cover_frames < min_prior_f:
                                diagnostics["insufficient_prior_coverage_drops"] += 1
                            if not in_left_censored_uncovered:
                                diagnostics["left_censored_already_uncovered_spells"] += 1
                                in_left_censored_uncovered = True
                            diagnostics["left_censored_already_uncovered_frames"] += 1
                            state = "INIT"
                            cover_frames = 0
                            primary_def = None
                            primary_def_frames = 0
                            overlap_contiguous.clear()
                    else:
                        in_left_censored_uncovered = False
                        best_def, best_score, _ = eff_list[0]
                        if primary_def is None:
                            primary_def = best_def
                            primary_def_frames = 1
                            cover_frames = 1
                            state = "COVERED"
                        elif primary_def in eff_defs:
                            # Reset disconnected overlap counters before advancing contiguous ones
                            active_others = {od for od, _, _ in eff_list if od != primary_def}
                            for k_pair in list(overlap_contiguous.keys()):
                                if k_pair[0] == primary_def and k_pair[1] not in active_others:
                                    if overlap_contiguous[k_pair] > 0:
                                        diagnostics["non_contiguous_overlap_resets"] += 1
                                    overlap_contiguous[k_pair] = 0
                            for od in active_others:
                                pair = (primary_def, od)
                                overlap_contiguous[pair] = overlap_contiguous.get(pair, 0) + 1

                            old_score = next(s for d, s, _ in eff_list if d == primary_def)
                            if best_def != primary_def and (best_score - old_score) > 0.10:
                                overlap_f = overlap_contiguous.get((primary_def, best_def), 1)
                                if primary_def_frames >= min_prior_f:
                                    _emit_event(
                                        idx_start=max(0, idx - overlap_f + 1),
                                        idx_end=idx,
                                        out_def=primary_def,
                                        in_def=best_def,
                                        ho_type="overlap_handover",
                                        restoration_status="restored_transfer",
                                        censoring_status="observed_complete",
                                        is_transfer=True,
                                        restored=True,
                                        gap_s=0.0,
                                        overlap_s=overlap_f * dt,
                                        prior_team_f=cover_frames,
                                        prior_pdef_f=primary_def_frames,
                                    )
                                primary_def = best_def
                                primary_def_frames = 1
                                overlap_contiguous.clear()
                            else:
                                primary_def_frames += 1
                            cover_frames += 1
                            state = "COVERED"
                        else:
                            # Previous primary_def exited while another defender is effective on frame idx
                            overlap_f = overlap_contiguous.get((primary_def, best_def), 0)
                            if primary_def_frames >= min_prior_f:
                                if overlap_f > 0:
                                    _emit_event(
                                        idx_start=max(0, idx - overlap_f),
                                        idx_end=idx - 1,
                                        out_def=primary_def,
                                        in_def=best_def,
                                        ho_type="overlap_handover",
                                        restoration_status="restored_transfer",
                                        censoring_status="observed_complete",
                                        is_transfer=True,
                                        restored=True,
                                        gap_s=0.0,
                                        overlap_s=overlap_f * dt,
                                        prior_team_f=cover_frames,
                                        prior_pdef_f=primary_def_frames,
                                    )
                                else:
                                    diagnostics["instant_zero_overlap_swaps"] += 1
                                    _emit_event(
                                        idx_start=idx,
                                        idx_end=idx,
                                        out_def=primary_def,
                                        in_def=best_def,
                                        ho_type="instant_handover",
                                        restoration_status="restored_transfer",
                                        censoring_status="observed_complete",
                                        is_transfer=True,
                                        restored=True,
                                        gap_s=0.0,
                                        overlap_s=0.0,
                                        prior_team_f=cover_frames,
                                        prior_pdef_f=primary_def_frames,
                                    )
                            primary_def = best_def
                            primary_def_frames = 1
                            cover_frames += 1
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
                            f_exp0 = int(seg[exp_start_idx]["frame"])
                            f_exp1 = int(seg[restore_start_idx - 1]["frame"])
                            gap_f = f_exp1 - f_exp0 + 1
                            if gap_f < min_gap_f:
                                diagnostics["short_gap_below_min_count"] += 1
                            elif exp_out_def is not None and restore_cand_def is not None:
                                is_xfer = restore_cand_def != exp_out_def
                                ho_type = "gapped_handover" if is_xfer else "self_recovery"
                                rest_status = "restored_transfer" if is_xfer else "restored_self"
                                is_long = gap_f > max_gap_f
                                if is_long:
                                    diagnostics["long_gap_restored_count"] += 1
                                cens_status = "observed_long_complete" if is_long else "observed_complete"
                                _emit_event(
                                    idx_start=exp_start_idx,
                                    idx_end=restore_start_idx - 1,
                                    out_def=exp_out_def,
                                    in_def=restore_cand_def,
                                    ho_type=ho_type,
                                    restoration_status=rest_status,
                                    censoring_status=cens_status,
                                    is_transfer=is_xfer,
                                    restored=True,
                                    gap_s=gap_f * dt,
                                    overlap_s=0.0,
                                    prior_team_f=exp_prior_team_frames,
                                    prior_pdef_f=exp_prior_pdef_frames,
                                )
                            # Transition back to COVERED
                            state = "COVERED"
                            primary_def = restore_cand_def
                            primary_def_frames = restore_streak
                            cover_frames = restore_streak
                            overlap_contiguous.clear()
                            exp_start_idx = None
                            exp_out_def = None
                            restore_streak = 0

            # Handle sequence ending while still EXPOSED (right-censored unrestored exposure)
            if state == "EXPOSED" and exp_start_idx is not None and exp_out_def is not None:
                end_idx = (restore_start_idx - 1) if restore_start_idx is not None else (len(seg) - 1)
                if end_idx >= exp_start_idx:
                    f_exp0 = int(seg[exp_start_idx]["frame"])
                    f_exp1 = int(seg[end_idx]["frame"])
                    gap_f = f_exp1 - f_exp0 + 1
                    if gap_f < min_gap_f:
                        diagnostics["short_gap_below_min_count"] += 1
                    else:
                        diagnostics["right_censored_segment_end_count"] += 1
                        if gap_f > max_gap_f:
                            diagnostics["long_gap_unrestored_count"] += 1
                        _emit_event(
                            idx_start=exp_start_idx,
                            idx_end=end_idx,
                            out_def=exp_out_def,
                            in_def=None,
                            ho_type="unrestored_exposure",
                            restoration_status="unrestored",
                            censoring_status="right_censored_segment_end",
                            is_transfer=False,
                            restored=False,
                            gap_s=gap_f * dt,
                            overlap_s=0.0,
                            prior_team_f=exp_prior_team_frames,
                            prior_pdef_f=exp_prior_pdef_frames,
                        )

    if not records:
        empty_labeled = match_exploitation_labels(
            _empty_handover_df(),
            events_df,
            fps=fps,
            horizon_s=cfg.exposure.exploitation_horizon_s,
        )
        return empty_labeled, empty_labeled, diagnostics

    all_df = pl.DataFrame(records).sort(["frame_start", "attacker_id"])

    # Tag defensive line shifts: >= 4 distinct defender releases in same defending team within +-3 frames
    f_starts = all_df["frame_start"].to_numpy()
    def_teams = all_df["defending_team_id"].fill_null(-1).to_numpy()
    ho_types = all_df["handover_type"].to_numpy()
    line_shift_flags = np.zeros(len(all_df), dtype=bool)
    for i in range(len(all_df)):
        if ho_types[i] in ("overlap_handover", "instant_handover"):
            continue
        near = (
            (np.abs(f_starts - f_starts[i]) <= 3)
            & (def_teams == def_teams[i])
            & (~np.isin(ho_types, ("overlap_handover", "instant_handover")))
        )
        if np.sum(near) >= 4:
            line_shift_flags[i] = True

    all_df = all_df.with_columns(pl.Series("is_line_shift", line_shift_flags, dtype=pl.Boolean))

    # Attach nearby dynamic event context (e.g., on_ball_engagement / off_ball_run overlapping window)
    if events_df is not None and not events_df.is_empty() and {"frame_start", "frame_end", "event_type"}.issubset(events_df.columns):
        has_subtype = "event_subtype" in events_df.columns
        ev_ctx = events_df.filter(
            pl.col("event_type").is_in(["off_ball_run", "on_ball_engagement", "passing_option"])
        ).select(
            [
                "frame_start",
                "frame_end",
                "player_id",
                "event_type",
                pl.col("event_subtype") if has_subtype else pl.lit(None, dtype=pl.String).alias("event_subtype"),
            ]
        )
        ctx_by_player: dict[int, list[tuple[int, int, str]]] = {}
        for er in ev_ctx.iter_rows(named=True):
            if er["player_id"] is None or er["frame_start"] is None:
                continue
            pid = int(er["player_id"])
            fs = int(er["frame_start"])
            fe = int(er["frame_end"]) if er["frame_end"] is not None else fs
            label = f"{er['event_type']}:{er['event_subtype']}" if er.get("event_subtype") else str(er["event_type"])
            ctx_by_player.setdefault(pid, []).append((fs, fe, label))

        contexts: list[str | None] = []
        for row in all_df.iter_rows(named=True):
            aid = int(row["attacker_id"])
            out_d = int(row["outgoing_defender_id"])
            w0, w1 = int(row["frame_start"]), int(row["frame_end"])
            tags: list[str] = []
            for pid in (aid, out_d):
                for fs, fe, lbl in ctx_by_player.get(pid, []):
                    if fs <= w1 + 5 and fe >= w0 - 5:
                        tags.append(lbl)
            contexts.append(", ".join(sorted(set(tags))) if tags else None)
        all_df = all_df.with_columns(pl.Series("relevant_event_context", contexts, dtype=pl.String))

    # Match exploitation labels (leakage-free forward 2.0s completed-pass release check)
    labeled_df = match_exploitation_labels(
        all_df,
        events_df,
        fps=fps,
        horizon_s=cfg.exposure.exploitation_horizon_s,
    )

    # Filter set plays and enforce HandoverConfig.min_detected_share on valid handover table
    handovers_df = labeled_df
    if cfg.handover.exclude_set_plays:
        n_before_sp = handovers_df.height
        handovers_df = handovers_df.filter(pl.col("is_set_play") == False)
        diagnostics["filtered_set_play_count"] = n_before_sp - handovers_df.height

    if min_det_share > 0.0:
        n_before_det = handovers_df.height
        handovers_df = handovers_df.filter(pl.col("passes_detection_filter") == True)
        diagnostics["filtered_low_detected_share_count"] = n_before_det - handovers_df.height

    return handovers_df, labeled_df, diagnostics


def detect_handovers_from_coverage(
    edges_df: pl.DataFrame,
    attacker_states_df: pl.DataFrame,
    frames_norm_df: pl.DataFrame,
    events_df: pl.DataFrame | None = None,
    match_id: int | None = None,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    config: RelayConfig | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Detect handover events and exposure windows from frame-level coverage."""
    handovers_df, labeled_df, _ = _detect_handovers_with_diagnostics(
        edges_df=edges_df,
        attacker_states_df=attacker_states_df,
        frames_norm_df=frames_norm_df,
        events_df=events_df,
        match_id=match_id,
        pitch_length=pitch_length,
        pitch_width=pitch_width,
        config=config,
    )
    return handovers_df, labeled_df


class HandoverDetector:
    """High-level public API for RELAY defensive coverage and handover detection.

    Example:
        ```python
        from relay import HandoverDetector

        detector = HandoverDetector()
        results = detector.detect(
            tracking=(frames_df, players_df),
            events=events_df,
            phases=phases_df,
            metadata=metadata,
        )
        ```
    """

    def __init__(self, config: RelayConfig | None = None) -> None:
        self.config = config or RelayConfig()

    def detect(
        self,
        tracking: int | Path | str | tuple[pl.DataFrame, pl.DataFrame],
        events: pl.DataFrame | None = None,
        phases: pl.DataFrame | None = None,
        metadata: MatchMetadata | None = None,
        match_id: int | None = None,
    ) -> HandoverDetectionResult:
        """Run full defensive coverage modeling and handover clock detection.

        Args:
            tracking: Either a `match_id` (`int`), a path to a SkillCorner tracking
                `.jsonl` file, or a `(frames_df, players_df)` tuple (raw or normalized).
            events: Optional dynamic events DataFrame. Loaded automatically if `tracking`
                is an integer `match_id` and `events` is None.
            phases: Optional phases-of-play DataFrame. Loaded automatically if `tracking`
                is an integer `match_id` and `phases` is None.
            metadata: Optional `MatchMetadata`. Required if `tracking` is raw `(frames, players)`.
            match_id: Optional explicit match ID tag for output tables.

        Returns:
            `HandoverDetectionResult` with `handovers`, `exposure_windows`,
            `coverage_edges`, `attacker_states`, `frames_norm`, `players_norm`, and `summary`.
        """
        cfg = self.config

        if isinstance(tracking, int):
            mid = tracking
            meta = metadata or load_match_metadata(mid, cfg.data)
            frames_raw, players_raw = load_tracking_tables(mid, cfg.data)
            events_df = events if events is not None else load_dynamic_events(mid, cfg.data)
            phases_df = phases if phases is not None else load_phases_of_play(mid, cfg.data)
            frames_norm, players_norm = preprocess_match(
                frames_raw,
                players_raw,
                meta,
                phases_df=phases_df,
                fps=cfg.data.tracking_fps,
                config=cfg.preprocessing,
            )
        elif isinstance(tracking, (str, Path)):
            if metadata is None:
                raise ValueError("`metadata` is required when `tracking` is a JSONL path.")
            mid = match_id if match_id is not None else metadata.match_id
            meta = metadata
            from relay.tracking import convert_tracking_jsonl_to_parquet

            tmp_dir = Path(cfg.data.cache_dir) / "tmp"
            f_pq, p_pq = convert_tracking_jsonl_to_parquet(
                tracking, tmp_dir / f"{mid}_f.parquet", tmp_dir / f"{mid}_p.parquet"
            )
            frames_raw = pl.read_parquet(f_pq)
            players_raw = pl.read_parquet(p_pq)
            events_df = events
            phases_df = phases
            frames_norm, players_norm = preprocess_match(
                frames_raw,
                players_raw,
                meta,
                phases_df=phases_df,
                fps=cfg.data.tracking_fps,
                config=cfg.preprocessing,
            )
        elif isinstance(tracking, tuple) and len(tracking) == 2:
            frames_in, players_in = tracking
            mid = match_id if match_id is not None else (metadata.match_id if metadata else None)
            events_df = events
            phases_df = phases
            already_norm = (
                "x_norm" in players_in.columns
                and "ball_x_norm" in frames_in.columns
                and "team_role" in players_in.columns
            )
            if already_norm:
                frames_norm, players_norm = frames_in, players_in
                meta = metadata
            else:
                if metadata is None:
                    raise ValueError(
                        "`metadata` is required when passing un-normalized `(frames_df, players_df)`."
                    )
                meta = metadata
                frames_norm, players_norm = preprocess_match(
                    frames_in,
                    players_in,
                    meta,
                    phases_df=phases_df,
                    fps=cfg.data.tracking_fps,
                    config=cfg.preprocessing,
                )
        else:
            raise TypeError(
                "`tracking` must be a match_id (int), JSONL path, or `(frames_df, players_df)` tuple."
            )

        pitch_l = meta.pitch_length if meta is not None else cfg.preprocessing.default_pitch_length_m
        pitch_w = meta.pitch_width if meta is not None else cfg.preprocessing.default_pitch_width_m

        edges_df, att_states_df = compute_match_coverage_edges(
            frames_norm,
            players_norm,
            config=cfg.coverage,
            exclude_goalkeepers=True,
            in_play_only=cfg.handover.require_in_play_phase,
        )

        handovers_df, windows_df, cens_diag = _detect_handovers_with_diagnostics(
            edges_df=edges_df,
            attacker_states_df=att_states_df,
            frames_norm_df=frames_norm,
            events_df=events_df,
            match_id=mid,
            pitch_length=pitch_l,
            pitch_width=pitch_w,
            config=cfg,
        )

        # Compute separated per-category KPIs without conflating transfers vs non-transfers
        gapped = handovers_df.filter(pl.col("handover_type") == "gapped_handover")
        overlaps = handovers_df.filter(pl.col("handover_type") == "overlap_handover")
        instants = handovers_df.filter(pl.col("handover_type") == "instant_handover")
        unrestored = handovers_df.filter(pl.col("handover_type") == "unrestored_exposure")
        self_rec = handovers_df.filter(pl.col("handover_type") == "self_recovery")
        exposed_all = handovers_df.filter(pl.col("gap_duration") > 0)
        transfers_all = handovers_df.filter(pl.col("is_transfer") == True)

        summary = {
            "match_id": mid,
            "total_events": handovers_df.height,
            "transfer_handovers": transfers_all.height,
            "gapped_handovers": gapped.height,
            "overlap_handovers": overlaps.height,
            "instant_handovers": instants.height,
            "self_recoveries": self_rec.height,
            "unrestored_exposures": unrestored.height,
            "hgt_mean_s": float(gapped["gap_duration"].mean()) if gapped.height > 0 else 0.0,
            "hgt_median_s": float(gapped["gap_duration"].median()) if gapped.height > 0 else 0.0,
            "hgt_p90_s": float(gapped["gap_duration"].quantile(0.90)) if gapped.height > 0 else 0.0,
            "self_recovery_gap_median_s": float(self_rec["gap_duration"].median()) if self_rec.height > 0 else 0.0,
            "unrestored_gap_median_s": float(unrestored["gap_duration"].median()) if unrestored.height > 0 else 0.0,
            "cot_mean_s": float(overlaps["overlap_duration"].mean()) if overlaps.height > 0 else 0.0,
            "cot_median_s": float(overlaps["overlap_duration"].median()) if overlaps.height > 0 else 0.0,
            "dwe_total": float(exposed_all["danger_weighted_exposure"].sum()) if exposed_all.height > 0 else 0.0,
            "dwe_capped_total": float(exposed_all["danger_weighted_exposure_capped"].sum()) if exposed_all.height > 0 else 0.0,
            "dwe_gapped_transfer_total": float(gapped["danger_weighted_exposure"].sum()) if gapped.height > 0 else 0.0,
            "dwe_self_recovery_total": float(self_rec["danger_weighted_exposure"].sum()) if self_rec.height > 0 else 0.0,
            "dwe_unrestored_total": float(unrestored["danger_weighted_exposure"].sum()) if unrestored.height > 0 else 0.0,
            "exploitation_rate_gapped": compute_exploitation_rate(gapped),
            "exploitation_rate_overlap": compute_exploitation_rate(overlaps),
            "exploitation_rate_instant": compute_exploitation_rate(instants),
            "exploitation_rate_self_recovery": compute_exploitation_rate(self_rec),
            "exploitation_rate_unrestored": compute_exploitation_rate(unrestored),
            "exploitation_rate_exposed": compute_exploitation_rate(exposed_all),
            "censoring_diagnostics": cens_diag,
        }

        return HandoverDetectionResult(
            match_id=mid,
            handovers=handovers_df,
            exposure_windows=windows_df,
            coverage_edges=edges_df,
            attacker_states=att_states_df,
            frames_norm=frames_norm,
            players_norm=players_norm,
            summary=summary,
        )
