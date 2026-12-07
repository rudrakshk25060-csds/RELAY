"""Unit and integration tests for Phase 3 (coverage) & Phase 4 (handovers & exposure)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from relay import HandoverDetector, RelayConfig
from relay.coverage import (
    compute_kinematic_tti,
    compute_simple_tti,
    evaluate_frame_coverage,
)
from relay.exposure import (
    compute_danger_weighted_exposure,
    compute_spatial_danger_score,
    match_exploitation_labels,
)
from relay.tracking import parse_match_metadata


def _make_synthetic_metadata() -> dict:
    return {
        "id": 999002,
        "status": "closed",
        "home_team": {"id": 10, "name": "Home FC", "short_name": "HFC"},
        "away_team": {"id": 20, "name": "Away FC", "short_name": "AFC"},
        "pitch_length": 105.0,
        "pitch_width": 68.0,
        "home_team_side": ["left_to_right", "right_to_left"],
        "match_periods": [{"period": 1, "start_frame": 10, "end_frame": 200}],
        "players": [
            {"id": 101, "team_id": 10, "short_name": "Att1", "number": 9, "player_role": {"acronym": "CF"}},
            {"id": 102, "team_id": 10, "short_name": "Passer", "number": 8, "player_role": {"acronym": "CM"}},
            {"id": 201, "team_id": 20, "short_name": "DefOut", "number": 4, "player_role": {"acronym": "LCB"}},
            {"id": 202, "team_id": 20, "short_name": "DefIn", "number": 5, "player_role": {"acronym": "RCB"}},
            {"id": 299, "team_id": 20, "short_name": "GK", "number": 1, "player_role": {"acronym": "GK"}},
        ],
    }


def test_kinematic_tti_accounts_for_direction_and_simple_baseline() -> None:
    pos_d = np.array([[0.0, 0.0], [0.0, 0.0]])
    # Defender 0 sprints toward target (+x), Defender 1 sprints away (-x)
    vel_d = np.array([[6.0, 0.0], [-6.0, 0.0]])
    targets = np.array([[8.0, 0.0]])

    tti_kin = compute_kinematic_tti(pos_d, vel_d, targets, reaction_time_s=0.25, max_speed_mps=8.0, accel_mps2=5.5)
    tti_smp = compute_simple_tti(np.array([[8.0], [8.0]]), reaction_time_s=0.25, estimated_speed_mps=8.0)

    assert tti_kin[0, 0] < tti_kin[1, 0]  # moving toward target is faster than braking & reversing
    assert tti_smp[0, 0] == pytest.approx(1.25)


def test_frame_coverage_goal_side_and_extrapolation_penalty() -> None:
    snap_det = evaluate_frame_coverage(
        def_pos=np.array([[22.0, 0.0]]),
        def_vel=np.array([[0.0, 0.0]]),
        def_ids=np.array([201]),
        def_detected=np.array([True]),
        att_pos=np.array([[20.0, 0.0]]),
        att_vel=np.array([[0.0, 0.0]]),
        att_ids=np.array([101]),
        att_detected=np.array([True]),
        ball_pos=np.array([0.0, 0.0]),
        frame=10,
        period=1,
    )
    snap_ext = evaluate_frame_coverage(
        def_pos=np.array([[22.0, 0.0]]),
        def_vel=np.array([[0.0, 0.0]]),
        def_ids=np.array([201]),
        def_detected=np.array([False]),
        att_pos=np.array([[20.0, 0.0]]),
        att_vel=np.array([[0.0, 0.0]]),
        att_ids=np.array([101]),
        att_detected=np.array([True]),
        ball_pos=np.array([0.0, 0.0]),
        frame=10,
        period=1,
    )
    assert bool(snap_det.is_goal_side[0, 0]) is True
    assert bool(snap_det.effective_mask[0, 0]) is True
    assert snap_ext.tti_defender_s[0, 0] > snap_det.tti_defender_s[0, 0]


def _build_handover_sequence_frames(
    def_out_x_fn,
    def_in_x_fn,
    n_frames: int = 40,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Create normalized frames/players/phases over frames 10..10+n_frames-1."""
    frames_rows = []
    players_rows = []
    for k in range(n_frames):
        fr = 10 + k
        frames_rows.append(
            {
                "frame": fr,
                "timestamp": f"00:00:{k*0.1:04.1f}",
                "timestamp_s": k * 0.1,
                "period": 1,
                "ball_x": 0.0,
                "ball_y": 0.0,
                "ball_z": 0.0,
                "ball_is_detected": True,
                "possession_player_id": 102,
                "possession_group": "home team",
                "n_players": 5,
            }
        )
        # Attacker 101 at (20, 0), Passer 102 at (0, 0), GK 299 at (50, 0)
        players_rows.extend(
            [
                {"frame": fr, "period": 1, "player_id": 101, "x": 20.0, "y": 0.0, "is_detected": True},
                {"frame": fr, "period": 1, "player_id": 102, "x": 0.0, "y": 0.0, "is_detected": True},
                {"frame": fr, "period": 1, "player_id": 201, "x": float(def_out_x_fn(k)), "y": 0.0, "is_detected": True},
                {"frame": fr, "period": 1, "player_id": 202, "x": float(def_in_x_fn(k)), "y": 0.0, "is_detected": True},
                {"frame": fr, "period": 1, "player_id": 299, "x": 50.0, "y": 0.0, "is_detected": True},
            ]
        )

    phases_df = pl.DataFrame(
        {
            "index": [0],
            "frame_start": [10],
            "frame_end": [10 + n_frames - 1],
            "team_in_possession_id": [10],
            "team_in_possession_phase_type": ["create"],
            "team_out_of_possession_phase_type": ["medium_block"],
        }
    )
    return pl.DataFrame(frames_rows), pl.DataFrame(players_rows), phases_df


def test_gapped_handover_detection_and_pass_exploitation() -> None:
    meta = parse_match_metadata(_make_synthetic_metadata())

    # Frames k=0..9 (1.0s): DefOut 201 covers Att1 at x=21 (1m away), DefIn 202 far at x=40.
    # Frames k=10..17 (0.8s gap): DefOut drops far to x=40, DefIn still far at x=40 -> UNCOVERED GAP!
    # Frames k=18..35 (1.8s): DefIn steps to x=21 to restore coverage -> GAPPED HANDOVER!
    def def_out_x(k: int) -> float:
        return 21.0 if k < 10 else 40.0

    def def_in_x(k: int) -> float:
        return 40.0 if k < 18 else 21.0

    frames_df, players_df, phases_df = _build_handover_sequence_frames(def_out_x, def_in_x, n_frames=36)

    # Pass event released at frame 25 (during/within 2.0s of exposure start frame 20) targeting 101
    events_df = pl.DataFrame(
        {
            "event_id": ["8_early", "8_target"],
            "event_type": ["player_possession", "player_possession"],
            "frame_start": [12, 22],
            "frame_end": [14, 25],  # 8_early is BEFORE exposure frame 20; 8_target is 0.5s after!
            "player_id": [102, 102],
            "player_targeted_id": [101, 101],
            "end_type": ["pass", "pass"],
            "pass_outcome": ["successful", "successful"],
            "player_targeted_xthreat": [0.01, 0.12],
        }
    )

    detector = HandoverDetector()
    res = detector.detect(
        tracking=(frames_df, players_df),
        events=events_df,
        phases=phases_df,
        metadata=meta,
    )

    gapped = res.handovers.filter(pl.col("handover_type") == "gapped_handover")
    assert gapped.height == 1
    row = gapped.row(0, named=True)
    assert row["outgoing_defender_id"] == 201
    assert row["incoming_defender_id"] == 202
    assert row["is_transfer"] is True
    assert row["restored"] is True
    assert 0.5 <= row["gap_duration"] <= 1.1
    assert row["overlap_duration"] == pytest.approx(0.0)
    assert row["danger_weighted_exposure"] > 0.0
    assert row["pass_received_within_horizon"] is True
    assert row["exploiting_event_id"] == "8_target"


def test_overlap_handover_measures_cot_and_zero_gap() -> None:
    meta = parse_match_metadata(_make_synthetic_metadata())

    # k=0..9: DefOut at 21.0 covers Att1, DefIn jogs inward from 26.0 -> 20.5
    # k=10..15 (0.6s overlap): BOTH DefOut at 21.5 and DefIn at 20.5 cover Att1!
    # k=16..31: DefOut jogs out to 32.0, DefIn stays at 20.5 -> OVERLAP HANDOVER!
    def def_out_x(k: int) -> float:
        if k < 10:
            return 21.0
        if k <= 15:
            return 21.5
        return min(32.0, 21.5 + 0.7 * (k - 15))

    def def_in_x(k: int) -> float:
        if k < 10:
            return max(20.5, 26.0 - 0.55 * k)
        return 20.5

    frames_df, players_df, phases_df = _build_handover_sequence_frames(def_out_x, def_in_x, n_frames=32)

    detector = HandoverDetector()
    res = detector.detect(
        tracking=(frames_df, players_df),
        events=pl.DataFrame(),
        phases=phases_df,
        metadata=meta,
    )

    overlaps = res.handovers.filter(pl.col("handover_type") == "overlap_handover")
    assert overlaps.height >= 1
    row = overlaps.row(0, named=True)
    assert row["outgoing_defender_id"] == 201
    assert row["incoming_defender_id"] == 202
    assert row["gap_duration"] == pytest.approx(0.0)
    assert row["overlap_duration"] > 0.0
    assert res.handovers.filter(pl.col("handover_type") == "gapped_handover").height == 0


def test_already_uncovered_attacker_does_not_trigger_handover() -> None:
    meta = parse_match_metadata(_make_synthetic_metadata())
    # Both defenders stay 20m away for entire sequence -> attacker was never covered
    frames_df, players_df, phases_df = _build_handover_sequence_frames(
        lambda k: 42.0, lambda k: 43.0, n_frames=30
    )
    res = HandoverDetector().detect(
        tracking=(frames_df, players_df),
        events=pl.DataFrame(),
        phases=phases_df,
        metadata=meta,
    )
    assert res.handovers.height == 0


def test_danger_score_and_dwe_monotonicity() -> None:
    d_deep = compute_spatial_danger_score(
        attacker_x=np.array([-25.0, 38.0]),
        attacker_y=np.array([25.0, 2.0]),
        ball_x=np.array([0.0, 20.0]),
        ball_y=np.array([0.0, 0.0]),
        best_delta_t_s=np.array([0.5, -0.8]),
    )
    assert d_deep[1] > d_deep[0]
    dwe = compute_danger_weighted_exposure(np.array([0.5, 1.0]), d_deep)
    assert dwe[1] > dwe[0]
    # No leakage from passes before window
    win = pl.DataFrame({"attacker_id": [101], "frame_start": [50]})
    ev = pl.DataFrame(
        {
            "event_id": ["past"],
            "event_type": ["player_possession"],
            "frame_end": [49],
            "player_targeted_id": [101],
            "end_type": ["pass"],
            "pass_outcome": ["successful"],
        }
    )
    labeled = match_exploitation_labels(win, ev, fps=10.0, horizon_s=2.0)
    assert labeled["pass_received_within_horizon"][0] is False


def test_zero_overlap_same_frame_swap_emits_instant_handover() -> None:
    """Same-frame defender swap with 0 simultaneous frames must emit instant_handover, not overlap_handover."""
    meta = parse_match_metadata(_make_synthetic_metadata())
    # k=0..9: DefOut at 21.0 covers, DefIn far at 40.0.
    # k=10..20: DefOut jumps to 40.0, DefIn instantaneously at 20.5 on exact frame k=10.
    frames_df, players_df, phases_df = _build_handover_sequence_frames(
        lambda k: 21.0 if k < 10 else 40.0,
        lambda k: 40.0 if k < 10 else 20.5,
        n_frames=22,
    )
    res = HandoverDetector().detect(
        tracking=(frames_df, players_df), events=pl.DataFrame(), phases=phases_df, metadata=meta
    )
    assert res.handovers.filter(pl.col("handover_type") == "overlap_handover").height == 0
    inst = res.handovers.filter(pl.col("handover_type") == "instant_handover")
    assert inst.height >= 1
    row = inst.row(0, named=True)
    assert row["overlap_duration"] == pytest.approx(0.0)
    assert row["gap_duration"] == pytest.approx(0.0)
    assert row["is_transfer"] is True
    assert row["censoring_status"] == "observed_complete"
    assert res.summary["instant_handovers"] == inst.height


def test_overlap_interruption_and_reentry_resets_cot_to_contiguous_span() -> None:
    """Disconnected overlap spells must reset rather than summing into one COT."""
    meta = parse_match_metadata(_make_synthetic_metadata())
    # Keep stationary velocity jitter away using clean step placements and direct edge input
    from relay.handovers import _detect_handovers_with_diagnostics

    frames_rows, att_rows, edge_rows = [], [], []
    for fr in range(10, 35):
        frames_rows.append(
            {"frame": fr, "period": 1, "timestamp_s": (fr - 10) * 0.1, "attacking_team_id": 10, "defending_team_id": 20}
        )
        # Def 201 covers frames 10..21; Def 202 co-covers 12..14 (3f), leaves 15..17, re-enters 18..24 (4f overlap 18..21)
        d201_on = fr <= 21
        d202_on = (12 <= fr <= 14) or (fr >= 18)
        att_rows.append(
            {
                "frame": fr,
                "period": 1,
                "attacker_id": 101,
                "attacker_x": 20.0,
                "attacker_y": 0.0,
                "ball_x": 0.0,
                "ball_y": 0.0,
                "best_delta_t_s": 0.4,
                "nearest_defender_dist_m": 1.0,
                "attacker_detected": True,
                "primary_defender_detected": True,
                "defending_phase": "medium_block",
            }
        )
        if d201_on:
            edge_rows.append({"frame": fr, "period": 1, "defender_id": 201, "attacker_id": 101, "coverage_score": 0.85, "is_effective": True, "both_detected": True})
        if d202_on:
            edge_rows.append({"frame": fr, "period": 1, "defender_id": 202, "attacker_id": 101, "coverage_score": 0.82, "is_effective": True, "both_detected": True})

    ho, _, diag = _detect_handovers_with_diagnostics(
        edges_df=pl.DataFrame(edge_rows),
        attacker_states_df=pl.DataFrame(att_rows),
        frames_norm_df=pl.DataFrame(frames_rows),
        match_id=meta.match_id,
    )
    ov = ho.filter(pl.col("handover_type") == "overlap_handover")
    assert ov.height == 1
    row = ov.row(0, named=True)
    # Contiguous overlap before 201 drops at fr=22 is strictly frames 18..21 = 4 frames = 0.4s (NOT 7 frames = 0.7s)
    assert row["overlap_duration"] == pytest.approx(0.4)
    assert (row["frame_end"] - row["frame_start"] + 1) * 0.1 == pytest.approx(0.4)
    assert diag["non_contiguous_overlap_resets"] >= 1


def test_self_recovery_unrestored_long_short_and_missing_frame_censoring() -> None:
    """Verify exact taxonomy separation, censoring statuses, long-spell retention, short drops, and span clock."""
    from relay.handovers import _detect_handovers_with_diagnostics

    cfg = RelayConfig()
    cfg.handover.max_gap_duration_s = 1.0  # 10 frames cap to test long gap retention
    cfg.handover.min_gap_duration_s = 0.2  # 2 frames min

    def _run_pattern(uncovered_frames: set[int], restored_after: bool, skip_frame: int | None = None, restore_def: int = 201):
        frames_rows, att_rows, edge_rows = [], [], []
        for fr in range(10, 45):
            if skip_frame is not None and fr == skip_frame:
                continue
            frames_rows.append(
                {"frame": fr, "period": 1, "timestamp_s": (fr - 10) * 0.1, "attacking_team_id": 10, "defending_team_id": 20}
            )
            is_unc = fr in uncovered_frames
            att_rows.append(
                {
                    "frame": fr,
                    "period": 1,
                    "attacker_id": 101,
                    "attacker_x": 20.0,
                    "attacker_y": 0.0,
                    "ball_x": 0.0,
                    "ball_y": 0.0,
                    "best_delta_t_s": -0.5 if is_unc else 0.4,
                    "nearest_defender_dist_m": 8.0 if is_unc else 1.0,
                    "attacker_detected": True,
                    "primary_defender_detected": True,
                    "defending_phase": "medium_block",
                }
            )
            if not is_unc:
                did = 201 if fr < 15 else (restore_def if restored_after else 999)
                if did != 999:
                    edge_rows.append({"frame": fr, "period": 1, "defender_id": did, "attacker_id": 101, "coverage_score": 0.85, "is_effective": True, "both_detected": True})
        return _detect_handovers_with_diagnostics(
            edges_df=pl.DataFrame(edge_rows) if edge_rows else pl.DataFrame(schema={"frame": pl.Int64, "period": pl.Int64, "defender_id": pl.Int64, "attacker_id": pl.Int64, "coverage_score": pl.Float64, "is_effective": pl.Boolean, "both_detected": pl.Boolean}),
            attacker_states_df=pl.DataFrame(att_rows),
            frames_norm_df=pl.DataFrame(frames_rows),
            match_id=1,
            config=cfg,
        )

    # 1. Self-recovery (frames 15..19 uncovered = 0.5s, 201 recovers)
    ho_sr, _, _ = _run_pattern(set(range(15, 20)), restored_after=True, restore_def=201)
    assert ho_sr.height == 1
    r_sr = ho_sr.row(0, named=True)
    assert r_sr["handover_type"] == "self_recovery"
    assert r_sr["is_transfer"] is False
    assert r_sr["restored"] is True
    assert r_sr["restoration_status"] == "restored_self"
    assert r_sr["censoring_status"] == "observed_complete"
    assert r_sr["gap_duration"] == pytest.approx(0.5)

    # 2. Long uncovered restored spell (> max_gap_duration_s=1.0s): 15..29 = 1.5s -> NOT discarded!
    ho_long, _, diag_long = _run_pattern(set(range(15, 30)), restored_after=True, restore_def=202)
    assert ho_long.height == 1
    r_lg = ho_long.row(0, named=True)
    assert r_lg["handover_type"] == "gapped_handover"
    assert r_lg["restoration_status"] == "restored_transfer"
    assert r_lg["censoring_status"] == "observed_long_complete"
    assert r_lg["exceeds_max_gap_window"] is True
    assert r_lg["gap_duration"] == pytest.approx(1.5)
    assert r_lg["gap_duration_capped_s"] == pytest.approx(1.0)
    assert diag_long["long_gap_restored_count"] == 1

    # 3. Right-censored unrestored long exposure at segment end (15..44 = 3.0s > 1.0s)
    ho_unr, _, diag_unr = _run_pattern(set(range(15, 45)), restored_after=False)
    assert ho_unr.height == 1
    r_unr = ho_unr.row(0, named=True)
    assert r_unr["handover_type"] == "unrestored_exposure"
    assert r_unr["restored"] is False
    assert r_unr["incoming_defender_id"] is None
    assert r_unr["restoration_status"] == "unrestored"
    assert r_unr["censoring_status"] == "right_censored_segment_end"
    assert r_unr["exceeds_max_gap_window"] is True
    assert r_unr["gap_duration"] == pytest.approx(3.0)
    assert diag_unr["right_censored_segment_end_count"] == 1

    # 4. Short 1-frame gap (<0.2s) rejected and counted
    ho_sh, _, diag_sh = _run_pattern({15}, restored_after=True, restore_def=202)
    assert ho_sh.height == 0
    assert diag_sh["short_gap_below_min_count"] == 1

    # 5. Missing 1-frame tracking interruption inside uncovered gap preserves true clock span (15..19 = 0.5s even with fr 17 missing)
    ho_miss, _, _ = _run_pattern(set(range(15, 20)), restored_after=True, skip_frame=17, restore_def=202)
    assert ho_miss.height == 1
    assert ho_miss["gap_duration"][0] == pytest.approx(0.5)
    assert ho_miss["elapsed_span_s"][0] == pytest.approx(0.5)


def test_detection_share_enforcement_left_censoring_and_summary_category_separation() -> None:
    """Verify HandoverConfig.min_detected_share filters low-visibility events and summary separates categories."""
    meta = parse_match_metadata(_make_synthetic_metadata())
    frames_df, players_df, phases_df = _build_handover_sequence_frames(
        lambda k: 21.0 if k < 10 else 40.0,
        lambda k: 40.0 if k < 18 else 21.0,
        n_frames=36,
    )
    # Mark attacker as extrapolated (is_detected=False) across gap -> detected_share = 0.0
    players_low_det = players_df.with_columns(
        pl.when(pl.col("player_id") == 101).then(False).otherwise(pl.col("is_detected")).alias("is_detected")
    )

    cfg_enforced = RelayConfig()
    cfg_enforced.handover.min_detected_share = 0.50
    res_filt = HandoverDetector(cfg_enforced).detect(
        tracking=(frames_df, players_low_det), events=pl.DataFrame(), phases=phases_df, metadata=meta
    )
    assert res_filt.handovers.height == 0
    assert res_filt.exposure_windows.height == 1
    assert res_filt.exposure_windows["passes_detection_filter"][0] is False
    assert res_filt.summary["censoring_diagnostics"]["filtered_low_detected_share_count"] == 1

    cfg_off = RelayConfig()
    cfg_off.handover.min_detected_share = 0.0
    res_unfilt = HandoverDetector(cfg_off).detect(
        tracking=(frames_df, players_low_det), events=pl.DataFrame(), phases=phases_df, metadata=meta
    )
    assert res_unfilt.handovers.height == 1
    assert res_unfilt.summary["gapped_handovers"] == 1
    assert res_unfilt.summary["dwe_total"] == pytest.approx(
        res_unfilt.summary["dwe_gapped_transfer_total"]
        + res_unfilt.summary["dwe_self_recovery_total"]
        + res_unfilt.summary["dwe_unrestored_total"]
    )
    assert res_unfilt.summary["exploitation_rate_gapped"] == 0.0

    # Left-censored already-uncovered check
    frames_unc, players_unc, phases_unc = _build_handover_sequence_frames(lambda k: 42.0, lambda k: 43.0, n_frames=25)
    res_lc = HandoverDetector().detect(
        tracking=(frames_unc, players_unc), events=pl.DataFrame(), phases=phases_unc, metadata=meta
    )
    assert res_lc.handovers.height == 0
    assert res_lc.summary["censoring_diagnostics"]["left_censored_already_uncovered_spells"] >= 1
