"""Unit and integration tests for Phase 2: data ingestion, preprocessing, and quality audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from relay.config import PreprocessingConfig, RelayConfig
from relay.events import extract_pass_events, load_dynamic_events, load_phases_of_play
from relay.preprocessing import (
    attach_phases_to_frames,
    audit_match_quality,
    compute_ball_kinematics,
    compute_player_kinematics,
    normalize_tracking_direction,
    preprocess_match,
)
from relay.tracking import (
    convert_tracking_jsonl_to_parquet,
    load_tracking_tables,
    parse_match_metadata,
    parse_timestamp_seconds,
)


def _synthetic_match_metadata() -> dict:
    return {
        "id": 999001,
        "date_time": "2025-01-01T00:00:00Z",
        "status": "closed",
        "home_team": {"id": 10, "name": "Home FC", "short_name": "HFC"},
        "away_team": {"id": 20, "name": "Away FC", "short_name": "AFC"},
        "home_team_score": 1,
        "away_team_score": 0,
        "pitch_length": 105.0,
        "pitch_width": 68.0,
        "home_team_side": ["right_to_left", "left_to_right"],
        "match_periods": [
            {"period": 1, "start_frame": 10, "end_frame": 100},
            {"period": 2, "start_frame": 110, "end_frame": 200},
        ],
        "players": [
            {
                "id": 101,
                "team_id": 10,
                "first_name": "Home",
                "last_name": "Attacker",
                "short_name": "H. Attacker",
                "number": 9,
                "player_role": {"id": 15, "name": "Center Forward", "acronym": "CF", "position_group": "Center Forward"},
                "playing_time": {"total": {"start_frame": 10, "end_frame": 200, "minutes_played": 90.0}},
            },
            {
                "id": 201,
                "team_id": 20,
                "first_name": "Away",
                "last_name": "Defender",
                "short_name": "A. Defender",
                "number": 4,
                "player_role": {"id": 3, "name": "Left Center Back", "acronym": "LCB", "position_group": "Central Defender"},
                "playing_time": {"total": {"start_frame": 10, "end_frame": 200, "minutes_played": 90.0}},
            },
            {
                "id": 202,
                "team_id": 20,
                "first_name": "Away",
                "last_name": "Keeper",
                "short_name": "A. Keeper",
                "number": 1,
                "player_role": {"id": 0, "name": "Goalkeeper", "acronym": "GK", "position_group": "Other"},
                "playing_time": {"total": {"start_frame": 10, "end_frame": 200, "minutes_played": 90.0}},
            },
        ],
    }


def test_parse_timestamp_seconds() -> None:
    assert parse_timestamp_seconds("00:00:00.00") == pytest.approx(0.0)
    assert parse_timestamp_seconds("00:49:47.48") == pytest.approx(49 * 60 + 47.48)
    assert parse_timestamp_seconds("01:02.5") == pytest.approx(62.5)
    assert parse_timestamp_seconds(None) is None
    assert parse_timestamp_seconds("") is None


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg = RelayConfig()
    cfg.coverage.reaction_time_s = 0.30
    yaml_path = tmp_path / "cfg.yaml"
    cfg.to_yaml(yaml_path)
    loaded = RelayConfig.from_yaml(yaml_path)
    assert loaded.coverage.reaction_time_s == pytest.approx(0.30)
    assert loaded.data.tracking_fps == pytest.approx(10.0)


def test_streaming_jsonl_to_parquet_and_missing_fields(tmp_path: Path) -> None:
    jsonl = tmp_path / "999001_tracking_extrapolated.jsonl"
    records = [
        {"frame": 0, "timestamp": None, "period": None, "ball_data": None, "possession": None, "player_data": []},
        {
            "frame": 10,
            "timestamp": "00:00:00.00",
            "period": 1,
            "ball_data": {"x": 0.0, "y": 1.0, "z": 0.2, "is_detected": True},
            "possession": {"player_id": 101, "group": "home team"},
            "player_data": [
                {"player_id": 101, "x": 5.0, "y": 2.0, "is_detected": True},
                {"player_id": 201, "x": -10.0, "y": -3.0, "is_detected": False},
            ],
        },
        # Duplicate frame to test downstream deduplication
        {
            "frame": 10,
            "timestamp": "00:00:00.00",
            "period": 1,
            "ball_data": {"x": 0.0, "y": 1.0, "z": 0.2, "is_detected": True},
            "possession": {"player_id": 101, "group": "home team"},
            "player_data": [
                {"player_id": 101, "x": 5.0, "y": 2.0, "is_detected": True},
            ],
        },
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    f_pq = tmp_path / "frames.parquet"
    p_pq = tmp_path / "players.parquet"
    convert_tracking_jsonl_to_parquet(jsonl, f_pq, p_pq, chunk_size_frames=2)

    frames_df = pl.read_parquet(f_pq)
    players_df = pl.read_parquet(p_pq)
    assert frames_df.height == 3
    assert players_df.height == 3
    assert frames_df.filter(pl.col("frame") == 0)["ball_x"][0] is None


def test_velocity_no_spike_on_possession_flip_and_gaps() -> None:
    meta = parse_match_metadata(_synthetic_match_metadata())

    # Player 101 moves steadily at +5 m/s in raw x (x = 0.5 * (frame - 10)) across frames 10..25.
    # Possession switches from home team (attacking right_to_left -> flip=-1)
    # to away team (attacking left_to_right -> flip=+1) at frame 18.
    frames_rows = []
    players_rows = []
    for f in range(10, 26):
        poss_group = "home team" if f < 18 else "away team"
        frames_rows.append(
            {
                "frame": f,
                "timestamp": f"00:00:{(f-10)*0.1:04.1f}",
                "timestamp_s": (f - 10) * 0.1,
                "period": 1,
                "ball_x": 0.0,
                "ball_y": 0.0,
                "ball_z": 0.0,
                "ball_is_detected": True,
                "possession_player_id": 101 if f < 18 else 201,
                "possession_group": poss_group,
                "n_players": 2,
            }
        )
        players_rows.append(
            {
                "frame": f,
                "period": 1,
                "player_id": 101,
                "x": 0.5 * (f - 10),
                "y": 1.0,
                "is_detected": True,
            }
        )
        players_rows.append(
            {
                "frame": f,
                "period": 1,
                "player_id": 201,
                "x": -10.0,
                "y": -2.0,
                "is_detected": True,
            }
        )

    frames_df = pl.DataFrame(frames_rows)
    players_df = pl.DataFrame(players_rows)

    f_norm, p_norm = preprocess_match(frames_df, players_df, meta, fps=10.0)
    p101 = p_norm.filter(pl.col("player_id") == 101).sort("frame")

    # Causal kinematics: frame 0 of segment has 0.0 (no prior history), frames >= 1 remain ~5.0 m/s across flip!
    speeds = p101["speed"].to_numpy()
    assert speeds[0] == pytest.approx(0.0)
    assert np.allclose(speeds[1:], 5.0, atol=0.2)
    assert not bool(p101["is_speed_outlier"].any())

    # Before flip (home in poss, home attacks right_to_left): x_norm = -x_raw, vx_norm = -5.0
    row_12 = p101.filter(pl.col("frame") == 12).row(0, named=True)
    assert row_12["attacking_direction"] == "right_to_left"
    assert row_12["x_norm"] == pytest.approx(-1.0)
    assert row_12["vx_norm"] == pytest.approx(-5.0, abs=0.2)
    assert row_12["team_role"] == "attacking"

    # After flip (away in poss, away attacks left_to_right): x_norm = +x_raw, vx_norm = +5.0
    row_20 = p101.filter(pl.col("frame") == 20).row(0, named=True)
    assert row_20["attacking_direction"] == "left_to_right"
    assert row_20["x_norm"] == pytest.approx(5.0)
    assert row_20["vx_norm"] == pytest.approx(5.0, abs=0.2)
    assert row_20["team_role"] == "defending"


def test_velocity_respects_frame_gaps_and_period_boundaries() -> None:
    df = pl.DataFrame(
        {
            "frame": [10, 11, 12, 50, 51, 52, 53],
            "period": [1, 1, 1, 1, 1, 2, 2],
            "player_id": [101] * 7,
            "x": [0.0, 0.5, 1.0, 40.0, 40.5, -30.0, -29.5],
            "y": [0.0] * 7,
            "is_detected": [True] * 7,
        }
    )
    out = compute_player_kinematics(df, fps=10.0, config=PreprocessingConfig(smoothing_window_frames=3, smoothing_polyorder=1))
    # First frame of each independent segment [0, 3, 5] has 0.0 (no prior history); subsequent frames = 5.0 m/s
    expected = np.array([0.0, 5.0, 5.0, 0.0, 5.0, 0.0, 5.0])
    assert np.allclose(out["speed"].to_numpy(), expected, atol=1e-6)
    assert not bool(out["is_speed_outlier"].any())


def test_phase_attachment_and_events_tolerance(tmp_path: Path) -> None:
    phases_csv = tmp_path / "phases.csv"
    phases_csv.write_text(
        "index,frame_start,frame_end,team_in_possession_id,team_in_possession_phase_type,team_out_of_possession_phase_type\n"
        "0,10,15,10,build_up,high_block\n"
        "1,20,25,20,create,medium_block\n",
        encoding="utf-8",
    )
    phases_df = load_phases_of_play(999001, local_path=phases_csv)
    frames_df = pl.DataFrame({"frame": [9, 10, 15, 16, 20, 26]})
    attached = attach_phases_to_frames(frames_df, phases_df)
    assert attached["is_in_play_phase"].to_list() == [False, True, True, False, True, False]
    assert attached["team_out_of_possession_phase_type"].to_list() == [
        None,
        "high_block",
        "high_block",
        None,
        "medium_block",
        None,
    ]

    events_csv = tmp_path / "events.csv"
    events_csv.write_text(
        "event_id,event_type,frame_start,frame_end,player_id,x_start,y_start,end_type,pass_outcome,player_targeted_id\n"
        "8_1,player_possession,10,12,101,-1.0,0.0,pass,successful,102\n"
        "7_0,passing_option,12,12,102,5.0,2.0,,,\n",
        encoding="utf-8",
    )
    ev_df = load_dynamic_events(999001, local_path=events_csv)
    passes = extract_pass_events(ev_df)
    assert passes.height == 1
    assert bool(passes["is_pass_successful"][0]) is True


def test_quality_report_catches_duplicates_oob_and_sync(tmp_path: Path) -> None:
    meta = parse_match_metadata(_synthetic_match_metadata())
    frames_raw = pl.DataFrame(
        {
            "frame": [10, 11, 11, 12],
            "timestamp": ["00:00:00.00", "00:00:00.10", "00:00:00.10", "00:00:00.20"],
            "timestamp_s": [0.0, 0.1, 0.1, 0.2],
            "period": [1, 1, 1, 1],
            "ball_x": [0.0, 1.0, 1.0, None],
            "ball_y": [0.0, 1.0, 1.0, None],
            "ball_z": [0.0, 0.0, 0.0, None],
            "ball_is_detected": [True, True, True, False],
            "possession_player_id": [101, 101, 101, None],
            "possession_group": ["home team", "home team", "home team", None],
            "n_players": [2, 2, 2, 2],
        }
    )
    players_raw = pl.DataFrame(
        {
            "frame": [10, 10, 11, 11, 11, 12, 12],
            "period": [1] * 7,
            "player_id": [101, 201, 101, 101, 201, 101, 201],
            "x": [1.0, -5.0, 1.0, 1.0, -5.0, 80.0, -5.0],
            "y": [0.0] * 7,
            "is_detected": [True, False, True, True, False, True, False],
        }
    )
    phases = pl.DataFrame(
        {
            "index": [0],
            "frame_start": [10],
            "frame_end": [11],
            "team_in_possession_id": [10],
            "team_in_possession_phase_type": ["build_up"],
            "team_out_of_possession_phase_type": ["high_block"],
        }
    )
    events = pl.DataFrame(
        {
            "event_id": ["8_1", "7_0"],
            "event_type": ["player_possession", "passing_option"],
            "frame_start": [10, 10],
            "player_id": [101, 201],
            "x_start": [-1.0, 12.0],  # 101 matches -1.0; 201 extrapolated differs by 7m
            "y_start": [0.0, 0.0],
        }
    )
    f_norm, p_norm = preprocess_match(frames_raw, players_raw, meta, phases_df=phases)
    rep = audit_match_quality(meta, frames_raw, players_raw, f_norm, p_norm, events, phases)
    assert rep.duplicate_frame_rows == 1
    assert rep.duplicate_player_frame_rows == 1
    assert rep.out_of_bounds_player_rows == 1
    assert rep.ball_missing_frames == 1
    assert rep.sync_detected_median_coord_err_m == pytest.approx(0.0)
    assert rep.sync_extrapolated_median_coord_err_m == pytest.approx(7.0)


def test_player_and_ball_kinematics_are_strictly_future_invariant() -> None:
    """Changing positions after frame t must have ZERO effect on kinematics at <= t."""
    meta = parse_match_metadata(_synthetic_match_metadata())
    cutoff_frame = 20

    def _build_pair(future_jump_m: float) -> tuple[pl.DataFrame, pl.DataFrame]:
        f_rows, p_rows = [], []
        for idx, fr in enumerate(range(10, 31)):
            t = idx * 0.1
            # Smooth quadratic motion up to cutoff_frame, then dramatic jump afterwards
            if fr <= cutoff_frame:
                px = 1.0 + 3.0 * t + 1.0 * (t ** 2)
                py = -2.0 + 1.5 * t
                bx = 0.0 + 4.0 * t
                by = 0.5 - 0.5 * (t ** 2)
            else:
                px = 1.0 + 3.0 * t + 1.0 * (t ** 2) + future_jump_m
                py = -2.0 + 1.5 * t - future_jump_m
                bx = 0.0 + 4.0 * t - future_jump_m
                by = 0.5 - 0.5 * (t ** 2) + future_jump_m

            f_rows.append(
                {
                    "frame": fr,
                    "timestamp": f"00:00:{t:04.1f}",
                    "timestamp_s": t,
                    "period": 1,
                    "ball_x": bx,
                    "ball_y": by,
                    "ball_z": 0.0,
                    "ball_is_detected": True,
                    "possession_player_id": 101,
                    "possession_group": "home team",
                    "n_players": 1,
                }
            )
            p_rows.append(
                {
                    "frame": fr,
                    "period": 1,
                    "player_id": 101,
                    "x": px,
                    "y": py,
                    "is_detected": True,
                }
            )
        return pl.DataFrame(f_rows), pl.DataFrame(p_rows)

    f_a_raw, p_a_raw = _build_pair(0.0)
    f_b_raw, p_b_raw = _build_pair(50.0)

    f_a, p_a = preprocess_match(f_a_raw, p_a_raw, meta, fps=10.0)
    f_b, p_b = preprocess_match(f_b_raw, p_b_raw, meta, fps=10.0)

    pa_pre = p_a.filter(pl.col("frame") <= cutoff_frame).sort("frame")
    pb_pre = p_b.filter(pl.col("frame") <= cutoff_frame).sort("frame")
    for col in ("vx_raw", "vy_raw", "speed", "ax_raw", "ay_raw", "accel", "vx_norm", "vy_norm", "ax_norm", "ay_norm"):
        assert np.array_equal(pa_pre[col].to_numpy(), pb_pre[col].to_numpy()), f"Future leakage in player `{col}`!"

    fa_pre = f_a.filter(pl.col("frame") <= cutoff_frame).sort("frame")
    fb_pre = f_b.filter(pl.col("frame") <= cutoff_frame).sort("frame")
    for col in ("ball_vx_raw", "ball_vy_raw", "ball_speed", "ball_ax_raw", "ball_ay_raw", "ball_accel", "ball_vx_norm", "ball_ax_norm"):
        assert np.array_equal(fa_pre[col].to_numpy(), fb_pre[col].to_numpy()), f"Future leakage in ball `{col}`!"

    # Verify quadratic velocity & acceleration accuracy at cutoff_frame (t = 1.0s: v_x=5.0, a_x=2.0)
    row_t = pa_pre.filter(pl.col("frame") == cutoff_frame).row(0, named=True)
    assert row_t["vx_raw"] == pytest.approx(5.0, abs=1e-9)
    assert row_t["ax_raw"] == pytest.approx(2.0, abs=1e-9)


def test_causal_kinematics_short_segments_and_missing_frame_gaps() -> None:
    """Test startup frames (1, 2, 3, 4 frames) and missing-frame gaps (step=2 vs step=5)."""
    # Segment A: 1 frame (frame 10)
    # Segment B: 3 frames (frames 20, 21, 22)
    # Segment C: gapped contiguous frames (frames 30, 32, 33, 35) with step <= 2
    df = pl.DataFrame(
        {
            "frame": [10, 20, 21, 22, 30, 32, 33, 35],
            "period": [1] * 8,
            "player_id": [101] * 8,
            "x": [0.0, 0.0, 0.4, 0.8, 0.0, 1.0, 1.5, 2.5],  # Seg B=4 m/s; Seg C=5 m/s across gaps
            "y": [0.0] * 8,
            "is_detected": [True] * 8,
        }
    )
    out = compute_player_kinematics(df, fps=10.0).sort("frame")
    speeds = out["speed"].to_numpy()
    accels = out["accel"].to_numpy()

    # Single-frame segment at frame 10 -> zero velocity & accel
    assert speeds[0] == pytest.approx(0.0)
    assert accels[0] == pytest.approx(0.0)
    # Startup of Seg B (frame 20 -> 0, frames 21-22 -> 4.0 m/s)
    assert speeds[1] == pytest.approx(0.0)
    assert speeds[2] == pytest.approx(4.0, abs=1e-9)
    assert speeds[3] == pytest.approx(4.0, abs=1e-9)
    # Gapped Seg C (frame 30 -> 0, frames 32,33,35 -> 5.0 m/s)
    assert speeds[4] == pytest.approx(0.0)
    assert speeds[5] == pytest.approx(5.0, abs=1e-9)
    assert speeds[6] == pytest.approx(5.0, abs=1e-9)
    assert speeds[7] == pytest.approx(5.0, abs=1e-9)

    # Also check ball kinematics future-invariance on a short gapped segment
    f_df_a = pl.DataFrame(
        {
            "frame": [10, 12, 13, 14],
            "period": [1, 1, 1, 1],
            "ball_x": [0.0, 1.0, 1.5, 2.0],
            "ball_y": [0.0, 0.0, 0.0, 0.0],
        }
    )
    f_df_b = pl.DataFrame(
        {
            "frame": [10, 12, 13, 14],
            "period": [1, 1, 1, 1],
            "ball_x": [0.0, 1.0, 1.5, 99.0],  # diverges at frame 14
            "ball_y": [0.0, 0.0, 0.0, -99.0],
        }
    )
    ba = compute_ball_kinematics(f_df_a, fps=10.0).filter(pl.col("frame") <= 13)
    bb = compute_ball_kinematics(f_df_b, fps=10.0).filter(pl.col("frame") <= 13)
    assert np.array_equal(ba["ball_vx_raw"].to_numpy(), bb["ball_vx_raw"].to_numpy())
    assert np.array_equal(ba["ball_ax_raw"].to_numpy(), bb["ball_ax_raw"].to_numpy())
