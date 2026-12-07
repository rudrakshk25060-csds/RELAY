"""Unit tests for Phase 6: body-pose orientation, quality gating, and ORP."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from relay.bodypose import (
    attach_pose_features_to_windows,
    compute_orientation_readiness_penalty,
    extract_pose_orientation_table,
    fold_pose_to_tracking_frame,
    pair_orientation_rad,
)
from relay.config import BodyPoseConfig


def test_pose_frame_folding_matches_skillcorner_grid() -> None:
    assert fold_pose_to_tracking_frame(0) == 0
    assert fold_pose_to_tracking_frame(5) == 2
    assert fold_pose_to_tracking_frame(25) == 10
    assert fold_pose_to_tracking_frame(124487) == 49795


def test_shoulder_and_hip_orientation_convention() -> None:
    # Left shoulder at (0, 0.2), Right shoulder at (0, -0.2) -> facing +x (0 deg)
    ang, width = pair_orientation_rad(0.0, 0.2, 0.0, -0.2)
    assert width == pytest.approx(0.4)
    assert ang == pytest.approx(0.0)

    # Left shoulder at (0, -0.2), Right shoulder at (0, 0.2) -> facing -x (pi rad)
    ang2, _ = pair_orientation_rad(0.0, -0.2, 0.0, 0.2)
    assert abs(abs(ang2) - math.pi) < 1e-6


def test_pose_quality_gating_drops_collapsed_and_noisy_joints() -> None:
    records = [
        {
            "frame": 25,  # exact sync -> tracking frame 10
            "period": 1,
            "player_data": [
                # Valid shoulders & hips facing +x
                {
                    "player_id": 201,
                    "x": 10.0,
                    "y": 0.0,
                    "joints": {
                        "lShoulder": {"xyz": [10.0, 0.2, 1.4], "p90_mae_cm": 8.0},
                        "rShoulder": {"xyz": [10.0, -0.2, 1.4], "p90_mae_cm": 9.0},
                        "lHip": {"xyz": [10.0, 0.15, 0.9], "p90_mae_cm": 10.0},
                        "rHip": {"xyz": [10.0, -0.15, 0.9], "p90_mae_cm": 10.0},
                    },
                },
                # Collapsed shoulder width (0.05m < 0.15m) and no hips -> dropped
                {
                    "player_id": 202,
                    "x": 12.0,
                    "y": 2.0,
                    "joints": {
                        "lShoulder": {"xyz": [12.0, 0.025, 1.4], "p90_mae_cm": 8.0},
                        "rShoulder": {"xyz": [12.0, -0.025, 1.4], "p90_mae_cm": 8.0},
                    },
                },
                # Too noisy (p90_mae_cm = 28 > 15) -> dropped
                {
                    "player_id": 203,
                    "x": 14.0,
                    "y": -2.0,
                    "joints": {
                        "lShoulder": {"xyz": [14.0, 0.2, 1.4], "p90_mae_cm": 28.0},
                        "rShoulder": {"xyz": [14.0, -0.2, 1.4], "p90_mae_cm": 10.0},
                    },
                },
                # Null joints -> dropped
                {"player_id": 204, "x": 15.0, "y": 0.0, "joints": None},
            ],
        }
    ]
    df, stats = extract_pose_orientation_table(records, BodyPoseConfig())
    assert stats["player_frames_seen"] == 4
    assert stats["no_joints"] == 1
    assert df.height == 1
    row = df.row(0, named=True)
    assert row["player_id"] == 201
    assert row["frame"] == 10
    assert row["heading_raw_deg"] == pytest.approx(0.0, abs=1e-6)
    assert row["orientation_source"] == "both"


def test_orp_increases_when_facing_away_and_handles_flip() -> None:
    misalign, orp = compute_orientation_readiness_penalty(
        heading_norm_rad=np.array([0.0, math.pi / 2, math.pi]),
        target_dx=np.array([5.0, 5.0, 5.0]),
        target_dy=np.array([0.0, 0.0, 0.0]),
        penalty_gain_s=0.25,
    )
    assert misalign[0] == pytest.approx(0.0)
    assert orp[0] == pytest.approx(0.0)
    assert misalign[1] == pytest.approx(90.0)
    assert orp[1] == pytest.approx(0.125)
    assert misalign[2] == pytest.approx(180.0)
    assert orp[2] == pytest.approx(0.25)

    # Test attachment with flip_sign = -1 (raw heading 0 deg becomes 180 deg in normalized frame)
    causal = pl.DataFrame(
        {
            "frame_start": [10],
            "attacker_id": [101],
            "outgoing_defender_id": [201],
            "attacker_x_start": [20.0],
            "attacker_y_start": [0.0],
        }
    )
    frames_norm = pl.DataFrame({"frame": [10], "flip_sign": [-1.0]})
    players_norm = pl.DataFrame(
        {
            "frame": [10],
            "player_id": [201],
            "x_norm": [15.0],
            "y_norm": [0.0],
            "is_detected": [True],
        }
    )
    pose_df = pl.DataFrame(
        {
            "frame": [10],
            "player_id": [201],
            "heading_raw_rad": [0.0],  # raw +x -> flipped to -x (away from attacker at +20 vs +15!)
            "torso_twist_deg": [5.0],
            "pose_err_cm": [8.0],
        }
    )
    out = attach_pose_features_to_windows(causal, pose_df, players_norm, frames_norm, penalty_gain_s=0.25)
    assert bool(out["has_reliable_pose"][0]) is True
    assert out["def_heading_misalign_deg"][0] == pytest.approx(180.0)
    assert out["def_orp_s"][0] == pytest.approx(0.25)
