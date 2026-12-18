"""Exposure danger scoring, Danger-Weighted Exposure (DWE), and Exploitation Rate (ER)."""

from __future__ import annotations

import numpy as np
import polars as pl

from relay.config import ExposureConfig
from relay.events import extract_pass_events


def compute_spatial_danger_score(
    attacker_x: np.ndarray,
    attacker_y: np.ndarray,
    ball_x: np.ndarray,
    ball_y: np.ndarray,
    best_delta_t_s: np.ndarray,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    config: ExposureConfig | None = None,
) -> np.ndarray:
    """Compute an interpretable attacking-opportunity danger score in [0, 1].

    Normalized coordinates assume attacking direction is left-to-right (+x),
    so the opponent goal is at `(+pitch_length / 2, 0)`.

    Components:
    1. Goal proximity / progression (`goal_x_score`): smooth sigmoid around x=0
       rising toward +pitch_length/2 (penalty area & final third).
    2. Centrality (`centrality_score`): Gaussian decay away from central y=0 corridor.
    3. Lane openness (`open_lane_score`): degree to which best defender loses the race
       (`-best_delta_t_s` positive => attacker beats defender to pass).
    """
    cfg = config or ExposureConfig()
    ax = np.asarray(attacker_x, dtype=np.float64)
    ay = np.asarray(attacker_y, dtype=np.float64)
    bx = np.asarray(ball_x, dtype=np.float64)
    by = np.asarray(ball_y, dtype=np.float64)
    dt = np.asarray(best_delta_t_s, dtype=np.float64)

    half_l = max(float(pitch_length) / 2.0, 1.0)
    half_w = max(float(pitch_width) / 2.0, 1.0)

    # 1. Progression toward goal (+half_l): 0 at own goal, ~0.5 at halfway, ~0.95 inside box
    x_norm = np.clip(ax / half_l, -1.0, 1.0)
    goal_x_score = 1.0 / (1.0 + np.exp(-3.2 * (x_norm - 0.15)))

    # 2. Centrality: central corridors (|y| < 15m) carry higher shot/cutback danger
    centrality_score = np.exp(-0.5 * (ay / (0.45 * half_w)) ** 2)

    # 3. Lane openness & forward pass feasibility
    forward_bonus = np.clip((ax - bx) / 20.0, -0.25, 0.50)
    openness_raw = 1.0 / (1.0 + np.exp(2.5 * dt))  # larger when delta_t < 0 (uncovered)
    open_lane_score = np.clip(0.75 * openness_raw + 0.25 * (forward_bonus + 0.25), 0.0, 1.0)

    w_sum = (
        cfg.danger_goal_x_weight
        + cfg.danger_centrality_weight
        + cfg.danger_open_lane_weight
    )
    w_sum = max(w_sum, 1e-9)
    danger = (
        cfg.danger_goal_x_weight * goal_x_score
        + cfg.danger_centrality_weight * centrality_score
        + cfg.danger_open_lane_weight * open_lane_score
    ) / w_sum
    return np.clip(danger, 0.0, 1.0)


def compute_danger_weighted_exposure(
    gap_duration_s: np.ndarray,
    danger_score: np.ndarray,
) -> np.ndarray:
    """Compute Danger-Weighted Exposure: `DWE = HGT_s * danger_score` (danger-seconds)."""
    return np.maximum(np.asarray(gap_duration_s, dtype=np.float64), 0.0) * np.clip(
        np.asarray(danger_score, dtype=np.float64), 0.0, 1.0
    )


def match_exploitation_labels(
    windows_df: pl.DataFrame,
    events_df: pl.DataFrame | None,
    fps: float = 10.0,
    horizon_s: float = 2.0,
) -> pl.DataFrame:
    """Label each window/landmark with forward completed-pass release within `horizon_s`.

    Target definition (leakage-free):
        For a window starting at `frame_start` for `attacker_id`, checks whether a
        `player_possession` event (`end_type == "pass"`, `player_targeted_id == attacker_id`)
        has its pass release (`frame_end`) in `[frame_start, frame_start + horizon_frames]`
        and is subsequently classified `pass_outcome == "successful"` (`pass_received_within_horizon`).
        Passes released strictly before `frame_start` are excluded.
    """
    if windows_df.is_empty():
        return windows_df.with_columns(
            pl.lit(False, dtype=pl.Boolean).alias("pass_received_within_horizon"),
            pl.lit(False, dtype=pl.Boolean).alias("pass_targeted_within_horizon"),
            pl.lit(None, dtype=pl.String).alias("exploiting_event_id"),
            pl.lit(None, dtype=pl.Float64).alias("time_to_pass_s"),
            pl.lit(None, dtype=pl.Float64).alias("exploiting_xthreat"),
        )

    if events_df is None or events_df.is_empty():
        return windows_df.with_columns(
            pl.lit(False, dtype=pl.Boolean).alias("pass_received_within_horizon"),
            pl.lit(False, dtype=pl.Boolean).alias("pass_targeted_within_horizon"),
            pl.lit(None, dtype=pl.String).alias("exploiting_event_id"),
            pl.lit(None, dtype=pl.Float64).alias("time_to_pass_s"),
            pl.lit(None, dtype=pl.Float64).alias("exploiting_xthreat"),
        )

    passes = extract_pass_events(events_df)
    if passes.is_empty() or "player_targeted_id" not in passes.columns:
        return windows_df.with_columns(
            pl.lit(False, dtype=pl.Boolean).alias("pass_received_within_horizon"),
            pl.lit(False, dtype=pl.Boolean).alias("pass_targeted_within_horizon"),
            pl.lit(None, dtype=pl.String).alias("exploiting_event_id"),
            pl.lit(None, dtype=pl.Float64).alias("time_to_pass_s"),
            pl.lit(None, dtype=pl.Float64).alias("exploiting_xthreat"),
        )

    horizon_frames = int(round(horizon_s * fps))
    p_clean = passes.filter(
        pl.col("player_targeted_id").is_not_null() & pl.col("frame_end").is_not_null()
    ).select(
        [
            pl.col("event_id").cast(pl.String),
            pl.col("frame_end").cast(pl.Int64).alias("pass_frame"),
            pl.col("player_targeted_id").cast(pl.Int64).alias("target_id"),
            pl.col("is_pass_successful").fill_null(False).alias("pass_ok"),
            (
                pl.col("player_targeted_xthreat").cast(pl.Float64)
                if "player_targeted_xthreat" in passes.columns
                else pl.lit(None, dtype=pl.Float64)
            ).alias("pass_xt"),
        ]
    )

    # Index passes by target_id for O(1) lookup
    pass_by_target: dict[int, list[tuple[int, str, bool, float | None]]] = {}
    for row in p_clean.iter_rows(named=True):
        tid = int(row["target_id"])
        pass_by_target.setdefault(tid, []).append(
            (int(row["pass_frame"]), str(row["event_id"]), bool(row["pass_ok"]), row["pass_xt"])
        )
    for lst in pass_by_target.values():
        lst.sort(key=lambda x: x[0])

    rec_flags: list[bool] = []
    tgt_flags: list[bool] = []
    ev_ids: list[str | None] = []
    ttp_list: list[float | None] = []
    xt_list: list[float | None] = []

    for row in windows_df.iter_rows(named=True):
        aid = int(row["attacker_id"])
        f0 = int(row["frame_start"])
        f_hi = f0 + horizon_frames
        candidates = [c for c in pass_by_target.get(aid, []) if f0 <= c[0] <= f_hi]
        if not candidates:
            rec_flags.append(False)
            tgt_flags.append(False)
            ev_ids.append(None)
            ttp_list.append(None)
            xt_list.append(None)
            continue

        tgt_flags.append(True)
        succ = [c for c in candidates if c[2]]
        chosen = succ[0] if succ else candidates[0]
        rec_flags.append(bool(succ))
        ev_ids.append(chosen[1])
        ttp_list.append((chosen[0] - f0) / fps)
        xt_list.append(chosen[3])

    return windows_df.with_columns(
        pl.Series("pass_received_within_horizon", rec_flags, dtype=pl.Boolean),
        pl.Series("pass_targeted_within_horizon", tgt_flags, dtype=pl.Boolean),
        pl.Series("exploiting_event_id", ev_ids, dtype=pl.String),
        pl.Series("time_to_pass_s", ttp_list, dtype=pl.Float64),
        pl.Series("exploiting_xthreat", xt_list, dtype=pl.Float64),
    )


def compute_exploitation_rate(windows_df: pl.DataFrame) -> float:
    """Compute Exploitation Rate (ER): share of eligible windows with a completed-pass release within horizon.

    Reads the `pass_received_within_horizon` indicator produced by `match_exploitation_labels`
    (which checks SkillCorner `player_possession.frame_end` pass release within `horizon_s`
    for passes subsequently marked `pass_outcome == 'successful'`).
    """
    if windows_df.is_empty() or "pass_received_within_horizon" not in windows_df.columns:
        return 0.0
    return float(windows_df["pass_received_within_horizon"].mean() or 0.0)
