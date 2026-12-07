"""Interpretable physics-informed defensive coverage engine and bipartite coverage graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from relay.config import CoverageConfig


@dataclass(frozen=True)
class FrameCoverageSnapshot:
    """Computed coverage matrices for a single tracking frame."""

    frame: int
    period: int | None
    defender_ids: np.ndarray
    attacker_ids: np.ndarray
    coverage_score: np.ndarray       # (D, A) in [0, 1]
    effective_mask: np.ndarray       # (D, A) bool
    tti_defender_s: np.ndarray       # (D, A) seconds
    tti_simple_s: np.ndarray         # (D, A) seconds
    ball_travel_s: np.ndarray        # (D, A) seconds
    delta_t_s: np.ndarray            # (D, A) seconds (positive = defender beats ball)
    distance_m: np.ndarray           # (D, A) Euclidean distance defender-attacker
    is_goal_side: np.ndarray         # (D, A) bool (x_d >= x_a when attacking +x)
    both_detected: np.ndarray        # (D, A) bool


def compute_simple_tti(
    distances_m: np.ndarray,
    reaction_time_s: float,
    estimated_speed_mps: float,
) -> np.ndarray:
    """Initial baseline Time-to-Intercept approximation: `T_d = t_react + d / v`."""
    speed = max(float(estimated_speed_mps), 1e-6)
    return float(reaction_time_s) + np.asarray(distances_m, dtype=np.float64) / speed


def compute_kinematic_tti(
    pos_d: np.ndarray,
    vel_d: np.ndarray,
    targets: np.ndarray,
    reaction_time_s: float,
    max_speed_mps: float,
    accel_mps2: float,
) -> np.ndarray:
    """Compute directional kinematic Time-to-Intercept from defenders `(D, 2)` to targets `(..., 2)`.

    Accounts for:
    - Reaction latency `reaction_time_s`
    - Turning/braking penalty when current defender velocity opposes or crosses the target vector
    - Trapezoidal acceleration-to-cruise motion (`accel_mps2`, `max_speed_mps`)

    Supports broadcasting: `pos_d` `(D, 2)`, `vel_d` `(D, 2)`, and `targets` either `(A, 2)`
    or `(D, A, 2)` (e.g., per-pair passing-lane interception points).
    """
    pos_d = np.asarray(pos_d, dtype=np.float64)
    vel_d = np.asarray(vel_d, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)

    if targets.ndim == 2:
        # Broadcast (D, 1, 2) against (1, A, 2)
        diff = targets[None, :, :] - pos_d[:, None, :]
        v_d = vel_d[:, None, :]
    elif targets.ndim == 3:
        diff = targets - pos_d[:, None, :]
        v_d = vel_d[:, None, :]
    else:
        raise ValueError(f"targets must be 2D or 3D, got shape {targets.shape}")

    dist = np.hypot(diff[..., 0], diff[..., 1])
    safe_dist = np.maximum(dist, 1e-9)
    unit_dir = diff / safe_dist[..., None]

    # Decompose defender velocity along and perpendicular to target vector
    v_parallel = np.sum(v_d * unit_dir, axis=-1)
    v_perp_vec = v_d - v_parallel[..., None] * unit_dir
    v_perp = np.hypot(v_perp_vec[..., 0], v_perp_vec[..., 1])

    # Braking/redirection penalty for opposing or lateral momentum
    a_max = max(float(accel_mps2), 1e-6)
    v_max = max(float(max_speed_mps), 1e-6)
    t_redirect = (np.maximum(0.0, -v_parallel) + 0.5 * v_perp) / a_max
    t_react_eff = float(reaction_time_s) + t_redirect

    # Modest forward-momentum carry during initial reaction
    carry_dist = np.maximum(0.0, v_parallel) * min(float(reaction_time_s), 0.25)
    rem_dist = np.maximum(0.0, dist - carry_dist)

    # Trapezoidal acceleration + cruise time from effective zero-aligned start
    d_accel = (v_max ** 2) / (2.0 * a_max)
    t_move = np.where(
        rem_dist <= d_accel,
        np.sqrt(2.0 * rem_dist / a_max),
        (v_max / a_max) + (rem_dist - d_accel) / v_max,
    )
    return t_react_eff + t_move


def evaluate_frame_coverage(
    def_pos: np.ndarray,
    def_vel: np.ndarray,
    def_ids: np.ndarray,
    def_detected: np.ndarray,
    att_pos: np.ndarray,
    att_vel: np.ndarray,
    att_ids: np.ndarray,
    att_detected: np.ndarray,
    ball_pos: np.ndarray,
    frame: int,
    period: int | None = None,
    config: CoverageConfig | None = None,
) -> FrameCoverageSnapshot:
    """Evaluate pairwise defender-attacker coverage for one normalized frame (+x attacking)."""
    cfg = config or CoverageConfig()
    n_def = len(def_ids)
    n_att = len(att_ids)

    if n_def == 0 or n_att == 0 or not np.all(np.isfinite(ball_pos)):
        empty_f = np.zeros((n_def, n_att), dtype=np.float64)
        empty_b = np.zeros((n_def, n_att), dtype=bool)
        return FrameCoverageSnapshot(
            frame=frame,
            period=period,
            defender_ids=def_ids,
            attacker_ids=att_ids,
            coverage_score=empty_f,
            effective_mask=empty_b,
            tti_defender_s=empty_f,
            tti_simple_s=empty_f,
            ball_travel_s=empty_f,
            delta_t_s=empty_f,
            distance_m=empty_f,
            is_goal_side=empty_b,
            both_detected=empty_b,
        )

    def_vel_clean = np.where(np.isfinite(def_vel), def_vel, 0.0)
    att_vel_clean = np.where(np.isfinite(att_vel), att_vel, 0.0)

    # Direct defender-to-attacker Euclidean distance
    da_diff = att_pos[None, :, :] - def_pos[:, None, :]
    da_dist = np.hypot(da_diff[..., 0], da_diff[..., 1])

    # Ball travel time to attacker (using configured nominal pass speed)
    v_pass = max(float(cfg.ball_pass_speed_mps), 1e-6)
    ball_to_att_vec = att_pos - ball_pos[None, :]
    ball_to_att_dist = np.hypot(ball_to_att_vec[:, 0], ball_to_att_vec[:, 1])
    t_ball_att = ball_to_att_dist / v_pass

    # Projected attacker reception point capped within 0.6 s to avoid over-extrapolation
    proj_horizon = np.minimum(t_ball_att, 0.60)[:, None]
    reception_pts = att_pos + att_vel_clean * proj_horizon

    # 1. Marking TTI: defender reaching attacker's reception point
    tti_mark = compute_kinematic_tti(
        def_pos,
        def_vel_clean,
        reception_pts,
        reaction_time_s=cfg.reaction_time_s,
        max_speed_mps=cfg.defender_max_speed_mps,
        accel_mps2=cfg.defender_accel_mps2,
    )

    # 2. Passing-lane interception TTI: defender stepping onto [ball, reception_pts]
    lane_vec = reception_pts - ball_pos[None, :]  # (A, 2)
    lane_len_sq = np.sum(lane_vec ** 2, axis=-1)   # (A,)
    rel_def = def_pos[:, None, :] - ball_pos[None, None, :]  # (D, A, 2)
    s_proj = np.where(
        lane_len_sq[None, :] > 1e-6,
        np.sum(rel_def * lane_vec[None, :, :], axis=-1) / np.maximum(lane_len_sq[None, :], 1e-6),
        1.0,
    )
    s_proj = np.clip(s_proj, 0.0, 1.0)
    lane_pts = ball_pos[None, None, :] + s_proj[..., None] * lane_vec[None, :, :]  # (D, A, 2)
    lane_dist = np.hypot(lane_pts[..., 0] - def_pos[:, None, 0], lane_pts[..., 1] - def_pos[:, None, 1])

    tti_lane = compute_kinematic_tti(
        def_pos,
        def_vel_clean,
        lane_pts,
        reaction_time_s=cfg.reaction_time_s,
        max_speed_mps=cfg.defender_max_speed_mps,
        accel_mps2=cfg.defender_accel_mps2,
    )
    t_ball_lane = (s_proj * np.sqrt(lane_len_sq)[None, :]) / v_pass

    # Uncertainty penalty when either player is extrapolated rather than observed
    both_det = def_detected[:, None] & att_detected[None, :]
    uncertainty_pen = np.where(both_det, 0.0, float(cfg.extrapolated_uncertainty_penalty_s))

    tti_mark_adj = tti_mark + uncertainty_pen
    tti_lane_adj = tti_lane + uncertainty_pen

    # Effective time advantage: best of marking or lane-shadow interception
    delta_mark = t_ball_att[None, :] - tti_mark_adj
    delta_lane = np.where(
        lane_dist <= float(cfg.lane_corridor_half_width_m) * 2.0,
        t_ball_lane - tti_lane_adj,
        -1e6,
    )
    use_lane = delta_lane > delta_mark
    delta_t = np.where(use_lane, delta_lane, delta_mark)
    tti_best = np.where(use_lane, tti_lane_adj, tti_mark_adj)
    t_ball_best = np.where(use_lane, t_ball_lane, t_ball_att[None, :])

    # Simple baseline TTI for transparent comparison
    tti_simple = compute_simple_tti(da_dist, cfg.reaction_time_s, cfg.defender_max_speed_mps)

    # Goal-side check: attacking direction is +x, so defending goal is +L/2 -> x_d >= x_a
    is_goal_side = def_pos[:, None, 0] >= att_pos[None, :, 0]

    # Spatial range gate: defender must be within max_cover_distance_m of attacker OR passing lane
    in_range = np.minimum(da_dist, lane_dist) <= float(cfg.max_cover_distance_m)

    # Smooth logistic coverage score centered at -interception_margin_s
    # delta_t >= -interception_margin_s => coverage_score >= 0.50
    logit = (delta_t + float(cfg.interception_margin_s)) / 0.25
    score = np.where(in_range, 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0))), 0.0)

    effective_mask = in_range & (score >= float(cfg.coverage_score_threshold))

    return FrameCoverageSnapshot(
        frame=frame,
        period=period,
        defender_ids=def_ids,
        attacker_ids=att_ids,
        coverage_score=score,
        effective_mask=effective_mask,
        tti_defender_s=tti_best,
        tti_simple_s=tti_simple,
        ball_travel_s=t_ball_best,
        delta_t_s=delta_t,
        distance_m=da_dist,
        is_goal_side=is_goal_side,
        both_detected=both_det,
    )


def compute_match_coverage_edges(
    frames_norm_df: pl.DataFrame,
    players_norm_df: pl.DataFrame,
    config: CoverageConfig | None = None,
    exclude_goalkeepers: bool = True,
    in_play_only: bool = True,
    min_score_to_store: float = 0.25,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute dynamic bipartite coverage edges and attacker-level coverage summaries across a match.

    Returns:
        `(edges_df, attacker_state_df)`:
        - `edges_df`: sparse defender->attacker coverage edges where
          `coverage_score >= min_score_to_store` or `is_effective == True`.
        - `attacker_state_df`: per-frame, per-attacker coverage status (`n_covering_defenders`,
          `primary_defender_id`, `max_coverage_score`, `nearest_defender_dist_m`,
          `min_simple_tti_s`, `best_delta_t_s`, `is_covered`, `attacker_detected`,
          `primary_defender_detected`).
    """
    cfg = config or CoverageConfig()

    f_df = frames_norm_df.filter(
        pl.col("attacking_team_id").is_not_null()
        & pl.col("ball_x_norm").is_not_null()
        & pl.col("ball_y_norm").is_not_null()
    )
    if in_play_only and "is_in_play_phase" in f_df.columns:
        f_df = f_df.filter(pl.col("is_in_play_phase") == True)

    if f_df.is_empty() or players_norm_df.is_empty():
        return pl.DataFrame(), pl.DataFrame()

    p_df = players_norm_df.filter(
        pl.col("x_norm").is_not_null()
        & pl.col("y_norm").is_not_null()
        & pl.col("team_role").is_in(["attacking", "defending"])
    )
    if exclude_goalkeepers and "is_goalkeeper" in p_df.columns:
        p_df = p_df.filter(pl.col("is_goalkeeper") == False)

    # Filter players to valid frames via semi-join
    p_df = p_df.join(f_df.select(["frame"]), on="frame", how="semi").sort(["frame", "team_role", "player_id"])
    f_df = f_df.sort("frame")

    # Build frame lookup dictionary cleanly using numpy arrays grouped by frame
    f_frames = f_df["frame"].to_numpy()
    f_periods = f_df["period"].to_numpy()
    f_bx = f_df["ball_x_norm"].to_numpy()
    f_by = f_df["ball_y_norm"].to_numpy()
    f_phase = (
        f_df["team_out_of_possession_phase_type"].to_list()
        if "team_out_of_possession_phase_type" in f_df.columns
        else [None] * len(f_frames)
    )
    f_poss_pid = (
        f_df["possession_player_id"].to_numpy()
        if "possession_player_id" in f_df.columns
        else np.full(len(f_frames), None)
    )
    frame_meta = {
        int(f_frames[i]): (
            int(f_periods[i]) if f_periods[i] is not None else None,
            np.array([float(f_bx[i]), float(f_by[i])], dtype=np.float64),
            f_phase[i],
            int(f_poss_pid[i]) if f_poss_pid[i] is not None and np.isfinite(float(f_poss_pid[i])) else None,
        )
        for i in range(len(f_frames))
    }

    # Partition player arrays by frame boundaries
    p_frames = p_df["frame"].to_numpy()
    p_pids = p_df["player_id"].to_numpy()
    p_roles = p_df["team_role"].to_numpy()
    p_x = p_df["x_norm"].to_numpy().astype(np.float64)
    p_y = p_df["y_norm"].to_numpy().astype(np.float64)
    p_vx = p_df["vx_norm"].fill_null(0.0).to_numpy().astype(np.float64)
    p_vy = p_df["vy_norm"].fill_null(0.0).to_numpy().astype(np.float64)
    p_det = p_df["is_detected"].fill_null(False).to_numpy().astype(bool)

    _, split_idx = np.unique(p_frames, return_index=True)
    ends = np.append(split_idx[1:], len(p_frames))

    edge_rows: list[dict[str, Any]] = []
    att_rows: list[dict[str, Any]] = []

    for start, end in zip(split_idx, ends):
        fr = int(p_frames[start])
        meta = frame_meta.get(fr)
        if meta is None:
            continue
        period, ball_pos, def_phase, poss_pid = meta

        roles_slice = p_roles[start:end]
        def_mask = roles_slice == "defending"
        att_mask = roles_slice == "attacking"
        if not np.any(def_mask) or not np.any(att_mask):
            continue

        def_ids = p_pids[start:end][def_mask]
        att_ids = p_pids[start:end][att_mask]
        def_pos = np.column_stack((p_x[start:end][def_mask], p_y[start:end][def_mask]))
        def_vel = np.column_stack((p_vx[start:end][def_mask], p_vy[start:end][def_mask]))
        att_pos = np.column_stack((p_x[start:end][att_mask], p_y[start:end][att_mask]))
        att_vel = np.column_stack((p_vx[start:end][att_mask], p_vy[start:end][att_mask]))
        def_det = p_det[start:end][def_mask]
        att_det = p_det[start:end][att_mask]

        snap = evaluate_frame_coverage(
            def_pos=def_pos,
            def_vel=def_vel,
            def_ids=def_ids,
            def_detected=def_det,
            att_pos=att_pos,
            att_vel=att_vel,
            att_ids=att_ids,
            att_detected=att_det,
            ball_pos=ball_pos,
            frame=fr,
            period=period,
            config=cfg,
        )

        # Store sparse bipartite edges above min_score_to_store
        keep_d, keep_a = np.where((snap.coverage_score >= min_score_to_store) | snap.effective_mask)
        for di, ai in zip(keep_d, keep_a):
            edge_rows.append(
                {
                    "frame": fr,
                    "period": period,
                    "defender_id": int(def_ids[di]),
                    "attacker_id": int(att_ids[ai]),
                    "coverage_score": float(snap.coverage_score[di, ai]),
                    "is_effective": bool(snap.effective_mask[di, ai]),
                    "tti_defender_s": float(snap.tti_defender_s[di, ai]),
                    "tti_simple_s": float(snap.tti_simple_s[di, ai]),
                    "ball_travel_s": float(snap.ball_travel_s[di, ai]),
                    "delta_t_s": float(snap.delta_t_s[di, ai]),
                    "distance_m": float(snap.distance_m[di, ai]),
                    "is_goal_side": bool(snap.is_goal_side[di, ai]),
                    "both_detected": bool(snap.both_detected[di, ai]),
                }
            )

        # Attacker-level summary for fast handover graph tracking
        for ai in range(len(att_ids)):
            a_id = int(att_ids[ai])
            scores_col = snap.coverage_score[:, ai]
            eff_col = snap.effective_mask[:, ai]
            best_di = int(np.argmax(scores_col))
            nearest_di = int(np.argmin(snap.distance_m[:, ai]))
            att_rows.append(
                {
                    "frame": fr,
                    "period": period,
                    "attacker_id": a_id,
                    "is_ball_carrier": bool(poss_pid is not None and a_id == poss_pid),
                    "attacker_x": float(att_pos[ai, 0]),
                    "attacker_y": float(att_pos[ai, 1]),
                    "ball_x": float(ball_pos[0]),
                    "ball_y": float(ball_pos[1]),
                    "attacker_detected": bool(att_det[ai]),
                    "n_covering_defenders": int(np.sum(eff_col)),
                    "is_covered": bool(np.any(eff_col)),
                    "primary_defender_id": int(def_ids[best_di]),
                    "primary_defender_detected": bool(def_det[best_di]),
                    "max_coverage_score": float(scores_col[best_di]),
                    "best_delta_t_s": float(snap.delta_t_s[best_di, ai]),
                    "best_tti_s": float(snap.tti_defender_s[best_di, ai]),
                    "nearest_defender_id": int(def_ids[nearest_di]),
                    "nearest_defender_dist_m": float(snap.distance_m[nearest_di, ai]),
                    "min_simple_tti_s": float(np.min(snap.tti_simple_s[:, ai])),
                    "defending_phase": def_phase,
                }
            )

    edges_df = pl.DataFrame(edge_rows) if edge_rows else pl.DataFrame()
    att_df = pl.DataFrame(att_rows) if att_rows else pl.DataFrame()
    return edges_df, att_df
