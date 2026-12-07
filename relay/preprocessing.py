"""Preprocessing, kinematics, attacking-direction normalization, and data quality auditing."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.signal import savgol_coeffs

from relay.config import PreprocessingConfig
from relay.tracking import MatchMetadata

logger = logging.getLogger(__name__)


@dataclass
class MatchQualityReport:
    """Comprehensive data quality and synchronization report for a single match."""

    match_id: int
    status: str | None
    pitch_length: float
    pitch_width: float
    total_frames: int
    active_frames: int
    in_possession_frames: int
    metadata_players: int
    observed_players: int
    player_frame_rows: int
    detected_player_frames: int
    extrapolated_player_frames: int
    player_detected_share: float
    missing_player_xy_rows: int
    duplicate_player_frame_rows: int
    duplicate_frame_rows: int
    out_of_bounds_player_rows: int
    speed_outlier_player_rows: int
    ball_missing_frames: int
    ball_detected_share: float
    non_monotonic_frame_jumps: int
    period_count_tracking: int
    dynamic_events_total: int
    dynamic_events_by_type: dict[str, int]
    phases_total: int
    frames_covered_by_phase: int
    phase_frame_coverage_share: float
    sync_detected_median_coord_err_m: float | None
    sync_extrapolated_median_coord_err_m: float | None
    bodypose_available: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _causal_trailing_poly_fit(
    taus: np.ndarray,
    vals: np.ndarray,
    degree: int,
) -> tuple[float, float]:
    """Fit `vals(tau) ~ c0 + c1*tau + 0.5*c2*tau^2` using strictly historical taus <= 0.

    Returns `(vel_at_0 = c1, accel_at_0 = c2)`.
    """
    m = len(taus)
    if m < 2:
        return 0.0, 0.0
    if degree >= 2 and m >= 4:
        design = np.column_stack((np.ones(m), taus, 0.5 * (taus ** 2)))
        coef, *_ = np.linalg.lstsq(design, vals, rcond=None)
        return float(coef[1]), float(coef[2])
    design = np.column_stack((np.ones(m), taus))
    coef, *_ = np.linalg.lstsq(design, vals, rcond=None)
    return float(coef[1]), 0.0


def _causal_differentiate_segment(
    coords: np.ndarray,
    seg_frames: np.ndarray,
    fps: float,
    window: int,
    polyorder: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal velocity and acceleration estimation using only observations <= t.

    Uses right-endpoint (`pos = win - 1`) Savitzky-Golay FIR filters for uniform 1-frame
    steps once sufficient trailing history (`>= 4` frames) exists, causal linear/finite-difference
    startup for the first 3 frames, and trailing Vandermonde least-squares over actual
    `tau = (frame_j - frame_k) / fps <= 0` when small frame gaps are present.
    """
    n = len(coords)
    vel = np.zeros(n, dtype=np.float64)
    acc = np.zeros(n, dtype=np.float64)
    if n < 2:
        return vel, acc

    dt = 1.0 / fps
    win = max(int(window), 2)
    deg = min(int(polyorder), 2)
    uniform = bool(np.all(np.diff(seg_frames) == 1))

    if uniform:
        # Startup frames k = 1, 2, 3 using strictly causal history [0..k]
        # k = 0 remains (0.0, 0.0)
        vel[1] = (coords[1] - coords[0]) / dt
        acc[1] = 0.0

        if n >= 3:
            if win >= 3:
                c_lin = savgol_coeffs(3, 1, deriv=1, delta=dt, pos=2, use="dot")
                vel[2] = float(np.dot(c_lin, coords[0:3]))
            else:
                vel[2] = (coords[2] - coords[1]) / dt
            acc[2] = (vel[2] - vel[1]) / dt

        if n >= 4:
            # Handle k in [3 .. min(n, win)-1] with growing causal window [0..k]
            for k in range(3, min(n, win)):
                w_k = k + 1
                d_k = min(deg, w_k - 1)
                c_v = savgol_coeffs(w_k, d_k, deriv=1, delta=dt, pos=k, use="dot")
                vel[k] = float(np.dot(c_v, coords[0 : k + 1]))
                if d_k >= 2:
                    c_a = savgol_coeffs(w_k, d_k, deriv=2, delta=dt, pos=k, use="dot")
                    acc[k] = float(np.dot(c_a, coords[0 : k + 1]))
                else:
                    acc[k] = (vel[k] - vel[k - 1]) / dt

        if n >= win and win >= 4:
            # Vectorized causal convolution for all k >= win - 1 using reversed FIR kernel
            d_w = min(deg, win - 1)
            c_v = savgol_coeffs(win, d_w, deriv=1, delta=dt, pos=win - 1, use="dot")
            vel[win - 1 :] = np.convolve(coords, c_v[::-1], mode="valid")
            if d_w >= 2:
                c_a = savgol_coeffs(win, d_w, deriv=2, delta=dt, pos=win - 1, use="dot")
                acc[win - 1 :] = np.convolve(coords, c_a[::-1], mode="valid")
            else:
                acc[win - 1 :] = (vel[win - 1 :] - vel[win - 2 : -1]) / dt
        elif n >= win and win < 4:
            d_w = min(1, win - 1)
            c_v = savgol_coeffs(win, d_w, deriv=1, delta=dt, pos=win - 1, use="dot")
            vel[win - 1 :] = np.convolve(coords, c_v[::-1], mode="valid")
            acc[win - 1 :] = (vel[win - 1 :] - vel[win - 2 : -1]) / dt
        return vel, acc

    # Non-uniform (gapped) contiguous segment: causal trailing regression on actual taus <= 0
    times = seg_frames.astype(np.float64) * dt
    for k in range(1, n):
        start = max(0, k - win + 1)
        taus = times[start : k + 1] - times[k]
        vals = coords[start : k + 1]
        m = len(taus)
        d_k = 2 if (deg >= 2 and m >= 4) else 1
        v_k, a_k = _causal_trailing_poly_fit(taus, vals, degree=d_k)
        vel[k] = v_k
        if d_k >= 2:
            acc[k] = a_k
        elif k >= 2:
            acc[k] = (vel[k] - vel[k - 1]) / max(times[k] - times[k - 1], 1e-6)
        else:
            acc[k] = 0.0
    return vel, acc


def compute_player_kinematics(
    players_df: pl.DataFrame,
    fps: float = 10.0,
    config: PreprocessingConfig | None = None,
) -> pl.DataFrame:
    """Compute strictly causal gap-aware velocity and acceleration per `(period, player_id)`.

    Velocities `(vx_raw, vy_raw)` and accelerations `(ax_raw, ay_raw)` at frame `t`
    use ONLY observations at `<= t` in raw pitch coordinates BEFORE any possession-based
    coordinate flipping so neither future frames nor turnovers introduce leakage or spikes.
    """
    cfg = config or PreprocessingConfig()
    if players_df.is_empty():
        return players_df.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("vx_raw"),
            pl.lit(0.0, dtype=pl.Float64).alias("vy_raw"),
            pl.lit(0.0, dtype=pl.Float64).alias("speed"),
            pl.lit(0.0, dtype=pl.Float64).alias("ax_raw"),
            pl.lit(0.0, dtype=pl.Float64).alias("ay_raw"),
            pl.lit(0.0, dtype=pl.Float64).alias("accel"),
            pl.lit(False, dtype=pl.Boolean).alias("is_speed_outlier"),
        )

    df = players_df.sort(["player_id", "period", "frame"])
    frames = df["frame"].to_numpy()
    periods = df["period"].fill_null(-1).to_numpy()
    pids = df["player_id"].to_numpy()
    xs = df["x"].to_numpy().astype(np.float64)
    ys = df["y"].to_numpy().astype(np.float64)

    n = len(frames)
    vx = np.full(n, np.nan, dtype=np.float64)
    vy = np.full(n, np.nan, dtype=np.float64)
    ax = np.full(n, np.nan, dtype=np.float64)
    ay = np.full(n, np.nan, dtype=np.float64)

    valid_xy = np.isfinite(xs) & np.isfinite(ys) & (periods >= 0)

    # Identify contiguous segments where player, period, valid XY, and small frame gap hold.
    same_entity = (pids[1:] == pids[:-1]) & (periods[1:] == periods[:-1])
    small_gap = (frames[1:] - frames[:-1] >= 1) & (
        frames[1:] - frames[:-1] <= cfg.max_frame_gap_for_velocity
    )
    both_valid = valid_xy[1:] & valid_xy[:-1]
    cont = same_entity & small_gap & both_valid

    i = 0
    while i < n:
        if not valid_xy[i]:
            i += 1
            continue
        j = i
        while j < n - 1 and cont[j]:
            j += 1
        seg_frames = frames[i : j + 1]
        vx[i : j + 1], ax[i : j + 1] = _causal_differentiate_segment(
            xs[i : j + 1], seg_frames, fps, cfg.smoothing_window_frames, cfg.smoothing_polyorder
        )
        vy[i : j + 1], ay[i : j + 1] = _causal_differentiate_segment(
            ys[i : j + 1], seg_frames, fps, cfg.smoothing_window_frames, cfg.smoothing_polyorder
        )
        i = j + 1

    speed = np.hypot(vx, vy)
    accel = np.hypot(ax, ay)
    is_outlier = np.where(np.isfinite(speed), speed > cfg.max_player_speed_mps, False)

    return df.with_columns(
        pl.Series("vx_raw", vx),
        pl.Series("vy_raw", vy),
        pl.Series("speed", speed),
        pl.Series("ax_raw", ax),
        pl.Series("ay_raw", ay),
        pl.Series("accel", accel),
        pl.Series("is_speed_outlier", is_outlier),
    )


def compute_ball_kinematics(
    frames_df: pl.DataFrame,
    fps: float = 10.0,
    config: PreprocessingConfig | None = None,
) -> pl.DataFrame:
    """Compute strictly causal gap-aware ball velocity and acceleration using only frames <= t."""
    cfg = config or PreprocessingConfig()
    if frames_df.is_empty():
        return frames_df.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("ball_vx_raw"),
            pl.lit(0.0, dtype=pl.Float64).alias("ball_vy_raw"),
            pl.lit(0.0, dtype=pl.Float64).alias("ball_speed"),
            pl.lit(0.0, dtype=pl.Float64).alias("ball_ax_raw"),
            pl.lit(0.0, dtype=pl.Float64).alias("ball_ay_raw"),
            pl.lit(0.0, dtype=pl.Float64).alias("ball_accel"),
        )

    df = frames_df.sort("frame")
    frames = df["frame"].to_numpy()
    periods = df["period"].fill_null(-1).to_numpy()
    bx = df["ball_x"].to_numpy().astype(np.float64)
    by = df["ball_y"].to_numpy().astype(np.float64)

    n = len(frames)
    vx = np.full(n, np.nan, dtype=np.float64)
    vy = np.full(n, np.nan, dtype=np.float64)
    ax = np.full(n, np.nan, dtype=np.float64)
    ay = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(bx) & np.isfinite(by) & (periods >= 0)

    cont = (
        (periods[1:] == periods[:-1])
        & (frames[1:] - frames[:-1] >= 1)
        & (frames[1:] - frames[:-1] <= cfg.max_frame_gap_for_velocity)
        & valid[1:]
        & valid[:-1]
    )

    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n - 1 and cont[j]:
            j += 1
        seg_frames = frames[i : j + 1]
        vx[i : j + 1], ax[i : j + 1] = _causal_differentiate_segment(
            bx[i : j + 1], seg_frames, fps, cfg.smoothing_window_frames, cfg.smoothing_polyorder
        )
        vy[i : j + 1], ay[i : j + 1] = _causal_differentiate_segment(
            by[i : j + 1], seg_frames, fps, cfg.smoothing_window_frames, cfg.smoothing_polyorder
        )
        i = j + 1

    ball_speed = np.hypot(vx, vy)
    ball_accel = np.hypot(ax, ay)
    return df.with_columns(
        pl.Series("ball_vx_raw", vx),
        pl.Series("ball_vy_raw", vy),
        pl.Series("ball_speed", ball_speed),
        pl.Series("ball_ax_raw", ax),
        pl.Series("ball_ay_raw", ay),
        pl.Series("ball_accel", ball_accel),
    )


def attach_phases_to_frames(
    frames_df: pl.DataFrame,
    phases_df: pl.DataFrame,
) -> pl.DataFrame:
    """Attach phase-of-play context (`phase_index`, `team_in_possession_phase_type`, etc.) to frames."""
    empty_cols = [
        pl.lit(None, dtype=pl.Int64).alias("phase_index"),
        pl.lit(None, dtype=pl.Int64).alias("phase_team_in_possession_id"),
        pl.lit(None, dtype=pl.String).alias("team_in_possession_phase_type"),
        pl.lit(None, dtype=pl.String).alias("team_out_of_possession_phase_type"),
        pl.lit(False, dtype=pl.Boolean).alias("is_in_play_phase"),
    ]
    if frames_df.is_empty() or phases_df.is_empty():
        return frames_df.with_columns(empty_cols)

    # Sort phases by frame_start and use asof join + end_frame verification
    p_cols = ["frame_start", "frame_end"]
    rename_map: dict[str, str] = {}
    if "index" in phases_df.columns:
        p_cols.append("index")
        rename_map["index"] = "phase_index"
    if "team_in_possession_id" in phases_df.columns:
        p_cols.append("team_in_possession_id")
        rename_map["team_in_possession_id"] = "phase_team_in_possession_id"
    if "team_in_possession_phase_type" in phases_df.columns:
        p_cols.append("team_in_possession_phase_type")
    if "team_out_of_possession_phase_type" in phases_df.columns:
        p_cols.append("team_out_of_possession_phase_type")

    p_clean = (
        phases_df.select(p_cols)
        .rename(rename_map)
        .filter(pl.col("frame_start").is_not_null() & pl.col("frame_end").is_not_null())
        .with_columns(pl.col("frame_start").cast(pl.Int32))
        .sort("frame_start")
    )
    if p_clean.is_empty():
        return frames_df.with_columns(empty_cols)

    joined = frames_df.sort("frame").join_asof(
        p_clean,
        left_on="frame",
        right_on="frame_start",
        strategy="backward",
    )
    in_phase = pl.col("frame_end").is_not_null() & (pl.col("frame") <= pl.col("frame_end"))

    out_exprs: list[pl.Expr] = [in_phase.alias("is_in_play_phase")]
    for col in (
        "phase_index",
        "phase_team_in_possession_id",
        "team_in_possession_phase_type",
        "team_out_of_possession_phase_type",
    ):
        if col in joined.columns:
            out_exprs.append(pl.when(in_phase).then(pl.col(col)).otherwise(None).alias(col))
        else:
            dtype = pl.Int64 if col in ("phase_index", "phase_team_in_possession_id") else pl.String
            out_exprs.append(pl.lit(None, dtype=dtype).alias(col))

    drop_cols = [c for c in ("frame_start", "frame_end") if c in joined.columns]
    return joined.with_columns(out_exprs).drop(drop_cols)


def normalize_tracking_direction(
    frames_df: pl.DataFrame,
    players_df: pl.DataFrame,
    metadata: MatchMetadata,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Normalize frame and player coordinates so the team in possession attacks left-to-right (+x).

    Raw coordinates are preserved as `(x_raw, y_raw, vx_raw, vy_raw)` and
    `(ball_x_raw, ball_y_raw, ball_vx_raw, ball_vy_raw)`. Normalized coordinates are
    written to `(x, y, vx, vy)` and `(ball_x, ball_y, ball_vx, ball_vy)`.
    """
    home_id = metadata.home_team_id
    away_id = metadata.away_team_id
    home_sides = metadata.home_team_side  # e.g. ('right_to_left', 'left_to_right')

    def _home_side_for_period(p: int | None) -> str | None:
        if p is None or p < 1 or p > len(home_sides):
            return None
        return home_sides[p - 1]

    def _opp_side(side: str | None) -> str | None:
        if side == "left_to_right":
            return "right_to_left"
        if side == "right_to_left":
            return "left_to_right"
        return None

    p1_home = _home_side_for_period(1)
    p2_home = _home_side_for_period(2)
    p1_away = _opp_side(p1_home)
    p2_away = _opp_side(p2_home)

    f = frames_df.with_columns(
        pl.when(pl.col("possession_group") == "home team")
        .then(pl.lit(home_id))
        .when(pl.col("possession_group") == "away team")
        .then(pl.lit(away_id))
        .otherwise(None)
        .alias("attacking_team_id"),
        pl.when(pl.col("possession_group") == "home team")
        .then(pl.lit(away_id))
        .when(pl.col("possession_group") == "away team")
        .then(pl.lit(home_id))
        .otherwise(None)
        .alias("defending_team_id"),
    ).with_columns(
        pl.when((pl.col("possession_group") == "home team") & (pl.col("period") == 1))
        .then(pl.lit(p1_home))
        .when((pl.col("possession_group") == "home team") & (pl.col("period") == 2))
        .then(pl.lit(p2_home))
        .when((pl.col("possession_group") == "away team") & (pl.col("period") == 1))
        .then(pl.lit(p1_away))
        .when((pl.col("possession_group") == "away team") & (pl.col("period") == 2))
        .then(pl.lit(p2_away))
        .otherwise(None)
        .alias("attacking_direction"),
    ).with_columns(
        pl.when(pl.col("attacking_direction") == "right_to_left")
        .then(-1.0)
        .when(pl.col("attacking_direction") == "left_to_right")
        .then(1.0)
        .otherwise(None)
        .alias("flip_sign")
    )

    # Preserve raw ball columns and compute normalized ball coords
    ball_exprs = [
        pl.col("ball_x").alias("ball_x_raw"),
        pl.col("ball_y").alias("ball_y_raw"),
        (pl.col("ball_x") * pl.col("flip_sign")).alias("ball_x_norm"),
        (pl.col("ball_y") * pl.col("flip_sign")).alias("ball_y_norm"),
        (pl.col("ball_vx_raw") * pl.col("flip_sign")).alias("ball_vx_norm"),
        (pl.col("ball_vy_raw") * pl.col("flip_sign")).alias("ball_vy_norm"),
    ]
    if "ball_ax_raw" in f.columns:
        ball_exprs.extend(
            [
                (pl.col("ball_ax_raw") * pl.col("flip_sign")).alias("ball_ax_norm"),
                (pl.col("ball_ay_raw") * pl.col("flip_sign")).alias("ball_ay_norm"),
            ]
        )
    f_norm = f.with_columns(ball_exprs)

    # Join player metadata (team_id, role, goalkeeper flag) + frame flip_sign/team roles
    meta_players = metadata.players.select(
        ["player_id", "team_id", "team_side", "short_name", "number", "role_acronym", "position_group", "is_goalkeeper"]
    )
    frame_ctx = f_norm.select(
        ["frame", "attacking_team_id", "defending_team_id", "attacking_direction", "flip_sign"]
    )

    p_exprs = [
        pl.col("x").alias("x_raw"),
        pl.col("y").alias("y_raw"),
        (pl.col("x") * pl.col("flip_sign")).alias("x_norm"),
        (pl.col("y") * pl.col("flip_sign")).alias("y_norm"),
        (pl.col("vx_raw") * pl.col("flip_sign")).alias("vx_norm"),
        (pl.col("vy_raw") * pl.col("flip_sign")).alias("vy_norm"),
        pl.when(pl.col("team_id") == pl.col("attacking_team_id"))
        .then(pl.lit("attacking"))
        .when(pl.col("team_id") == pl.col("defending_team_id"))
        .then(pl.lit("defending"))
        .otherwise(pl.lit("unknown"))
        .alias("team_role"),
    ]
    if "ax_raw" in players_df.columns:
        p_exprs.extend(
            [
                (pl.col("ax_raw") * pl.col("flip_sign")).alias("ax_norm"),
                (pl.col("ay_raw") * pl.col("flip_sign")).alias("ay_norm"),
            ]
        )

    p_norm = (
        players_df.join(meta_players, on="player_id", how="left")
        .join(frame_ctx, on="frame", how="left")
        .with_columns(p_exprs)
    )
    return f_norm, p_norm


def preprocess_match(
    frames_df: pl.DataFrame,
    players_df: pl.DataFrame,
    metadata: MatchMetadata,
    phases_df: pl.DataFrame | None = None,
    fps: float = 10.0,
    config: PreprocessingConfig | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Full Phase-2 preprocessing pipeline: kinematics, phase alignment, and direction normalization."""
    cfg = config or PreprocessingConfig()
    # Deduplicate any duplicate (frame, player_id) or frame rows while keeping deterministic order
    frames_clean = frames_df.unique(subset=["frame"], keep="first").sort("frame")
    players_clean = players_df.unique(subset=["frame", "player_id"], keep="first").sort(
        ["frame", "player_id"]
    )

    frames_kin = compute_ball_kinematics(frames_clean, fps=fps, config=cfg)
    players_kin = compute_player_kinematics(players_clean, fps=fps, config=cfg)

    if phases_df is not None and not phases_df.is_empty():
        frames_kin = attach_phases_to_frames(frames_kin, phases_df)
    else:
        frames_kin = attach_phases_to_frames(frames_kin, pl.DataFrame())

    return normalize_tracking_direction(frames_kin, players_kin, metadata)


def _compute_event_tracking_sync_errors(
    players_norm_df: pl.DataFrame,
    events_df: pl.DataFrame,
) -> tuple[float | None, float | None]:
    """Compare dynamic event `x_start`/`y_start` against normalized tracking `(x_norm, y_norm)`.

    Returns `(detected_median_error_m, extrapolated_median_error_m)`.
    """
    required = {"frame_start", "player_id", "x_start", "y_start"}
    if events_df.is_empty() or not required.issubset(set(events_df.columns)):
        return None, None
    if players_norm_df.is_empty() or "x_norm" not in players_norm_df.columns:
        return None, None

    ev = (
        events_df.select(["frame_start", "player_id", "x_start", "y_start"])
        .filter(
            pl.col("frame_start").is_not_null()
            & pl.col("player_id").is_not_null()
            & pl.col("x_start").is_not_null()
            & pl.col("y_start").is_not_null()
        )
        .with_columns(
            pl.col("frame_start").cast(pl.Int32).alias("frame"),
            pl.col("player_id").cast(pl.Int64),
        )
        .unique(subset=["frame", "player_id"], keep="first")
    )
    if ev.is_empty():
        return None, None

    trk = players_norm_df.select(
        ["frame", "player_id", "x_norm", "y_norm", "is_detected"]
    ).filter(pl.col("x_norm").is_not_null() & pl.col("y_norm").is_not_null())

    joined = ev.join(trk, on=["frame", "player_id"], how="inner")
    if joined.is_empty():
        return None, None

    joined = joined.with_columns(
        ((pl.col("x_start") - pl.col("x_norm")).pow(2) + (pl.col("y_start") - pl.col("y_norm")).pow(2))
        .sqrt()
        .alias("coord_err_m")
    )
    det = joined.filter(pl.col("is_detected") == True)["coord_err_m"]
    ext = joined.filter(pl.col("is_detected") == False)["coord_err_m"]

    det_med = float(det.median()) if len(det) > 0 else None
    ext_med = float(ext.median()) if len(ext) > 0 else None
    return det_med, ext_med


def audit_match_quality(
    metadata: MatchMetadata,
    frames_raw_df: pl.DataFrame,
    players_raw_df: pl.DataFrame,
    frames_norm_df: pl.DataFrame,
    players_norm_df: pl.DataFrame,
    events_df: pl.DataFrame,
    phases_df: pl.DataFrame,
    config: PreprocessingConfig | None = None,
    bodypose_available: bool = False,
) -> MatchQualityReport:
    """Compute a complete data quality and synchronization report for one match."""
    cfg = config or PreprocessingConfig()
    half_x = metadata.pitch_length / 2.0 + cfg.pitch_margin_m
    half_y = metadata.pitch_width / 2.0 + cfg.pitch_margin_m

    total_frames = len(frames_raw_df)
    active_frames = int(frames_raw_df.filter(pl.col("n_players") > 0).height)
    in_poss_frames = int(frames_raw_df.filter(pl.col("possession_group").is_not_null()).height)

    dup_frames = int(total_frames - frames_raw_df.unique(subset=["frame"]).height)
    dup_player_rows = int(
        len(players_raw_df) - players_raw_df.unique(subset=["frame", "player_id"]).height
    )

    frame_arr = frames_raw_df["frame"].to_numpy()
    non_mono = int(np.sum(np.diff(frame_arr) <= 0)) if len(frame_arr) > 1 else 0

    player_rows = len(players_norm_df)
    det_rows = int(players_norm_df.filter(pl.col("is_detected") == True).height)
    ext_rows = int(players_norm_df.filter(pl.col("is_detected") == False).height)
    det_share = det_rows / player_rows if player_rows > 0 else 0.0

    missing_xy = int(
        players_norm_df.filter(pl.col("x_raw").is_null() | pl.col("y_raw").is_null()).height
    )
    oob_rows = int(
        players_norm_df.filter(
            (pl.col("x_raw").abs() > half_x) | (pl.col("y_raw").abs() > half_y)
        ).height
    )
    speed_outliers = (
        int(players_norm_df.filter(pl.col("is_speed_outlier") == True).height)
        if "is_speed_outlier" in players_norm_df.columns
        else 0
    )

    ball_missing = int(
        frames_raw_df.filter(pl.col("ball_x").is_null() | pl.col("ball_y").is_null()).height
    )
    ball_det = int(frames_raw_df.filter(pl.col("ball_is_detected") == True).height)
    ball_det_share = ball_det / active_frames if active_frames > 0 else 0.0

    observed_players = int(players_norm_df["player_id"].n_unique()) if player_rows > 0 else 0
    period_count = int(frames_raw_df["period"].drop_nulls().n_unique())

    ev_counts: dict[str, int] = {}
    if not events_df.is_empty() and "event_type" in events_df.columns:
        vc = events_df.group_by("event_type").len()
        ev_counts = {str(r["event_type"]): int(r["len"]) for r in vc.iter_rows(named=True)}

    frames_in_phase = (
        int(frames_norm_df.filter(pl.col("is_in_play_phase") == True).height)
        if "is_in_play_phase" in frames_norm_df.columns
        else 0
    )
    phase_cov_share = frames_in_phase / active_frames if active_frames > 0 else 0.0

    det_err, ext_err = _compute_event_tracking_sync_errors(players_norm_df, events_df)

    return MatchQualityReport(
        match_id=metadata.match_id,
        status=metadata.status,
        pitch_length=metadata.pitch_length,
        pitch_width=metadata.pitch_width,
        total_frames=total_frames,
        active_frames=active_frames,
        in_possession_frames=in_poss_frames,
        metadata_players=metadata.players.height,
        observed_players=observed_players,
        player_frame_rows=player_rows,
        detected_player_frames=det_rows,
        extrapolated_player_frames=ext_rows,
        player_detected_share=det_share,
        missing_player_xy_rows=missing_xy,
        duplicate_player_frame_rows=dup_player_rows,
        duplicate_frame_rows=dup_frames,
        out_of_bounds_player_rows=oob_rows,
        speed_outlier_player_rows=speed_outliers,
        ball_missing_frames=ball_missing,
        ball_detected_share=ball_det_share,
        non_monotonic_frame_jumps=non_mono,
        period_count_tracking=period_count,
        dynamic_events_total=events_df.height,
        dynamic_events_by_type=ev_counts,
        phases_total=phases_df.height,
        frames_covered_by_phase=frames_in_phase,
        phase_frame_coverage_share=phase_cov_share,
        sync_detected_median_coord_err_m=det_err,
        sync_extrapolated_median_coord_err_m=ext_err,
        bodypose_available=bodypose_available,
    )
