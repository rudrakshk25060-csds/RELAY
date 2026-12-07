"""Leakage-free research validation, baselines, calibration, ablations, and sensitivity analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from relay.config import RelayConfig
from relay.exposure import compute_spatial_danger_score, match_exploitation_labels
from relay.handovers import _apply_edge_hysteresis


@dataclass
class ModelEvalResult:
    """Out-of-fold evaluation metrics and confidence intervals for one model."""

    model_name: str
    n_samples: int
    n_positives: int
    base_rate: float
    pr_auc: float
    pr_auc_ci95: tuple[float, float]
    roc_auc: float
    roc_auc_ci95: tuple[float, float]
    brier_score: float
    brier_skill_score: float
    bss_ci95: tuple[float, float]
    ece: float
    quantile_ece: float
    equal_width_ece: float
    threshold: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]
    calibration_bins: list[dict[str, float]]
    quantile_calibration_bins: list[dict[str, float]]
    oof_probs: np.ndarray
    oof_targets: np.ndarray
    fold_ids: np.ndarray
    per_fold: list[dict[str, Any]]
    n_matches: int
    n_boot: int


def build_causal_window_features(
    windows_df: pl.DataFrame,
    attacker_states_df: pl.DataFrame,
    frames_norm_df: pl.DataFrame,
    players_norm_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> pl.DataFrame:
    """Extract strictly causal features available at `frame_start` (zero future leakage).

    Never uses `frame_end`, total `gap_duration`, `restored`, or `handover_type`
    which depend on future events after `frame_start`.
    """
    if windows_df.is_empty():
        return pl.DataFrame()

    # Team compactness at each frame across defending outfield players
    def_players = players_norm_df.filter(
        (pl.col("team_role") == "defending")
        & pl.col("x_norm").is_not_null()
        & pl.col("y_norm").is_not_null()
    )
    if "is_goalkeeper" in def_players.columns:
        def_players = def_players.filter(pl.col("is_goalkeeper") == False)

    compact_df = def_players.group_by("frame").agg(
        [
            (pl.col("x_norm").max() - pl.col("x_norm").min()).alias("def_length_m"),
            (pl.col("y_norm").max() - pl.col("y_norm").min()).alias("def_width_m"),
            pl.col("x_norm").std().fill_null(0.0).alias("def_x_std_m"),
            pl.col("y_norm").std().fill_null(0.0).alias("def_y_std_m"),
            pl.col("x_norm").mean().alias("def_centroid_x"),
            pl.col("y_norm").mean().alias("def_centroid_y"),
        ]
    )

    # Attacker speed (and causal acceleration when present) at frame_start
    att_vel_cols = [
        pl.col("frame").alias("frame_start"),
        pl.col("player_id").alias("attacker_id"),
        pl.col("vx_norm").fill_null(0.0).alias("attacker_vx_start"),
        pl.col("vy_norm").fill_null(0.0).alias("attacker_vy_start"),
        pl.col("speed").fill_null(0.0).alias("attacker_speed_start"),
    ]
    if "ax_norm" in players_norm_df.columns:
        att_vel_cols.extend(
            [
                pl.col("ax_norm").fill_null(0.0).alias("attacker_ax_start"),
                pl.col("ay_norm").fill_null(0.0).alias("attacker_ay_start"),
                pl.col("accel").fill_null(0.0).alias("attacker_accel_start"),
            ]
        )
    att_vel = players_norm_df.filter(pl.col("team_role") == "attacking").select(att_vel_cols)

    # Start-frame attacker state + 5-frame (0.5s) causal lookback coverage score
    att_start = attacker_states_df.select(
        [
            pl.col("frame").alias("frame_start"),
            "attacker_id",
            "is_ball_carrier",
            "attacker_x",
            "attacker_y",
            "ball_x",
            "ball_y",
            "attacker_detected",
            "primary_defender_detected",
            "n_covering_defenders",
            "max_coverage_score",
            "best_delta_t_s",
            "best_tti_s",
            "nearest_defender_dist_m",
            "min_simple_tti_s",
            "defending_phase",
        ]
    ).rename(
        {
            "attacker_x": "attacker_x_start",
            "attacker_y": "attacker_y_start",
            "ball_x": "ball_x_start",
            "ball_y": "ball_y_start",
            "n_covering_defenders": "n_covering_at_start",
            "max_coverage_score": "max_cov_score_start",
            "best_delta_t_s": "best_delta_t_start_s",
            "best_tti_s": "best_tti_start_s",
            "min_simple_tti_s": "min_simple_tti_start_s",
            "nearest_defender_dist_m": "nearest_dist_start_m_exact",
        }
    )

    att_prev5 = attacker_states_df.select(
        [
            (pl.col("frame") + 5).alias("frame_start"),
            "attacker_id",
            pl.col("max_coverage_score").alias("max_cov_score_prev5"),
        ]
    )

    # Track whether attacker & primary defender were detected across the trailing 5 frames [t0-4 .. t0]
    det_over_cols = (
        ["attacker_id", "period"]
        if "period" in attacker_states_df.columns
        else ["attacker_id"]
    )
    att_hist_det = (
        attacker_states_df.sort([*det_over_cols, "frame"])
        .with_columns(
            (
                pl.col("attacker_detected").fill_null(False)
                & pl.col("primary_defender_detected").fill_null(False)
            )
            .cast(pl.Int8)
            .rolling_min(window_size=5, min_samples=1)
            .over(det_over_cols)
            .cast(pl.Boolean)
            .alias("both_detected_hist5")
        )
        .select([pl.col("frame").alias("frame_start"), "attacker_id", "both_detected_hist5"])
    )

    # Backup defender TTI (2nd best defender at frame_start) from sparse edges
    if not edges_df.is_empty():
        edges_ranked = (
            edges_df.sort(["frame", "attacker_id", "tti_defender_s"])
            .with_columns(
                pl.col("tti_defender_s")
                .rank(method="ordinal")
                .over(["frame", "attacker_id"])
                .alias("tti_rank")
            )
            .filter(pl.col("tti_rank") == 2)
            .select(
                [
                    pl.col("frame").alias("frame_start"),
                    "attacker_id",
                    pl.col("tti_defender_s").alias("backup_tti_start_s"),
                ]
            )
        )
    else:
        edges_ranked = pl.DataFrame(
            schema={
                "frame_start": pl.Int32,
                "attacker_id": pl.Int64,
                "backup_tti_start_s": pl.Float64,
            }
        )

    # Select causal columns from windows_df (explicitly exclude future leakage columns!)
    base_cols = [
        c
        for c in (
            "match_id",
            "period",
            "defending_team_id",
            "frame_start",
            "attacker_id",
            "outgoing_defender_id",
            "is_conceded_space",
            "is_set_play",
            "pass_received_within_horizon",
            "pass_targeted_within_horizon",
            "handover_type",
        )
        if c in windows_df.columns
    ]
    df = windows_df.select(base_cols).unique(subset=["match_id", "frame_start", "attacker_id"], keep="first")

    df = (
        df.join(att_start, on=["frame_start", "attacker_id"], how="left")
        .join(att_prev5, on=["frame_start", "attacker_id"], how="left")
        .join(att_hist_det, on=["frame_start", "attacker_id"], how="left")
        .join(att_vel, on=["frame_start", "attacker_id"], how="left")
        .join(compact_df, left_on="frame_start", right_on="frame", how="left")
        .join(edges_ranked, on=["frame_start", "attacker_id"], how="left")
    )

    # Exact causal spatial & closing-speed features at frame_start across all defending outfielders
    frame_dtype = df.schema["frame_start"]
    target_frames = df.select(pl.col("frame_start").unique())
    def_cols = [
        pl.col("frame").cast(frame_dtype).alias("frame_start"),
        pl.col("x_norm").alias("def_x"),
        pl.col("y_norm").alias("def_y"),
    ]
    if "vx_norm" in def_players.columns and "vy_norm" in def_players.columns:
        def_cols.extend(
            [
                pl.col("vx_norm").fill_null(0.0).alias("def_vx"),
                pl.col("vy_norm").fill_null(0.0).alias("def_vy"),
            ]
        )
    else:
        def_cols.extend([pl.lit(0.0).alias("def_vx"), pl.lit(0.0).alias("def_vy")])

    def_sub = def_players.select(def_cols).join(target_frames, on="frame_start", how="semi")

    if not def_sub.is_empty():
        pair_df = (
            df.select(
                [
                    "frame_start",
                    "attacker_id",
                    "attacker_x_start",
                    "attacker_y_start",
                    "attacker_vx_start",
                    "attacker_vy_start",
                ]
            )
            .filter(pl.col("attacker_x_start").is_not_null() & pl.col("attacker_y_start").is_not_null())
            .join(def_sub, on="frame_start", how="inner")
            .with_columns(
                (pl.col("attacker_x_start") - pl.col("def_x")).alias("_dx_da"),
                (pl.col("attacker_y_start") - pl.col("def_y")).alias("_dy_da"),
            )
            .with_columns(
                (pl.col("_dx_da").pow(2) + pl.col("_dy_da").pow(2)).sqrt().alias("_def_att_dist"),
            )
            .with_columns(
                pl.when(pl.col("_def_att_dist") > 1e-6)
                .then(
                    (
                        (pl.col("def_vx") - pl.col("attacker_vx_start").fill_null(0.0)) * pl.col("_dx_da")
                        + (pl.col("def_vy") - pl.col("attacker_vy_start").fill_null(0.0)) * pl.col("_dy_da")
                    )
                    / pl.col("_def_att_dist")
                )
                .otherwise(0.0)
                .alias("_closing_speed"),
                pl.col("_def_att_dist")
                .rank(method="ordinal")
                .over(["frame_start", "attacker_id"])
                .alias("_dist_rank"),
            )
        )
        def1_df = pair_df.filter(pl.col("_dist_rank") == 1).select(
            [
                "frame_start",
                "attacker_id",
                pl.col("_closing_speed").alias("nearest_def_closing_speed_mps"),
            ]
        )
        def2_df = pair_df.filter(pl.col("_dist_rank") == 2).select(
            [
                "frame_start",
                "attacker_id",
                pl.col("_def_att_dist").alias("second_nearest_dist_start_m"),
            ]
        )
        ball_sub = (
            frames_norm_df.filter(pl.col("ball_x_norm").is_not_null() & pl.col("ball_y_norm").is_not_null())
            .select(
                [
                    pl.col("frame").cast(frame_dtype).alias("frame_start"),
                    "ball_x_norm",
                    "ball_y_norm",
                ]
            )
            .join(target_frames, on="frame_start", how="semi")
        )
        ball_press_df = (
            def_sub.join(ball_sub, on="frame_start", how="inner")
            .with_columns(
                ((pl.col("ball_x_norm") - pl.col("def_x")).pow(2) + (pl.col("ball_y_norm") - pl.col("def_y")).pow(2))
                .sqrt()
                .alias("_ball_def_dist")
            )
            .group_by("frame_start")
            .agg(pl.col("_ball_def_dist").min().alias("ball_pressure_dist_m"))
        )
        df = (
            df.join(def1_df, on=["frame_start", "attacker_id"], how="left")
            .join(def2_df, on=["frame_start", "attacker_id"], how="left")
            .join(ball_press_df, on="frame_start", how="left")
        )
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("nearest_def_closing_speed_mps"),
            pl.lit(None, dtype=pl.Float64).alias("second_nearest_dist_start_m"),
            pl.lit(None, dtype=pl.Float64).alias("ball_pressure_dist_m"),
        )

    # Compute causal derived metrics at frame_start
    danger_start = compute_spatial_danger_score(
        attacker_x=df["attacker_x_start"].fill_null(0.0).to_numpy(),
        attacker_y=df["attacker_y_start"].fill_null(0.0).to_numpy(),
        ball_x=df["ball_x_start"].fill_null(0.0).to_numpy(),
        ball_y=df["ball_y_start"].fill_null(0.0).to_numpy(),
        best_delta_t_s=df["best_delta_t_start_s"].fill_null(0.0).to_numpy(),
        pitch_length=pitch_length,
        pitch_width=pitch_width,
    )

    half_len = float(pitch_length) / 2.0
    df = df.with_columns(
        pl.Series("danger_score_start", danger_start),
        (
            (pl.col("attacker_x_start") - pl.col("ball_x_start")).pow(2)
            + (pl.col("attacker_y_start") - pl.col("ball_y_start")).pow(2)
        )
        .sqrt()
        .alias("ball_to_att_dist_m"),
        (
            (pl.lit(half_len) - pl.col("attacker_x_start")).pow(2)
            + pl.col("attacker_y_start").pow(2)
        )
        .sqrt()
        .alias("att_dist_to_goal_m"),
        (
            (pl.col("attacker_x_start") - pl.col("def_centroid_x")).pow(2)
            + (pl.col("attacker_y_start") - pl.col("def_centroid_y")).pow(2)
        )
        .sqrt()
        .alias("att_to_def_centroid_dist_m"),
        (pl.col("max_cov_score_prev5") - pl.col("max_cov_score_start"))
        .fill_null(0.0)
        .alias("coverage_drop_05s"),
        (pl.col("n_covering_at_start") == 0).cast(pl.Float64).alias("is_exposed_at_start"),
        (pl.col("attacker_x_start") - pl.col("ball_x_start")).alias("dx_ahead_of_ball_m"),
        (pl.col("attacker_detected") & pl.col("primary_defender_detected")).alias("both_detected_start"),
        pl.col("both_detected_hist5").fill_null(False).alias("both_detected_hist5"),
        ((pl.col("attacker_x_start") < -10.0) & (pl.col("attacker_x_start") < pl.col("ball_x_start") - 8.0))
        .fill_null(False)
        .alias("is_conceded_space_start"),
    )
    return df


def build_causal_prediction_cohort(
    attacker_states_df: pl.DataFrame,
    frames_norm_df: pl.DataFrame,
    players_norm_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    events_df: pl.DataFrame | None = None,
    match_id: int | None = None,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    config: RelayConfig | None = None,
    min_landmark_spacing_frames: int = 20,
    exclude_conceded_space_at_start: bool = True,
) -> pl.DataFrame:
    """Construct a strictly causal prospective prediction cohort at landmark time `t0 = frame_start`.

    Unlike retrospective handover events, sample inclusion here depends EXCLUSIVELY on
    information observed at or before `t0`:
    1. Continuous defending possession sequence (`period`, `defending_team_id` constant,
       frame step `<= max_interruption_gap_s`).
    2. Prior effective coverage for at least `min_prior_coverage_s` frames `[t0 - L .. t0 - 1]`.
    3. Causal transition trigger at `t0`:
       - `coverage_release`: hysteretic effective coverage drops to 0 at `t0`
       - `overlap_onset`: a 2nd effective defender joins at `t0` (`n_eff(t0) >= 2`, `n_eff(t0-1) == 1`)
       - `covered_switch`: primary effective defender changes while `n_eff(t0) >= 1`
    4. Eligibility evaluated strictly at `t0` (`is_ball_carrier == False`, not set play,
       and `is_conceded_space_start == False` if `exclude_conceded_space_at_start=True`).
    5. Causal forward cooldown (`min_landmark_spacing_frames`, default 20 frames = 2.0s)
       per `(match_id, attacker_id)` so outcome horizons `[t0, t0 + 2.0s]` do not overlap.

    Future event data (`events_df`) is used ONLY after cohort & feature construction to
    attach the outcome label `pass_received_within_horizon` in `[t0, t0 + horizon_s]`.
    """
    cfg = config or RelayConfig()
    fps = float(cfg.data.tracking_fps)
    dt = 1.0 / fps
    min_prior_f = max(1, int(round(cfg.handover.min_prior_coverage_s * fps)))
    max_interrupt_f = max(1, int(round(cfg.handover.max_interruption_gap_s * fps)))

    if attacker_states_df.is_empty() or frames_norm_df.is_empty():
        return pl.DataFrame()

    # Apply strictly causal forward edge hysteresis
    hyst_edges = _apply_edge_hysteresis(
        edges_df,
        enter_threshold=cfg.coverage.coverage_score_threshold,
        exit_threshold=cfg.coverage.hysteresis_exit_threshold,
        max_frame_gap=max_interrupt_f,
    )
    eff_edges = hyst_edges.filter(pl.col("is_effective_hyst") == True)
    eff_map: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for row in eff_edges.iter_rows(named=True):
        key = (int(row["frame"]), int(row["attacker_id"]))
        eff_map.setdefault(key, []).append((int(row["defender_id"]), float(row["coverage_score"])))
    for lst in eff_map.values():
        lst.sort(key=lambda item: item[1], reverse=True)

    frame_def_team: dict[int, int | None] = {
        int(r["frame"]): r["defending_team_id"]
        for r in frames_norm_df.select(["frame", "defending_team_id"]).iter_rows(named=True)
    }

    att_sorted = attacker_states_df.sort(["attacker_id", "period", "frame"])
    landmark_rows: list[dict[str, Any]] = []

    for part in att_sorted.partition_by("attacker_id", maintain_order=True):
        rows = part.to_dicts()
        if not rows:
            continue
        aid = int(rows[0]["attacker_id"])

        prev_fr: int | None = None
        prev_period: int | None = None
        prev_def_tid: int | None = None
        cover_streak = 0
        prev_n_eff = 0
        prev_primary_def: int | None = None
        last_landmark_frame: int | None = None

        for r in rows:
            fr = int(r["frame"])
            per = r["period"]
            def_tid = frame_def_team.get(fr)

            same_seq = (
                prev_fr is not None
                and per == prev_period
                and def_tid == prev_def_tid
                and (fr - prev_fr) <= max_interrupt_f
            )
            if not same_seq:
                cover_streak = 0
                prev_n_eff = 0
                prev_primary_def = None
                last_landmark_frame = None

            eff_list = eff_map.get((fr, aid), [])
            n_eff = len(eff_list)
            cur_primary: int | None = None
            if eff_list:
                eff_defs = {d for d, _ in eff_list}
                best_def, best_score = eff_list[0]
                if prev_primary_def is not None and prev_primary_def in eff_defs:
                    old_score = next(s for d, s in eff_list if d == prev_primary_def)
                    if best_def != prev_primary_def and (best_score - old_score) > 0.10:
                        cur_primary = best_def
                    else:
                        cur_primary = prev_primary_def
                else:
                    cur_primary = best_def

            # Determine causal landmark trigger using ONLY past streak [t0-L..t0-1] & current t0
            trigger: str | None = None
            if same_seq and cover_streak >= min_prior_f:
                if n_eff == 0:
                    trigger = "coverage_release"
                elif n_eff >= 2 and prev_n_eff == 1:
                    trigger = "overlap_onset"
                elif prev_primary_def is not None and cur_primary is not None and cur_primary != prev_primary_def:
                    trigger = "covered_switch"

            if trigger is not None:
                is_bc = bool(r.get("is_ball_carrier"))
                phase = r.get("defending_phase")
                is_sp = (phase == "defending_set_play")
                ax0 = float(r["attacker_x"])
                bx0 = float(r["ball_x"])
                is_conc0 = (ax0 < -10.0) and (ax0 < bx0 - 8.0)

                cooldown_ok = (
                    min_landmark_spacing_frames <= 0
                    or last_landmark_frame is None
                    or (fr - last_landmark_frame) >= min_landmark_spacing_frames
                )
                eligible = (
                    (not is_bc)
                    and (not is_sp)
                    and (not exclude_conceded_space_at_start or not is_conc0)
                    and cooldown_ok
                )
                if eligible:
                    landmark_rows.append(
                        {
                            "match_id": match_id,
                            "period": per,
                            "defending_team_id": def_tid,
                            "frame_start": fr,
                            "attacker_id": aid,
                            "outgoing_defender_id": prev_primary_def,
                            "landmark_type": trigger,
                            "prior_cover_duration_s": cover_streak * dt,
                            "is_set_play": is_sp,
                            "is_conceded_space": is_conc0,
                        }
                    )
                    last_landmark_frame = fr

            # Update causal state for next frame t0 + 1
            if n_eff >= 1:
                cover_streak += 1
            else:
                cover_streak = 0
            prev_n_eff = n_eff
            prev_primary_def = cur_primary
            prev_fr = fr
            prev_period = per
            prev_def_tid = def_tid

    if not landmark_rows:
        return pl.DataFrame()

    landmarks_df = pl.DataFrame(landmark_rows).sort(["frame_start", "attacker_id"])
    causal_df = build_causal_window_features(
        windows_df=landmarks_df,
        attacker_states_df=attacker_states_df,
        frames_norm_df=frames_norm_df,
        players_norm_df=players_norm_df,
        edges_df=edges_df,
        pitch_length=pitch_length,
        pitch_width=pitch_width,
    )
    # Re-attach causal landmark metadata & attach forward outcome label strictly last
    causal_df = causal_df.join(
        landmarks_df.select(["frame_start", "attacker_id", "landmark_type", "prior_cover_duration_s"]),
        on=["frame_start", "attacker_id"],
        how="left",
    )
    return match_exploitation_labels(
        causal_df,
        events_df,
        fps=fps,
        horizon_s=cfg.exposure.exploitation_horizon_s,
    )


def compute_brier_skill_score(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Compute Brier Skill Score (BSS) relative to the climatological base-rate predictor.

    BSS = 1 - BS_model / BS_ref, where BS_ref predicts constant sample prevalence p_bar.
    A constant predictor equal to p_bar scores exactly 0.0.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if len(yt) == 0:
        return 0.0
    p_bar = float(np.mean(yt))
    brier_ref = p_bar * (1.0 - p_bar)
    if brier_ref <= 1e-12:
        return 0.0
    brier_model = float(np.mean((yt - yp) ** 2))
    return float(1.0 - (brier_model / brier_ref))


def compute_quantile_calibration_stats(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute equal-count (quantile-binned) ECE and reliability curve stats.

    Quantile binning avoids collapsing 99%+ of predictions into a single [0, 0.1)
    bin in rare-event settings (~1.7% positive rate). Handles probability ties cleanly.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    n = len(yt)
    if n == 0:
        return 0.0, []

    n_unique = int(np.unique(yp).size)
    if n_unique <= 1:
        bin_ids = np.zeros(n, dtype=int)
    else:
        q = min(n_bins, n_unique)
        try:
            codes = pd.qcut(yp, q=q, labels=False, duplicates="drop")
            bin_ids = np.asarray(codes, dtype=float)
            if np.isnan(bin_ids).any():
                bin_ids = np.zeros(n, dtype=int)
            else:
                bin_ids = bin_ids.astype(int)
        except ValueError:
            bin_ids = np.zeros(n, dtype=int)

    ece = 0.0
    bins: list[dict[str, float]] = []
    for b_idx, b_val in enumerate(sorted(np.unique(bin_ids).tolist())):
        mask = bin_ids == b_val
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        probs_b = yp[mask]
        mean_p = float(np.mean(probs_b))
        mean_y = float(np.mean(yt[mask]))
        se = float(np.sqrt(max(mean_y * (1.0 - mean_y), 0.0) / cnt))
        ece += (cnt / n) * abs(mean_p - mean_y)
        bins.append(
            {
                "bin_index": int(b_idx),
                "bin_low": float(np.min(probs_b)),
                "bin_high": float(np.max(probs_b)),
                "count": cnt,
                "mean_pred": mean_p,
                "empirical_rate": mean_y,
                "abs_gap": float(abs(mean_p - mean_y)),
                "ci95_low": float(max(0.0, mean_y - 1.96 * se)),
                "ci95_high": float(min(1.0, mean_y + 1.96 * se)),
            }
        )
    return float(ece), bins


def compute_calibration_stats(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute equal-width Expected Calibration Error (ECE) and binned reliability curve."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_p = float(np.mean(y_prob[mask]))
        mean_y = float(np.mean(y_true[mask]))
        ece += (cnt / max(n, 1)) * abs(mean_p - mean_y)
        bins.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": cnt,
                "mean_pred": mean_p,
                "empirical_rate": mean_y,
            }
        )
    return float(ece), bins


def match_cluster_bootstrap_ci(
    groups: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster-bootstrap 95% CIs by resampling complete matches with replacement.

    Preserves within-match temporal and tactical dependence across windows/landmarks
    rather than treating rows from the same match as i.i.d. observations.
    """
    grp = np.asarray(groups)
    yt_all = np.asarray(y_true, dtype=int)
    yp_all = np.asarray(y_prob, dtype=np.float64)

    unique_clusters = np.unique(grp)
    n_matches = len(unique_clusters)
    cluster_y = [yt_all[grp == c] for c in unique_clusters]
    cluster_p = [yp_all[grp == c] for c in unique_clusters]

    point_pr = (
        float(average_precision_score(yt_all, yp_all))
        if len(np.unique(yt_all)) >= 2
        else 0.0
    )
    point_roc = (
        float(roc_auc_score(yt_all, yp_all))
        if len(np.unique(yt_all)) >= 2
        else 0.5
    )
    point_bss = compute_brier_skill_score(yt_all, yp_all)

    if n_matches < 2 or n_boot <= 0:
        return {
            "pr_auc_ci95": (point_pr, point_pr),
            "roc_auc_ci95": (point_roc, point_roc),
            "bss_ci95": (point_bss, point_bss),
            "n_matches": int(n_matches),
            "n_boot": int(n_boot),
            "seed": int(seed),
        }

    rng = np.random.default_rng(seed)
    pr_vals: list[float] = []
    roc_vals: list[float] = []
    bss_vals: list[float] = []

    for _ in range(n_boot):
        chosen = rng.integers(0, n_matches, size=n_matches)
        yt = np.concatenate([cluster_y[i] for i in chosen])
        yp = np.concatenate([cluster_p[i] for i in chosen])
        bss_vals.append(compute_brier_skill_score(yt, yp))
        if len(np.unique(yt)) >= 2:
            pr_vals.append(float(average_precision_score(yt, yp)))
            roc_vals.append(float(roc_auc_score(yt, yp)))

    def _pct_ci(vals: list[float], fallback: float) -> tuple[float, float]:
        if not vals:
            return (fallback, fallback)
        return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))

    return {
        "pr_auc_ci95": _pct_ci(pr_vals, point_pr),
        "roc_auc_ci95": _pct_ci(roc_vals, point_roc),
        "bss_ci95": _pct_ci(bss_vals, point_bss),
        "n_matches": int(n_matches),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def _build_estimator_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    estimator_kind: str = "logistic",
    random_state: int = 42,
) -> Pipeline:
    """Construct the fold-local preprocessing and classifier pipeline."""
    transformers = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )

    pre = ColumnTransformer(transformers=transformers)
    if estimator_kind == "logistic":
        clf = LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=random_state,
        )
    elif estimator_kind == "hgbt":
        clf = HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=120,
            learning_rate=0.05,
            min_samples_leaf=50,
            l2_regularization=2.0,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported estimator_kind={estimator_kind!r}")
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate_group_cv_model(
    df: pl.DataFrame,
    model_name: str,
    numeric_features: list[str],
    categorical_features: list[str] | None = None,
    target_col: str = "pass_received_within_horizon",
    group_col: str = "match_id",
    estimator_kind: str = "logistic",
    n_splits: int = 5,
    random_state: int = 42,
    n_boot: int = 1000,
) -> ModelEvalResult:
    """Evaluate a baseline or RELAY model using strict match-level GroupKFold CV.

    Guarantees zero match overlap between training and validation folds so
    consecutive frames/windows from the same match never leak across train/test.
    All preprocessing, model parameters, and operating probability thresholds are
    fit strictly inside each training fold and applied to held-out OOF rows.
    """
    cat_cols = categorical_features or []
    pdf = df.select(
        list(dict.fromkeys([group_col, target_col, *numeric_features, *cat_cols]))
    ).to_pandas()

    y = pdf[target_col].astype(int).to_numpy()
    groups = pdf[group_col].to_numpy()
    unique_groups = np.unique(groups)
    k = min(n_splits, len(unique_groups))
    if k < 2:
        raise ValueError(f"Need at least 2 distinct `{group_col}` groups for CV, got {len(unique_groups)}.")

    gkf = GroupKFold(n_splits=k)
    oof_probs = np.zeros(len(pdf), dtype=np.float64)
    fold_ids = np.full(len(pdf), -1, dtype=int)
    oof_preds_infold = np.zeros(len(pdf), dtype=int)
    fold_thresholds: list[float] = []
    per_fold: list[dict[str, Any]] = []

    X_all = pdf[[*numeric_features, *cat_cols]]

    for fold_id, (train_idx, test_idx) in enumerate(gkf.split(X_all, y, groups=groups)):
        # Verify zero group leakage explicitly
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), "Group leakage detected!"
        pipe = _build_estimator_pipeline(
            numeric_features=numeric_features,
            categorical_features=cat_cols,
            estimator_kind=estimator_kind,
            random_state=random_state,
        )
        pipe.fit(X_all.iloc[train_idx], y[train_idx])

        # Threshold calibrated strictly inside training fold (no validation/OOF leakage)
        train_probs = pipe.predict_proba(X_all.iloc[train_idx])[:, 1]
        fold_thr = float(np.quantile(train_probs, 0.90))
        fold_thresholds.append(fold_thr)

        test_probs = pipe.predict_proba(X_all.iloc[test_idx])[:, 1]
        oof_probs[test_idx] = test_probs
        fold_ids[test_idx] = int(fold_id)
        oof_preds_infold[test_idx] = (test_probs >= fold_thr).astype(int)

        y_fold = y[test_idx]
        n_pos_fold = int(np.sum(y_fold))
        has_both_classes = 0 < n_pos_fold < len(y_fold)
        fold_q_ece, _ = compute_quantile_calibration_stats(y_fold, test_probs)
        fold_ew_ece, _ = compute_calibration_stats(y_fold, test_probs)
        test_matches_list = [
            int(m) if isinstance(m, (int, np.integer)) else str(m)
            for m in np.unique(groups[test_idx])
        ]
        per_fold.append(
            {
                "fold_id": int(fold_id),
                "test_matches": sorted(test_matches_list),
                "n_samples": int(len(test_idx)),
                "n_positives": n_pos_fold,
                "base_rate": float(np.mean(y_fold)),
                "train_top_decile_threshold": fold_thr,
                "pr_auc": float(average_precision_score(y_fold, test_probs)) if has_both_classes else float("nan"),
                "roc_auc": float(roc_auc_score(y_fold, test_probs)) if has_both_classes else float("nan"),
                "brier_score": float(brier_score_loss(y_fold, test_probs)),
                "brier_skill_score": compute_brier_skill_score(y_fold, test_probs),
                "quantile_ece": fold_q_ece,
                "equal_width_ece": fold_ew_ece,
            }
        )

    assert np.all(fold_ids >= 0), "Unassigned OOF rows detected!"

    pr_auc = float(average_precision_score(y, oof_probs))
    roc_auc = float(roc_auc_score(y, oof_probs))
    brier = float(brier_score_loss(y, oof_probs))
    bss = compute_brier_skill_score(y, oof_probs)
    q_ece, q_cal_bins = compute_quantile_calibration_stats(y, oof_probs)
    ew_ece, _ = compute_calibration_stats(y, oof_probs)

    ci_stats = match_cluster_bootstrap_ci(
        groups=groups,
        y_true=y,
        y_prob=oof_probs,
        n_boot=n_boot,
        seed=random_state,
    )

    mean_thr = float(np.mean(fold_thresholds)) if fold_thresholds else 0.0
    cm = confusion_matrix(y, oof_preds_infold).tolist()

    return ModelEvalResult(
        model_name=model_name,
        n_samples=len(y),
        n_positives=int(np.sum(y)),
        base_rate=float(np.mean(y)),
        pr_auc=pr_auc,
        pr_auc_ci95=ci_stats["pr_auc_ci95"],
        roc_auc=roc_auc,
        roc_auc_ci95=ci_stats["roc_auc_ci95"],
        brier_score=brier,
        brier_skill_score=bss,
        bss_ci95=ci_stats["bss_ci95"],
        ece=q_ece,
        quantile_ece=q_ece,
        equal_width_ece=ew_ece,
        threshold=mean_thr,
        precision=float(precision_score(y, oof_preds_infold, zero_division=0)),
        recall=float(recall_score(y, oof_preds_infold, zero_division=0)),
        f1=float(f1_score(y, oof_preds_infold, zero_division=0)),
        confusion_matrix=cm,
        calibration_bins=q_cal_bins,
        quantile_calibration_bins=q_cal_bins,
        oof_probs=oof_probs,
        oof_targets=y,
        fold_ids=fold_ids,
        per_fold=per_fold,
        n_matches=ci_stats["n_matches"],
        n_boot=ci_stats["n_boot"],
    )


# Canonical prospective feature ordering matching Phase 2 M4/M5 (`causal_v2`).
# Scikit-learn HistGradientBoostingClassifier uses quantile-bin subsampling controlled
# by random_state and is sensitive (~+-0.003 PR-AUC on ~48k rare-event rows) to both
# input row order and feature column order; preserving this exact ordering enforces OOF parity.
CANONICAL_PROSPECTIVE_NUMERIC_ORDER: tuple[str, ...] = (
    "best_delta_t_start_s",
    "best_tti_start_s",
    "backup_tti_start_s",
    "is_exposed_at_start",
    "coverage_drop_05s",
    "prior_cover_duration_s",
    "danger_score_start",
    "ball_to_att_dist_m",
    "dx_ahead_of_ball_m",
    "att_dist_to_goal_m",
    "attacker_speed_start",
    "nearest_dist_start_m_exact",
    "second_nearest_dist_start_m",
    "nearest_def_closing_speed_mps",
    "ball_pressure_dist_m",
    "def_width_m",
    "def_length_m",
)
CANONICAL_PROSPECTIVE_CATEGORICAL_ORDER: tuple[str, ...] = ("landmark_type",)


def run_prospective_benchmark_suite(
    causal_df: pl.DataFrame,
    target_col: str = "pass_received_within_horizon",
    n_splits: int = 5,
    n_boot: int = 1000,
    random_state: int = 42,
) -> dict[str, ModelEvalResult]:
    """Compare strictly causal prospective models (M1-M5) under identical match-level CV.

    Excludes post-match interval labels such as `defending_phase` so every model
    feature is 100% causal and computable from tracking at `t <= t0`.
    """
    relay_cat_cols = [c for c in CANONICAL_PROSPECTIVE_CATEGORICAL_ORDER if c in causal_df.columns]
    relay_dyn_num_cols = [
        c
        for c in CANONICAL_PROSPECTIVE_NUMERIC_ORDER
        if c != "prior_cover_duration_s" or "prior_cover_duration_s" in causal_df.columns
    ]
    relay_static_num_cols = [
        "best_delta_t_start_s",
        "best_tti_start_s",
        "backup_tti_start_s",
        "is_exposed_at_start",
        "danger_score_start",
        "ball_to_att_dist_m",
        "dx_ahead_of_ball_m",
        "att_dist_to_goal_m",
        "def_width_m",
        "def_length_m",
        "nearest_dist_start_m_exact",
        "second_nearest_dist_start_m",
        "ball_pressure_dist_m",
    ]

    specs: list[tuple[str, list[str], list[str], str]] = [
        (
            "M1: Nearest Defender",
            ["nearest_dist_start_m_exact"],
            [],
            "logistic",
        ),
        (
            "M2: Standard Spatial/Kinematic",
            [
                "nearest_dist_start_m_exact",
                "second_nearest_dist_start_m",
                "nearest_def_closing_speed_mps",
                "ball_pressure_dist_m",
                "att_dist_to_goal_m",
                "attacker_speed_start",
            ],
            [],
            "logistic",
        ),
        (
            "M3: RELAY (No Temporal Dynamics)",
            relay_static_num_cols,
            [],
            "logistic",
        ),
        (
            "M4: RELAY Logistic",
            relay_dyn_num_cols,
            relay_cat_cols,
            "logistic",
        ),
        (
            "M5: RELAY HGBT",
            relay_dyn_num_cols,
            relay_cat_cols,
            "hgbt",
        ),
    ]

    results: dict[str, ModelEvalResult] = {}
    for name, num_cols, cat_cols, kind in specs:
        results[name] = evaluate_group_cv_model(
            causal_df,
            model_name=name,
            numeric_features=num_cols,
            categorical_features=cat_cols,
            target_col=target_col,
            estimator_kind=kind,
            n_splits=n_splits,
            random_state=random_state,
            n_boot=n_boot,
        )
    return results


def run_baseline_and_ablation_suite(
    causal_df: pl.DataFrame,
    target_col: str = "pass_received_within_horizon",
    n_splits: int = 5,
    n_boot: int = 1000,
) -> dict[str, ModelEvalResult]:
    """Compare legacy baseline/RELAY specifications under match-level CV."""
    cat_cols = ["defending_phase"] if "defending_phase" in causal_df.columns else []
    specs: list[tuple[str, list[str], list[str], str]] = [
        (
            "B1: Nearest Defender Distance",
            ["nearest_dist_start_m_exact"],
            [],
            "logistic",
        ),
        (
            "B2: Defensive Compactness",
            ["nearest_dist_start_m_exact", "def_length_m", "def_width_m", "att_to_def_centroid_dist_m"],
            [],
            "logistic",
        ),
        (
            "B3: Simple Time-to-Intercept",
            ["min_simple_tti_start_s"],
            [],
            "logistic",
        ),
        (
            "B4: RELAY XY (Logistic)",
            [
                "best_delta_t_start_s",
                "best_tti_start_s",
                "backup_tti_start_s",
                "is_exposed_at_start",
                "coverage_drop_05s",
                "danger_score_start",
                "ball_to_att_dist_m",
                "dx_ahead_of_ball_m",
                "attacker_speed_start",
                "def_width_m",
                "def_length_m",
            ],
            cat_cols,
            "logistic",
        ),
        (
            "B4b: RELAY XY (No Temporal Dynamics Ablation)",
            [
                "best_delta_t_start_s",
                "best_tti_start_s",
                "danger_score_start",
                "ball_to_att_dist_m",
                "dx_ahead_of_ball_m",
            ],
            cat_cols,
            "logistic",
        ),
        (
            "B4c: RELAY XY (HistGradientBoosting)",
            [
                "best_delta_t_start_s",
                "best_tti_start_s",
                "backup_tti_start_s",
                "is_exposed_at_start",
                "coverage_drop_05s",
                "danger_score_start",
                "ball_to_att_dist_m",
                "dx_ahead_of_ball_m",
                "attacker_speed_start",
                "def_width_m",
                "def_length_m",
                "nearest_dist_start_m_exact",
            ],
            cat_cols,
            "hgbt",
        ),
    ]

    results: dict[str, ModelEvalResult] = {}
    for name, num_cols, c_cols, kind in specs:
        results[name] = evaluate_group_cv_model(
            causal_df,
            model_name=name,
            numeric_features=num_cols,
            categorical_features=c_cols,
            target_col=target_col,
            estimator_kind=kind,
            n_splits=n_splits,
            n_boot=n_boot,
        )
    return results


def compute_oof_permutation_importance(
    df: pl.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str] | None = None,
    feature_groups: dict[str, list[str]] | None = None,
    target_col: str = "pass_received_within_horizon",
    group_col: str = "match_id",
    estimator_kind: str = "hgbt",
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute held-out GroupKFold permutation importance for individual features and groups.

    Models are fit strictly on training matches; feature columns (single or grouped) are
    permuted solely within each held-out validation fold to measure OOF degradation in
    PR-AUC, ROC-AUC, and Brier Score without relying on training-set split gains.
    """
    cat_cols = categorical_features or []
    all_cols = list(dict.fromkeys([*numeric_features, *cat_cols]))
    pdf = df.select(list(dict.fromkeys([group_col, target_col, *all_cols]))).to_pandas()
    y = pdf[target_col].astype(int).to_numpy()
    groups = pdf[group_col].to_numpy()
    unique_groups = np.unique(groups)
    k = min(n_splits, len(unique_groups))
    if k < 2:
        raise ValueError(f"Need at least 2 distinct `{group_col}` groups, got {len(unique_groups)}.")

    gkf = GroupKFold(n_splits=k)
    X_all = pdf[all_cols]
    rng = np.random.default_rng(random_state)

    single_deltas: dict[str, dict[str, list[float]]] = {
        col: {"pr": [], "roc": [], "brier": []} for col in all_cols
    }
    group_deltas: dict[str, dict[str, list[float]]] = {
        gname: {"pr": [], "roc": [], "brier": []}
        for gname in (feature_groups or {})
    }

    for train_idx, test_idx in gkf.split(X_all, y, groups=groups):
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), "Group leakage detected!"
        pipe = _build_estimator_pipeline(
            numeric_features=numeric_features,
            categorical_features=cat_cols,
            estimator_kind=estimator_kind,
            random_state=random_state,
        )
        pipe.fit(X_all.iloc[train_idx], y[train_idx])

        X_test = X_all.iloc[test_idx]
        y_test = y[test_idx]
        if len(np.unique(y_test)) < 2:
            continue

        base_probs = pipe.predict_proba(X_test)[:, 1]
        base_pr = float(average_precision_score(y_test, base_probs))
        base_roc = float(roc_auc_score(y_test, base_probs))
        base_brier = float(brier_score_loss(y_test, base_probs))

        for col in all_cols:
            rep_pr: list[float] = []
            rep_roc: list[float] = []
            rep_bs: list[float] = []
            orig_vals = X_test[col].to_numpy()
            X_perm = X_test.copy()
            for _ in range(n_repeats):
                perm_idx = rng.permutation(len(test_idx))
                X_perm[col] = orig_vals[perm_idx]
                p_perm = pipe.predict_proba(X_perm)[:, 1]
                rep_pr.append(base_pr - float(average_precision_score(y_test, p_perm)))
                rep_roc.append(base_roc - float(roc_auc_score(y_test, p_perm)))
                rep_bs.append(float(brier_score_loss(y_test, p_perm)) - base_brier)
            single_deltas[col]["pr"].append(float(np.mean(rep_pr)))
            single_deltas[col]["roc"].append(float(np.mean(rep_roc)))
            single_deltas[col]["brier"].append(float(np.mean(rep_bs)))

        if feature_groups:
            for gname, gcols in feature_groups.items():
                active = [c for c in gcols if c in all_cols]
                if not active:
                    continue
                rep_pr = []
                rep_roc = []
                rep_bs = []
                orig_block = {c: X_test[c].to_numpy() for c in active}
                X_perm = X_test.copy()
                for _ in range(n_repeats):
                    perm_idx = rng.permutation(len(test_idx))
                    for c in active:
                        X_perm[c] = orig_block[c][perm_idx]
                    p_perm = pipe.predict_proba(X_perm)[:, 1]
                    rep_pr.append(base_pr - float(average_precision_score(y_test, p_perm)))
                    rep_roc.append(base_roc - float(roc_auc_score(y_test, p_perm)))
                    rep_bs.append(float(brier_score_loss(y_test, p_perm)) - base_brier)
                group_deltas[gname]["pr"].append(float(np.mean(rep_pr)))
                group_deltas[gname]["roc"].append(float(np.mean(rep_roc)))
                group_deltas[gname]["brier"].append(float(np.mean(rep_bs)))

    def _summarize(store: dict[str, dict[str, list[float]]], key_name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for item, vals in store.items():
            prs = np.asarray(vals["pr"], dtype=np.float64)
            rocs = np.asarray(vals["roc"], dtype=np.float64)
            bss = np.asarray(vals["brier"], dtype=np.float64)
            if len(prs) == 0:
                continue
            rows.append(
                {
                    key_name: item,
                    "mean_delta_pr_auc": float(np.mean(prs)),
                    "std_fold_delta_pr_auc": float(np.std(prs, ddof=1)) if len(prs) > 1 else 0.0,
                    "min_fold_delta_pr_auc": float(np.min(prs)),
                    "max_fold_delta_pr_auc": float(np.max(prs)),
                    "positive_folds_pr": int(np.sum(prs > 0.0)),
                    "n_folds": int(len(prs)),
                    "mean_delta_roc_auc": float(np.mean(rocs)),
                    "mean_delta_brier": float(np.mean(bss)),
                    "per_fold_delta_pr_auc": [float(x) for x in prs],
                }
            )
        rows.sort(key=lambda r: r["mean_delta_pr_auc"], reverse=True)
        return rows

    return {
        "estimator_kind": estimator_kind,
        "n_splits": int(k),
        "n_repeats": int(n_repeats),
        "seed": int(random_state),
        "individual_features": _summarize(single_deltas, "feature"),
        "feature_groups": _summarize(group_deltas, "group"),
    }


def compute_paired_match_comparisons(
    groups: np.ndarray,
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    name_a: str = "Model A",
    name_b: str = "Model B",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two models via paired match-level differences, Wilcoxon test, and cluster bootstrap."""
    from scipy.stats import wilcoxon

    grp = np.asarray(groups)
    yt_all = np.asarray(y_true, dtype=int)
    pa_all = np.asarray(prob_a, dtype=np.float64)
    pb_all = np.asarray(prob_b, dtype=np.float64)

    clusters = np.unique(grp)
    per_match: list[dict[str, Any]] = []
    cluster_slices: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for m in clusters:
        mask = grp == m
        ym = yt_all[mask]
        pam = pa_all[mask]
        pbm = pb_all[mask]
        cluster_slices.append((ym, pam, pbm))

        has_both = len(np.unique(ym)) >= 2
        pr_a = float(average_precision_score(ym, pam)) if has_both else float("nan")
        pr_b = float(average_precision_score(ym, pbm)) if has_both else float("nan")
        roc_a = float(roc_auc_score(ym, pam)) if has_both else float("nan")
        roc_b = float(roc_auc_score(ym, pbm)) if has_both else float("nan")
        bs_a = float(brier_score_loss(ym, pam))
        bs_b = float(brier_score_loss(ym, pbm))
        bss_a = compute_brier_skill_score(ym, pam)
        bss_b = compute_brier_skill_score(ym, pbm)
        per_match.append(
            {
                "match_id": int(m) if isinstance(m, (int, np.integer)) else str(m),
                "n_samples": int(len(ym)),
                "n_positives": int(np.sum(ym)),
                "pr_auc_a": pr_a,
                "pr_auc_b": pr_b,
                "delta_pr_auc": float(pr_b - pr_a) if has_both else float("nan"),
                "roc_auc_a": roc_a,
                "roc_auc_b": roc_b,
                "delta_roc_auc": float(roc_b - roc_a) if has_both else float("nan"),
                "brier_a": bs_a,
                "brier_b": bs_b,
                "bss_a": bss_a,
                "bss_b": bss_b,
                "delta_bss": float(bss_b - bss_a),
            }
        )

    def _paired_summary(deltas: list[float]) -> dict[str, Any]:
        arr = np.asarray([d for d in deltas if np.isfinite(d)], dtype=np.float64)
        n_m = len(arr)
        if n_m == 0:
            return {"n_matches": 0, "mean_diff": 0.0, "median_diff": 0.0, "iqr_diff": 0.0, "wins_b_over_a": 0, "losses": 0, "ties": 0, "wilcoxon_p": 1.0}
        nonzero = arr[np.abs(arr) > 1e-12]
        if len(nonzero) == 0:
            pval = 1.0
        else:
            try:
                pval = float(wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue)
            except ValueError:
                pval = 1.0
        q25, q75 = np.percentile(arr, [25.0, 75.0])
        return {
            "n_matches": int(n_m),
            "mean_diff": float(np.mean(arr)),
            "median_diff": float(np.median(arr)),
            "iqr_diff": float(q75 - q25),
            "q25_diff": float(q25),
            "q75_diff": float(q75),
            "min_diff": float(np.min(arr)),
            "max_diff": float(np.max(arr)),
            "wins_b_over_a": int(np.sum(arr > 1e-12)),
            "losses": int(np.sum(arr < -1e-12)),
            "ties": int(np.sum(np.abs(arr) <= 1e-12)),
            "wilcoxon_p": pval,
        }

    # Paired match-cluster bootstrap on pooled metric difference (B - A)
    rng = np.random.default_rng(seed)
    n_clusters = len(cluster_slices)
    d_pr_boot: list[float] = []
    d_roc_boot: list[float] = []
    d_bss_boot: list[float] = []

    if n_clusters >= 2 and n_boot > 0:
        for _ in range(n_boot):
            chosen = rng.integers(0, n_clusters, size=n_clusters)
            yt = np.concatenate([cluster_slices[i][0] for i in chosen])
            pa = np.concatenate([cluster_slices[i][1] for i in chosen])
            pb = np.concatenate([cluster_slices[i][2] for i in chosen])
            d_bss_boot.append(compute_brier_skill_score(yt, pb) - compute_brier_skill_score(yt, pa))
            if len(np.unique(yt)) >= 2:
                d_pr_boot.append(float(average_precision_score(yt, pb) - average_precision_score(yt, pa)))
                d_roc_boot.append(float(roc_auc_score(yt, pb) - roc_auc_score(yt, pa)))

    pooled_pr_diff = float(average_precision_score(yt_all, pb_all) - average_precision_score(yt_all, pa_all))
    pooled_roc_diff = float(roc_auc_score(yt_all, pb_all) - roc_auc_score(yt_all, pa_all))
    pooled_bss_diff = float(compute_brier_skill_score(yt_all, pb_all) - compute_brier_skill_score(yt_all, pa_all))

    def _boot_ci_and_p(vals: list[float], point: float) -> dict[str, Any]:
        if not vals:
            return {"pooled_diff": point, "ci95": [point, point], "p_boot_two_sided": 1.0}
        arr = np.asarray(vals, dtype=np.float64)
        p_pos = float(np.mean(arr >= 0.0))
        p_neg = float(np.mean(arr <= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        return {
            "pooled_diff": point,
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "p_boot_two_sided": p_two,
        }

    return {
        "model_a": name_a,
        "model_b": name_b,
        "n_matches": int(n_clusters),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "pooled_cluster_bootstrap": {
            "delta_pr_auc": _boot_ci_and_p(d_pr_boot, pooled_pr_diff),
            "delta_roc_auc": _boot_ci_and_p(d_roc_boot, pooled_roc_diff),
            "delta_bss": _boot_ci_and_p(d_bss_boot, pooled_bss_diff),
        },
        "paired_match_distribution": {
            "delta_pr_auc": _paired_summary([r["delta_pr_auc"] for r in per_match]),
            "delta_roc_auc": _paired_summary([r["delta_roc_auc"] for r in per_match]),
            "delta_bss": _paired_summary([r["delta_bss"] for r in per_match]),
        },
        "per_match": per_match,
    }
