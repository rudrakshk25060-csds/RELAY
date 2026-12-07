"""Phase 6 Body Pose Research: Model A (XY only) vs Model B (XY + Body Orientation) on 1925299 & 1996435."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from relay.bodypose import (
    attach_pose_features_to_windows,
    download_bodypose_match,
    ensure_bodypose_sample,
    extract_pose_orientation_table,
    iter_bodypose_records,
)
from relay.config import RelayConfig
from relay.evaluation import (
    build_causal_prediction_cohort,
    build_causal_window_features,
    evaluate_group_cv_model,
)
from relay.events import load_dynamic_events
from relay.handovers import HandoverDetector
from relay.tracking import load_match_metadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("relay.bodypose_study")

POSE_MATCHES = (1925299, 1996435)


def _assign_purged_chronological_blocks(
    df: pl.DataFrame,
    n_blocks_per_match: int = 3,
    purge_frames: int = 20,
) -> pl.DataFrame:
    """Assign chronological CV blocks per match and purge boundary rows within `purge_frames`."""
    parts: list[pl.DataFrame] = []
    for part in df.sort(["match_id", "frame_start"]).partition_by("match_id", maintain_order=True):
        n = part.height
        if n < n_blocks_per_match:
            continue
        p_idx = part.with_row_index("_m_idx").with_columns(
            ((pl.col("_m_idx") * n_blocks_per_match) // n).cast(pl.Int32).alias("_block_num")
        )
        # Purge any sample within `purge_frames` of a block boundary within the same period
        boundaries = (
            p_idx.group_by(["period", "_block_num"])
            .agg(
                [
                    pl.col("frame_start").min().alias("_b_min"),
                    pl.col("frame_start").max().alias("_b_max"),
                ]
            )
            .sort(["period", "_block_num"])
        )
        b_rows = boundaries.to_dicts()
        cut_frames_by_period: dict[Any, list[int]] = {}
        for i in range(len(b_rows) - 1):
            if b_rows[i]["period"] == b_rows[i + 1]["period"]:
                cut_f = int(b_rows[i]["_b_max"])
                cut_frames_by_period.setdefault(b_rows[i]["period"], []).append(cut_f)

        if cut_frames_by_period:
            keep_mask = np.ones(p_idx.height, dtype=bool)
            frames_arr = p_idx["frame_start"].to_numpy()
            periods_arr = p_idx["period"].to_numpy()
            for r_i, (fr_v, per_v) in enumerate(zip(frames_arr, periods_arr)):
                for cf in cut_frames_by_period.get(per_v, ()):
                    if abs(int(fr_v) - cf) < purge_frames:
                        keep_mask[r_i] = False
                        break
            p_idx = p_idx.filter(pl.Series(keep_mask))

        parts.append(
            p_idx.with_columns(
                (pl.col("match_id").cast(pl.String) + "_" + pl.col("_block_num").cast(pl.String)).alias("cv_block")
            ).drop(["_m_idx", "_block_num"])
        )
    return pl.concat(parts, how="diagonal_relaxed") if parts else df.with_columns(pl.lit("0_0").alias("cv_block"))


def run_bodypose_study(full: bool = False, causal_v2: bool = False) -> dict:
    cfg = RelayConfig()
    out_dir = (
        Path(cfg.data.cache_dir) / "research" / "causal_v2"
        if causal_v2
        else Path(cfg.data.cache_dir) / "research"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pose_cache = Path(cfg.data.cache_dir) / "bodypose"

    detector = HandoverDetector(cfg)
    enriched_parts: list[pl.DataFrame] = []
    pose_gating_stats: dict[int, dict] = {}

    if not full:
        # Fast phase-406 sample study on match 1925299
        sample_path = ensure_bodypose_sample(cfg.data)
        pose_df, stats = extract_pose_orientation_table(
            iter_bodypose_records(sample_path),
            config=cfg.bodypose,
            pose_fps=cfg.data.pose_fps,
            tracking_fps=cfg.data.tracking_fps,
        )
        pose_gating_stats[1925299] = stats
        meta = load_match_metadata(1925299, cfg.data)
        res = detector.detect(1925299, metadata=meta)
        if causal_v2:
            events_df = load_dynamic_events(1925299, cfg.data)
            causal_df = build_causal_prediction_cohort(
                res.attacker_states,
                res.frames_norm,
                res.players_norm,
                res.coverage_edges,
                events_df=events_df,
                match_id=1925299,
                pitch_length=meta.pitch_length,
                pitch_width=meta.pitch_width,
                config=cfg,
            )
        else:
            causal_df = build_causal_window_features(
                res.exposure_windows,
                res.attacker_states,
                res.frames_norm,
                res.players_norm,
                res.coverage_edges,
                pitch_length=meta.pitch_length,
                pitch_width=meta.pitch_width,
            )
        enriched = attach_pose_features_to_windows(
            causal_df, pose_df, res.players_norm, res.frames_norm, penalty_gain_s=cfg.bodypose.orientation_penalty_gain_s
        )
        enriched_parts.append(enriched)
    else:
        for mid in POSE_MATCHES:
            pq_path = pose_cache / f"{mid}_pose_orientation.parquet"
            stats_path = pose_cache / f"{mid}_pose_stats.json"
            if pq_path.exists() and stats_path.exists():
                pose_df = pl.read_parquet(pq_path)
                stats = json.loads(stats_path.read_text(encoding="utf-8"))
            else:
                archive = download_bodypose_match(mid, cfg.data, verify_sha256=True)
                logger.info("Streaming pose orientation extraction for match %s...", mid)
                pose_df, stats = extract_pose_orientation_table(
                    iter_bodypose_records(archive),
                    config=cfg.bodypose,
                    pose_fps=cfg.data.pose_fps,
                    tracking_fps=cfg.data.tracking_fps,
                )
                pose_df.write_parquet(pq_path)
                stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

            pose_gating_stats[mid] = stats
            meta = load_match_metadata(mid, cfg.data)
            res = detector.detect(mid, metadata=meta)
            if causal_v2:
                events_df = load_dynamic_events(mid, cfg.data)
                causal_df = build_causal_prediction_cohort(
                    res.attacker_states,
                    res.frames_norm,
                    res.players_norm,
                    res.coverage_edges,
                    events_df=events_df,
                    match_id=mid,
                    pitch_length=meta.pitch_length,
                    pitch_width=meta.pitch_width,
                    config=cfg,
                )
            else:
                causal_df = build_causal_window_features(
                    res.exposure_windows,
                    res.attacker_states,
                    res.frames_norm,
                    res.players_norm,
                    res.coverage_edges,
                    pitch_length=meta.pitch_length,
                    pitch_width=meta.pitch_width,
                )
            enriched = attach_pose_features_to_windows(
                causal_df,
                pose_df,
                res.players_norm,
                res.frames_norm,
                penalty_gain_s=cfg.bodypose.orientation_penalty_gain_s,
            )
            if not causal_v2:
                # Join handover gap duration for legacy descriptive ORP correlation check
                ho_meta = res.handovers.select(["frame_start", "attacker_id", "gap_duration", "handover_type"])
                enriched = enriched.join(ho_meta, on=["frame_start", "attacker_id"], how="left")
            enriched_parts.append(enriched)

    all_enriched = pl.concat(enriched_parts, how="diagonal_relaxed")
    pq_name = "pose_windows_v2.parquet" if causal_v2 else ("pose_windows_full.parquet" if full else "pose_windows_sample.parquet")
    all_enriched.write_parquet(out_dir / pq_name)

    # Filter to equivalent detected-player samples with reliable pose orientation
    equiv_filter = (
        (pl.col("is_ball_carrier") == False)
        & (pl.col("is_set_play") == False)
        & (pl.col("is_conceded_space") == False)
        & (pl.col("has_reliable_pose") == True)
        & (pl.col("attacker_detected") == True)
    )
    if causal_v2 and "out_def_is_detected" in all_enriched.columns:
        equiv_filter = equiv_filter & (pl.col("out_def_is_detected") == True)
    equiv = all_enriched.filter(equiv_filter)

    report: dict = {
        "mode": ("causal_v2_" if causal_v2 else "") + ("full" if full else "sample_phase406"),
        "gating_stats": pose_gating_stats,
        "total_windows_pose_matches": all_enriched.height,
        "equivalent_pose_windows": equiv.height,
        "equivalent_positives": int(equiv["pass_received_within_horizon"].sum()) if not equiv.is_empty() else 0,
    }

    if equiv.height >= 50 and int(equiv["pass_received_within_horizon"].sum()) >= 5:
        if causal_v2:
            equiv_cv = _assign_purged_chronological_blocks(equiv, n_blocks_per_match=3, purge_frames=20)
            cat_feats: list[str] = ["landmark_type"] if "landmark_type" in equiv_cv.columns else []
            xy_features = [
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
            ]
        else:
            equiv_cv = equiv.sort(["match_id", "frame_start"]).with_row_index("row_idx").with_columns(
                (
                    pl.col("match_id").cast(pl.String)
                    + "_"
                    + ((pl.col("row_idx") * 6) // max(equiv.height, 1)).cast(pl.String)
                ).alias("cv_block")
            )
            cat_feats = ["defending_phase"]
            xy_features = [
                "best_delta_t_start_s",
                "best_tti_start_s",
                "backup_tti_start_s",
                "is_exposed_at_start",
                "coverage_drop_05s",
                "danger_score_start",
                "ball_to_att_dist_m",
                "dx_ahead_of_ball_m",
                "attacker_speed_start",
                "nearest_dist_start_m_exact",
            ]
        pose_features = [*xy_features, "def_heading_misalign_deg", "def_orp_s", "def_torso_twist_deg"]

        model_a = evaluate_group_cv_model(
            equiv_cv,
            model_name="Model A: RELAY XY Only (Equivalent Pose Subset)",
            numeric_features=xy_features,
            categorical_features=cat_feats,
            group_col="cv_block",
            n_splits=5,
        )
        model_b = evaluate_group_cv_model(
            equiv_cv,
            model_name="Model B: RELAY XY + Body Orientation (ORP)",
            numeric_features=pose_features,
            categorical_features=cat_feats,
            group_col="cv_block",
            n_splits=5,
        )
        report["model_a"] = {
            "n_samples": model_a.n_samples,
            "n_positives": model_a.n_positives,
            "pr_auc": model_a.pr_auc,
            "pr_auc_ci95": list(model_a.pr_auc_ci95),
            "roc_auc": model_a.roc_auc,
            "brier_score": model_a.brier_score,
            "brier_skill_score": model_a.brier_skill_score,
            "quantile_ece": model_a.quantile_ece,
        }
        report["model_b"] = {
            "n_samples": model_b.n_samples,
            "n_positives": model_b.n_positives,
            "pr_auc": model_b.pr_auc,
            "pr_auc_ci95": list(model_b.pr_auc_ci95),
            "roc_auc": model_b.roc_auc,
            "brier_score": model_b.brier_score,
            "brier_skill_score": model_b.brier_skill_score,
            "quantile_ece": model_b.quantile_ece,
        }

        if "def_orp_s" in equiv.columns:
            orp_bins = equiv.with_columns(
                pl.when(pl.col("def_heading_misalign_deg") < 45.0)
                .then(pl.lit("0-45 deg (Facing Attacker)"))
                .when(pl.col("def_heading_misalign_deg") < 90.0)
                .then(pl.lit("45-90 deg (Side-On)"))
                .when(pl.col("def_heading_misalign_deg") < 135.0)
                .then(pl.lit("90-135 deg (Half-Turned)"))
                .otherwise(pl.lit("135-180 deg (Back Turned)"))
                .alias("orientation_band")
            ).group_by("orientation_band").agg(
                [
                    pl.len().alias("n"),
                    pl.col("def_orp_s").mean().alias("mean_orp_s"),
                    pl.col("pass_received_within_horizon").mean().alias("er_received"),
                    pl.col("pass_targeted_within_horizon").mean().alias("er_targeted"),
                    pl.col("gap_duration").mean().alias("mean_gap_s") if "gap_duration" in equiv.columns else pl.lit(None).alias("mean_gap_s"),
                ]
            )
            report["by_orientation_band"] = orp_bins.to_dicts()

    out_name = "bodypose_results_v2.json" if causal_v2 else ("bodypose_results_full.json" if full else "bodypose_results_sample.json")
    out_json = out_dir / out_name
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RELAY Body Pose study.")
    parser.add_argument("--full", action="store_true", help="Process full 1925299 & 1996435 pose archives.")
    parser.add_argument("--causal-v2", action="store_true", help="Use prospective causal cohort & purged CV blocks into causal_v2/.")
    args = parser.parse_args()
    run_bodypose_study(full=args.full, causal_v2=args.causal_v2)


if __name__ == "__main__":
    main()
