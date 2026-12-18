"""Run full 20-match RELAY causal prospective benchmark (v2) and retrospective descriptive analytics.

Strict separation of analytical regimes:
1. Retrospective descriptive analytics (HGT, COT, DWE, ER across observed handover events)
   summarizes completed defensive transitions saved into `causal_v2/descriptive_handovers_summary.json`.
2. Prospective predictive evaluation uses `build_causal_prediction_cohort` (samples triggered and
   featurized strictly at or before `t0 = frame_start`, outcome horizons `[t0, t0 + 2.0s]`
   de-duplicated via forward cooldown) and evaluates 5 strictly causal models (M1-M5) using
   match-level 5-fold GroupKFold CV, match-cluster bootstrap CIs, quantile-binned ECE, and BSS.

Original baseline results in `data_cache/research/` are preserved untouched; all Phase 2
artifacts are written to `data_cache/research/causal_v2/`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from relay.config import RelayConfig
from relay.evaluation import (
    ModelEvalResult,
    build_causal_prediction_cohort,
    run_prospective_benchmark_suite,
)
from relay.events import load_dynamic_events
from relay.handovers import HandoverDetector
from relay.tracking import fetch_matches_index, load_match_metadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("relay.research_v2")


def _serialize_eval(res_map: dict[str, ModelEvalResult]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for v in res_map.values():
        rows.append(
            {
                "model_name": v.model_name,
                "n_samples": v.n_samples,
                "n_positives": v.n_positives,
                "base_rate": v.base_rate,
                "n_matches": v.n_matches,
                "n_boot": v.n_boot,
                "pr_auc": v.pr_auc,
                "pr_auc_ci95_low": v.pr_auc_ci95[0],
                "pr_auc_ci95_high": v.pr_auc_ci95[1],
                "roc_auc": v.roc_auc,
                "roc_auc_ci95_low": v.roc_auc_ci95[0],
                "roc_auc_ci95_high": v.roc_auc_ci95[1],
                "brier_score": v.brier_score,
                "brier_skill_score": v.brier_skill_score,
                "bss_ci95_low": v.bss_ci95[0],
                "bss_ci95_high": v.bss_ci95[1],
                "quantile_ece": v.quantile_ece,
                "equal_width_ece": v.equal_width_ece,
                "ece": v.quantile_ece,
                "mean_fold_top10_threshold": v.threshold,
                "precision_top10": v.precision,
                "recall_top10": v.recall,
                "f1_top10": v.f1,
                "confusion_matrix": v.confusion_matrix,
                "quantile_calibration_bins": v.quantile_calibration_bins,
                "per_fold": v.per_fold,
            }
        )
    return rows


def _max_positive_overlap_check(cohort_df: pl.DataFrame, cooldown_frames: int = 20) -> dict[str, Any]:
    """Verify no `(match_id, attacker_id)` has consecutive positive landmarks within cooldown."""
    pos_df = (
        cohort_df.filter(pl.col("pass_received_within_horizon") == True)
        .sort(["match_id", "attacker_id", "frame_start"])
        .with_columns(
            pl.col("frame_start")
            .diff()
            .over(["match_id", "attacker_id"])
            .alias("pos_frame_gap")
        )
    )
    violations = int(
        pos_df.filter(
            pl.col("pos_frame_gap").is_not_null() & (pl.col("pos_frame_gap") < cooldown_frames)
        ).height
    )
    min_gap_val = pos_df["pos_frame_gap"].min()
    return {
        "n_positive_landmarks": pos_df.height,
        "min_positive_frame_gap": int(min_gap_val) if min_gap_val is not None else None,
        "positives_within_horizon_overlap": violations,
    }


def run_all_matches() -> None:
    cfg = RelayConfig()
    index = fetch_matches_index(cfg.data)
    match_ids = [int(m["id"]) for m in index]

    detector = HandoverDetector(cfg)

    all_handovers: list[pl.DataFrame] = []
    all_prospective: list[pl.DataFrame] = []
    match_summaries: list[dict] = []

    out_dir = Path(cfg.data.cache_dir) / "research" / "causal_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    for mid in match_ids:
        logger.info("Processing match %s (retrospective descriptive + prospective cohort)...", mid)
        meta = load_match_metadata(mid, cfg.data)
        res = detector.detect(mid, metadata=meta)
        events_df = load_dynamic_events(mid, cfg.data)

        match_summaries.append(res.summary)
        if not res.handovers.is_empty():
            all_handovers.append(res.handovers)

        prospective_df = build_causal_prediction_cohort(
            attacker_states_df=res.attacker_states,
            frames_norm_df=res.frames_norm,
            players_norm_df=res.players_norm,
            edges_df=res.coverage_edges,
            events_df=events_df,
            match_id=mid,
            pitch_length=meta.pitch_length,
            pitch_width=meta.pitch_width,
            config=cfg,
        )
        if not prospective_df.is_empty():
            all_prospective.append(prospective_df)

    handovers_all = pl.concat(all_handovers, how="diagonal_relaxed")
    prospective_all = pl.concat(all_prospective, how="diagonal_relaxed")

    # 1. Save retrospective descriptive analytics separately (never mixed with predictive cohort)
    handovers_all.write_parquet(out_dir / "retrospective_handovers.parquet")
    pl.DataFrame(match_summaries).write_csv(out_dir / "match_summaries.csv")

    by_type = (
        handovers_all.group_by("handover_type")
        .agg(
            [
                pl.len().alias("count"),
                pl.col("gap_duration").mean().alias("mean_gap_s"),
                pl.col("gap_duration").median().alias("median_gap_s"),
                pl.col("overlap_duration").mean().alias("mean_overlap_s"),
                pl.col("danger_score").mean().alias("mean_danger"),
                pl.col("danger_weighted_exposure").sum().alias("total_dwe"),
                pl.col("pass_received_within_horizon").mean().alias("er_received"),
                pl.col("pass_targeted_within_horizon").mean().alias("er_targeted"),
            ]
        )
        .sort("count", descending=True)
    )

    by_phase = (
        handovers_all.filter(pl.col("defending_phase").is_not_null())
        .group_by("defending_phase")
        .agg(
            [
                pl.len().alias("count"),
                (pl.col("handover_type") == "gapped_handover").sum().alias("n_gapped"),
                (pl.col("handover_type") == "overlap_handover").sum().alias("n_overlap"),
                pl.col("gap_duration").filter(pl.col("handover_type") == "gapped_handover").median().alias("median_hgt_s"),
                pl.col("overlap_duration").filter(pl.col("handover_type") == "overlap_handover").median().alias("median_cot_s"),
                pl.col("danger_weighted_exposure").sum().alias("total_dwe"),
                pl.col("pass_received_within_horizon").mean().alias("er_received"),
            ]
        )
        .sort("count", descending=True)
    )

    exposed_only = handovers_all.filter(pl.col("gap_duration") > 0).with_columns(
        pl.when(pl.col("gap_duration") < 0.5)
        .then(pl.lit("0.2-0.5s"))
        .when(pl.col("gap_duration") < 1.0)
        .then(pl.lit("0.5-1.0s"))
        .when(pl.col("gap_duration") < 2.0)
        .then(pl.lit("1.0-2.0s"))
        .otherwise(pl.lit(">=2.0s"))
        .alias("hgt_bin")
    )
    by_hgt_bin = exposed_only.group_by("hgt_bin").agg(
        [
            pl.len().alias("count"),
            pl.col("danger_score").mean().alias("mean_danger"),
            pl.col("pass_received_within_horizon").mean().alias("er_received"),
            pl.col("pass_targeted_within_horizon").mean().alias("er_targeted"),
        ]
    )

    descriptive_report = {
        "analytics_regime": "retrospective_descriptive_events",
        "note": "Descriptive retrospective metrics (HGT, COT, DWE, ER) conditioned on completed events; kept separate from prospective prediction.",
        "n_matches": len(match_ids),
        "total_handover_events": handovers_all.height,
        "by_handover_type": by_type.to_dicts(),
        "by_defending_phase": by_phase.to_dicts(),
        "by_hgt_bin": by_hgt_bin.to_dicts(),
    }
    (out_dir / "descriptive_handovers_summary.json").write_text(
        json.dumps(descriptive_report, indent=2), encoding="utf-8"
    )

    # 2. Prospective strictly causal benchmark cohort & tracking quality subsets
    prospective_all.write_parquet(out_dir / "prospective_cohort.parquet")

    det_only_df = prospective_all.filter(pl.col("both_detected_start") == True)
    extrap_only_df = prospective_all.filter(pl.col("both_detected_start") == False)

    n_det_start = det_only_df.height
    n_det_start_extrap_hist = int(det_only_df.filter(pl.col("both_detected_hist5") == False).height)
    extrap_hist_share = float(n_det_start_extrap_hist / max(n_det_start, 1))

    logger.info("Running 5-model prospective CV benchmark on ALL landmarks (n=%d)...", prospective_all.height)
    suite_all = run_prospective_benchmark_suite(prospective_all, n_splits=5, n_boot=1000, random_state=42)

    logger.info("Running 5-model prospective CV benchmark on DETECTED-ONLY landmarks (n=%d)...", det_only_df.height)
    suite_det = run_prospective_benchmark_suite(det_only_df, n_splits=5, n_boot=1000, random_state=42)

    logger.info("Running 5-model prospective CV benchmark on EXTRAPOLATED landmarks (n=%d)...", extrap_only_df.height)
    suite_extrap = run_prospective_benchmark_suite(extrap_only_df, n_splits=5, n_boot=1000, random_state=42)

    # 3. Persist out-of-fold predictions Parquet across all 5 models
    model_prob_cols = {
        "M1: Nearest Defender": "prob_m1_nearest_def",
        "M2: Standard Spatial/Kinematic": "prob_m2_spatial_kinematic",
        "M3: RELAY (No Temporal Dynamics)": "prob_m3_relay_static",
        "M4: RELAY Logistic": "prob_m4_relay_logistic",
        "M5: RELAY HGBT": "prob_m5_relay_hgbt",
    }
    ref_result = next(iter(suite_all.values()))
    ref_folds = ref_result.fold_ids
    for m_name, m_res in suite_all.items():
        assert np.array_equal(m_res.fold_ids, ref_folds), f"Fold mismatch detected for {m_name}!"
        assert np.array_equal(m_res.oof_targets, ref_result.oof_targets), f"Target mismatch for {m_name}!"

    oof_df = prospective_all.select(
        [
            "match_id",
            "frame_start",
            "attacker_id",
            "landmark_type",
            "both_detected_start",
            "both_detected_hist5",
            pl.col("pass_received_within_horizon").cast(pl.Int8).alias("y_true"),
        ]
    ).with_columns(
        pl.Series("fold_id", ref_folds, dtype=pl.Int32),
        *[
            pl.Series(col_name, suite_all[m_name].oof_probs, dtype=pl.Float64)
            for m_name, col_name in model_prob_cols.items()
        ],
    )
    oof_df.write_parquet(out_dir / "oof_predictions.parquet")

    # 4. Persist per-fold JSON
    per_fold_payload = {
        "all_landmarks": {name: res.per_fold for name, res in suite_all.items()},
        "detected_only": {name: res.per_fold for name, res in suite_det.items()},
        "extrapolated_only": {name: res.per_fold for name, res in suite_extrap.items()},
    }
    (out_dir / "per_fold_metrics.json").write_text(
        json.dumps(per_fold_payload, indent=2), encoding="utf-8"
    )

    # 5. Landmark breakdown and final V2 report JSON
    by_landmark_type = (
        prospective_all.group_by("landmark_type")
        .agg(
            [
                pl.len().alias("count"),
                pl.col("pass_received_within_horizon").sum().alias("n_positives"),
                pl.col("pass_received_within_horizon").mean().alias("base_rate"),
                pl.col("both_detected_start").mean().alias("both_detected_share"),
            ]
        )
        .sort("count", descending=True)
    )

    report = {
        "schema_version": "causal_v2",
        "analytics_regime": "prospective_causal_prediction",
        "horizons": {
            "prediction_time": "t0 = frame_start (causal transition landmark observed at t0)",
            "observation_horizon": "t <= t0 (Savitzky-Golay trailing velocity/accel fit on [t-4..t]; 0.5s coverage drop [t0-4..t0]; >=0.3s prior coverage streak [t0-3..t0-1]; zero post-match phases_of_play features in M1-M5)",
            "cooldown_horizon": "20 frames (2.0s) minimum spacing per (match_id, attacker_id) so outcome horizons do not overlap",
            "outcome_horizon": "[t0, t0 + 2.0s] ([t0, t0 + 20 frames]) completed-pass release (`player_possession.frame_end` with `pass_outcome == 'successful'`) exclusively as target label",
            "eligible_cohort_filter": "off-ball (is_ball_carrier == False), not defending_set_play at t0, not conceded deep behind ball at t0",
        },
        "n_matches": len(match_ids),
        "prospective_cohort_summary": {
            "total_landmarks": prospective_all.height,
            "n_positives": int(prospective_all["pass_received_within_horizon"].sum()),
            "base_rate": float(prospective_all["pass_received_within_horizon"].mean()),
            "detected_start_landmarks": n_det_start,
            "detected_start_positives": int(det_only_df["pass_received_within_horizon"].sum()),
            "extrapolated_start_landmarks": extrap_only_df.height,
            "extrapolated_start_positives": int(extrap_only_df["pass_received_within_horizon"].sum()),
            "detected_start_with_extrapolated_hist5_count": n_det_start_extrap_hist,
            "detected_start_with_extrapolated_hist5_share": extrap_hist_share,
            "by_landmark_type": by_landmark_type.to_dicts(),
            "positive_overlap_check": _max_positive_overlap_check(prospective_all, cooldown_frames=20),
        },
        "descriptive_retrospective_summary_path": str(out_dir / "descriptive_handovers_summary.json"),
        "oof_predictions_path": str(out_dir / "oof_predictions.parquet"),
        "per_fold_metrics_path": str(out_dir / "per_fold_metrics.json"),
        "cv_all_landmarks": _serialize_eval(suite_all),
        "cv_detected_only": _serialize_eval(suite_det),
        "cv_extrapolated_only": _serialize_eval(suite_extrap),
    }
    (out_dir / "research_results_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== PROSPECTIVE CAUSAL V2: LANDMARK COHORT (20 MATCHES) ===")
    print(by_landmark_type)
    print(
        f"Tracking caveat: {n_det_start_extrap_hist:,}/{n_det_start:,} "
        f"({extrap_hist_share:.1%}) of `both_detected_start == True` landmarks contain at least "
        f"one upstream extrapolated frame in [t0-4..t0-1]."
    )
    for label, key in [
        ("ALL PROSPECTIVE LANDMARKS", "cv_all_landmarks"),
        ("DETECTED-ONLY AT START (`both_detected_start == True`)", "cv_detected_only"),
        ("EXTRAPOLATED AT START (`both_detected_start == False`)", "cv_extrapolated_only"),
    ]:
        print(f"\n=== MATCH-LEVEL 5-FOLD CV ({label}) ===")
        for r in report[key]:
            print(
                f"  {r['model_name']:<34} n={r['n_samples']:,} pos={r['n_positives']:,} ({r['base_rate']:.2%}) | "
                f"PR-AUC={r['pr_auc']:.4f} [{r['pr_auc_ci95_low']:.4f}, {r['pr_auc_ci95_high']:.4f}] | "
                f"ROC-AUC={r['roc_auc']:.4f} [{r['roc_auc_ci95_low']:.4f}, {r['roc_auc_ci95_high']:.4f}] | "
                f"BSS={r['brier_skill_score']:+.4f} [{r['bss_ci95_low']:+.4f}, {r['bss_ci95_high']:+.4f}] | "
                f"qECE={r['quantile_ece']:.5f}"
            )


if __name__ == "__main__":
    run_all_matches()
