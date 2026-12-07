"""Phase 3A: Controlled feature ablation, strict detection-history audit, and paired match inference.

All experiments hold constant:
- the exact 59,792 prospective cohort landmarks from `data_cache/research/causal_v2/prospective_cohort.parquet`,
- 5-fold match-level GroupKFold CV (`n_splits=5`),
- target label (`pass_received_within_horizon`),
- preprocessing, hyperparameters, and random seed (`random_state=42`, `n_boot=1000`).

Outputs are written strictly to `data_cache/research/causal_v3_ablation/` leaving
`data_cache/research/causal_v2/` and original `data_cache/research/` baselines untouched.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from relay.config import RelayConfig
from relay.evaluation import (
    CANONICAL_PROSPECTIVE_NUMERIC_ORDER,
    ModelEvalResult,
    compute_oof_permutation_importance,
    compute_paired_match_comparisons,
    evaluate_group_cv_model,
)
from relay.tracking import load_tracking_tables

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("relay.phase3a")


# ----------------------------------------------------------------------
# Canonical Phase 3A Feature Group Definitions (Purely Causal at <= t0)
# ----------------------------------------------------------------------
FEATURE_GROUPS: dict[str, dict[str, Any]] = {
    "static_spatial_standard": {
        "description": "Conventional single-instant spatial & trailing-5-frame kinematic baselines (exact M2 feature set).",
        "numeric": [
            "nearest_dist_start_m_exact",
            "second_nearest_dist_start_m",
            "nearest_def_closing_speed_mps",
            "ball_pressure_dist_m",
            "att_dist_to_goal_m",
            "attacker_speed_start",
        ],
        "categorical": [],
    },
    "extended_relay_spatial": {
        "description": "Pass-geometry separation & team block spread at t0.",
        "numeric": [
            "ball_to_att_dist_m",
            "dx_ahead_of_ball_m",
            "def_width_m",
            "def_length_m",
        ],
        "categorical": [],
    },
    "defensive_coverage": {
        "description": "Directional kinematic Time-to-Intercept, lane interception margin, backup defender TTI, and exposure state at t0.",
        "numeric": [
            "best_delta_t_start_s",
            "best_tti_start_s",
            "backup_tti_start_s",
            "is_exposed_at_start",
        ],
        "categorical": [],
    },
    "temporal_handover": {
        "description": "Temporal transition dynamics observed at t0 over prior history [t0-L..t0].",
        "numeric": [
            "coverage_drop_05s",
            "prior_cover_duration_s",
        ],
        "categorical": [
            "landmark_type",
        ],
    },
    "exposure_danger": {
        "description": "Spatial goal/centrality/open-lane danger score derived at t0.",
        "numeric": [
            "danger_score_start",
        ],
        "categorical": [],
    },
    "orientation_readiness_experimental": {
        "description": "Body-pose orientation misalignment & ORP (available only on 2 pose matches 1925299 & 1996435; excluded from 20-match M3-M5).",
        "numeric": [
            "def_heading_misalign_deg",
            "def_orp_s",
            "def_torso_twist_deg",
        ],
        "categorical": [],
    },
    "tracking_quality_metadata": {
        "description": "Detection flags used for subset stratification and +0.15s TTI uncertainty penalty (not fed directly as M3-M5 columns).",
        "numeric": [],
        "categorical": [
            "attacker_detected",
            "primary_defender_detected",
            "both_detected_start",
            "both_detected_hist5",
            "strict_hist_detected",
        ],
    },
}


CANONICAL_NUMERIC_ORDER = list(CANONICAL_PROSPECTIVE_NUMERIC_ORDER)


def _collect_group_cols(group_names: list[str]) -> tuple[list[str], list[str]]:
    raw_num: set[str] = set()
    cat_cols: list[str] = []
    for g in group_names:
        raw_num.update(FEATURE_GROUPS[g]["numeric"])
        cat_cols.extend(FEATURE_GROUPS[g]["categorical"])
    num_ordered = [c for c in CANONICAL_NUMERIC_ORDER if c in raw_num]
    # Append any remaining features (none in M1-M5) deterministically
    for g in group_names:
        for c in FEATURE_GROUPS[g]["numeric"]:
            if c not in num_ordered:
                num_ordered.append(c)
    return num_ordered, list(dict.fromkeys(cat_cols))


def _serialize_result(res: ModelEvalResult, numeric_cols: list[str], cat_cols: list[str]) -> dict[str, Any]:
    return {
        "model_name": res.model_name,
        "n_features": len(numeric_cols) + len(cat_cols),
        "numeric_features": numeric_cols,
        "categorical_features": cat_cols,
        "n_samples": res.n_samples,
        "n_positives": res.n_positives,
        "base_rate": res.base_rate,
        "n_matches": res.n_matches,
        "n_boot": res.n_boot,
        "pr_auc": res.pr_auc,
        "pr_auc_ci95_low": res.pr_auc_ci95[0],
        "pr_auc_ci95_high": res.pr_auc_ci95[1],
        "roc_auc": res.roc_auc,
        "roc_auc_ci95_low": res.roc_auc_ci95[0],
        "roc_auc_ci95_high": res.roc_auc_ci95[1],
        "brier_score": res.brier_score,
        "brier_skill_score": res.brier_skill_score,
        "bss_ci95_low": res.bss_ci95[0],
        "bss_ci95_high": res.bss_ci95[1],
        "quantile_ece": res.quantile_ece,
        "equal_width_ece": res.equal_width_ece,
        "precision_top10": res.precision,
        "recall_top10": res.recall,
        "f1_top10": res.f1,
        "per_fold_pr_auc": [float(f["pr_auc"]) for f in res.per_fold],
        "per_fold_roc_auc": [float(f["roc_auc"]) for f in res.per_fold],
        "per_fold_bss": [float(f["brier_skill_score"]) for f in res.per_fold],
        "per_fold": res.per_fold,
    }


def _annotate_strict_detection_history(cohort_df: pl.DataFrame, cfg: RelayConfig) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Annotate exact detection-history flags while preserving exact cohort row order."""
    mids = sorted(cohort_df["match_id"].unique().to_list())
    parts: list[pl.DataFrame] = []
    audit = {
        "all_landmarks": 0,
        "detected_at_t0_both": 0,
        "detected_at_t0_both_and_ball": 0,
        "detected_w5_core_and_ball": 0,
        "detected_w9_strict_core_and_ball": 0,
        "detected_w5_all_players_pitchwide": 0,
    }
    indexed_cohort = cohort_df.with_row_index("_orig_row_idx")

    for mid in mids:
        c_part = indexed_cohort.filter(pl.col("match_id") == mid)
        f_df, p_df = load_tracking_tables(int(mid), cfg.data)

        f_det = (
            f_df.sort(["period", "frame"])
            .with_columns(
                pl.col("ball_is_detected").fill_null(False).cast(pl.Int8).alias("_ball_t0"),
                pl.col("ball_is_detected")
                .fill_null(False)
                .cast(pl.Int8)
                .rolling_min(window_size=6, min_samples=6)
                .over("period")
                .alias("_ball_w5"),
                pl.col("ball_is_detected")
                .fill_null(False)
                .cast(pl.Int8)
                .rolling_min(window_size=10, min_samples=10)
                .over("period")
                .alias("_ball_w9"),
                (pl.col("frame").diff().over("period") == 1)
                .fill_null(True)
                .cast(pl.Int8)
                .rolling_min(window_size=9, min_samples=9)
                .over("period")
                .alias("_cont_w9"),
            )
            .select([pl.col("frame").cast(pl.Int64).alias("frame_start"), "_ball_t0", "_ball_w5", "_ball_w9", "_cont_w9"])
        )

        p_det = (
            p_df.sort(["player_id", "period", "frame"])
            .with_columns(
                pl.col("is_detected")
                .fill_null(False)
                .cast(pl.Int8)
                .rolling_min(window_size=6, min_samples=6)
                .over(["player_id", "period"])
                .alias("_p_w5"),
                pl.col("is_detected")
                .fill_null(False)
                .cast(pl.Int8)
                .rolling_min(window_size=10, min_samples=10)
                .over(["player_id", "period"])
                .alias("_p_w9"),
            )
            .select([pl.col("frame").cast(pl.Int64).alias("frame_start"), pl.col("player_id").cast(pl.Int64), "_p_w5", "_p_w9"])
        )

        all_p_w5 = (
            p_df.group_by(["period", "frame"])
            .agg(pl.col("is_detected").fill_null(False).min().cast(pl.Int8).alias("_allp_f"))
            .sort(["period", "frame"])
            .with_columns(
                pl.col("_allp_f").rolling_min(window_size=6, min_samples=6).over("period").alias("_allp_w5")
            )
            .select([pl.col("frame").cast(pl.Int64).alias("frame_start"), "_allp_w5"])
        )

        joined = (
            c_part.join(f_det, on="frame_start", how="left")
            .join(
                p_det.rename({"player_id": "attacker_id", "_p_w5": "_att_w5", "_p_w9": "_att_w9"}),
                on=["frame_start", "attacker_id"],
                how="left",
            )
            .join(
                p_det.rename({"player_id": "outgoing_defender_id", "_p_w5": "_out_w5", "_p_w9": "_out_w9"}),
                on=["frame_start", "outgoing_defender_id"],
                how="left",
            )
            .join(all_p_w5, on="frame_start", how="left")
            .with_columns(
                (
                    (pl.col("both_detected_start") == True)
                    & (pl.col("both_detected_hist5") == True)
                    & (pl.col("_ball_w9") == 1)
                    & (pl.col("_att_w9") == 1)
                    & (pl.col("_out_w9") == 1)
                    & (pl.col("_cont_w9") == 1)
                )
                .fill_null(False)
                .alias("strict_hist_detected"),
                (
                    (pl.col("both_detected_start") == True)
                    & (pl.col("both_detected_hist5") == True)
                    & (pl.col("_ball_w5") == 1)
                    & (pl.col("_att_w5") == 1)
                    & (pl.col("_out_w5") == 1)
                )
                .fill_null(False)
                .alias("strict_hist5_detected"),
            )
        )

        audit["all_landmarks"] += joined.height
        audit["detected_at_t0_both"] += int(joined.filter(pl.col("both_detected_start") == True).height)
        audit["detected_at_t0_both_and_ball"] += int(
            joined.filter((pl.col("both_detected_start") == True) & (pl.col("_ball_t0") == 1)).height
        )
        audit["detected_w5_core_and_ball"] += int(joined.filter(pl.col("strict_hist5_detected") == True).height)
        audit["detected_w9_strict_core_and_ball"] += int(joined.filter(pl.col("strict_hist_detected") == True).height)
        audit["detected_w5_all_players_pitchwide"] += int(
            joined.filter((pl.col("strict_hist5_detected") == True) & (pl.col("_allp_w5") == 1)).height
        )

        parts.append(joined.drop(["_ball_t0", "_ball_w5", "_ball_w9", "_cont_w9", "_att_w5", "_att_w9", "_out_w5", "_out_w9", "_allp_w5"]))

    restored = pl.concat(parts, how="diagonal_relaxed").sort("_orig_row_idx").drop("_orig_row_idx")
    return restored, audit


def _generate_phase3a_figures(
    out_dir: Path,
    ablation_summary: dict[str, Any],
    perm_hgbt: dict[str, Any],
    logo_hgbt: dict[str, Any],
    comparisons: dict[str, Any],
    detection_summary: dict[str, Any],
) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "figure.facecolor": "#0F172A",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "text.color": "#F8FAFC",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "font.size": 9.5,
        }
    )

    # 1. Ablation Ladder (Experiments A..F across Logistic & HGBT)
    exp_keys = ["Exp A", "Exp B", "Exp C", "Exp D", "Exp E", "Exp F"]
    short_lbls = [
        "A: Spatial\nBase (6)",
        "B: +Cov.\n(10)",
        "C: +Temp.\n(13)",
        "D: +Danger\n(14)",
        "E: Full RELAY\n(18)",
        "F: No Dyn.\n(13)",
    ]
    log_rows = [ablation_summary["logistic"][k] for k in exp_keys]
    hgbt_rows = [ablation_summary["hgbt"][k] for k in exp_keys]

    x = np.arange(len(exp_keys))
    w = 0.36

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220)
    for ax, metric_key, ci_lo_k, ci_hi_k, title, ylabel, ref_val in [
        (ax1, "pr_auc", "pr_auc_ci95_low", "pr_auc_ci95_high", "A. PR-AUC Ablation Ladder", "Out-of-Fold PR-AUC", float(log_rows[0]["base_rate"])),
        (ax2, "roc_auc", "roc_auc_ci95_low", "roc_auc_ci95_high", "B. ROC-AUC Ablation Ladder", "Out-of-Fold ROC-AUC", 0.50),
        (ax3, "brier_skill_score", "bss_ci95_low", "bss_ci95_high", "C. Brier Skill Score Ladder", "BSS vs. Base Rate", 0.0),
    ]:
        lv = [r[metric_key] for r in log_rows]
        le_lo = [max(0.0, r[metric_key] - r[ci_lo_k]) for r in log_rows]
        le_hi = [max(0.0, r[ci_hi_k] - r[metric_key]) for r in log_rows]
        hv = [r[metric_key] for r in hgbt_rows]
        he_lo = [max(0.0, r[metric_key] - r[ci_lo_k]) for r in hgbt_rows]
        he_hi = [max(0.0, r[ci_hi_k] - r[metric_key]) for r in hgbt_rows]

        b_l = ax.bar(x - w / 2, lv, width=w, color="#38BDF8", label="Logistic Regression")
        b_h = ax.bar(x + w / 2, hv, width=w, color="#10B981", label="HistGradientBoosting")
        ax.errorbar(x - w / 2, lv, yerr=[le_lo, le_hi], fmt="none", ecolor="#E2E8F0", elinewidth=1.1, capsize=3)
        ax.errorbar(x + w / 2, hv, yerr=[he_lo, he_hi], fmt="none", ecolor="#F8FAFC", elinewidth=1.1, capsize=3)
        ax.axhline(ref_val, color="#EF4444", linestyle="--", linewidth=1.0)
        ax.set_xticks(x, short_lbls, fontsize=8.0)
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
        if ax is ax1:
            ax.legend(loc="upper left", fontsize=8)
        for bar, v, hi in zip(b_h, hv, he_hi):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + hi + (0.0015 if metric_key != "roc_auc" else 0.005),
                f"{v:.4f}" if metric_key != "roc_auc" else f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#A7F3D0",
                fontweight="bold",
            )
    ax2.set_ylim(0.55, 0.83)
    fig.suptitle("Phase 3A Controlled Feature Ablation (n=59,792 Landmarks, 20 Matches, 5-Fold GroupKFold)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_ablation_ladder.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Held-out OOF Permutation Importance (Single Features + Groups) & LOGO for M5 HGBT
    fig, (ax_f, ax_g) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=220)
    feats = list(reversed(perm_hgbt["individual_features"]))
    f_names = [f["feature"] for f in feats]
    f_vals = [f["mean_delta_pr_auc"] for f in feats]
    f_stds = [f["std_fold_delta_pr_auc"] for f in feats]
    y_pos = np.arange(len(f_names))
    f_cols = ["#10B981" if v > 0 else "#64748B" for v in f_vals]
    ax_f.barh(y_pos, f_vals, xerr=f_stds, color=f_cols, height=0.65, ecolor="#CBD5E1", capsize=2.5)
    ax_f.axvline(0.0, color="#F8FAFC", linestyle="--", linewidth=0.9)
    ax_f.set_yticks(y_pos, f_names, fontsize=8.0)
    ax_f.set_xlabel("Held-Out Fold PR-AUC Drop (Mean ± Fold SD, 10 Repeats)")
    ax_f.set_title("A. Held-Out Single-Feature Permutation (M5 HGBT)", fontweight="bold", pad=10)
    ax_f.grid(axis="x", alpha=0.2)

    grps = perm_hgbt["feature_groups"]
    g_names = [g["group"] for g in grps]
    g_perm = [g["mean_delta_pr_auc"] for g in grps]
    logo_map = {r["dropped_group"]: (ablation_summary["hgbt"]["Exp E"]["pr_auc"] - r["pr_auc"]) for r in logo_hgbt}
    g_logo = [logo_map.get(g, 0.0) for g in g_names]
    yg = np.arange(len(g_names))
    ax_g.barh(yg - 0.18, g_perm, height=0.34, color="#38BDF8", label="Held-Out Group Permutation Drop")
    ax_g.barh(yg + 0.18, g_logo, height=0.34, color="#F59E0B", label="Leave-One-Group-Out CV Retrain Drop")
    ax_g.axvline(0.0, color="#F8FAFC", linestyle="--", linewidth=0.9)
    ax_g.set_yticks(yg, g_names, fontsize=8.5)
    ax_g.set_xlabel("PR-AUC Degradation When Removed / Permuted")
    ax_g.set_title("B. Feature-Group Permutation vs. LOGO Retrain (M5 HGBT)", fontweight="bold", pad=10)
    ax_g.grid(axis="x", alpha=0.2)
    ax_g.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_oof_permutation_and_logo.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Paired Match-by-Match Differences across 20 Matches
    pair_keys = ["M2_vs_M4", "M2_vs_M5", "M3_vs_M4", "M4_vs_M5", "ExpB_vs_ExpC_hgbt", "ExpF_vs_ExpE_hgbt"]
    pair_titles = [
        "M2 → M4\n(Log.)",
        "M2 → M5\n(HGBT)",
        "M3 → M4\n(Log.)",
        "M4 → M5\n(Tree)",
        "B → C\n(HGBT)",
        "F → E\n(HGBT)",
    ]
    fig, (ax_p1, ax_p2) = plt.subplots(1, 2, figsize=(13.5, 4.7), dpi=220)
    for ax, mkey, ttl, ylbl in [
        (ax_p1, "delta_pr_auc", "A. Paired 20-Match ΔPR-AUC Distribution", "Per-Match ΔPR-AUC (Model B − Model A)"),
        (ax_p2, "delta_bss", "B. Paired 20-Match ΔBSS Distribution", "Per-Match ΔBSS (Model B − Model A)"),
    ]:
        data = [[r[mkey] for r in comparisons[pk]["per_match"] if np.isfinite(r[mkey])] for pk in pair_keys]
        bp = ax.boxplot(data, tick_labels=pair_titles, patch_artist=True, showmeans=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("#1E293B")
            patch.set_edgecolor("#38BDF8")
        for med in bp["medians"]:
            med.set_color("#F59E0B")
            med.set_linewidth(1.8)
        for mn in bp["means"]:
            mn.set_markerfacecolor("#10B981")
            mn.set_markeredgecolor("#10B981")
        ax.axhline(0.0, color="#EF4444", linestyle="--", linewidth=1.0)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_title(ttl, fontweight="bold", pad=10)
        ax.set_ylabel(ylbl)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_paired_match_deltas.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Strict Detection-History Comparison (All vs t0 Detected vs Strict Complete History)
    sub_keys = ["all_observations", "detected_at_t0_partial_hist", "strict_complete_history_w9"]
    sub_lbls = [
        f"All Landmarks\n(n={detection_summary['all_observations']['n_samples']:,})",
        f"Detected at t0 Only\n(Partial Hist, n={detection_summary['detected_at_t0_partial_hist']['n_samples']:,})",
        f"Strict Complete Hist [t0-9..t0]\n(n={detection_summary['strict_complete_history_w9']['n_samples']:,})",
    ]
    models = ["M2: Standard Spatial/Kinematic", "M3: RELAY (No Temporal Dynamics)", "M4: RELAY Logistic", "M5: RELAY HGBT"]
    m_colors = ["#64748B", "#94A3B8", "#38BDF8", "#10B981"]
    xs = np.arange(len(sub_keys))
    bw = 0.19

    fig, (ax_d1, ax_d2) = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=220)
    for idx, (mname, col) in enumerate(zip(models, m_colors)):
        offset = (idx - 1.5) * bw
        prs = [detection_summary[sk]["models"][mname]["pr_auc"] for sk in sub_keys]
        bsss = [detection_summary[sk]["models"][mname]["brier_skill_score"] for sk in sub_keys]
        ax_d1.bar(xs + offset, prs, width=bw, color=col, label=mname)
        ax_d2.bar(xs + offset, bsss, width=bw, color=col, label=mname)
    ax_d1.set_xticks(xs, sub_lbls, fontsize=8.5)
    ax_d2.set_xticks(xs, sub_lbls, fontsize=8.5)
    ax_d1.set_ylim(0.0, 0.078)
    ax_d2.set_ylim(0.0, 0.025)
    ax_d1.set_title("A. PR-AUC Across Tracking-History Regimes", fontweight="bold", pad=10)
    ax_d2.set_title("B. Brier Skill Score Across Tracking-History Regimes", fontweight="bold", pad=10)
    ax_d1.set_ylabel("5-Fold GroupKFold PR-AUC")
    ax_d2.set_ylabel("Brier Skill Score")
    ax_d1.grid(axis="y", alpha=0.2)
    ax_d2.grid(axis="y", alpha=0.2)
    ax_d1.legend(loc="upper left", ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_detection_history_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = RelayConfig()
    v2_cohort_path = Path(cfg.data.cache_dir) / "research" / "causal_v2" / "prospective_cohort.parquet"
    if not v2_cohort_path.exists():
        raise FileNotFoundError(f"Expected Phase 2 prospective cohort at {v2_cohort_path}")

    out_dir = Path(cfg.data.cache_dir) / "research" / "causal_v3_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading exact 59,792 prospective cohort landmarks from %s...", v2_cohort_path)
    cohort_raw = pl.read_parquet(v2_cohort_path)
    cohort_df, det_audit = _annotate_strict_detection_history(cohort_raw, cfg)
    assert cohort_df.height == cohort_raw.height == 59792, f"Cohort modified unexpectedly: {cohort_df.height}"
    logger.info("Detection audit: %s", det_audit)

    # Save canonical feature group definitions
    (out_dir / "feature_groups.json").write_text(json.dumps(FEATURE_GROUPS, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # PART B: Controlled Ablation Experiments (A..F + F_handover_only)
    # ------------------------------------------------------------------
    ablation_specs: dict[str, tuple[str, list[str], list[str]]] = {
        "Exp A": ("Exp A: Standard Spatial/Kinematic Baseline", *_collect_group_cols(["static_spatial_standard"])),
        "Exp B": ("Exp B: Spatial + Defensive Coverage", *_collect_group_cols(["static_spatial_standard", "defensive_coverage"])),
        "Exp C": ("Exp C: Spatial + Coverage + Temporal Handover", *_collect_group_cols(["static_spatial_standard", "defensive_coverage", "temporal_handover"])),
        "Exp D": ("Exp D: Spatial + Coverage + Temporal + Exposure", *_collect_group_cols(["static_spatial_standard", "defensive_coverage", "temporal_handover", "exposure_danger"])),
        "Exp E": ("Exp E: Full RELAY Model", *_collect_group_cols(["static_spatial_standard", "extended_relay_spatial", "defensive_coverage", "temporal_handover", "exposure_danger"])),
        "Exp F": (
            "Exp F: Full RELAY Without Temporal Dynamics",
            [
                c
                for c in _collect_group_cols(["static_spatial_standard", "extended_relay_spatial", "defensive_coverage", "exposure_danger"])[0]
                if c not in {"attacker_speed_start", "nearest_def_closing_speed_mps"}
            ],
            [],
        ),
        "Exp F_handover_only": (
            "Exp F2: Full RELAY Minus Handover Dynamics Only",
            *_collect_group_cols(["static_spatial_standard", "extended_relay_spatial", "defensive_coverage", "exposure_danger"]),
        ),
    }

    ablation_summary: dict[str, dict[str, Any]] = {"logistic": {}, "hgbt": {}}
    per_fold_all: dict[str, dict[str, Any]] = {"logistic": {}, "hgbt": {}}
    eval_objects: dict[str, dict[str, ModelEvalResult]] = {"logistic": {}, "hgbt": {}}

    for kind in ("logistic", "hgbt"):
        for exp_key, (label, num_cols, cat_cols) in ablation_specs.items():
            logger.info("Running [%s] %s (%d features)...", kind, label, len(num_cols) + len(cat_cols))
            res = evaluate_group_cv_model(
                cohort_df,
                model_name=f"{label} ({kind})",
                numeric_features=num_cols,
                categorical_features=cat_cols,
                estimator_kind=kind,
                n_splits=5,
                random_state=42,
                n_boot=1000,
            )
            eval_objects[kind][exp_key] = res
            ablation_summary[kind][exp_key] = _serialize_result(res, num_cols, cat_cols)
            per_fold_all[kind][exp_key] = res.per_fold

    # Sanity-verify Exp A (logistic) == M2, Exp F (logistic) == M3, Exp E (logistic) == M4, Exp E (hgbt) == M5
    ref_folds = eval_objects["hgbt"]["Exp E"].fold_ids
    oof_out = cohort_df.select(
        [
            "match_id",
            "frame_start",
            "attacker_id",
            "landmark_type",
            "both_detected_start",
            "both_detected_hist5",
            "strict_hist5_detected",
            "strict_hist_detected",
            pl.col("pass_received_within_horizon").cast(pl.Int8).alias("y_true"),
        ]
    ).with_columns(pl.Series("fold_id", ref_folds, dtype=pl.Int32))

    for kind in ("logistic", "hgbt"):
        for exp_key, res in eval_objects[kind].items():
            assert np.array_equal(res.fold_ids, ref_folds), f"Fold mismatch on {kind}/{exp_key}"
            col_slug = f"prob_{exp_key.lower().replace(' ', '_')}_{kind}"
            oof_out = oof_out.with_columns(pl.Series(col_slug, res.oof_probs, dtype=pl.Float64))
    oof_out.write_parquet(out_dir / "oof_predictions.parquet")

    # Verify exact match with Phase 2 saved OOF probabilities for M2, M3, M4, M5
    v2_oof = pl.read_parquet(Path(cfg.data.cache_dir) / "research" / "causal_v2" / "oof_predictions.parquet")
    assert np.allclose(eval_objects["logistic"]["Exp A"].oof_probs, v2_oof["prob_m2_spatial_kinematic"].to_numpy(), atol=1e-12)
    assert np.allclose(eval_objects["logistic"]["Exp F"].oof_probs, v2_oof["prob_m3_relay_static"].to_numpy(), atol=1e-12)
    assert np.allclose(eval_objects["logistic"]["Exp E"].oof_probs, v2_oof["prob_m4_relay_logistic"].to_numpy(), atol=1e-12)
    assert np.allclose(eval_objects["hgbt"]["Exp E"].oof_probs, v2_oof["prob_m5_relay_hgbt"].to_numpy(), atol=1e-12)
    logger.info("Verified exact OOF probability parity with Phase 2 M2, M3, M4, and M5.")

    # ------------------------------------------------------------------
    # PART C: Strict Detection-History Comparison
    # ------------------------------------------------------------------
    subsets = {
        "all_observations": cohort_df,
        "detected_at_t0_partial_hist": cohort_df.filter(pl.col("both_detected_start") == True),
        "strict_complete_history_w9": cohort_df.filter(pl.col("strict_hist_detected") == True),
    }
    det_benchmark_specs = [
        ("M1: Nearest Defender", ["nearest_dist_start_m_exact"], [], "logistic"),
        ("M2: Standard Spatial/Kinematic", *ablation_specs["Exp A"][1:], "logistic"),
        ("M3: RELAY (No Temporal Dynamics)", *ablation_specs["Exp F"][1:], "logistic"),
        ("M4: RELAY Logistic", *ablation_specs["Exp E"][1:], "logistic"),
        ("M5: RELAY HGBT", *ablation_specs["Exp E"][1:], "hgbt"),
        ("Exp A: Spatial/Kinematic (HGBT)", *ablation_specs["Exp A"][1:], "hgbt"),
        ("Exp B: Spatial + Coverage (HGBT)", *ablation_specs["Exp B"][1:], "hgbt"),
        ("Exp C: Spatial + Coverage + Temporal (HGBT)", *ablation_specs["Exp C"][1:], "hgbt"),
        ("Exp F: No Temporal (HGBT)", *ablation_specs["Exp F"][1:], "hgbt"),
    ]
    detection_summary: dict[str, Any] = {"audit_counts": det_audit}
    for sub_name, sub_df in subsets.items():
        logger.info("Evaluating tracking regime `%s` (n=%d, pos=%d)...", sub_name, sub_df.height, int(sub_df["pass_received_within_horizon"].sum()))
        m_res: dict[str, Any] = {}
        for mname, ncols, ccols, kind in det_benchmark_specs:
            r = evaluate_group_cv_model(
                sub_df,
                model_name=mname,
                numeric_features=ncols,
                categorical_features=ccols,
                estimator_kind=kind,
                n_splits=5,
                random_state=42,
                n_boot=1000,
            )
            m_res[mname] = _serialize_result(r, ncols, ccols)
        detection_summary[sub_name] = {
            "n_samples": sub_df.height,
            "n_positives": int(sub_df["pass_received_within_horizon"].sum()),
            "base_rate": float(sub_df["pass_received_within_horizon"].mean()),
            "models": m_res,
        }

    # ------------------------------------------------------------------
    # PART D: Paired Match-Level Statistical Comparisons
    # ------------------------------------------------------------------
    groups_arr = cohort_df["match_id"].to_numpy()
    y_arr = cohort_df["pass_received_within_horizon"].cast(pl.Int8).to_numpy()

    comp_pairs = [
        ("M3_vs_M4", "M3 (No Temporal Logistic)", eval_objects["logistic"]["Exp F"].oof_probs, "M4 (Full RELAY Logistic)", eval_objects["logistic"]["Exp E"].oof_probs),
        ("M4_vs_M5", "M4 (Full RELAY Logistic)", eval_objects["logistic"]["Exp E"].oof_probs, "M5 (Full RELAY HGBT)", eval_objects["hgbt"]["Exp E"].oof_probs),
        ("M2_vs_M4", "M2 (Spatial Baseline Logistic)", eval_objects["logistic"]["Exp A"].oof_probs, "M4 (Full RELAY Logistic)", eval_objects["logistic"]["Exp E"].oof_probs),
        ("M2_vs_M5", "M2 (Spatial Baseline Logistic)", eval_objects["logistic"]["Exp A"].oof_probs, "M5 (Full RELAY HGBT)", eval_objects["hgbt"]["Exp E"].oof_probs),
        ("ExpA_vs_ExpE_hgbt", "Exp A (Spatial HGBT)", eval_objects["hgbt"]["Exp A"].oof_probs, "Exp E (Full RELAY HGBT)", eval_objects["hgbt"]["Exp E"].oof_probs),
        ("ExpB_vs_ExpC_hgbt", "Exp B (Spatial+Cov HGBT)", eval_objects["hgbt"]["Exp B"].oof_probs, "Exp C (Spatial+Cov+Temp HGBT)", eval_objects["hgbt"]["Exp C"].oof_probs),
        ("ExpF_vs_ExpE_hgbt", "Exp F (No Temporal HGBT)", eval_objects["hgbt"]["Exp F"].oof_probs, "Exp E (Full RELAY HGBT)", eval_objects["hgbt"]["Exp E"].oof_probs),
        ("ExpF2_vs_ExpE_hgbt", "Exp F2 (No Handover Only HGBT)", eval_objects["hgbt"]["Exp F_handover_only"].oof_probs, "Exp E (Full RELAY HGBT)", eval_objects["hgbt"]["Exp E"].oof_probs),
        ("ExpB_vs_ExpC_logistic", "Exp B (Spatial+Cov Logistic)", eval_objects["logistic"]["Exp B"].oof_probs, "Exp C (Spatial+Cov+Temp Logistic)", eval_objects["logistic"]["Exp C"].oof_probs),
    ]
    comparisons: dict[str, Any] = {}
    match_csv_rows: list[dict[str, Any]] = []
    for ck, na, pa, nb, pb in comp_pairs:
        res_c = compute_paired_match_comparisons(groups_arr, y_arr, pa, pb, name_a=na, name_b=nb, n_boot=1000, seed=42)
        comparisons[ck] = res_c
        for pm in res_c["per_match"]:
            match_csv_rows.append({"comparison": ck, "model_a": na, "model_b": nb, **pm})

    pl.DataFrame(match_csv_rows).write_csv(out_dir / "match_by_match_metrics.csv")
    (out_dir / "match_level_comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # PART E: Held-Out OOF Permutation Importance & Leave-One-Group-Out CV
    # ------------------------------------------------------------------
    full_num, full_cat = _collect_group_cols(
        ["static_spatial_standard", "extended_relay_spatial", "defensive_coverage", "temporal_handover", "exposure_danger"]
    )
    active_group_map = {
        g: [*FEATURE_GROUPS[g]["numeric"], *FEATURE_GROUPS[g]["categorical"]]
        for g in ["static_spatial_standard", "extended_relay_spatial", "defensive_coverage", "temporal_handover", "exposure_danger"]
    }
    logger.info("Computing held-out OOF permutation importance for M5 (HGBT) & M4 (Logistic)...")
    perm_hgbt = compute_oof_permutation_importance(
        cohort_df,
        numeric_features=full_num,
        categorical_features=full_cat,
        feature_groups=active_group_map,
        estimator_kind="hgbt",
        n_splits=5,
        n_repeats=10,
        random_state=42,
    )
    perm_logistic = compute_oof_permutation_importance(
        cohort_df,
        numeric_features=full_num,
        categorical_features=full_cat,
        feature_groups=active_group_map,
        estimator_kind="logistic",
        n_splits=5,
        n_repeats=10,
        random_state=42,
    )
    (out_dir / "permutation_importance.json").write_text(
        json.dumps({"hgbt": perm_hgbt, "logistic": perm_logistic}, indent=2), encoding="utf-8"
    )

    logo_results: dict[str, list[dict[str, Any]]] = {"logistic": [], "hgbt": []}
    all_5_groups = ["static_spatial_standard", "extended_relay_spatial", "defensive_coverage", "temporal_handover", "exposure_danger"]
    for kind in ("logistic", "hgbt"):
        full_pr = ablation_summary[kind]["Exp E"]["pr_auc"]
        full_roc = ablation_summary[kind]["Exp E"]["roc_auc"]
        full_bss = ablation_summary[kind]["Exp E"]["brier_skill_score"]
        for drop_g in all_5_groups:
            kept = [g for g in all_5_groups if g != drop_g]
            ncols, ccols = _collect_group_cols(kept)
            r_logo = evaluate_group_cv_model(
                cohort_df,
                model_name=f"LOGO minus {drop_g} ({kind})",
                numeric_features=ncols,
                categorical_features=ccols,
                estimator_kind=kind,
                n_splits=5,
                random_state=42,
                n_boot=1000,
            )
            ser = _serialize_result(r_logo, ncols, ccols)
            ser["dropped_group"] = drop_g
            ser["delta_pr_auc_vs_full"] = r_logo.pr_auc - full_pr
            ser["delta_roc_auc_vs_full"] = r_logo.roc_auc - full_roc
            ser["delta_bss_vs_full"] = r_logo.brier_skill_score - full_bss
            logo_results[kind].append(ser)
    (out_dir / "logo_ablation.json").write_text(json.dumps(logo_results, indent=2), encoding="utf-8")

    # Save master ablation & per-fold JSONs
    full_payload = {
        "schema_version": "causal_v3_ablation",
        "cohort_source": str(v2_cohort_path),
        "n_matches": 20,
        "n_samples": cohort_df.height,
        "n_positives": int(cohort_df["pass_received_within_horizon"].sum()),
        "base_rate": float(cohort_df["pass_received_within_horizon"].mean()),
        "random_state": 42,
        "n_splits": 5,
        "n_boot": 1000,
        "ablation_experiments": ablation_summary,
        "strict_detection_history": detection_summary,
    }
    (out_dir / "ablation_results.json").write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
    (out_dir / "per_fold_metrics.json").write_text(json.dumps(per_fold_all, indent=2), encoding="utf-8")

    # Figures
    _generate_phase3a_figures(
        out_dir=out_dir,
        ablation_summary=ablation_summary,
        perm_hgbt=perm_hgbt,
        logo_hgbt=logo_results["hgbt"],
        comparisons=comparisons,
        detection_summary=detection_summary,
    )

    print("\n=== PHASE 3A ABLATION LADDER (LOGISTIC vs HGBT, n=59,792) ===")
    for kind in ("logistic", "hgbt"):
        print(f"\n[{kind.upper()}]")
        for ek in ["Exp A", "Exp B", "Exp C", "Exp D", "Exp E", "Exp F", "Exp F_handover_only"]:
            r = ablation_summary[kind][ek]
            print(
                f"  {r['model_name']:<52} p={r['n_features']:2d} | PR={r['pr_auc']:.4f} "
                f"[{r['pr_auc_ci95_low']:.4f},{r['pr_auc_ci95_high']:.4f}] | "
                f"ROC={r['roc_auc']:.4f} | BSS={r['brier_skill_score']:+.4f} | qECE={r['quantile_ece']:.5f}"
            )

    print("\n=== PAIRED MATCH-LEVEL COMPARISONS (20 MATCHES) ===")
    for ck in ["M3_vs_M4", "M4_vs_M5", "M2_vs_M4", "M2_vs_M5", "ExpF_vs_ExpE_hgbt", "ExpF2_vs_ExpE_hgbt", "ExpB_vs_ExpC_hgbt"]:
        c = comparisons[ck]
        cb = c["pooled_cluster_bootstrap"]
        md = c["paired_match_distribution"]
        print(
            f"  {ck:<20} | Pooled ΔPR={cb['delta_pr_auc']['pooled_diff']:+.4f} "
            f"[{cb['delta_pr_auc']['ci95'][0]:+.4f}, {cb['delta_pr_auc']['ci95'][1]:+.4f}] (p_boot={cb['delta_pr_auc']['p_boot_two_sided']:.4f}) | "
            f"Wins={md['delta_pr_auc']['wins_b_over_a']}/20 (Wilcoxon p={md['delta_pr_auc']['wilcoxon_p']:.4f}) | "
            f"ΔBSS={cb['delta_bss']['pooled_diff']:+.4f} (Wilcoxon p={md['delta_bss']['wilcoxon_p']:.4f})"
        )

    print("\n=== HELD-OUT PERMUTATION TOP 8 FEATURES (M5 HGBT) ===")
    for row in perm_hgbt["individual_features"][:8]:
        print(
            f"  {row['feature']:<30} ΔPR={row['mean_delta_pr_auc']:+.5f} (±{row['std_fold_delta_pr_auc']:.5f}, "
            f"{row['positive_folds_pr']}/{row['n_folds']} folds+) | ΔROC={row['mean_delta_roc_auc']:+.5f}"
        )


if __name__ == "__main__":
    main()
