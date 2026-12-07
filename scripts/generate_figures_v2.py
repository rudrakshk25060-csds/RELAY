"""Generate Phase 2 prospective causal evaluation figures from saved OOF & v2 outputs.

Writes:
- assets/fig2_benchmark_comparison_v2.png (5 models, PR-AUC, ROC-AUC, BSS with match-cluster 95% CIs)
- assets/fig3_calibration_reliability.png (zoomed low-probability quantile reliability diagram + qECE / BSS panel)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from relay.config import RelayConfig
from relay.evaluation import compute_brier_skill_score, compute_quantile_calibration_stats


def main() -> None:
    cfg = RelayConfig()
    v2_dir = Path(cfg.data.cache_dir) / "research" / "causal_v2"
    research_v2 = json.loads((v2_dir / "research_results_v2.json").read_text(encoding="utf-8"))
    oof_df = pl.read_parquet(v2_dir / "oof_predictions.parquet")

    assets_dir = Path("assets")
    assets_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "figure.facecolor": "#0F172A",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "text.color": "#F8FAFC",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "font.size": 10,
        }
    )

    # ------------------------------------------------------------------
    # Figure 2 v2: Prospective Causal Benchmark (M1-M5, Match-Cluster CIs)
    # ------------------------------------------------------------------
    cv_rows = research_v2["cv_all_landmarks"]
    short_names = {
        "M1: Nearest Defender": "M1: Nearest\nDefender",
        "M2: Standard Spatial/Kinematic": "M2: Standard\nSpatial/Kin.",
        "M3: RELAY (No Temporal Dynamics)": "M3: RELAY\n(No Dyn.)",
        "M4: RELAY Logistic": "M4: RELAY\nLogistic",
        "M5: RELAY HGBT": "M5: RELAY\nHGBT",
    }
    colors = ["#64748B", "#475569", "#94A3B8", "#38BDF8", "#10B981"]

    labels = [short_names.get(r["model_name"], r["model_name"]) for r in cv_rows]
    base_rate = float(cv_rows[0]["base_rate"])
    n_matches = int(cv_rows[0]["n_matches"])
    n_samples = int(cv_rows[0]["n_samples"])

    pr_vals = [float(r["pr_auc"]) for r in cv_rows]
    pr_err_lo = [max(0.0, float(r["pr_auc"]) - float(r["pr_auc_ci95_low"])) for r in cv_rows]
    pr_err_hi = [max(0.0, float(r["pr_auc_ci95_high"]) - float(r["pr_auc"])) for r in cv_rows]

    roc_vals = [float(r["roc_auc"]) for r in cv_rows]
    roc_err_lo = [max(0.0, float(r["roc_auc"]) - float(r["roc_auc_ci95_low"])) for r in cv_rows]
    roc_err_hi = [max(0.0, float(r["roc_auc_ci95_high"]) - float(r["roc_auc"])) for r in cv_rows]

    bss_vals = [float(r["brier_skill_score"]) for r in cv_rows]
    bss_err_lo = [max(0.0, float(r["brier_skill_score"]) - float(r["bss_ci95_low"])) for r in cv_rows]
    bss_err_hi = [max(0.0, float(r["bss_ci95_high"]) - float(r["brier_skill_score"])) for r in cv_rows]

    x = np.arange(len(labels))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=220)

    # Panel A: PR-AUC
    b1 = ax1.bar(x, pr_vals, color=colors, width=0.58)
    ax1.errorbar(
        x,
        pr_vals,
        yerr=[pr_err_lo, pr_err_hi],
        fmt="none",
        ecolor="#F8FAFC",
        elinewidth=1.4,
        capsize=4,
    )
    ax1.axhline(base_rate, color="#EF4444", linestyle="--", linewidth=1.2, label=f"Prevalence ({base_rate:.2%})")
    ax1.set_xticks(x, labels, fontsize=8.5)
    ax1.set_ylim(0.0, max(max(v + h for v, h in zip(pr_vals, pr_err_hi)) * 1.25, 0.08))
    ax1.set_title("A. PR-AUC (Match-Cluster 95% CI)", fontweight="bold", pad=10)
    ax1.set_ylabel("Out-of-Fold PR-AUC")
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(loc="upper left", fontsize=8)
    for bar, v, hi in zip(b1, pr_vals, pr_err_hi):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + hi + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: ROC-AUC
    b2 = ax2.bar(x, roc_vals, color=colors, width=0.58)
    ax2.errorbar(
        x,
        roc_vals,
        yerr=[roc_err_lo, roc_err_hi],
        fmt="none",
        ecolor="#F8FAFC",
        elinewidth=1.4,
        capsize=4,
    )
    ax2.axhline(0.50, color="#EF4444", linestyle="--", linewidth=1.2, label="Random (0.50)")
    ax2.set_xticks(x, labels, fontsize=8.5)
    ax2.set_ylim(0.45, max(max(v + h for v, h in zip(roc_vals, roc_err_hi)) + 0.06, 0.85))
    ax2.set_title("B. ROC-AUC (Match-Cluster 95% CI)", fontweight="bold", pad=10)
    ax2.set_ylabel("Out-of-Fold ROC-AUC")
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(loc="lower right", fontsize=8)
    for bar, v, hi in zip(b2, roc_vals, roc_err_hi):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + hi + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel C: Brier Skill Score
    b3 = ax3.bar(x, bss_vals, color=colors, width=0.58)
    ax3.errorbar(
        x,
        bss_vals,
        yerr=[bss_err_lo, bss_err_hi],
        fmt="none",
        ecolor="#F8FAFC",
        elinewidth=1.4,
        capsize=4,
    )
    ax3.axhline(0.0, color="#EF4444", linestyle="--", linewidth=1.2, label="Constant Base Rate (0.0)")
    ax3.set_xticks(x, labels, fontsize=8.5)
    min_bss = min(v - lo for v, lo in zip(bss_vals, bss_err_lo))
    max_bss = max(v + hi for v, hi in zip(bss_vals, bss_err_hi))
    ax3.set_ylim(min(-0.01, min_bss - 0.005), max(0.04, max_bss * 1.35))
    ax3.set_title("C. Brier Skill Score (Match-Cluster 95% CI)", fontweight="bold", pad=10)
    ax3.set_ylabel("BSS vs. Prevalence Baseline")
    ax3.grid(axis="y", alpha=0.2)
    ax3.legend(loc="upper left", fontsize=8)
    for bar, v, hi in zip(b3, bss_vals, bss_err_hi):
        ax3.text(bar.get_x() + bar.get_width() / 2, max(v + hi, 0.0) + 0.001, f"{v:+.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle(
        f"RELAY Causal V2 Prospective Evaluation (n={n_samples:,} landmarks across {n_matches} matches, 5-Fold Match GroupKFold)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(assets_dir / "fig2_benchmark_comparison_v2.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Zoomed Low-Probability Calibration & Quantile-ECE / BSS
    # ------------------------------------------------------------------
    y_true = oof_df["y_true"].to_numpy()
    cal_models = [
        ("M2: Standard Spatial/Kin.", "prob_m2_spatial_kinematic", "#94A3B8", "o"),
        ("M4: RELAY Logistic", "prob_m4_relay_logistic", "#38BDF8", "s"),
        ("M5: RELAY HGBT", "prob_m5_relay_hgbt", "#10B981", "^"),
    ]

    fig, (ax_rel, ax_ece) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=220)

    max_coord = 0.05
    for label, col_name, color, marker in cal_models:
        yp = oof_df[col_name].to_numpy()
        q_ece, q_bins = compute_quantile_calibration_stats(y_true, yp, n_bins=10)
        bss = compute_brier_skill_score(y_true, yp)
        xs = np.array([b["mean_pred"] for b in q_bins])
        ys = np.array([b["empirical_rate"] for b in q_bins])
        lo = np.maximum(0.0, ys - np.array([b["ci95_low"] for b in q_bins]))
        hi = np.maximum(0.0, np.array([b["ci95_high"] for b in q_bins]) - ys)
        max_coord = max(max_coord, float(np.max(xs)) * 1.15, float(np.max(ys + hi)) * 1.10)

        ax_rel.plot(xs, ys, marker=marker, linewidth=1.9, markersize=6, color=color, label=f"{label} (qECE={q_ece:.5f}, BSS={bss:+.4f})")
        ax_rel.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=color, alpha=0.55, elinewidth=1.2, capsize=3)

    axis_lim = min(max(max_coord, 0.06), 0.12)
    ax_rel.plot([0.0, axis_lim], [0.0, axis_lim], linestyle="--", color="#F8FAFC", linewidth=1.1, label="Perfect Calibration (y = x)")
    ax_rel.axhline(base_rate, linestyle=":", color="#EF4444", linewidth=1.0, label=f"Mean Base Rate ({base_rate:.2%})")
    ax_rel.set_xlim(0.0, axis_lim)
    ax_rel.set_ylim(0.0, axis_lim)
    ax_rel.set_xlabel("Mean Predicted Probability (10 Quantile Deciles)")
    ax_rel.set_ylabel("Empirical Exploitation Rate (95% CI)")
    ax_rel.set_title("A. Zoomed Quantile-Binned Reliability Diagram", fontweight="bold", pad=10)
    ax_rel.grid(True, alpha=0.2)
    ax_rel.legend(loc="upper left", fontsize=8)

    # Panel B: Quantile ECE across all 5 models
    q_eces = [float(r["quantile_ece"]) for r in cv_rows]
    b_q = ax_ece.bar(x, q_eces, color=colors, width=0.58)
    ax_ece.set_xticks(x, labels, fontsize=8.5)
    ax_ece.set_ylim(0.0, max(q_eces) * 1.32)
    ax_ece.set_ylabel("Quantile-Binned ECE (10 Equal-Count Bins, Lower Better)")
    ax_ece.set_title("B. Rare-Event Calibration Error (Quantile ECE)", fontweight="bold", pad=10)
    ax_ece.grid(axis="y", alpha=0.2)
    for bar, v, bss in zip(b_q, q_eces, bss_vals):
        ax_ece.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(q_eces) * 0.025,
            f"qECE={v:.5f}\nBSS={bss:+.4f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(assets_dir / "fig3_calibration_reliability.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved assets/fig2_benchmark_comparison_v2.png and assets/fig3_calibration_reliability.png")


if __name__ == "__main__":
    main()
