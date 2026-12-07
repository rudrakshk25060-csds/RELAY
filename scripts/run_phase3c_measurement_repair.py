"""Phase 3C: Retrospective Handover Measurement Repair across 20 cached SkillCorner matches.

Runs ONLY the repaired retrospective descriptive HandoverDetector (`relay/handovers.py`)
and writes all outputs to `data_cache/research/phase3c_measurement_repair/`.
Never modifies `build_causal_prediction_cohort`, `causal_v2`, `causal_v3_ablation`,
or original `data_cache/research/` baselines.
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
from relay.handovers import HandoverDetector
from relay.tracking import fetch_matches_index, load_match_metadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("relay.phase3c")


METRIC_DEFINITIONS: dict[str, Any] = {
    "taxonomy": {
        "overlap_handover": "Inter-defender transfer where incoming coverage overlaps outgoing coverage for >=1 contiguous frame (COT > 0.0s, HGT = 0.0s, is_transfer = True).",
        "instant_handover": "Zero-gap, zero-overlap same-frame transfer where outgoing defender drops on exact frame incoming defender becomes effective (COT = 0.0s, HGT = 0.0s, is_transfer = True).",
        "gapped_handover": "Genuine inter-defender transfer after uncovered gap >= 0.20s following >= 0.40s prior coverage and >= 0.30s restoration by a different defender (is_transfer = True, restored = True).",
        "self_recovery": "Single defender loses and regains >= 0.30s coverage without transfer to a teammate (is_transfer = False, restored = True).",
        "unrestored_exposure": "Uncovered spell >= 0.20s after >= 0.40s prior coverage that does not restore before observable sequence end (is_transfer = False, restored = False, right-censored).",
    },
    "metrics": {
        "HGT": {
            "full_name": "Inter-Defender Handover Gap Time (HGT)",
            "eligible_category": "gapped_handover ONLY",
            "definition": "Elapsed uncovered clock duration `(frame_end - frame_start + 1) * dt` between outgoing release and teammate restoration (>= 0.20s). Spells > 5.00s are retained and flagged `observed_long_complete` with `gap_duration_capped_s = 5.0`.",
        },
        "COT": {
            "full_name": "Contiguous Coverage Overlap Time (COT)",
            "eligible_category": "overlap_handover ONLY",
            "definition": "Strictly contiguous simultaneous co-coverage duration (COT > 0.0s) immediately culminating in transfer; resets on interruption.",
        },
        "DWE": {
            "full_name": "Danger-Weighted Exposure (DWE)",
            "eligible_category": "gap_duration > 0 (decomposed explicitly into gapped_handover, self_recovery, and right-censored unrestored_exposure)",
            "definition": "`gap_duration * mean(D_spatial)`, with capped counterpart `gap_duration_capped_s * mean(D_spatial)` also reported.",
        },
        "ER": {
            "full_name": "2-Second Completed-Pass Release Rate (ER)",
            "numerator": "Count of eligible events where an attacking pass targeting `attacker_id` is released (`player_possession.frame_end`) inside `[frame_start, frame_start + 2.0s]` and subsequently succeeds (`pass_outcome == 'successful'`).",
            "denominator": "Count of valid open-play events in the category passing `detected_share >= min_detected_share` (0.50).",
        },
    },
    "eligibility_and_censoring": {
        "min_prior_coverage_s": 0.40,
        "min_gap_duration_s": 0.20,
        "max_gap_analysis_cap_s": 5.00,
        "min_restored_coverage_s": 0.30,
        "min_detected_share": 0.50,
        "exclude_set_plays": True,
        "long_gap_handling": "Uncovered spells > 5.00s are preserved (never silently dropped) with `censoring_status` in {'observed_long_complete', 'right_censored_segment_end'}, `exceeds_max_gap_window=True`, and `gap_duration_capped_s=5.0`.",
    },
}


def _generate_comparison_figures(
    out_dir: Path,
    old_ho: pl.DataFrame,
    new_ho: pl.DataFrame,
    censor_agg: dict[str, int],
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

    cats = ["overlap_handover", "instant_handover", "gapped_handover", "self_recovery", "unrestored_exposure"]
    lbls = ["Overlap\n(COT>0)", "Instant\n(COT=0)", "Gapped\nTransfer", "Self-\nRecovery", "Unrestored\n(Censored)"]

    old_counts = [old_ho.filter(pl.col("handover_type") == c).height for c in cats]
    new_counts = [new_ho.filter(pl.col("handover_type") == c).height for c in cats]
    old_ers = [
        float(old_ho.filter(pl.col("handover_type") == c)["pass_received_within_horizon"].mean() or 0.0) * 100.0
        if old_ho.filter(pl.col("handover_type") == c).height > 0
        else 0.0
        for c in cats
    ]
    new_ers = [
        float(new_ho.filter(pl.col("handover_type") == c)["pass_received_within_horizon"].mean() or 0.0) * 100.0
        if new_ho.filter(pl.col("handover_type") == c).height > 0
        else 0.0
        for c in cats
    ]

    x = np.arange(len(cats))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7), dpi=220)
    b1 = ax1.bar(x - w / 2, old_counts, width=w, color="#64748B", label="Legacy Unfiltered (Phase 1/2)")
    b2 = ax1.bar(x + w / 2, new_counts, width=w, color="#38BDF8", label="Repaired Taxonomy (Phase 3C)")
    ax1.set_xticks(x, lbls, fontsize=8.5)
    ax1.set_ylabel("Event Count (20 Matches)")
    ax1.set_title("A. Event Taxonomy Counts: Legacy vs. Repaired", fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(loc="upper right", fontsize=8)
    for bar, v in zip(b2, new_counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 300, f"{v:,}", ha="center", va="bottom", fontsize=7.5, color="#BAE6FD")

    ax2.bar(x - w / 2, old_ers, width=w, color="#64748B", label="Legacy ER (%)")
    b4 = ax2.bar(x + w / 2, new_ers, width=w, color="#10B981", label="Repaired ER (%, det >= 0.50)")
    ax2.set_xticks(x, lbls, fontsize=8.5)
    ax2.set_ylabel("2-Second Pass Release Rate (%)")
    ax2.set_title("B. Per-Category Exploitation Rate: Legacy vs. Repaired", fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(loc="upper left", fontsize=8)
    for bar, v in zip(b4, new_ers):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.06, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.5, color="#A7F3D0")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_old_vs_repaired_taxonomy.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: DWE decomposition & Censoring Status counts
    fig, (ax_c1, ax_c2) = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=220)
    dwe_cats = ["gapped_handover", "self_recovery", "unrestored_exposure"]
    dwe_lbls = ["Gapped Transfer\n(Inter-Defender)", "Self-Recovery\n(Same Defender)", "Unrestored Exposure\n(Right-Censored)"]
    dwe_old = [float(old_ho.filter(pl.col("handover_type") == c)["danger_weighted_exposure"].sum()) for c in dwe_cats]
    dwe_unc = [float(new_ho.filter(pl.col("handover_type") == c)["danger_weighted_exposure"].sum()) for c in dwe_cats]
    dwe_cap = [float(new_ho.filter(pl.col("handover_type") == c)["danger_weighted_exposure_capped"].sum()) for c in dwe_cats]

    xd = np.arange(len(dwe_cats))
    wd = 0.26
    ax_c1.bar(xd - wd, dwe_old, width=wd, color="#64748B", label="Legacy DWE")
    ax_c1.bar(xd, dwe_unc, width=wd, color="#F59E0B", label="Repaired DWE (Uncapped Obs.)")
    ax_c1.bar(xd + wd, dwe_cap, width=wd, color="#10B981", label="Repaired DWE (5.0s Capped)")
    ax_c1.set_xticks(xd, dwe_lbls, fontsize=8.5)
    ax_c1.set_ylabel("Total DWE (danger-seconds)")
    ax_c1.set_title("A. DWE Contribution by Event Category", fontweight="bold", pad=10)
    ax_c1.grid(axis="y", alpha=0.2)
    ax_c1.legend(loc="upper left", fontsize=8)

    cens_lbls = [
        "Observed Complete\n(<=5.0s / Transfer)",
        "Observed Long\n(>5.0s Restored)",
        "Right-Censored\n(Unrestored End)",
        "Filtered Low\nDetected (<0.50)",
        "Non-Contiguous\nOverlap Resets",
    ]
    cens_vals = [
        new_ho.filter(pl.col("censoring_status") == "observed_complete").height,
        new_ho.filter(pl.col("censoring_status") == "observed_long_complete").height,
        new_ho.filter(pl.col("censoring_status") == "right_censored_segment_end").height,
        int(censor_agg["filtered_low_detected_share_count"]),
        int(censor_agg["non_contiguous_overlap_resets"]),
    ]
    xc = np.arange(len(cens_lbls))
    bc = ax_c2.bar(xc, cens_vals, width=0.58, color=["#38BDF8", "#F59E0B", "#EF4444", "#94A3B8", "#A855F7"])
    ax_c2.set_xticks(xc, cens_lbls, fontsize=8.0)
    ax_c2.set_ylabel("Count Across 20 Matches")
    ax_c2.set_title("B. Censoring, Filtering & Overlap Integrity Audit", fontweight="bold", pad=10)
    ax_c2.grid(axis="y", alpha=0.2)
    for bar, v in zip(bc, cens_vals):
        ax_c2.text(bar.get_x() + bar.get_width() / 2, v + 350, f"{v:,}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_censoring_and_duration_audit.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = RelayConfig()
    index = fetch_matches_index(cfg.data)
    match_ids = sorted([int(m["id"]) for m in index])

    out_dir = Path(cfg.data.cache_dir) / "research" / "phase3c_measurement_repair"
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = HandoverDetector(cfg)
    ho_parts: list[pl.DataFrame] = []
    win_parts: list[pl.DataFrame] = []
    flat_summaries: list[dict[str, Any]] = []
    censor_agg: dict[str, int] = {}

    for mid in match_ids:
        logger.info("Running repaired retrospective measurement on match %s...", mid)
        meta = load_match_metadata(mid, cfg.data)
        res = detector.detect(mid, metadata=meta)
        if not res.handovers.is_empty():
            ho_parts.append(res.handovers)
        if not res.exposure_windows.is_empty():
            win_parts.append(res.exposure_windows)

        s = dict(res.summary)
        cd = s.pop("censoring_diagnostics", {})
        for k, v in cd.items():
            censor_agg[k] = censor_agg.get(k, 0) + int(v)
            s[f"diag_{k}"] = int(v)
        flat_summaries.append(s)

    new_ho = pl.concat(ho_parts, how="diagonal_relaxed")
    all_wins = pl.concat(win_parts, how="diagonal_relaxed")
    new_ho.write_parquet(out_dir / "corrected_handovers.parquet")
    all_wins.write_parquet(out_dir / "all_exposure_windows_unfiltered.parquet")
    pl.DataFrame(flat_summaries).write_csv(out_dir / "match_summaries.csv")

    old_ho = pl.read_parquet(Path(cfg.data.cache_dir) / "research" / "causal_v2" / "retrospective_handovers.parquet")

    # Verify strict measurement invariants
    ov_rows = new_ho.filter(pl.col("handover_type") == "overlap_handover")
    inst_rows = new_ho.filter(pl.col("handover_type") == "instant_handover")
    gap_rows = new_ho.filter(pl.col("handover_type") == "gapped_handover")
    assert ov_rows.filter(pl.col("overlap_duration") <= 0.0).height == 0, "Zero-duration overlap_handover detected!"
    assert inst_rows.filter(pl.col("overlap_duration") != 0.0).height == 0, "Non-zero overlap in instant_handover!"
    assert new_ho.filter(pl.col("detected_share") < cfg.handover.min_detected_share).height == 0, "Low detected_share leaked!"

    # Category summary
    total_dwe_unc = float(new_ho["danger_weighted_exposure"].sum())
    total_dwe_cap = float(new_ho["danger_weighted_exposure_capped"].sum())
    cat_summary = []
    for cat in ("overlap_handover", "instant_handover", "gapped_handover", "self_recovery", "unrestored_exposure"):
        sub = new_ho.filter(pl.col("handover_type") == cat)
        n_pos = int(sub["pass_received_within_horizon"].sum()) if sub.height else 0
        cat_summary.append(
            {
                "event_category": cat,
                "count": sub.height,
                "share_of_events": float(sub.height / max(new_ho.height, 1)),
                "is_transfer": bool(cat in ("overlap_handover", "instant_handover", "gapped_handover")),
                "gap_duration_mean_s": float(sub["gap_duration"].mean()) if sub.height else 0.0,
                "gap_duration_median_s": float(sub["gap_duration"].median()) if sub.height else 0.0,
                "gap_duration_p90_s": float(sub["gap_duration"].quantile(0.90)) if sub.height else 0.0,
                "overlap_duration_mean_s": float(sub["overlap_duration"].mean()) if sub.height else 0.0,
                "overlap_duration_median_s": float(sub["overlap_duration"].median()) if sub.height else 0.0,
                "exceeds_max_gap_count": int(sub.filter(pl.col("exceeds_max_gap_window") == True).height),
                "dwe_uncapped_total": float(sub["danger_weighted_exposure"].sum()) if sub.height else 0.0,
                "dwe_uncapped_share": float(sub["danger_weighted_exposure"].sum() / max(total_dwe_unc, 1e-9)) if sub.height else 0.0,
                "dwe_capped_total": float(sub["danger_weighted_exposure_capped"].sum()) if sub.height else 0.0,
                "dwe_capped_share": float(sub["danger_weighted_exposure_capped"].sum() / max(total_dwe_cap, 1e-9)) if sub.height else 0.0,
                "er_numerator_pass_released": n_pos,
                "er_denominator_events": sub.height,
                "er_received": float(n_pos / max(sub.height, 1)) if sub.height else 0.0,
                "er_targeted": float(sub["pass_targeted_within_horizon"].mean()) if sub.height else 0.0,
                "censoring_breakdown": {
                    cs: int(sub.filter(pl.col("censoring_status") == cs).height)
                    for cs in sorted(sub["censoring_status"].unique().to_list())
                },
            }
        )

    old_summary = {
        cat: {
            "count": old_ho.filter(pl.col("handover_type") == cat).height,
            "zero_overlap_count": old_ho.filter((pl.col("handover_type") == cat) & (pl.col("overlap_duration") == 0.0)).height,
            "dwe_total": float(old_ho.filter(pl.col("handover_type") == cat)["danger_weighted_exposure"].sum()),
            "er_received": float(old_ho.filter(pl.col("handover_type") == cat)["pass_received_within_horizon"].mean()),
        }
        for cat in ("overlap_handover", "gapped_handover", "self_recovery", "unrestored_exposure")
    }

    old_vs_new = {
        "old_total_events_unfiltered": old_ho.height,
        "new_total_valid_events_detected_ge_0_5": new_ho.height,
        "new_all_unfiltered_events_incl_setplay_and_low_det": all_wins.height,
        "old_by_category": old_summary,
        "new_by_category": cat_summary,
        "censoring_diagnostics_20_matches": censor_agg,
        "key_repairs_quantified": {
            "old_zero_overlap_mislabeled_as_overlap": int(old_summary["overlap_handover"]["zero_overlap_count"]),
            "new_zero_overlap_mislabeled_as_overlap": 0,
            "new_instant_handover_isolated": inst_rows.height,
            "old_unfiltered_low_detected_events": int(old_ho.filter(pl.col("detected_share") < 0.50).height),
            "new_filtered_low_detected_events": int(censor_agg["filtered_low_detected_share_count"]),
            "new_retained_long_gaps_gt_5s_valid": int(new_ho.filter(pl.col("exceeds_max_gap_window") == True).height),
            "new_retained_long_gaps_gt_5s_all_windows": int(all_wins.filter(pl.col("exceeds_max_gap_window") == True).height),
            "new_gapped_span_mismatch_count": int(
                gap_rows.filter((pl.col("frame_end") - pl.col("frame_start") + 1) != (pl.col("gap_duration") * 10).round(0)).height
            ),
            "new_overlap_span_mismatch_count": int(
                ov_rows.filter((pl.col("frame_end") - pl.col("frame_start") + 1) != (pl.col("overlap_duration") * 10).round(0)).height
            ),
        },
        "match_level_er_comparison_repaired": {
            "exposed_gt_overlap_matches": int(sum(1 for r in flat_summaries if r["exploitation_rate_exposed"] > r["exploitation_rate_overlap"])),
            "gapped_gt_overlap_matches": int(sum(1 for r in flat_summaries if r["exploitation_rate_gapped"] > r["exploitation_rate_overlap"])),
        },
    }

    (out_dir / "event_category_counts.json").write_text(json.dumps(cat_summary, indent=2), encoding="utf-8")
    (out_dir / "old_vs_new_comparison.json").write_text(json.dumps(old_vs_new, indent=2), encoding="utf-8")
    (out_dir / "metric_definitions_and_eligibility.json").write_text(json.dumps(METRIC_DEFINITIONS, indent=2), encoding="utf-8")

    audit_results = {
        "status": "PASS",
        "invariants_verified": {
            "zero_overlap_in_overlap_handover": 0,
            "non_zero_overlap_in_instant_handover": 0,
            "low_detected_share_in_valid_handovers": 0,
            "gap_span_mismatch_in_gapped_handover": old_vs_new["key_repairs_quantified"]["new_gapped_span_mismatch_count"],
            "overlap_span_mismatch_in_overlap_handover": old_vs_new["key_repairs_quantified"]["new_overlap_span_mismatch_count"],
        },
        "transfer_vs_non_transfer": {
            "transfer_handover_count": int(new_ho.filter(pl.col("is_transfer") == True).height),
            "non_transfer_exposure_count": int(new_ho.filter(pl.col("is_transfer") == False).height),
            "dwe_gapped_transfer_share_uncapped": float(gap_rows["danger_weighted_exposure"].sum() / max(total_dwe_unc, 1e-9)),
            "dwe_self_recovery_share_uncapped": float(new_ho.filter(pl.col("handover_type") == "self_recovery")["danger_weighted_exposure"].sum() / max(total_dwe_unc, 1e-9)),
            "dwe_unrestored_share_uncapped": float(new_ho.filter(pl.col("handover_type") == "unrestored_exposure")["danger_weighted_exposure"].sum() / max(total_dwe_unc, 1e-9)),
        },
    }
    (out_dir / "audit_results.json").write_text(json.dumps(audit_results, indent=2), encoding="utf-8")

    _generate_comparison_figures(out_dir, old_ho, new_ho, censor_agg)

    print("\n=== PHASE 3C REPAIRED RETROSPECTIVE TAXONOMY (20 MATCHES) ===")
    for row in cat_summary:
        print(
            f"  {row['event_category']:<20} n={row['count']:>6,} ({row['share_of_events']:.1%}) | "
            f"HGT_med={row['gap_duration_median_s']:.1f}s | COT_med={row['overlap_duration_median_s']:.1f}s | "
            f"long>5s={row['exceeds_max_gap_count']:,} | DWE_unc={row['dwe_uncapped_total']:,.1f} ({row['dwe_uncapped_share']:.1%}) | "
            f"ER={row['er_numerator_pass_released']}/{row['er_denominator_events']} ({row['er_received']:.2%})"
        )
    print("\n=== KEY REPAIRS & DIAGNOSTICS ===")
    print(json.dumps(old_vs_new["key_repairs_quantified"], indent=2))
    print("Diagnostics:", json.dumps(censor_agg, indent=2))
    print("Match ER wins:", json.dumps(old_vs_new["match_level_er_comparison_repaired"], indent=2))


if __name__ == "__main__":
    main()
