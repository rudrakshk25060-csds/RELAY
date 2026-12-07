"""Phase 4: Build authoritative consolidated results JSON & SHA-256 artifact integrity manifest.

Reads ONLY frozen Phase 1, Phase 2, Phase 3A, Phase 3B, and Phase 3C saved outputs
without re-running any models, altering cohorts, or modifying upstream artifacts.
Writes strictly to `data_cache/research/phase4_consolidation/`.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import sys
from pathlib import Path
from typing import Any

import polars as pl

from relay.config import RelayConfig


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    cfg = RelayConfig()
    res_root = Path(cfg.data.cache_dir) / "research"
    out_dir = res_root / "phase4_consolidation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen machine-readable outputs
    v2 = json.loads((res_root / "causal_v2" / "research_results_v2.json").read_text(encoding="utf-8"))
    pose_v2 = json.loads((res_root / "causal_v2" / "bodypose_results_v2.json").read_text(encoding="utf-8"))
    v3_ab = json.loads((res_root / "causal_v3_ablation" / "ablation_results.json").read_text(encoding="utf-8"))
    v3_comp = json.loads((res_root / "causal_v3_ablation" / "match_level_comparisons.json").read_text(encoding="utf-8"))
    v3_perm = json.loads((res_root / "causal_v3_ablation" / "permutation_importance.json").read_text(encoding="utf-8"))
    v3_logo = json.loads((res_root / "causal_v3_ablation" / "logo_ablation.json").read_text(encoding="utf-8"))
    p3b_claim = json.loads((res_root / "phase3b_validity" / "claim_evidence_matrix.json").read_text(encoding="utf-8"))
    p3b_out = json.loads((res_root / "phase3b_validity" / "outcome_label_audit.json").read_text(encoding="utf-8"))
    p3c_cats = json.loads((res_root / "phase3c_measurement_repair" / "event_category_counts.json").read_text(encoding="utf-8"))
    p3c_old_new = json.loads((res_root / "phase3c_measurement_repair" / "old_vs_new_comparison.json").read_text(encoding="utf-8"))
    p3c_defs = json.loads((res_root / "phase3c_measurement_repair" / "metric_definitions_and_eligibility.json").read_text(encoding="utf-8"))
    p3c_audit = json.loads((res_root / "phase3c_measurement_repair" / "audit_results.json").read_text(encoding="utf-8"))

    # Compute exact Phase 3C duration-stratified ER directly from corrected_handovers.parquet
    p3c_df = pl.read_parquet(res_root / "phase3c_measurement_repair" / "corrected_handovers.parquet")
    exp_df = p3c_df.filter(pl.col("gap_duration") > 0).with_columns(
        pl.when(pl.col("gap_duration") < 0.5)
        .then(pl.lit("0.2-0.5s"))
        .when(pl.col("gap_duration") < 1.0)
        .then(pl.lit("0.5-1.0s"))
        .when(pl.col("gap_duration") < 2.0)
        .then(pl.lit("1.0-2.0s"))
        .when(pl.col("gap_duration") <= 5.0)
        .then(pl.lit("2.0-5.0s"))
        .otherwise(pl.lit(">5.0s"))
        .alias("dur_bin")
    )
    dur_bins: list[dict[str, Any]] = []
    for b in ("0.2-0.5s", "0.5-1.0s", "1.0-2.0s", "2.0-5.0s", ">5.0s"):
        sub = exp_df.filter(pl.col("dur_bin") == b)
        g_sub = sub.filter(pl.col("handover_type") == "gapped_handover")
        dur_bins.append(
            {
                "duration_bin": b,
                "all_exposed_n": sub.height,
                "all_exposed_pos": int(sub["pass_received_within_horizon"].sum()),
                "all_exposed_er": float(sub["pass_received_within_horizon"].mean()) if sub.height else 0.0,
                "gapped_transfer_n": g_sub.height,
                "gapped_transfer_pos": int(g_sub["pass_received_within_horizon"].sum()),
                "gapped_transfer_er": float(g_sub["pass_received_within_horizon"].mean()) if g_sub.height else 0.0,
            }
        )

    bounded_vs_long: dict[str, Any] = {}
    for cat in ("gapped_handover", "self_recovery", "unrestored_exposure"):
        c_sub = p3c_df.filter(pl.col("handover_type") == cat)
        le5 = c_sub.filter(pl.col("exceeds_max_gap_window") == False)
        gt5 = c_sub.filter(pl.col("exceeds_max_gap_window") == True)
        bounded_vs_long[cat] = {
            "bounded_le_5s": {
                "n": le5.height,
                "median_s": float(le5["gap_duration"].median()) if le5.height else 0.0,
                "er_received": float(le5["pass_received_within_horizon"].mean()) if le5.height else 0.0,
            },
            "long_gt_5s": {
                "n": gt5.height,
                "median_s": float(gt5["gap_duration"].median()) if gt5.height else 0.0,
                "er_received": float(gt5["pass_received_within_horizon"].mean()) if gt5.height else 0.0,
            },
        }

    authoritative_summary = {
        "schema_version": "phase4_consolidation_v1",
        "regime_separation_notice": "Prospective predictive benchmarks, feature ablations, and retrospective descriptive handover statistics are strictly separated and must never be pooled.",
        "prospective_predictive_results": {
            "cohort": v2["prospective_cohort_summary"],
            "horizons": v2["horizons"],
            "models_all_landmarks": v2["cv_all_landmarks"],
            "models_detected_at_t0_partial_hist": v2["cv_detected_only"],
            "models_strict_complete_history_w9": v3_ab["strict_detection_history"]["strict_complete_history_w9"],
            "paired_match_comparisons": {
                k: {
                    "model_a": v["model_a"],
                    "model_b": v["model_b"],
                    "pooled_cluster_bootstrap": v["pooled_cluster_bootstrap"],
                    "paired_match_distribution": v["paired_match_distribution"],
                }
                for k, v in v3_comp.items()
            },
            "bodypose_causal_v2": pose_v2,
        },
        "feature_contribution_ablation": {
            "ablation_experiments": v3_ab["ablation_experiments"],
            "heldout_permutation_hgbt_top_and_groups": {
                "feature_groups": v3_perm["hgbt"]["feature_groups"],
                "individual_features": v3_perm["hgbt"]["individual_features"],
            },
            "heldout_permutation_logistic_groups": v3_perm["logistic"]["feature_groups"],
            "logo_cv_ablation": v3_logo,
        },
        "retrospective_descriptive_results": {
            "total_valid_events_detected_ge_0_5": p3c_old_new["new_total_valid_events_detected_ge_0_5"],
            "total_unfiltered_events": p3c_old_new["new_all_unfiltered_events_incl_setplay_and_low_det"],
            "event_categories": p3c_cats,
            "bounded_vs_long_spells": bounded_vs_long,
            "duration_stratified_bins": dur_bins,
            "censoring_diagnostics_20_matches": p3c_old_new["censoring_diagnostics_20_matches"],
            "match_level_er_wins": p3c_old_new["match_level_er_comparison_repaired"],
            "repaired_invariants": p3c_audit,
            "metric_definitions_and_eligibility": p3c_defs,
        },
        "scientific_audit_and_terminology": {
            "claim_evidence_matrix": p3b_claim,
            "outcome_label_release_vs_reception": p3b_out["skillcorner_pass_release_vs_reception_lag"],
            "terminology_resolutions": [
                {
                    "issue": "pass_received_within_horizon naming vs SkillCorner pass release (`frame_end`)",
                    "resolution": "Label matches `player_possession.frame_end` (pass release, median 1.3s prior to receiver control across 12,658 matched passes, 0 zero-lag passes) for passes later marked `pass_outcome == 'successful'`. All Phase 4/3B/3C docs refer to '2-second completed-pass release rate'; legacy column name retained strictly to keep frozen Parquets unchanged.",
                },
                {
                    "issue": "False real-time deployment claims",
                    "resolution": "Explicitly rejected: 43.3% of player-frames (42.0% of prospective t0 landmarks) rely on SkillCorner offline extrapolation, open-play filtering uses post-match `phases_of_play`, and top-decile precision is 6.31% (BSS +0.0220).",
                },
                {
                    "issue": "Temporal handover covariates vs instantaneous pass-lane geometry",
                    "resolution": "Abandon claim that temporal handover variables (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) independently boost prediction once kinematics are known (HGBT Exp F2->Exp E ΔPR = -0.0010, p = 0.956). Attribute predictive gain accurately to bipartite pass-lane TTI kinematics (`ball_to_att_dist_m`, `dx_ahead_of_ball_m`, `best_delta_t_start_s`, `attacker_speed_start`).",
                },
                {
                    "issue": "Human coaching responsibility ground truth",
                    "resolution": "SkillCorner tracking lacks coaching assignment labels; all transfer labels (`is_transfer`) denote geometric coverage transitions only.",
                },
                {
                    "issue": "Unqualified '20/20 matches' & missing censoring / detection eligibility",
                    "resolution": "Legacy 20/20 win depended on pooling non-transfer `unrestored_exposure` (42.3% of legacy DWE; `gapped_handover > overlap` was 14/20 before repair). Phase 3C enforces `detected_share >= 0.50`, isolates `instant_handover`, retains >5.0s censored/long spells explicitly, and reports both capped and uncapped DWE.",
                },
            ],
        },
    }
    (out_dir / "authoritative_results_summary.json").write_text(
        json.dumps(authoritative_summary, indent=2), encoding="utf-8"
    )

    # Build complete SHA-256 integrity manifest
    pkgs = ["numpy", "pandas", "polars", "pyarrow", "scipy", "scikit-learn", "PyYAML", "requests", "plotly", "matplotlib", "mplsoccer", "streamlit", "pytest", "pytest-cov"]
    artifact_paths: list[Path] = []
    for pattern_dir in [
        res_root / "causal_v2",
        res_root / "causal_v3_ablation",
        res_root / "phase3b_validity",
        res_root / "phase3c_measurement_repair",
    ]:
        artifact_paths.extend(sorted(p for p in pattern_dir.rglob("*") if p.is_file()))
    artifact_paths.extend(
        [
            res_root / "research_results.json",
            res_root / "bodypose_results_full.json",
            res_root / "causal_v1" / "causal_comparison.json",
            res_root / "sensitivity_and_errors.json",
        ]
    )

    manifest_entries = []
    for p in artifact_paths:
        if p.exists():
            manifest_entries.append(
                {
                    "path": str(p),
                    "size_bytes": p.stat().st_size,
                    "sha256": _sha256(p),
                }
            )

    integrity_manifest = {
        "python_version": sys.version.split()[0],
        "packages": {pkg: md.version(pkg) for pkg in pkgs},
        "config": cfg.to_dict(),
        "cv_and_seeds": {
            "group_cv": "5-fold match-disjoint GroupKFold",
            "random_state": 42,
            "bootstrap": "match-cluster bootstrap, n_boot=1000, seed=42",
            "permutation_importance": "held-out fold permutation, n_repeats=10, seed=42",
        },
        "unresolved_reproducibility_issues": [
            {
                "id": "R1",
                "severity": "medium",
                "component": "scripts/reproduce_all.py",
                "detail": "Orchestrator still invokes legacy `scripts/generate_figures.py` and `scripts/run_sensitivity_and_errors.py` pointing to archived root `data_cache/research/` files rather than Phase 2/3A/3B/3C entrypoints.",
            },
            {
                "id": "R2",
                "severity": "medium",
                "component": "External SkillCorner GitHub & HuggingFace datasets",
                "detail": "Zero competition tracking or 1.25 GB body-pose files are stored in the repository; fresh runs without cached `data_cache/matches/` and `data_cache/bodypose/` require external internet URLs to remain live.",
            },
            {
                "id": "R3",
                "severity": "low",
                "component": "HistGradientBoostingClassifier quantile binning order sensitivity",
                "detail": "On ~48k training rows with ~1.7% prevalence, scikit-learn 1.9.1 HGBT shifts PR-AUC by ~±0.003 if input row order or feature column order changes; preserving `causal_v2` canonical ordering reproduces M5 identically (atol=1e-12).",
            },
            {
                "id": "R4",
                "severity": "low",
                "component": "Dependency lockfile & pre-repair archived JSONs",
                "detail": "pyproject.toml / requirements.txt pin lower bounds rather than exact versions, and root `research_results.json` / `causal_v1/` predate Phase 2/3C code edits so cannot be regenerated verbatim from current HEAD code.",
            },
        ],
        "frozen_artifacts": manifest_entries,
    }
    (out_dir / "artifact_integrity_manifest.json").write_text(
        json.dumps(integrity_manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote authoritative_results_summary.json and artifact_integrity_manifest.json ({len(manifest_entries)} tracked files).")


if __name__ == "__main__":
    main()
