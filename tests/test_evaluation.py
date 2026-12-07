"""Unit and leakage-prevention tests for Phase 5: research evaluation and baselines."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from relay.coverage import compute_match_coverage_edges
from relay.evaluation import (
    CANONICAL_PROSPECTIVE_CATEGORICAL_ORDER,
    CANONICAL_PROSPECTIVE_NUMERIC_ORDER,
    build_causal_prediction_cohort,
    compute_brier_skill_score,
    compute_calibration_stats,
    compute_oof_permutation_importance,
    compute_paired_match_comparisons,
    compute_quantile_calibration_stats,
    evaluate_group_cv_model,
    match_cluster_bootstrap_ci,
    run_baseline_and_ablation_suite,
    run_prospective_benchmark_suite,
)
from relay.preprocessing import preprocess_match
from relay.tracking import parse_match_metadata


def _synthetic_causal_dataset(n_matches: int = 6, rows_per_match: int = 80) -> pl.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    landmark_choices = ["coverage_release", "overlap_onset", "covered_switch"]
    for mid in range(1, n_matches + 1):
        for i in range(rows_per_match):
            delta_t = rng.normal(-0.2, 0.5)
            nearest = max(0.5, 4.0 - 2.0 * delta_t + rng.normal(0.0, 1.0))
            second_nearest = nearest + float(rng.uniform(1.0, 6.0))
            danger = float(np.clip(0.5 - 0.35 * delta_t + rng.normal(0.0, 0.1), 0.05, 0.95))
            backup_tti = max(0.3, 1.2 - 0.3 * delta_t + rng.normal(0.0, 0.2))
            is_exposed = float(delta_t < -0.1)
            logit = -2.2 + 1.8 * danger + 0.9 * is_exposed - 0.8 * delta_t
            prob = 1.0 / (1.0 + np.exp(-logit))
            y = bool(rng.random() < prob)
            rows.append(
                {
                    "match_id": mid,
                    "frame_start": 100 + i * 25,
                    "attacker_id": 10 + (i % 5),
                    "landmark_type": landmark_choices[i % 3],
                    "prior_cover_duration_s": float(rng.uniform(0.3, 2.5)),
                    "nearest_dist_start_m_exact": nearest,
                    "second_nearest_dist_start_m": second_nearest,
                    "nearest_def_closing_speed_mps": float(rng.normal(0.5, 2.0)),
                    "ball_pressure_dist_m": float(rng.uniform(1.0, 10.0)),
                    "att_dist_to_goal_m": float(rng.uniform(12.0, 48.0)),
                    "def_length_m": float(rng.uniform(25.0, 45.0)),
                    "def_width_m": float(rng.uniform(20.0, 40.0)),
                    "att_to_def_centroid_dist_m": float(rng.uniform(3.0, 20.0)),
                    "min_simple_tti_start_s": 0.25 + nearest / 8.0,
                    "best_delta_t_start_s": delta_t,
                    "best_tti_start_s": max(0.25, 0.8 - delta_t),
                    "backup_tti_start_s": backup_tti,
                    "is_exposed_at_start": is_exposed,
                    "coverage_drop_05s": float(rng.uniform(-0.1, 0.4)),
                    "danger_score_start": danger,
                    "ball_to_att_dist_m": float(rng.uniform(8.0, 30.0)),
                    "dx_ahead_of_ball_m": float(rng.uniform(-5.0, 20.0)),
                    "attacker_speed_start": float(rng.uniform(0.5, 7.0)),
                    "defending_phase": "medium_block" if i % 2 == 0 else "low_block",
                    "pass_received_within_horizon": y,
                }
            )
    return pl.DataFrame(rows)


def test_group_cv_prevents_match_leakage_and_evaluates_suite() -> None:
    df = _synthetic_causal_dataset(n_matches=6, rows_per_match=80)
    results = run_baseline_and_ablation_suite(df, n_splits=3)
    assert "B1: Nearest Defender Distance" in results
    assert "B4: RELAY XY (Logistic)" in results
    r4 = results["B4: RELAY XY (Logistic)"]
    assert 0.0 <= r4.pr_auc <= 1.0
    assert 0.0 <= r4.roc_auc <= 1.0
    assert r4.pr_auc_ci95[0] <= r4.pr_auc <= r4.pr_auc_ci95[1]
    assert len(r4.confusion_matrix) == 2
    # RELAY XY should outperform nearest-distance-only baseline on this synthetic DGP
    assert r4.roc_auc >= results["B1: Nearest Defender Distance"].roc_auc


def test_group_cv_rejects_single_match() -> None:
    df = _synthetic_causal_dataset(n_matches=1, rows_per_match=40)
    with pytest.raises(ValueError, match="at least 2"):
        evaluate_group_cv_model(df, "single", ["nearest_dist_start_m_exact"], n_splits=2)


def test_calibration_stats_bounds() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    ece, bins = compute_calibration_stats(y, p, n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert len(bins) >= 2


def test_causal_prediction_cohort_is_strictly_future_invariant() -> None:
    """Changing future positions/coverage/space after t0 must NEVER alter cohort selection or features <= t0."""
    meta = parse_match_metadata(
        {
            "id": 999003,
            "status": "closed",
            "home_team": {"id": 10, "name": "Home", "short_name": "HOM"},
            "away_team": {"id": 20, "name": "Away", "short_name": "AWY"},
            "pitch_length": 105.0,
            "pitch_width": 68.0,
            "home_team_side": ["left_to_right", "right_to_left"],
            "match_periods": [{"period": 1, "start_frame": 10, "end_frame": 100}],
            "players": [
                {"id": 101, "team_id": 10, "short_name": "Att1", "number": 9, "player_role": {"acronym": "CF"}},
                {"id": 102, "team_id": 10, "short_name": "Passer", "number": 8, "player_role": {"acronym": "CM"}},
                {"id": 201, "team_id": 20, "short_name": "Def1", "number": 4, "player_role": {"acronym": "CB"}},
                {"id": 202, "team_id": 20, "short_name": "Def2", "number": 5, "player_role": {"acronym": "CB"}},
            ],
        }
    )
    t0 = 20  # coverage release occurs at frame 20 after frames 10..19 covered (1.0s)

    def _run_scenario(immediate_recover: bool, move_conceded_after: bool, pass_after: bool) -> pl.DataFrame:
        f_rows, p_rows = [], []
        for fr in range(10, 45):
            f_rows.append(
                {
                    "frame": fr,
                    "timestamp": f"00:00:{(fr-10)*0.1:04.1f}",
                    "timestamp_s": (fr - 10) * 0.1,
                    "period": 1,
                    "ball_x": 0.0,
                    "ball_y": 0.0,
                    "ball_z": 0.0,
                    "ball_is_detected": True,
                    "possession_player_id": 102,
                    "possession_group": "home team",
                    "n_players": 4,
                }
            )
            att_x = 20.0
            if fr > t0 and move_conceded_after:
                att_x = -25.0  # moves deep behind ball after t0
            if fr < t0:
                d1_x, d2_x = 21.0, 40.0
            elif fr == t0:
                d1_x, d2_x = 40.0, 40.0
            else:
                d1_x = 21.0 if immediate_recover else 45.0
                d2_x = 21.5 if immediate_recover else 45.0

            p_rows.extend(
                [
                    {"frame": fr, "period": 1, "player_id": 101, "x": att_x, "y": 0.0, "is_detected": True},
                    {"frame": fr, "period": 1, "player_id": 102, "x": 0.0, "y": 0.0, "is_detected": True},
                    {"frame": fr, "period": 1, "player_id": 201, "x": d1_x, "y": 0.0, "is_detected": True},
                    {"frame": fr, "period": 1, "player_id": 202, "x": d2_x, "y": 0.0, "is_detected": True},
                ]
            )
        phases = pl.DataFrame(
            {
                "index": [0],
                "frame_start": [10],
                "frame_end": [44],
                "team_in_possession_id": [10],
                "team_in_possession_phase_type": ["create"],
                "team_out_of_possession_phase_type": ["medium_block"],
            }
        )
        events = (
            pl.DataFrame(
                {
                    "event_id": ["8_fut"],
                    "event_type": ["player_possession"],
                    "frame_start": [22],
                    "frame_end": [25],
                    "player_id": [102],
                    "player_targeted_id": [101],
                    "end_type": ["pass"],
                    "pass_outcome": ["successful"],
                }
            )
            if pass_after
            else pl.DataFrame()
        )
        f_norm, p_norm = preprocess_match(pl.DataFrame(f_rows), pl.DataFrame(p_rows), meta, phases_df=phases)
        edges, att_states = compute_match_coverage_edges(f_norm, p_norm)
        cohort = build_causal_prediction_cohort(
            att_states,
            f_norm,
            p_norm,
            edges,
            events_df=events,
            match_id=999003,
        )
        return cohort.filter(pl.col("frame_start") <= t0).sort(["frame_start", "attacker_id"])

    c_base = _run_scenario(immediate_recover=False, move_conceded_after=False, pass_after=False)
    # Immediate recovery after 1 frame (would be dropped by old min_gap_f=2!) + future conceded space + future pass
    c_alt = _run_scenario(immediate_recover=True, move_conceded_after=True, pass_after=True)

    assert c_base.height >= 1
    assert c_base.height == c_alt.height
    assert c_base["frame_start"].to_list() == c_alt["frame_start"].to_list()
    assert c_base["landmark_type"].to_list() == c_alt["landmark_type"].to_list()

    feature_cols = [
        "best_delta_t_start_s",
        "best_tti_start_s",
        "nearest_dist_start_m_exact",
        "is_exposed_at_start",
        "coverage_drop_05s",
        "danger_score_start",
        "attacker_speed_start",
        "attacker_accel_start",
        "is_conceded_space",
    ]
    for col in feature_cols:
        assert np.array_equal(c_base[col].to_numpy(), c_alt[col].to_numpy()), f"Leakage in `{col}`!"

    # Only the outcome label reflects future pass events
    row_t0_base = c_base.filter((pl.col("frame_start") == t0) & (pl.col("attacker_id") == 101)).row(0, named=True)
    row_t0_alt = c_alt.filter((pl.col("frame_start") == t0) & (pl.col("attacker_id") == 101)).row(0, named=True)
    assert row_t0_base["landmark_type"] == "coverage_release"
    assert row_t0_base["pass_received_within_horizon"] is False
    assert row_t0_alt["pass_received_within_horizon"] is True
    # Verify exact causal spatial/kinematic features added in Phase 2
    assert np.isclose(row_t0_base["att_dist_to_goal_m"], 52.5 - 20.0, atol=1e-6)
    assert np.isclose(row_t0_base["second_nearest_dist_start_m"], 20.0, atol=1e-6)
    assert np.isclose(row_t0_base["ball_pressure_dist_m"], 40.0, atol=1e-6)
    assert np.isfinite(row_t0_base["nearest_def_closing_speed_mps"])
    assert row_t0_base["both_detected_hist5"] is True


def test_brier_skill_score_and_quantile_ece_rare_event_behavior() -> None:
    y = np.array([0] * 980 + [1] * 20)
    # Constant climatological base-rate baseline must score BSS == 0.0
    const_p = np.full_like(y, 0.02, dtype=np.float64)
    assert np.isclose(compute_brier_skill_score(y, const_p), 0.0, atol=1e-12)
    assert np.isclose(compute_brier_skill_score(y, y.astype(float)), 1.0, atol=1e-12)

    # All probabilities in [0.005, 0.06] so equal-width 10 bins collapse into 1 bin,
    # whereas 10 equal-count quantile bins resolve miscalibration inside [0, 0.1).
    rng = np.random.default_rng(42)
    probs = np.linspace(0.005, 0.060, len(y))
    y_miscal = rng.binomial(1, np.clip(probs * 0.25, 0.0, 1.0))  # 4x overconfident
    q_ece, q_bins = compute_quantile_calibration_stats(y_miscal, probs, n_bins=10)
    ew_ece, ew_bins = compute_calibration_stats(y_miscal, probs, n_bins=10)
    assert len(ew_bins) == 1
    assert len(q_bins) == 10
    assert q_ece > 0.015
    assert ew_ece > 0.0


def test_match_cluster_bootstrap_ci_determinism_and_cluster_sensitivity() -> None:
    rng = np.random.default_rng(7)
    # Construct 10 matches where match-level prevalence shifts sharply across matches
    groups = np.repeat(np.arange(1, 11), 40)
    y = np.zeros(len(groups), dtype=int)
    p = np.full(len(groups), 0.05, dtype=np.float64)
    for m in range(10):
        sl = slice(m * 40, (m + 1) * 40)
        rate = 0.02 if m < 5 else 0.40
        y[sl] = rng.binomial(1, rate, size=40)
        p[sl] = np.clip(0.05 + 0.35 * y[sl] + rng.normal(0.0, 0.05, size=40), 0.01, 0.99)

    ci_a = match_cluster_bootstrap_ci(groups, y, p, n_boot=250, seed=42)
    ci_b = match_cluster_bootstrap_ci(groups, y, p, n_boot=250, seed=42)
    assert ci_a == ci_b
    assert ci_a["n_matches"] == 10
    assert ci_a["n_boot"] == 250
    assert ci_a["pr_auc_ci95"][0] < ci_a["pr_auc_ci95"][1]
    assert ci_a["bss_ci95"][0] < ci_a["bss_ci95"][1]


def test_prospective_benchmark_suite_oof_fold_integrity_and_reproducibility() -> None:
    df = _synthetic_causal_dataset(n_matches=5, rows_per_match=80)
    suite_1 = run_prospective_benchmark_suite(df, n_splits=5, n_boot=150, random_state=42)
    suite_2 = run_prospective_benchmark_suite(df, n_splits=5, n_boot=150, random_state=42)

    expected_models = [
        "M1: Nearest Defender",
        "M2: Standard Spatial/Kinematic",
        "M3: RELAY (No Temporal Dynamics)",
        "M4: RELAY Logistic",
        "M5: RELAY HGBT",
    ]
    assert list(suite_1.keys()) == expected_models

    match_arr = df["match_id"].to_numpy()
    for name in expected_models:
        r1 = suite_1[name]
        r2 = suite_2[name]
        assert np.array_equal(r1.oof_probs, r2.oof_probs)
        assert np.array_equal(r1.fold_ids, r2.fold_ids)
        assert r1.pr_auc_ci95 == r2.pr_auc_ci95
        assert r1.bss_ci95 == r2.bss_ci95
        assert r1.n_matches == 5
        assert len(r1.per_fold) == 5
        assert len(r1.quantile_calibration_bins) >= 2
        # Verify strict match disjointness across all folds
        fold_match_sets = [set(f["test_matches"]) for f in r1.per_fold]
        for i in range(len(fold_match_sets)):
            for j in range(i + 1, len(fold_match_sets)):
                assert fold_match_sets[i].isdisjoint(fold_match_sets[j])
        assert set().union(*fold_match_sets) == set(match_arr.tolist())
        # Verify each sample is assigned to its test match's fold
        for f in r1.per_fold:
            mask = np.isin(match_arr, f["test_matches"])
            assert np.all(r1.fold_ids[mask] == f["fold_id"])


def test_cooldown_prevents_duplicate_positive_events() -> None:
    """Two consecutive coverage drops inside cooldown must emit at most one landmark."""
    meta = parse_match_metadata(
        {
            "id": 999004,
            "status": "closed",
            "home_team": {"id": 10, "name": "Home", "short_name": "HOM"},
            "away_team": {"id": 20, "name": "Away", "short_name": "AWY"},
            "pitch_length": 105.0,
            "pitch_width": 68.0,
            "home_team_side": ["left_to_right", "right_to_left"],
            "match_periods": [{"period": 1, "start_frame": 10, "end_frame": 90}],
            "players": [
                {"id": 101, "team_id": 10, "short_name": "Att1", "number": 9, "player_role": {"acronym": "CF"}},
                {"id": 102, "team_id": 10, "short_name": "Passer", "number": 8, "player_role": {"acronym": "CM"}},
                {"id": 201, "team_id": 20, "short_name": "Def1", "number": 4, "player_role": {"acronym": "CB"}},
                {"id": 202, "team_id": 20, "short_name": "Def2", "number": 5, "player_role": {"acronym": "CB"}},
            ],
        }
    )
    f_rows, p_rows = [], []
    # Trigger 1 at fr=15 (cov 10..14), recover 16..24, trigger 2 at fr=25 (<20 frames after 15)
    for fr in range(10, 55):
        f_rows.append(
            {
                "frame": fr,
                "timestamp": f"00:00:{(fr-10)*0.1:04.1f}",
                "timestamp_s": (fr - 10) * 0.1,
                "period": 1,
                "ball_x": 0.0,
                "ball_y": 0.0,
                "ball_z": 0.0,
                "ball_is_detected": True,
                "possession_player_id": 102,
                "possession_group": "home team",
                "n_players": 4,
            }
        )
        covered = (10 <= fr <= 14) or (16 <= fr <= 24)
        d_x = 20.5 if covered else 48.0
        p_rows.extend(
            [
                {"frame": fr, "period": 1, "player_id": 101, "x": 20.0, "y": 0.0, "is_detected": True},
                {"frame": fr, "period": 1, "player_id": 102, "x": 0.0, "y": 0.0, "is_detected": True},
                {"frame": fr, "period": 1, "player_id": 201, "x": d_x, "y": 0.0, "is_detected": True},
                {"frame": fr, "period": 1, "player_id": 202, "x": 49.0, "y": 5.0, "is_detected": True},
            ]
        )
    phases = pl.DataFrame(
        {
            "index": [0],
            "frame_start": [10],
            "frame_end": [54],
            "team_in_possession_id": [10],
            "team_in_possession_phase_type": ["create"],
            "team_out_of_possession_phase_type": ["medium_block"],
        }
    )
    events = pl.DataFrame(
        {
            "event_id": ["e_pass"],
            "event_type": ["player_possession"],
            "frame_start": [27],
            "frame_end": [30],
            "player_id": [102],
            "player_targeted_id": [101],
            "end_type": ["pass"],
            "pass_outcome": ["successful"],
        }
    )
    f_norm, p_norm = preprocess_match(pl.DataFrame(f_rows), pl.DataFrame(p_rows), meta, phases_df=phases)
    edges, att_states = compute_match_coverage_edges(f_norm, p_norm)

    # Without cooldown, two consecutive releases (15 & 21) both duplicate the same pass at fr=23
    no_cd = build_causal_prediction_cohort(
        att_states, f_norm, p_norm, edges, events_df=events, match_id=999004, min_landmark_spacing_frames=0
    )
    assert no_cd.height == 2
    assert int(no_cd["pass_received_within_horizon"].sum()) == 2

    # With 20-frame (2.0s) causal cooldown, only the first landmark at fr=15 is retained
    cohort = build_causal_prediction_cohort(
        att_states, f_norm, p_norm, edges, events_df=events, match_id=999004, min_landmark_spacing_frames=20
    )
    assert cohort.height == 1
    assert int(cohort["frame_start"][0]) == 15
    assert int(cohort["pass_received_within_horizon"].sum()) == 1


def test_oof_permutation_importance_identifies_signal_on_heldout_folds() -> None:
    df = _synthetic_causal_dataset(n_matches=5, rows_per_match=80)
    rng = np.random.default_rng(99)
    df = df.with_columns(pl.Series("pure_noise_col", rng.normal(0.0, 1.0, size=df.height)))

    perm = compute_oof_permutation_importance(
        df,
        numeric_features=["danger_score_start", "best_delta_t_start_s", "is_exposed_at_start", "pure_noise_col"],
        categorical_features=["landmark_type"],
        feature_groups={
            "signal": ["danger_score_start", "best_delta_t_start_s", "is_exposed_at_start"],
            "noise": ["pure_noise_col"],
        },
        estimator_kind="logistic",
        n_splits=5,
        n_repeats=5,
        random_state=42,
    )
    grp_map = {r["group"]: r for r in perm["feature_groups"]}
    assert grp_map["signal"]["mean_delta_pr_auc"] > grp_map["noise"]["mean_delta_pr_auc"]
    assert grp_map["signal"]["mean_delta_pr_auc"] > 0.01


def test_paired_match_comparisons_detects_improvement_with_cluster_stats() -> None:
    df = _synthetic_causal_dataset(n_matches=8, rows_per_match=80)
    weak = evaluate_group_cv_model(df, "weak", ["nearest_dist_start_m_exact"], n_splits=4, n_boot=100)
    strong = evaluate_group_cv_model(
        df, "strong", ["danger_score_start", "best_delta_t_start_s", "is_exposed_at_start"], n_splits=4, n_boot=100
    )
    comp = compute_paired_match_comparisons(
        groups=df["match_id"].to_numpy(),
        y_true=strong.oof_targets,
        prob_a=weak.oof_probs,
        prob_b=strong.oof_probs,
        name_a="weak",
        name_b="strong",
        n_boot=200,
        seed=42,
    )
    assert comp["n_matches"] == 8
    assert comp["pooled_cluster_bootstrap"]["delta_pr_auc"]["pooled_diff"] > 0.0
    assert comp["paired_match_distribution"]["delta_pr_auc"]["wins_b_over_a"] >= 6
    assert comp["paired_match_distribution"]["delta_bss"]["wilcoxon_p"] < 0.05


def test_canonical_prospective_feature_ordering_and_oof_determinism() -> None:
    """Verify canonical Phase 2 M4/M5 column ordering and deterministic OOF parity."""
    df = _synthetic_causal_dataset(n_matches=5, rows_per_match=80)
    expected_m5 = (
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
    assert CANONICAL_PROSPECTIVE_NUMERIC_ORDER == expected_m5
    assert CANONICAL_PROSPECTIVE_CATEGORICAL_ORDER == ("landmark_type",)

    # Direct evaluate_group_cv_model with canonical columns must match M4 & M5 identically
    suite = run_prospective_benchmark_suite(df, n_splits=5, n_boot=50, random_state=42)
    m4_direct = evaluate_group_cv_model(
        df,
        "M4_direct",
        list(CANONICAL_PROSPECTIVE_NUMERIC_ORDER),
        list(CANONICAL_PROSPECTIVE_CATEGORICAL_ORDER),
        estimator_kind="logistic",
        n_splits=5,
        n_boot=50,
        random_state=42,
    )
    m5_direct = evaluate_group_cv_model(
        df,
        "M5_direct",
        list(CANONICAL_PROSPECTIVE_NUMERIC_ORDER),
        list(CANONICAL_PROSPECTIVE_CATEGORICAL_ORDER),
        estimator_kind="hgbt",
        n_splits=5,
        n_boot=50,
        random_state=42,
    )
    assert np.allclose(suite["M4: RELAY Logistic"].oof_probs, m4_direct.oof_probs, atol=1e-12)
    assert np.allclose(suite["M5: RELAY HGBT"].oof_probs, m5_direct.oof_probs, atol=1e-12)
    assert np.array_equal(suite["M5: RELAY HGBT"].fold_ids, m5_direct.fold_ids)

    # Also verify exact Phase 2 frozen OOF parity if local cache exists
    from pathlib import Path

    v2_pq = Path("data_cache/research/causal_v2/oof_predictions.parquet")
    v3_pq = Path("data_cache/research/causal_v3_ablation/oof_predictions.parquet")
    if v2_pq.exists() and v3_pq.exists():
        v2_oof = pl.read_parquet(v2_pq)
        v3_oof = pl.read_parquet(v3_pq)
        assert v2_oof.height == v3_oof.height == 59792
        assert np.allclose(v2_oof["prob_m5_relay_hgbt"].to_numpy(), v3_oof["prob_exp_e_hgbt"].to_numpy(), atol=1e-12)
        assert np.allclose(v2_oof["prob_m4_relay_logistic"].to_numpy(), v3_oof["prob_exp_e_logistic"].to_numpy(), atol=1e-12)
