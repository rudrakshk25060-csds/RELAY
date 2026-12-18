"""RELAY Studio — Competition-Facing Offline Research & Tactical Audit Platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import requests
import streamlit as st

from relay import HandoverDetector, RelayConfig
from relay import tracking as relay_tracking
from relay.visualization import plot_coverage_frame, plot_tactical_timeline

st.set_page_config(
    page_title="RELAY — The Defensive Handover Clock",
    page_icon="⏱️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0B111A; color: #E2E8F0; }
    [data-testid="stMetric"] {
        background: #131D2B;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 12px 14px;
    }
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricValue"] > div,
    [data-testid="stMetricDelta"] > div {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: break-word !important;
        line-height: 1.25 !important;
    }
    [data-testid="stMultiSelectTagsContainer"] [data-tag],
    [data-baseweb="tag"] {
        background-color: #1E293B !important;
        border: 1px solid #38BDF8 !important;
        color: #F8FAFC !important;
    }
    [data-testid="stMultiSelectTagsContainer"] [data-tag] span,
    [data-baseweb="tag"] span {
        color: #F8FAFC !important;
        font-weight: 500 !important;
        max-width: none !important;
    }
    [data-testid="stMain"] p {
        overflow-wrap: anywhere;
    }
    .relay-card {
        background: #131D2B;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .relay-card-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #38BDF8;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .relay-card-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: #F1F5F9;
        margin-bottom: 4px;
    }
    .relay-card-body {
        font-size: 0.86rem;
        color: #CBD5E1;
        line-height: 1.45;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CFG = RelayConfig()
CACHE_DIR = Path(CFG.data.cache_dir)
AUDIT_CSV = CACHE_DIR / "audit" / "data_quality_summary.csv"
AUTH_SUMMARY_JSON = CACHE_DIR / "research" / "phase4_consolidation" / "authoritative_results_summary.json"
V2_RESEARCH_JSON = CACHE_DIR / "research" / "causal_v2" / "research_results_v2.json"
PHASE3C_EVENTS_JSON = CACHE_DIR / "research" / "phase3c_measurement_repair" / "event_category_counts.json"
PHASE3C_PARQUET = CACHE_DIR / "research" / "phase3c_measurement_repair" / "corrected_handovers.parquet"
PHASE3C_MATCH_SUMMARIES_CSV = CACHE_DIR / "research" / "phase3c_measurement_repair" / "match_summaries.csv"
POSE_V2_JSON = CACHE_DIR / "research" / "causal_v2" / "bodypose_results_v2.json"

CATEGORY_LABELS: dict[str, str] = {
    "overlap_handover": "Overlap Handover",
    "instant_handover": "Instant Handover",
    "gapped_handover": "Gapped Handover",
    "self_recovery": "Self-Recovery",
    "unrestored_exposure": "Unrestored Exposure",
}

CENSORING_LABELS: dict[str, str] = {
    "observed_complete": "Observed (<=5.0s)",
    "observed_long_complete": "Long Complete (>5.0s)",
    "right_censored_segment_end": "Right-Censored (Segment End)",
}

RESTORATION_LABELS: dict[str, str] = {
    "restored_transfer": "Restored by Teammate",
    "restored_self": "Self-Recovered (Same Defender)",
    "unrestored": "Unrestored (Interval Ended)",
}


def _duration_category(row: pd.Series | dict) -> str:
    cat = str(row.get("handover_type") or "")
    if cat == "overlap_handover":
        return "Contiguous Overlap (COT > 0s)"
    if cat == "instant_handover":
        return "Same-Frame Swap (0.0s)"
    is_long = bool(row.get("exceeds_max_gap_window")) or float(row.get("gap_duration") or 0.0) > 5.0
    if cat == "unrestored_exposure":
        return "Right-Censored Long (>5.0s)" if is_long else "Right-Censored Bounded (<=5.0s)"
    return "Long Complete (>5.0s)" if is_long else "Bounded Complete (<=5.0s)"


def _human_phase(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "Unknown"
    return str(val).replace("_", " ").title()


def _apply_dark_chart(fig: go.Figure, title: str | None = None) -> go.Figure:
    layout_kwargs: dict[str, Any] = dict(
        plot_bgcolor="#0E1621",
        paper_bgcolor="#0B111A",
        template="plotly_dark",
        font=dict(color="#E2E8F0", size=12),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
        margin=dict(l=48, r=20, t=56, b=52),
    )
    if title is not None:
        layout_kwargs["title"] = dict(text=title, x=0.01, xanchor="left", font=dict(size=15, color="#F1F5F9"))
    fig.update_layout(**layout_kwargs)
    return fig


@st.cache_data(show_spinner=False)
def load_matches_catalog() -> list[dict]:
    try:
        return relay_tracking.fetch_matches_index(CFG.data)
    except (requests.RequestException, OSError, ValueError):
        return []


@st.cache_resource(show_spinner="Running repaired offline HandoverDetector on selected match...")
def run_match_detection(match_id: int):
    meta = relay_tracking.load_match_metadata(match_id, CFG.data)
    res = HandoverDetector(CFG).detect(match_id, metadata=meta)
    return meta, res


@st.cache_data(show_spinner=False)
def load_phase3c_phase_summary(parquet_path: str) -> pd.DataFrame | None:
    p = Path(parquet_path)
    if not p.exists():
        return None
    df = pl.read_parquet(p)
    if df.is_empty():
        return None
    agg = (
        df.group_by("defending_phase")
        .agg(
            [
                pl.len().alias("count"),
                (pl.col("handover_type") == "gapped_handover").sum().alias("n_gapped"),
                (pl.col("handover_type") == "overlap_handover").sum().alias("n_overlap"),
                (pl.col("handover_type") == "instant_handover").sum().alias("n_instant"),
                (pl.col("handover_type") == "self_recovery").sum().alias("n_self_recovery"),
                (pl.col("handover_type") == "unrestored_exposure").sum().alias("n_unrestored"),
                pl.col("gap_duration").filter(pl.col("handover_type") == "gapped_handover").median().alias("median_hgt_s"),
                pl.col("danger_weighted_exposure").sum().alias("dwe_uncapped_total"),
                pl.col("pass_received_within_horizon").mean().alias("er_pass_release"),
            ]
        )
        .sort("count", descending=True)
    )
    return agg.to_pandas()


def _load_json_if_exists(path: Path) -> dict | list | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _setup_sidebar() -> tuple[dict[int, str], int | None]:
    st.sidebar.title("RELAY Studio")
    st.sidebar.caption(
        "The Defensive Handover Clock · Offline Post-Match Audit & Causal Benchmark (Not Live Real-Time)."
    )
    matches = load_matches_catalog()
    if not matches:
        st.sidebar.warning(
            "Match catalog unavailable offline (`data_cache/matches.json` not cached). "
            "Pages 1 and 5–7 display available research artifacts; Pages 2–4 require cached SkillCorner match data."
        )
        return {}, None
    match_labels = {
        int(m["id"]): f"{m['id']} — {m['home_team']['short_name']} vs {m['away_team']['short_name']}"
        for m in matches
    }
    match_ids = list(match_labels.keys())
    default_idx = match_ids.index(1925299) if 1925299 in match_ids else 0
    selected_mid = st.sidebar.selectbox(
        "Active Match",
        match_ids,
        index=default_idx,
        format_func=lambda mid: match_labels.get(mid, str(mid)),
        key="active_match_id",
    )
    return match_labels, int(selected_mid)


def _active_match_ctx() -> tuple[dict[int, str], int | None]:
    match_labels = st.session_state.get("_match_labels")
    selected_mid = st.session_state.get("_selected_mid")
    if match_labels is None:
        return _setup_sidebar()
    return match_labels, (int(selected_mid) if selected_mid is not None else None)


def _match_detection_bundle(selected_mid: int | None):
    if selected_mid is None:
        st.info(
            "No active match selected because SkillCorner `matches.json` is not cached locally and could not be fetched. "
            "Run `PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --phases all --fetch-missing` to populate `data_cache/`."
        )
        return None, None, {}
    try:
        meta, res = run_match_detection(selected_mid)
    except (requests.RequestException, FileNotFoundError, OSError, ValueError) as exc:
        st.warning(
            f"Tracking and event files for match `{selected_mid}` are unavailable locally (`{type(exc).__name__}`). "
            "Populate `data_cache/matches/` with `scripts/reproduce_all.py --phases audit --fetch-missing` or check network access."
        )
        return None, None, {}
    player_names = {
        int(r["player_id"]): f"#{r['number']} {r['short_name']} ({r['role_acronym']})"
        for r in meta.players.iter_rows(named=True)
    }
    return meta, res, player_names


def page_overview() -> None:
    auth_summary = _load_json_if_exists(AUTH_SUMMARY_JSON)
    phase3c_counts = _load_json_if_exists(PHASE3C_EVENTS_JSON)
    audit_df = pd.read_csv(AUDIT_CSV) if AUDIT_CSV.exists() else None

    st.title("RELAY — The Defensive Handover Clock")
    st.caption(
        "SkillCorner × PySport Analytics Cup 2.0 · Offline Research & Post-Match Defensive Audit Platform."
    )
    st.markdown(
        """
        <div class="relay-card">
          <div class="relay-card-label">Core Research Contribution</div>
          <div class="relay-card-title">Bipartite Time-to-Intercept (TTI) Geometry Nearly Doubles Off-Ball Pass-Release PR-AUC Over Standard Proximity Baselines</div>
          <div class="relay-card-body">
            <b>Prospective Finding:</b> Using strictly causal <code>t &lt;= t0</code> geometry and kinematics across <b>59,792</b> landmarks, RELAY raises 2s completed-pass release PR-AUC from <b>0.0306</b> (M2 spatial baseline) to <b>0.0593</b> (M5 HGBT, <code>19/20</code> matches, <code>p &lt; 0.0001</code>), holding on completely unextrapolated <code>[t0-9..t0]</code> histories (<b>0.0620 vs 0.0369</b>)—while ablation shows explicit temporal handover history adds negligible marginal value.
            <br/><b>Descriptive Contribution:</b> Phase 3C separates <b>41,788</b> open-play coverage events into five censoring-aware handover and exposure states distinct from prospective prediction.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if auth_summary and isinstance(auth_summary, dict):
        prosp = auth_summary["prospective_predictive_results"]
        retro = auth_summary["retrospective_descriptive_results"]
        m5 = next(m for m in prosp["models_all_landmarks"] if m["model_name"] == "M5: RELAY HGBT")
        m2 = next(m for m in prosp["models_all_landmarks"] if m["model_name"] == "M2: Standard Spatial/Kinematic")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Matches Analyzed", "20", "SkillCorner Open Data")
        c2.metric(
            "Prospective Landmarks",
            f"{prosp['cohort']['total_landmarks']:,}",
            f"{prosp['cohort']['n_positives']:,} releases ({prosp['cohort']['base_rate']:.3%})",
        )
        c3.metric(
            "M5 HGBT vs M2 PR-AUC",
            f"{m5['pr_auc']:.4f}",
            f"+{m5['pr_auc'] - m2['pr_auc']:.4f} vs M2 ({m2['pr_auc']:.4f})",
        )
        c4.metric(
            "Phase 3C Eligible Events",
            f"{retro['total_valid_events_detected_ge_0_5']:,}",
            f"of {retro['total_unfiltered_events']:,} unfiltered",
        )

        st.subheader("Three Strictly Separated Research Regimes")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(
                """
                <div class="relay-card">
                  <div class="relay-card-label">Regime A</div>
                  <div class="relay-card-title">Prospective Prediction (Phase 2)</div>
                  <div class="relay-card-body">Forecasts 2.0s completed-pass releases using strictly causal <code>t &lt;= t0</code> features across <b>59,792</b> transition landmarks (match-disjoint 5-fold CV).</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                """
                <div class="relay-card">
                  <div class="relay-card-label">Regime B</div>
                  <div class="relay-card-title">Feature Attribution (Phase 3A)</div>
                  <div class="relay-card-body">Isolates feature groups under identical folds and seeds. Proves gain comes from pass-lane TTI geometry—temporal handover history adds no significant lift.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                """
                <div class="relay-card">
                  <div class="relay-card-label">Regime C</div>
                  <div class="relay-card-title">Retrospective Handover Audit (Phase 3C)</div>
                  <div class="relay-card-body">Post-hoc classification of <b>41,788</b> valid open-play events (<code>detected_share &gt;= 0.50</code> out of <b>68,650</b> unfiltered) using observed interval endpoints.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("Prospective Benchmark: M5 vs M2 Improvement (and M4 Comparison)")
        col_bench, col_note = st.columns([3, 2], gap="large")
        with col_bench:
            comp_models = [
                m for m in prosp["models_all_landmarks"]
                if m["model_name"] in {
                    "M1: Nearest Defender",
                    "M2: Standard Spatial/Kinematic",
                    "M4: RELAY Logistic",
                    "M5: RELAY HGBT",
                }
            ]
            bm_df = pd.DataFrame(comp_models)
            fig_m2_m5 = go.Figure(
                go.Bar(
                    y=bm_df["model_name"],
                    x=bm_df["pr_auc"],
                    orientation="h",
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=bm_df["pr_auc_ci95_high"] - bm_df["pr_auc"],
                        arrayminus=bm_df["pr_auc"] - bm_df["pr_auc_ci95_low"],
                        color="#CBD5E1",
                    ),
                    marker_color=["#475569", "#64748B", "#38BDF8", "#10B981"],
                    text=[f"{v:.4f}" for v in bm_df["pr_auc"]],
                    textposition="outside",
                )
            )
            _apply_dark_chart(fig_m2_m5, "Out-of-Fold PR-AUC (95% Match-Cluster Bootstrap CI)")
            fig_m2_m5.update_layout(
                xaxis_title="PR-AUC (Base Rate = 0.0168)",
                yaxis_title="",
                xaxis=dict(range=[0, 0.082]),
                height=280,
                margin=dict(l=180, r=36, t=48, b=44),
            )
            st.plotly_chart(fig_m2_m5, use_container_width=True)

        with col_note:
            st.markdown(
                """
                <div class="relay-card">
                  <div class="relay-card-label">Statistical Comparison</div>
                  <div class="relay-card-title">M5 vs M2 vs M4 Interpretation</div>
                  <div class="relay-card-body">
                    <ul>
                      <li><b>M5 HGBT (0.0593) vs M2 Baseline (0.0306):</b> Clear improvement of <b>+0.0287 PR-AUC</b> [<code>+0.0230, +0.0358</code>], winning <b>19 / 20</b> matches (Wilcoxon <code>p &lt; 0.0001</code>).</li>
                      <li><b>M5 HGBT (0.0593) vs M4 Logistic (0.0559):</b> Difference of <b>+0.0034 PR-AUC</b> [<code>-0.0017, +0.0080</code>], <b>10 / 20</b> match wins (Wilcoxon <code>p = 0.277</code>). <b>M5 is not statistically established as superior to M4</b>; both outperform M2.</li>
                      <li><b>Core Driver:</b> Instantaneous bipartite pass-lane distance &amp; TTI margin—not handover history.</li>
                    </ul>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info(
            "Local `data_cache/research/` JSON/Parquet outputs are not present in this clean checkout. "
            "Run `PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --phases all --include-bodypose --fetch-missing` "
            "to regenerate interactive tables and cached match exploration."
        )
        fig2_path = Path("assets/fig2_benchmark_comparison_v2.png")
        fig3_path = Path("assets/fig3_calibration_reliability.png")
        if fig2_path.exists() and fig3_path.exists():
            col_f2, col_f3 = st.columns(2, gap="large")
            col_f2.image(str(fig2_path), caption="Saved Prospective Causal Benchmark (M1–M5)")
            col_f3.image(str(fig3_path), caption="Saved Rare-Event Calibration & qECE")

    if phase3c_counts and isinstance(phase3c_counts, list):
        st.subheader("Phase 3C Repaired Retrospective Taxonomy (41,788 Valid Open-Play Events)")
        st.caption(
            "Filtered strictly to open-play events with `detected_share >= 0.50` (`41,788` eligible out of `68,650` unfiltered records; `22,118` low-detection spells and `4,744` set plays excluded)."
        )

        rows_compact = []
        for row in phase3c_counts:
            cat = row["event_category"]
            dur_str = (
                f"{row['overlap_duration_median_s']:.1f}s COT"
                if cat == "overlap_handover"
                else ("0.0s (Same Frame)" if cat == "instant_handover" else f"{row['gap_duration_median_s']:.1f}s Gap")
            )
            rows_compact.append(
                {
                    "Event Category": CATEGORY_LABELS.get(cat, cat),
                    "Transfer?": "Yes" if row["is_transfer"] else "No",
                    "Valid Events": f"{row['count']:,}",
                    "Share": f"{row['share_of_events']:.1%}",
                    "Median Duration": dur_str,
                    "2s Releases": f"{row['er_numerator_pass_released']:,}",
                    "2s Release Rate (ER)": f"{row['er_received']:.2%}",
                }
            )
        st.dataframe(pd.DataFrame(rows_compact), use_container_width=True, hide_index=True)

        if auth_summary and isinstance(auth_summary, dict):
            bins = auth_summary["retrospective_descriptive_results"].get("duration_stratified_bins", [])
            if bins:
                st.subheader("Duration-Stratified 2s Pass Release Rate (Non-Monotonic Short-Gap Profile)")
                b_rows = [
                    {
                        "Uncovered Duration Bin": b["duration_bin"],
                        "Gapped Transfers (n)": f"{b['gapped_transfer_n']:,}",
                        "Gapped Transfer ER": f"{b['gapped_transfer_er']:.2%}",
                        "All Exposed (n)": f"{b['all_exposed_n']:,}",
                        "All Exposed ER": f"{b['all_exposed_er']:.2%}",
                    }
                    for b in bins
                ]
                st.dataframe(pd.DataFrame(b_rows), use_container_width=True, hide_index=True)
                st.caption("Long gaps (`>= 2.0s`) carry much higher observed release rates (`2.06%` to `5.54%`), whereas short `< 2.0s` gapped handovers are non-monotonic (`1.24%` → `0.51%` → `0.46%`).")

    st.info(
        "**Methodology & Limitations Disclosure:** Outcome `ER` measures **2-second completed-pass release** (`player_possession.frame_end`, preceding receiver ball control `frame_start` by median `1.3 s`). "
        "SkillCorner data relies on `43.3%` offline broadcast extrapolation and post-match `phases_of_play`, provides zero human-verified man/zonal coaching assignments, and ORP showed virtually zero incremental predictive value across the two-match pose study (`0.0971 vs 0.0970`). Live real-time deployment has **not** been validated."
    )

    if audit_df is not None:
        with st.expander("Corpus Data Quality & Synchronization Audit (20 Matches)"):
            st.dataframe(audit_df, use_container_width=True, hide_index=True)


def page_match_explorer() -> None:
    match_labels, selected_mid = _active_match_ctx()
    label = match_labels.get(selected_mid, str(selected_mid)) if selected_mid is not None else "No Match Cached"
    st.title(f"Match Explorer — {label}")
    meta, res, player_names = _match_detection_bundle(selected_mid)
    if meta is None or res is None:
        return
    active_frames = res.frames_norm.filter(
        pl.col("attacking_team_id").is_not_null() & pl.col("ball_x_norm").is_not_null()
    ).sort("frame")
    frame_list = active_frames["frame"].to_list()
    if not frame_list:
        st.warning("No active frames with possession found for this match.")
        return

    col_ctrl1, col_ctrl2 = st.columns([3, 2], gap="medium")
    with col_ctrl2:
        ho_jump = res.handovers.filter(pl.col("handover_type") == "gapped_handover").head(50)
        jump_opts = ["Manual Frame"] + [
            f"Frame {r['frame_start']} | Att {player_names.get(r['attacker_id'], r['attacker_id'])} | Gap {r['gap_duration']:.1f}s"
            for r in ho_jump.iter_rows(named=True)
        ]
        chosen_jump = st.selectbox("Jump to Gapped Handover", jump_opts)

    default_idx = 0
    highlight_att = None
    if chosen_jump != "Manual Frame":
        jf = int(chosen_jump.split()[1])
        if jf in frame_list:
            default_idx = frame_list.index(jf)
        row_match = ho_jump.filter(pl.col("frame_start") == jf).head(1)
        if not row_match.is_empty():
            highlight_att = int(row_match["attacker_id"][0])

    with col_ctrl1:
        idx = st.slider("Frame Index (10 FPS)", 0, len(frame_list) - 1, default_idx)
    cur_frame = frame_list[idx]

    f_row = active_frames.filter(pl.col("frame") == cur_frame).row(0, named=True)
    p_slice = res.players_norm.filter(pl.col("frame") == cur_frame)
    e_slice = res.coverage_edges.filter(pl.col("frame") == cur_frame)

    fig = plot_coverage_frame(
        p_slice,
        f_row,
        e_slice,
        highlight_attacker_id=highlight_att,
        pitch_length=meta.pitch_length,
        pitch_width=meta.pitch_width,
    )
    fig.update_layout(height=540)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "**Marker Guide:** Green (`+x`) = Attacking team · Red = Defending team · Yellow circle = Ball · Yellow halo = Highlighted attacker · Solid circles = computer-vision detected (`is_detected=True`) · Open rings = offline broadcast extrapolated (`is_detected=False`). Blue lines indicate geometric bipartite TTI coverage, not human-verified coaching assignments."
    )


def page_handover_lab() -> None:
    match_labels, selected_mid = _active_match_ctx()
    label = match_labels.get(selected_mid, str(selected_mid)) if selected_mid is not None else "No Match Cached"
    st.title(f"Handover Lab — {label}")
    _, res, player_names = _match_detection_bundle(selected_mid)
    if res is None:
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Gapped Transfers", f"{res.summary['gapped_handovers']:,}", f"Overlap: {res.summary['overlap_handovers']:,} · Instant: {res.summary['instant_handovers']:,}")
    k2.metric("Median HGT (Gapped)", f"{res.summary['hgt_median_s']:.2f}s", f"Mean: {res.summary['hgt_mean_s']:.2f}s")
    k3.metric("Gapped Transfer ER", f"{res.summary['exploitation_rate_gapped']:.2%}", f"Overlap ER: {res.summary['exploitation_rate_overlap']:.2%}")
    k4.metric("All Exposed ER", f"{res.summary['exploitation_rate_exposed']:.2%}", f"Self-Rec: {res.summary['self_recoveries']:,} · Unrest: {res.summary['unrestored_exposures']:,}")

    st.caption(
        "**Event Taxonomy Distinction:** **Gapped Handovers** transfer coverage from one defender to a *different* teammate after an uncovered gap; **Self-Recoveries** occur when the *same* defender regains coverage (`is_transfer=False`); **Unrestored Exposures** end when the observable open-play tracking interval terminates (`right_censored_segment_end`)."
    )

    all_cats = ["gapped_handover", "instant_handover", "overlap_handover", "self_recovery", "unrestored_exposure"]
    ho_type_filter = st.multiselect(
        "Event Categories (Phase 3C Taxonomy)",
        all_cats,
        default=["gapped_handover", "unrestored_exposure"],
        format_func=lambda c: CATEGORY_LABELS.get(c, c),
    )
    selected_label_str = ", ".join(CATEGORY_LABELS.get(c, c) for c in ho_type_filter) if ho_type_filter else "None"
    f_gap, f_shift = st.columns([2, 1], gap="medium")
    min_gap = f_gap.slider("Minimum Gap Duration (s)", 0.0, 4.0, 0.0, 0.1)
    f_shift.markdown("<div style='height: 1.6rem'></div>", unsafe_allow_html=True)
    exclude_shifts = f_shift.checkbox("Exclude Defensive Line Shifts", value=True)

    ho = res.handovers.filter(pl.col("handover_type").is_in(ho_type_filter))
    ho = ho.filter(pl.col("gap_duration") >= min_gap)
    if exclude_shifts:
        ho = ho.filter(pl.col("is_line_shift") == False)

    ho_pd = ho.to_pandas()
    st.caption(f"**Active Filter ({len(ho_pd):,} events):** {selected_label_str} · Min gap >= `{min_gap:.1f}s` · Exclude line shifts = `{exclude_shifts}`")

    if not ho_pd.empty:
        ho_pd = ho_pd.sort_values("danger_weighted_exposure", ascending=False).reset_index(drop=True)
        ho_pd["attacker_name"] = ho_pd["attacker_id"].map(lambda x: player_names.get(int(x), str(x)))
        ho_pd["outgoing_defender"] = ho_pd["outgoing_defender_id"].map(lambda x: player_names.get(int(x), str(x)))
        ho_pd["incoming_defender"] = ho_pd["incoming_defender_id"].map(
            lambda x: player_names.get(int(x), str(x)) if pd.notna(x) else "None (Self / Unrestored)"
        )
        ho_pd["duration_category"] = ho_pd.apply(_duration_category, axis=1)

        ev_opts = [
            f"Frames {int(r['frame_start'])}-{int(r['frame_end'])} | {CATEGORY_LABELS.get(r['handover_type'], r['handover_type'])} | {r['attacker_name']} | DWE {r['danger_weighted_exposure']:.2f}"
            for _, r in ho_pd.head(60).iterrows()
        ]
        sel_i = st.selectbox("Inspect Selected Event", range(len(ev_opts)), format_func=lambda i: ev_opts[i])
        ev = ho_pd.iloc[sel_i]
        cat_key = str(ev["handover_type"])
        is_overlap_like = cat_key in ("overlap_handover", "instant_handover")
        obs_dur_val = float(ev["overlap_duration"] if cat_key == "overlap_handover" else ev["gap_duration"])
        obs_label = "Observed Overlap (COT)" if cat_key == "overlap_handover" else ("Observed Duration" if is_overlap_like else "Observed Gap Duration")
        cap_str = (
            "N/A (Zero-Gap Transfer)"
            if is_overlap_like
            else f"{float(ev.get('gap_duration_capped_s', min(obs_dur_val, 5.0))):.1f}s (<=5.0s analytical cap)"
        )
        dur_cat_text = str(ev["duration_category"])
        cens_text = CENSORING_LABELS.get(str(ev.get("censoring_status", "")), str(ev.get("censoring_status", "N/A")))
        rest_text = RESTORATION_LABELS.get(str(ev.get("restoration_status", "")), str(ev.get("restoration_status", "N/A")))
        released_text = "Yes (completed pass released within 2.0s)" if bool(ev["pass_received_within_horizon"]) else "No"

        st.markdown(
            f"""
            <div class="relay-card">
              <div class="relay-card-label">Selected Event Breakdown · Frames {int(ev['frame_start'])}–{int(ev['frame_end'])} ({ev['timestamp']})</div>
              <div class="relay-card-title">{CATEGORY_LABELS.get(cat_key, cat_key)} &mdash; Attacker: {ev['attacker_name']}</div>
              <div class="relay-card-body">
                <b>Outgoing Defender:</b> {ev['outgoing_defender']} &rarr; <b>Incoming Defender:</b> {ev['incoming_defender']}<br/>
                <b>{obs_label}:</b> {obs_dur_val:.1f}s &middot; <b>Capped Analytical Duration:</b> {cap_str} &middot; <b>Duration Category:</b> {dur_cat_text}<br/>
                <b>Restoration Status:</b> {rest_text} &middot; <b>Censoring Status:</b> {cens_text}<br/>
                <b>Phase:</b> {_human_phase(ev.get('defending_phase'))} &middot; <b>DWE:</b> {ev['danger_weighted_exposure']:.2f} &middot; <b>2s Pass Release:</b> {released_text}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ho_view = st.radio(
            "Event Table View",
            ["Compact (1280px Fit)", "Detailed (All Fields)"],
            horizontal=True,
            key="ho_table_view",
        )
        base_cols = {
            "Frames": ho_pd.apply(lambda r: f"{int(r['frame_start'])}-{int(r['frame_end'])}", axis=1),
            "Category": ho_pd["handover_type"].map(lambda x: CATEGORY_LABELS.get(x, x)),
            "Duration Category": ho_pd["duration_category"],
            "Attacker": ho_pd["attacker_name"],
            "Observed (s)": ho_pd.apply(
                lambda r: round(float(r["overlap_duration"] if r["handover_type"] == "overlap_handover" else r["gap_duration"]), 1),
                axis=1,
            ),
            "Capped (<=5s)": ho_pd.apply(
                lambda r: "—" if r["handover_type"] in ("overlap_handover", "instant_handover") else f"{float(r.get('gap_duration_capped_s', min(float(r['gap_duration']), 5.0))):.1f}s",
                axis=1,
            ),
            "Censoring Status": ho_pd["censoring_status"].map(lambda x: CENSORING_LABELS.get(str(x), str(x))),
            "2s Release": ho_pd["pass_received_within_horizon"].map(lambda b: "Yes" if bool(b) else "No"),
        }
        if ho_view == "Detailed (All Fields)":
            base_cols.update(
                {
                    "Restoration": ho_pd["restoration_status"].map(lambda x: RESTORATION_LABELS.get(str(x), str(x))),
                    "Outgoing Def.": ho_pd["outgoing_defender"],
                    "Incoming Def.": ho_pd["incoming_defender"],
                    "Phase": ho_pd["defending_phase"].map(_human_phase),
                    "DWE": ho_pd["danger_weighted_exposure"].round(2),
                }
            )
        st.dataframe(pd.DataFrame(base_cols), use_container_width=True, hide_index=True)
        st.caption(
            "Retrospective offline open-play events (`detected_share >= 0.50`, not live real-time predictions). `Outgoing` / `Incoming` reflect geometric bipartite TTI coverage rather than coaching man/zonal assignments, and `DWE` is an interpretable heuristic exposure score (`gap_duration * mean(D_spatial)`), not an expected-goals or causal metric."
        )
    else:
        st.info("No events match the current filter criteria.")


def page_tactical_timeline() -> None:
    match_labels, selected_mid = _active_match_ctx()
    label = match_labels.get(selected_mid, str(selected_mid)) if selected_mid is not None else "No Match Cached"
    st.title(f"Tactical Timeline — {label}")
    meta, res, player_names = _match_detection_bundle(selected_mid)
    if meta is None or res is None:
        return
    gapped = res.handovers.filter(
        (pl.col("handover_type").is_in(["gapped_handover", "unrestored_exposure"]))
        & (pl.col("is_line_shift") == False)
    ).sort("danger_weighted_exposure", descending=True)

    if gapped.is_empty():
        st.info("No non-line-shift exposed handover events found in this match.")
        return

    options = [
        f"{r['frame_start']}-{r['frame_end']} | {player_names.get(r['attacker_id'], r['attacker_id'])} | {CATEGORY_LABELS.get(r['handover_type'], r['handover_type'])} | Obs={r['gap_duration']:.1f}s (Cap={float(r.get('gap_duration_capped_s') or min(float(r['gap_duration']), 5.0)):.1f}s) | {CENSORING_LABELS.get(str(r.get('censoring_status', '')), str(r.get('censoring_status', '')))}"
        for r in gapped.head(60).iter_rows(named=True)
    ]
    choice_idx = st.selectbox("Select Exposure Window", range(len(options)), format_func=lambda i: options[i])
    row = gapped.row(choice_idx, named=True)

    obs_dur = float(row.get("gap_duration") or 0.0)
    cap_dur = float(row.get("gap_duration_capped_s") if row.get("gap_duration_capped_s") is not None else min(obs_dur, 5.0))
    tl_cens = CENSORING_LABELS.get(str(row.get("censoring_status", "")), str(row.get("censoring_status", "N/A")))
    tl_rest = RESTORATION_LABELS.get(str(row.get("restoration_status", "")), str(row.get("restoration_status", "N/A")))
    m1, m2, m3 = st.columns(3)
    m1.metric("Event & Restoration", CATEGORY_LABELS.get(str(row["handover_type"]), str(row["handover_type"])), tl_rest)
    m2.metric("Observed vs Capped Duration", f"{obs_dur:.1f}s observed", f"{cap_dur:.1f}s capped (<=5.0s bound)")
    m3.metric("Censoring Status", tl_cens, f"Phase: {_human_phase(row.get('defending_phase'))}")

    tl_fig = plot_tactical_timeline(
        res.attacker_states,
        attacker_id=int(row["attacker_id"]),
        frame_start=int(row["frame_start"]),
        frame_end=int(row["frame_end"]),
        handover_row=row,
    )
    tl_fig.update_layout(height=360)
    st.plotly_chart(tl_fig, use_container_width=True)
    st.caption(
        "Post-match retrospective trace: shaded red band highlights the uncovered exposure window (`frame_start` to observed `frame_end`); dashed line marks the `0.50` effective coverage threshold (`obs` reflects total uncapped duration, `cap` reflects the `<= 5.0 s` bounded sensitivity window, and both condition on retrospective tracking completion)."
    )

    end_label = (
        "Sequence End Frame (Unrestored)"
        if row["handover_type"] == "unrestored_exposure"
        else "Restoration Frame (End)"
    )
    c_start, c_end = st.columns(2, gap="large")
    for col_ui, fr_label, fr_num in (
        (c_start, "Release Frame (Start)", int(row["frame_start"])),
        (c_end, end_label, int(row["frame_end"])),
    ):
        with col_ui:
            st.markdown(f"**{fr_label} · Frame {fr_num}**")
            f_sub = res.frames_norm.filter(pl.col("frame") == fr_num)
            if not f_sub.is_empty():
                fig_p = plot_coverage_frame(
                    res.players_norm.filter(pl.col("frame") == fr_num),
                    f_sub.row(0, named=True),
                    res.coverage_edges.filter(pl.col("frame") == fr_num),
                    highlight_attacker_id=int(row["attacker_id"]),
                    pitch_length=meta.pitch_length,
                    pitch_width=meta.pitch_width,
                )
                fig_p.update_layout(height=420, margin=dict(l=12, r=12, t=58, b=58))
                st.plotly_chart(fig_p, use_container_width=True)


def page_pose_lab() -> None:
    st.title("Pose Lab — Exploratory Body Orientation Study (Null Result)")
    pose_res = _load_json_if_exists(POSE_V2_JSON)
    if not pose_res or not isinstance(pose_res, dict) or "model_a" not in pose_res or "model_b" not in pose_res:
        st.info("Run `PYTHONPATH=. .venv/bin/python scripts/run_bodypose_study.py --full --causal-v2` to generate authoritative `causal_v2` pose results.")
        return

    st.warning(
        "**Exploratory Two-Match Limitation & Null Result:** Evaluated only on matches **1925299 & 1996435** (`~62–69%` missing skeleton joints). Adding Orientation Readiness Penalty (**ORP**) yields virtually **no incremental PR-AUC over XY kinematics alone** (`0.0971` vs `0.0970`, Δ = `+0.0001`). ORP is **not** presented as a validated predictive contribution."
    )

    ma = pose_res["model_a"]
    mb = pose_res["model_b"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modeled Landmarks", f"{ma['n_samples']:,}", f"Pose windows: {pose_res['equivalent_pose_windows']:,}")
    c2.metric("2s Pass Releases", f"{ma['n_positives']:,}", f"{ma['n_positives'] / ma['n_samples']:.2%} base rate")
    c3.metric("Model A (XY) PR-AUC", f"{ma['pr_auc']:.4f}", f"CI [{ma['pr_auc_ci95'][0]:.4f}, {ma['pr_auc_ci95'][1]:.4f}]")
    c4.metric("Model B (+ORP) PR-AUC", f"{mb['pr_auc']:.4f}", f"ΔPR: {mb['pr_auc'] - ma['pr_auc']:+.4f} (Null Gain)")

    st.subheader("Purged Causal Model Comparison (Matches 1925299 & 1996435)")
    comp_df = pd.DataFrame(
        [
            {
                "Model": "Model A: Causal XY Only",
                "Landmarks": f"{ma['n_samples']:,}",
                "Releases": ma["n_positives"],
                "PR-AUC": f"{ma['pr_auc']:.4f}",
                "95% CI": f"[{ma['pr_auc_ci95'][0]:.4f}, {ma['pr_auc_ci95'][1]:.4f}]",
                "ROC-AUC": f"{ma['roc_auc']:.4f}",
                "BSS": f"{ma['brier_skill_score']:+.4f}",
                "qECE": f"{ma['quantile_ece']:.5f}",
            },
            {
                "Model": "Model B: Causal XY + ORP",
                "Landmarks": f"{mb['n_samples']:,}",
                "Releases": mb["n_positives"],
                "PR-AUC": f"{mb['pr_auc']:.4f}",
                "95% CI": f"[{mb['pr_auc_ci95'][0]:.4f}, {mb['pr_auc_ci95'][1]:.4f}]",
                "ROC-AUC": f"{mb['roc_auc']:.4f}",
                "BSS": f"{mb['brier_skill_score']:+.4f}",
                "qECE": f"{mb['quantile_ece']:.5f}",
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    if "by_orientation_band" in pose_res:
        st.subheader("Exploratory 2s Pass Release Rate Across Defender Orientation Bands")
        band_order = [
            "0-45 deg (Facing Attacker)",
            "45-90 deg (Side-On)",
            "90-135 deg (Half-Turned)",
            "135-180 deg (Back Turned)",
        ]
        ob = pd.DataFrame(pose_res["by_orientation_band"])
        ob["order"] = ob["orientation_band"].map(lambda x: band_order.index(x) if x in band_order else 99)
        ob = ob.sort_values("order").drop(columns=["order"])

        fig_ob = px.bar(
            ob,
            x="orientation_band",
            y="er_received",
            color="mean_orp_s",
            color_continuous_scale="Tealrose",
            text=[f"{er:.2%}<br>(n={n:,})" for er, n in zip(ob["er_received"], ob["n"])],
            title="Observed 2s Pass Release Rate by Defender Body Orientation",
            labels={
                "er_received": "2s Completed-Pass Release Rate (ER)",
                "orientation_band": "Torso Angle Relative to Attacker",
                "mean_orp_s": "Mean ORP (s)",
            },
        )
        _apply_dark_chart(fig_ob)
        fig_ob.update_traces(textposition="outside")
        fig_ob.update_layout(
            yaxis_tickformat=".1%",
            yaxis=dict(range=[0, 0.036]),
            height=380,
            coloraxis_colorbar=dict(title="Mean ORP (s)"),
        )
        st.plotly_chart(fig_ob, use_container_width=True)
        st.caption("Color encodes Mean ORP Penalty (`s`), rising monotonically as defenders turn away (`0.013s` facing → `0.238s` back-turned), yet ORP adds virtually no out-of-sample predictive lift over XY motion (`PR-AUC 0.0971 vs 0.0970`).")

        ob_display = pd.DataFrame(
            {
                "Defender Orientation Band": ob["orientation_band"],
                "Equivalent Pose Windows (n)": ob["n"].map(lambda v: f"{v:,}"),
                "Mean ORP Penalty (s)": ob["mean_orp_s"].map(lambda v: f"{v:.3f}s"),
                "2s Completed-Pass Release Rate (ER)": ob["er_received"].map(lambda v: f"{v:.2%}"),
            }
        )
        st.dataframe(ob_display, use_container_width=True, hide_index=True)

    st.subheader("Pose Quality-Gating Summary (Why Broadcast Pose Is Sparsity-Limited)")
    g_rows = []
    for mid_str, gs in pose_res["gating_stats"].items():
        tot = max(1, gs["player_frames_seen"])
        g_rows.append(
            {
                "Match ID": mid_str,
                "Pose Frames": f"{gs['pose_frames_seen']:,}",
                "Player-Frame Rows": f"{gs['player_frames_seen']:,}",
                "Missing Joints": f"{gs['no_joints'] / tot:.1%}",
                "Reliable Shoulders": f"{gs['shoulders_reliable'] / tot:.1%}",
                "Reliable Hips": f"{gs['hips_reliable'] / tot:.1%}",
                "Reliable Torso": f"{gs['torso_reliable'] / tot:.1%}",
            }
        )
    st.dataframe(pd.DataFrame(g_rows), use_container_width=True, hide_index=True)


def page_team_analysis() -> None:
    st.title("Team & Tactical Phase Analysis (Retrospective Open Play)")
    phase_df = load_phase3c_phase_summary(str(PHASE3C_PARQUET))
    if phase_df is not None:
        st.subheader("Phase 3C Defensive Phase Stratification (41,788 Valid Open-Play Events)")
        phase_df["phase_label"] = phase_df["defending_phase"].map(_human_phase)
        phase_df["scatter_label"] = [
            f"{lbl}<br>(n={cnt:,} · {er:.2%})"
            for lbl, cnt, er in zip(phase_df["phase_label"], phase_df["count"], phase_df["er_pass_release"])
        ]

        fig_ph = px.scatter(
            phase_df,
            x="median_hgt_s",
            y="er_pass_release",
            size="count",
            color="phase_label",
            text="scatter_label",
            size_max=46,
            hover_data={"count": ":,", "n_gapped": ":,", "median_hgt_s": ":.2f", "er_pass_release": ":.2%", "scatter_label": False},
            labels={
                "median_hgt_s": "Median Gapped-Handover Duration / HGT (s)",
                "er_pass_release": "2s Completed-Pass Release Rate (ER)",
                "phase_label": "Defending Phase",
                "count": "Valid Events",
            },
        )
        _apply_dark_chart(fig_ph, "Retrospective Phase Stratification: Median Gapped HGT vs 2s Pass Release Rate")
        fig_ph.update_traces(textposition="top center", textfont=dict(size=10))
        fig_ph.update_layout(
            yaxis_tickformat=".1%",
            xaxis=dict(range=[1.9, 4.4]),
            yaxis=dict(range=[0.0, 0.045]),
            height=440,
            showlegend=False,
        )
        st.plotly_chart(fig_ph, use_container_width=True)
        st.caption(
            "**What each point represents:** One post-match SkillCorner defending phase aggregated across `41,788` Phase 3C open-play events (`detected_share >= 0.50`, 20 matches); labels display event counts (`n`) alongside phase-specific 2s completed-pass release rates (`ER`). "
            "**Important:** Phase labels are post-match SkillCorner `phases_of_play` annotations, are **excluded from all causal `M1–M5` prospective models**, and do **not** imply causal tactical effects."
        )

        phase_view = st.radio(
            "Phase Table View",
            ["Compact (1280px Fit)", "Detailed (All Categories)"],
            horizontal=True,
            key="phase_table_view",
        )
        phase_cols: dict[str, Any] = {
            "Defending Phase (Post-Match)": phase_df["phase_label"],
            "Valid Events (n)": phase_df["count"].map(lambda v: f"{v:,}"),
            "Gapped (n)": phase_df["n_gapped"].map(lambda v: f"{v:,}"),
            "Median HGT (s)": phase_df["median_hgt_s"].map(lambda v: f"{v:.1f}s" if pd.notna(v) else "—"),
            "Uncapped DWE": phase_df["dwe_uncapped_total"].map(lambda v: f"{v:,.1f}"),
            "2s Release Rate (ER)": phase_df["er_pass_release"].map(lambda v: f"{v:.2%}"),
        }
        if phase_view == "Detailed (All Categories)":
            phase_cols.update(
                {
                    "Overlap (n)": phase_df["n_overlap"].map(lambda v: f"{v:,}"),
                    "Instant (n)": phase_df["n_instant"].map(lambda v: f"{v:,}"),
                    "Self-Rec (n)": phase_df["n_self_recovery"].map(lambda v: f"{v:,}"),
                    "Unrestored (n)": phase_df["n_unrestored"].map(lambda v: f"{v:,}"),
                }
            )
        st.dataframe(pd.DataFrame(phase_cols), use_container_width=True, hide_index=True)
    else:
        st.info("Run `PYTHONPATH=. .venv/bin/python scripts/run_phase3c_measurement_repair.py` to generate repaired phase stratifications and interactive match tables.")
        p3c_fig1 = Path("assets/phase3c_fig1_old_vs_repaired_taxonomy.png")
        p3c_fig2 = Path("assets/phase3c_fig2_censoring_and_duration_audit.png")
        if p3c_fig1.exists() and p3c_fig2.exists():
            col_c1, col_c2 = st.columns(2, gap="large")
            col_c1.image(str(p3c_fig1), caption="Saved Phase 3C Taxonomy & ER Audit (20 Matches)")
            col_c2.image(str(p3c_fig2), caption="Saved Phase 3C DWE & Censoring Integrity Audit")

    if PHASE3C_MATCH_SUMMARIES_CSV.exists():
        ms = pd.read_csv(PHASE3C_MATCH_SUMMARIES_CSV)
        st.subheader("Match-by-Match Repaired Retrospective Summary (20 Matches)")
        ms_view = st.radio(
            "Match Summary Table View",
            ["Compact (1280px Fit)", "Detailed (All Categories)"],
            horizontal=True,
            key="match_summary_view",
        )
        ms_cols: dict[str, Any] = {
            "Match ID": ms["match_id"],
            "Valid Events": ms["total_events"].map(lambda v: f"{v:,}"),
            "Gapped": ms["gapped_handovers"].map(lambda v: f"{v:,}"),
            "Overlap": ms["overlap_handovers"].map(lambda v: f"{v:,}"),
            "Med HGT (s)": ms["hgt_median_s"].map(lambda v: f"{v:.1f}s" if pd.notna(v) else "—"),
            "Gapped ER": ms["exploitation_rate_gapped"].map(lambda v: f"{v:.2%}"),
            "Overlap ER": ms["exploitation_rate_overlap"].map(lambda v: f"{v:.2%}"),
            "Exposed ER": ms["exploitation_rate_exposed"].map(lambda v: f"{v:.2%}"),
        }
        if ms_view == "Detailed (All Categories)":
            ms_cols.update(
                {
                    "Instant": ms["instant_handovers"].map(lambda v: f"{v:,}"),
                    "Self-Rec": ms["self_recoveries"].map(lambda v: f"{v:,}"),
                    "Unrestored": ms["unrestored_exposures"].map(lambda v: f"{v:,}"),
                    "Med COT (s)": ms["cot_median_s"].map(lambda v: f"{v:.1f}s" if pd.notna(v) else "—"),
                }
            )
        st.dataframe(pd.DataFrame(ms_cols), use_container_width=True, hide_index=True)


def page_research_evidence() -> None:
    auth_summary = _load_json_if_exists(AUTH_SUMMARY_JSON)
    v2_data = _load_json_if_exists(V2_RESEARCH_JSON)

    st.title("Research Evidence — Prospective Benchmark, Attribution & Limits")
    if not v2_data or not isinstance(v2_data, dict):
        st.info("Run `PYTHONPATH=. .venv/bin/python scripts/reproduce_all.py --phases phase2 phase3a` to populate authoritative evaluation tables.")
        p3a_figs = [
            ("assets/phase3a_fig1_ablation_ladder.png", "Saved Phase 3A Controlled Feature Ablation Ladder"),
            ("assets/phase3a_fig2_oof_permutation_and_logo.png", "Saved Held-Out Permutation & LOGO Attribution"),
            ("assets/phase3a_fig3_paired_match_deltas.png", "Saved Paired 20-Match ΔPR-AUC & ΔBSS Distributions"),
            ("assets/phase3a_fig4_detection_history_comparison.png", "Saved Tracking-History Regime Comparison"),
        ]
        avail = [(Path(p), cap) for p, cap in p3a_figs if Path(p).exists()]
        if avail:
            c_left, c_right = st.columns(2, gap="large")
            for idx, (fp, cap) in enumerate(avail):
                (c_left if idx % 2 == 0 else c_right).image(str(fp), caption=cap)
        return

    st.subheader("A. Prospective Causal Benchmark (59,792 Landmarks, 1,007 Releases, 1.684% Base Rate)")
    bm_view = st.radio(
        "Benchmark Table View",
        ["Compact (1280px Fit)", "Detailed (All Metrics)"],
        horizontal=True,
        key="bm_table_view",
    )
    bm_rows = []
    for r in v2_data["cv_all_landmarks"]:
        row_dict: dict[str, Any] = {
            "Model": r["model_name"],
            "PR-AUC": f"{r['pr_auc']:.4f}",
            "95% CI": f"[{r['pr_auc_ci95_low']:.4f}, {r['pr_auc_ci95_high']:.4f}]",
            "ROC-AUC": f"{r['roc_auc']:.4f}",
            "BSS": f"{r['brier_skill_score']:+.4f}",
            "qECE": f"{r['quantile_ece']:.5f}",
            "Top-10% Prec": f"{r['precision_top10']:.2%}",
        }
        if bm_view == "Detailed (All Metrics)":
            row_dict.update(
                {
                    "Landmarks": f"{r['n_samples']:,}",
                    "Releases": f"{r['n_positives']:,}",
                    "Top-10% Recall": f"{r['recall_top10']:.1%}",
                }
            )
        bm_rows.append(row_dict)
    st.dataframe(pd.DataFrame(bm_rows), use_container_width=True, hide_index=True)

    col_cv_plot, col_cal_plot = st.columns(2, gap="large")
    with col_cv_plot:
        cv_df = pd.DataFrame(v2_data["cv_all_landmarks"])
        fig_cv = go.Figure(
            go.Bar(
                x=cv_df["model_name"],
                y=cv_df["pr_auc"],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=cv_df["pr_auc_ci95_high"] - cv_df["pr_auc"],
                    arrayminus=cv_df["pr_auc"] - cv_df["pr_auc_ci95_low"],
                    color="#CBD5E1",
                ),
                marker_color=["#475569", "#64748B", "#0284C7", "#38BDF8", "#10B981"],
                text=[f"{v:.4f}" for v in cv_df["pr_auc"]],
                textposition="outside",
            )
        )
        _apply_dark_chart(fig_cv, "PR-AUC with 95% Match-Cluster Bootstrap CI")
        fig_cv.update_layout(yaxis_title="PR-AUC", yaxis=dict(range=[0, 0.082]), xaxis_tickangle=-18, height=380)
        st.plotly_chart(fig_cv, use_container_width=True)

    with col_cal_plot:
        fig_cal = go.Figure()
        for target_name, line_col in (("M4: RELAY Logistic", "#38BDF8"), ("M5: RELAY HGBT", "#10B981")):
            matched = [r for r in v2_data["cv_all_landmarks"] if r["model_name"] == target_name]
            if matched and matched[0].get("quantile_calibration_bins"):
                cal_df = pd.DataFrame(matched[0]["quantile_calibration_bins"])
                fig_cal.add_trace(
                    go.Scatter(
                        x=cal_df["mean_pred"],
                        y=cal_df["empirical_rate"],
                        mode="lines+markers",
                        name=target_name,
                        line=dict(color=line_col, width=2.2),
                    )
                )
        fig_cal.add_trace(
            go.Scatter(
                x=[0, 0.08],
                y=[0, 0.08],
                mode="lines",
                line=dict(dash="dash", color="gray"),
                name="Perfect Calibration",
            )
        )
        _apply_dark_chart(fig_cal, "Out-of-Fold Quantile Reliability (10 Deciles)")
        fig_cal.update_layout(
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Observed 2s Completed-Pass Release Rate",
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
            height=380,
            margin=dict(l=54, r=20, t=54, b=76),
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    st.markdown(
        """
        <div class="relay-card">
          <div class="relay-card-label">Paired Match-Level Inference (20 Matches)</div>
          <div class="relay-card-title">M2 Baseline Improvement vs. Non-Significant M4-to-M5 Difference</div>
          <div class="relay-card-body">
            <b>M2 &rarr; M5:</b> <code>+0.0287 PR-AUC</code> [<code>+0.0230, +0.0358</code>], <b>19 / 20</b> match wins (Wilcoxon <code>p &lt; 0.0001</code>). &nbsp;|&nbsp;
            <b>M2 &rarr; M4:</b> <code>+0.0253 PR-AUC</code> [<code>+0.0197, +0.0338</code>], <b>19 / 20</b> wins (<code>p &lt; 0.0001</code>). &nbsp;|&nbsp;
            <b>M4 &rarr; M5:</b> <code>+0.0034 PR-AUC</code> [<code>-0.0017, +0.0080</code>], <b>10 / 20</b> wins (Wilcoxon <code>p = 0.277</code>) &mdash; <b>not statistically significant on PR-AUC</b>.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if auth_summary and isinstance(auth_summary, dict):
        ablation = auth_summary.get("feature_contribution_ablation", {}).get("ablation_experiments", {})
        ab_rows = []
        for model_fam, exps in ablation.items():
            if isinstance(exps, dict):
                for exp_key, exp_val in exps.items():
                    ab_rows.append(
                        {
                            "Family": model_fam.upper(),
                            "Exp": exp_key,
                            "Configuration": exp_val.get("model_name"),
                            "Features": exp_val.get("n_features"),
                            "PR-AUC": f"{exp_val.get('pr_auc'):.4f}",
                            "ROC-AUC": f"{exp_val.get('roc_auc'):.4f}",
                            "BSS": f"{exp_val.get('brier_skill_score'):+.4f}",
                            "qECE": f"{exp_val.get('quantile_ece'):.5f}",
                        }
                    )
        if ab_rows:
            st.subheader("B. Phase 3A Controlled Feature Attribution (Null Temporal Handover History)")
            st.dataframe(pd.DataFrame(ab_rows), use_container_width=True, hide_index=True)
            st.info(
                "**Key Negative Predictive Finding:** Removing temporal handover-history covariates (`coverage_drop_05s`, `prior_cover_duration_s`, `landmark_type`) from Full RELAY (`Exp F2 -> Exp E`) produces **no statistically distinguishable loss** (HGBT `0.0603 -> 0.0593`, `ΔPR-AUC = -0.0010 [-0.0035, +0.0009]`, `9/20` wins, Wilcoxon `p = 0.9563`; Logistic `0.0549 -> 0.0559`). Predictive lift comes from instantaneous pass-lane separation (`ball_to_att_dist_m`, `dx_ahead_of_ball_m`), bipartite TTI coverage (`best_delta_t_start_s`), and player speed."
            )

        strict_w9 = auth_summary.get("prospective_predictive_results", {}).get("models_strict_complete_history_w9", {})
        if strict_w9 and isinstance(strict_w9.get("models"), dict):
            st.subheader("C. Detection-Reliability Sensitivity (All vs t0-Detected vs Strict [t0-9..t0])")
            det_rows = []
            regimes = [
                ("All Landmarks (Incl. Extrapolated)", v2_data["cv_all_landmarks"]),
                ("Both Detected at t0 (`both_detected_start`)", v2_data.get("cv_detected_only", [])),
                ("Strict Complete `[t0-9..t0]` Focal History", list(strict_w9["models"].values())),
            ]
            for reg_label, mod_list in regimes:
                if not mod_list:
                    continue
                by_name = {m["model_name"]: m for m in mod_list}
                m2_r = by_name.get("M2: Standard Spatial/Kinematic")
                m4_r = by_name.get("M4: RELAY Logistic")
                m5_r = by_name.get("M5: RELAY HGBT")
                if m2_r and m4_r and m5_r:
                    det_rows.append(
                        {
                            "Tracking Regime": reg_label,
                            "Landmarks": f"{m5_r['n_samples']:,}",
                            "Releases (Base Rate)": f"{m5_r['n_positives']:,} ({m5_r['base_rate']:.3%})",
                            "M2 PR": f"{m2_r['pr_auc']:.4f}",
                            "M4 PR": f"{m4_r['pr_auc']:.4f}",
                            "M5 PR": f"{m5_r['pr_auc']:.4f}",
                            "M5 - M2": f"{m5_r['pr_auc'] - m2_r['pr_auc']:+.4f}",
                            "M5 ROC": f"{m5_r['roc_auc']:.4f}",
                            "M5 BSS": f"{m5_r['brier_skill_score']:+.4f}",
                        }
                    )
            if det_rows:
                st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)
                st.caption(
                    "Each tracking regime is evaluated via independent match-level 5-fold CV on that subset. Positive base rate rises from `1.684%` to `2.154%` when restricting to actively tracked camera regions; within every regime, M5 outperforms M2 (`+0.0287`, `+0.0270`, `+0.0251` PR-AUC) with consistent ROC-AUC (`0.780` → `0.756`) and positive BSS (`+0.022` → `+0.020`)."
                )

            with st.expander(f"Strict Unextrapolated [t0-9..t0] Full Model Breakdown ({strict_w9['n_samples']:,} Landmarks)"):
                w9_rows = [
                    {
                        "Model": mv["model_name"],
                        "Landmarks": f"{mv['n_samples']:,}",
                        "Releases": f"{mv['n_positives']:,}",
                        "PR-AUC": f"{mv['pr_auc']:.4f}",
                        "95% CI": f"[{mv['pr_auc_ci95_low']:.4f}, {mv['pr_auc_ci95_high']:.4f}]",
                        "ROC-AUC": f"{mv['roc_auc']:.4f}",
                        "BSS": f"{mv['brier_skill_score']:+.4f}",
                        "qECE": f"{mv['quantile_ece']:.5f}",
                    }
                    for mv in strict_w9["models"].values()
                ]
                st.dataframe(pd.DataFrame(w9_rows), use_container_width=True, hide_index=True)

    st.subheader("D. Exploratory Limitations & Deployment Constraints")
    st.markdown(
        """
        - **No Tactical Causality Claimed:** Predictive and retrospective results reflect observational associations (`is_transfer`, `DWE`, `ER`, and prospective pass-release risk); they do **not** establish tactical causality because defender intent, off-ball decoy runs, and passer field-of-view are unobserved.
        - **Not Validated for Live Real-Time Deployment:** `43.3%` of player-frames (`42.0%` at `t0`) rely on SkillCorner offline broadcast extrapolation; retrospective open-play eligibility filters against post-match `phases_of_play`; and top-decile precision is `6.31%` (`BSS +0.0220`).
        - **No Human-Verified Defensive Assignment Ground Truth:** SkillCorner provides zero man-marking or zonal responsibility annotations; `is_transfer`, `outgoing_defender`, and `incoming_defender` reflect geometric bipartite TTI coverage transitions only.
        - **Exploratory Body-Pose Limitation:** `ORP` was tested only on matches `1925299` & `1996435` (`n = 4,033` modeled landmarks, `96` releases) with `~62–69%` missing skeleton joints and produced null incremental value (`0.0971 vs 0.0970`).
        - **Pass Release Horizon & Non-Monotonic Micro-Gaps:** Outcome `ER` measures completed-pass **release** (`player_possession.frame_end`, median `1.3 s` ahead of receiver `frame_start`), and sub-2s `gapped_handover` ER is non-monotonic (`1.24%` → `0.51%` → `0.46%`) before rising at `>= 2.0 s` (`2.06%`–`5.54%`).
        """
    )


def main() -> None:
    pages = [
        st.Page(page_overview, title="1. Overview", url_path="overview", default=True),
        st.Page(page_match_explorer, title="2. Match Explorer", url_path="match-explorer"),
        st.Page(page_handover_lab, title="3. Handover Lab", url_path="handover-lab"),
        st.Page(page_tactical_timeline, title="4. Tactical Timeline", url_path="tactical-timeline"),
        st.Page(page_pose_lab, title="5. Pose Lab", url_path="pose-lab"),
        st.Page(page_team_analysis, title="6. Team Analysis", url_path="team-analysis"),
        st.Page(page_research_evidence, title="7. Research Evidence", url_path="research-evidence"),
    ]
    pg = st.navigation(pages, position="sidebar")
    match_labels, selected_mid = _setup_sidebar()
    st.session_state["_match_labels"] = match_labels
    st.session_state["_selected_mid"] = selected_mid
    pg.run()


if __name__ == "__main__":
    main()
