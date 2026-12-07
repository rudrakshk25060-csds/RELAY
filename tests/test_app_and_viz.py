"""Integration tests for visualization utilities and RELAY Studio Streamlit app."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from streamlit.testing.v1 import AppTest

from relay.visualization import plot_coverage_frame, plot_tactical_timeline


def test_plotly_pitch_and_timeline_figures() -> None:
    p_df = pl.DataFrame(
        {
            "player_id": [101, 201],
            "team_role": ["attacking", "defending"],
            "x_norm": [20.0, 22.0],
            "y_norm": [0.0, 1.0],
            "vx_norm": [3.0, -1.0],
            "vy_norm": [0.5, 0.0],
            "speed": [3.04, 1.0],
            "is_detected": [True, True],
            "number": [9, 4],
            "short_name": ["Att", "Def"],
            "role_acronym": ["CF", "CB"],
        }
    )
    frame_row = {
        "frame": 100,
        "timestamp": "00:00:09.00",
        "ball_x_norm": 5.0,
        "ball_y_norm": 0.0,
        "team_out_of_possession_phase_type": "medium_block",
    }
    edges_df = pl.DataFrame(
        {
            "defender_id": [201],
            "attacker_id": [101],
            "coverage_score": [0.82],
            "is_effective": [True],
            "delta_t_s": [0.25],
        }
    )
    fig = plot_coverage_frame(p_df, frame_row, edges_df, highlight_attacker_id=101)
    assert len(fig.data) >= 4

    att_states = pl.DataFrame(
        {
            "frame": [95, 96, 97, 98, 99, 100],
            "attacker_id": [101] * 6,
            "max_coverage_score": [0.8, 0.7, 0.3, 0.25, 0.6, 0.75],
            "n_covering_defenders": [1, 1, 0, 0, 1, 1],
            "nearest_defender_dist_m": [2.0, 2.5, 5.0, 5.5, 3.0, 2.2],
        }
    )
    ho = {
        "frame_start": 97,
        "frame_end": 98,
        "handover_type": "gapped_handover",
        "gap_duration": 0.2,
    }
    tl = plot_tactical_timeline(att_states, 101, 97, 98, handover_row=ho)
    assert len(tl.data) == 2


def test_streamlit_app_all_pages_boot_cleanly(monkeypatch) -> None:
    import app as relay_app
    import relay.tracking as relay_tracking

    sample_matches = [
        {"id": 1925299, "home_team": {"short_name": "Brisbane FC"}, "away_team": {"short_name": "Perth Glory"}},
        {"id": 1996435, "home_team": {"short_name": "Melbourne City"}, "away_team": {"short_name": "Sydney FC"}},
    ]
    relay_app.load_matches_catalog.clear()
    monkeypatch.setattr(relay_tracking, "fetch_matches_index", lambda *args, **kwargs: sample_matches)
    monkeypatch.setattr(relay_app, "load_matches_catalog", lambda: sample_matches)

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at_main = AppTest.from_file(str(app_path), default_timeout=45).run()
    assert not at_main.exception
    assert len(at_main.title) >= 1
    assert at_main.title[0].value.startswith("RELAY")

    # Verify all 7 st.navigation page functions + sidebar match selector + interactive widgets
    pages_to_check = [
        ("1. Overview", "page_overview"),
        ("5. Pose Lab", "page_pose_lab"),
        ("6. Team Analysis", "page_team_analysis"),
        ("7. Research Evidence", "page_research_evidence"),
    ]
    if (Path(__file__).resolve().parents[1] / "data_cache" / "matches" / "1925299" / "1925299_frames.parquet").exists():
        pages_to_check.extend(
            [
                ("2. Match Explorer", "page_match_explorer"),
                ("3. Handover Lab", "page_handover_lab"),
                ("4. Tactical Timeline", "page_tactical_timeline"),
            ]
        )

    for page_label, fn_name in pages_to_check:
        script = f"""
import app
app.load_matches_catalog = lambda: [
    {{"id": 1925299, "home_team": {{"short_name": "Brisbane FC"}}, "away_team": {{"short_name": "Perth Glory"}}}},
    {{"id": 1996435, "home_team": {{"short_name": "Melbourne City"}}, "away_team": {{"short_name": "Sydney FC"}}}},
]
ml, mid = app._setup_sidebar()
import streamlit as st
st.session_state["_match_labels"] = ml
st.session_state["_selected_mid"] = mid
app.{fn_name}()
"""
        at = AppTest.from_string(script, default_timeout=45).run()
        assert not at.exception, f"Exception on {page_label}: {at.exception}"
        assert len(at.title) >= 1, f"Missing title on {page_label}"

        if page_label == "3. Handover Lab":
            if len(at.multiselect) > 0:
                at.multiselect[0].select("instant_handover").run()
                assert not at.exception
            if len(at.checkbox) > 0:
                at.checkbox[0].uncheck().run()
                assert not at.exception
            if len(at.radio) > 0:
                at.radio[0].set_value("Detailed (All Fields)").run()
                assert not at.exception
        elif page_label == "4. Tactical Timeline" and len(at.selectbox) >= 2:
            if len(at.selectbox[1].options) > 1:
                at.selectbox[1].select_index(1).run()
                assert not at.exception
        elif page_label == "2. Match Explorer" and len(at.selectbox) >= 2:
            if len(at.selectbox[1].options) > 1:
                at.selectbox[1].select_index(1).run()
                assert not at.exception
        elif page_label in ("6. Team Analysis", "7. Research Evidence") and len(at.radio) > 0:
            opts = at.radio[0].options
            if len(opts) > 1:
                at.radio[0].set_value(opts[1]).run()
                assert not at.exception


def test_clean_checkout_app_and_pages_make_no_network_calls(monkeypatch, tmp_path: Path) -> None:
    """Prove clean-checkout execution without data_cache makes zero external HTTP requests."""
    import urllib.request
    import requests
    import app as relay_app
    import relay.tracking as relay_tracking

    def _forbid_network(*args, **kwargs):
        raise AssertionError(f"Unexpected external HTTP request during clean-checkout test: {args}")

    monkeypatch.setattr(requests, "get", _forbid_network)
    monkeypatch.setattr(requests.Session, "get", _forbid_network)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    sample_matches = [
        {"id": 1925299, "home_team": {"short_name": "Brisbane FC"}, "away_team": {"short_name": "Perth Glory"}},
    ]
    monkeypatch.setattr(relay_tracking, "fetch_matches_index", lambda *args, **kwargs: sample_matches)

    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo_root))
    monkeypatch.chdir(tmp_path)
    assert not (tmp_path / "data_cache").exists()

    relay_app.load_matches_catalog.clear()
    at_main = AppTest.from_file(str(repo_root / "app.py"), default_timeout=45).run()
    assert not at_main.exception
    assert len(at_main.title) >= 1 and at_main.title[0].value.startswith("RELAY")

    for fn_name in ("page_overview", "page_pose_lab", "page_team_analysis", "page_research_evidence"):
        script = f"""
import relay.tracking as rt
rt.fetch_matches_index = lambda *a, **k: [
    {{"id": 1925299, "home_team": {{"short_name": "Brisbane FC"}}, "away_team": {{"short_name": "Perth Glory"}}}},
]
import app
app.load_matches_catalog.clear()
ml, mid = app._setup_sidebar()
import streamlit as st
st.session_state["_match_labels"] = ml
st.session_state["_selected_mid"] = mid
app.{fn_name}()
"""
        at = AppTest.from_string(script, default_timeout=45).run()
        assert not at.exception, f"Clean-checkout failure on {fn_name}: {at.exception}"
        assert len(at.title) >= 1
