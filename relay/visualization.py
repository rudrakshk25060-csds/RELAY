"""Interactive Plotly pitch and analytical visualizations for RELAY."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
import polars as pl


def build_plotly_pitch_figure(
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    dark_mode: bool = True,
) -> go.Figure:
    """Create a clean horizontal SkillCorner pitch canvas in Plotly."""
    half_l = pitch_length / 2.0
    half_w = pitch_width / 2.0
    bg = "#0E1621" if dark_mode else "#F7F9FB"
    line_col = "rgba(255,255,255,0.45)" if dark_mode else "rgba(30,41,59,0.55)"

    fig = go.Figure()
    shapes = [
        # Outer pitch
        dict(type="rect", x0=-half_l, y0=-half_w, x1=half_l, y1=half_w, line=dict(color=line_col, width=2)),
        # Halfway line
        dict(type="line", x0=0, y0=-half_w, x1=0, y1=half_w, line=dict(color=line_col, width=1.5)),
        # Center circle (r=9.15m)
        dict(type="circle", x0=-9.15, y0=-9.15, x1=9.15, y1=9.15, line=dict(color=line_col, width=1.5)),
        # Left penalty box (16.5m x 40.32m)
        dict(type="rect", x0=-half_l, y0=-20.16, x1=-half_l + 16.5, y1=20.16, line=dict(color=line_col, width=1.5)),
        # Right penalty box
        dict(type="rect", x0=half_l - 16.5, y0=-20.16, x1=half_l, y1=20.16, line=dict(color=line_col, width=1.5)),
        # Left 6-yard box
        dict(type="rect", x0=-half_l, y0=-9.16, x1=-half_l + 5.5, y1=9.16, line=dict(color=line_col, width=1.2)),
        # Right 6-yard box
        dict(type="rect", x0=half_l - 5.5, y0=-9.16, x1=half_l, y1=9.16, line=dict(color=line_col, width=1.2)),
    ]
    fig.update_layout(
        shapes=shapes,
        plot_bgcolor=bg,
        paper_bgcolor="#0B111A" if dark_mode else bg,
        xaxis=dict(range=[-half_l - 3, half_l + 3], showgrid=False, zeroline=False, showticklabels=False, fixedrange=True),
        yaxis=dict(
            range=[-half_w - 3, half_w + 3],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            scaleanchor="x",
            scaleratio=1,
            fixedrange=True,
        ),
        margin=dict(l=16, r=16, t=64, b=56),
        font=dict(color="#E2E8F0" if dark_mode else "#0F172A", size=12),
    )
    return fig


def plot_coverage_frame(
    frame_players: pl.DataFrame,
    frame_row: dict[str, Any],
    frame_edges: pl.DataFrame | None = None,
    highlight_attacker_id: int | None = None,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> go.Figure:
    """Plot a normalized tracking frame (+x attacking) with bipartite coverage connections."""
    fig = build_plotly_pitch_figure(pitch_length=pitch_length, pitch_width=pitch_width)

    att = frame_players.filter(pl.col("team_role") == "attacking")
    dfn = frame_players.filter(pl.col("team_role") == "defending")

    pos_lookup = {
        int(r["player_id"]): (float(r["x_norm"]), float(r["y_norm"]))
        for r in frame_players.iter_rows(named=True)
        if r.get("x_norm") is not None and r.get("y_norm") is not None
    }

    # Draw coverage edges first so markers sit cleanly on top
    if frame_edges is not None and not frame_edges.is_empty():
        eff = frame_edges.filter(pl.col("is_effective") == True)
        for er in eff.iter_rows(named=True):
            did = int(er["defender_id"])
            aid = int(er["attacker_id"])
            if did not in pos_lookup or aid not in pos_lookup:
                continue
            if highlight_attacker_id is not None and aid != highlight_attacker_id:
                continue
            dx, dy = pos_lookup[did]
            ax, ay = pos_lookup[aid]
            sc = float(er["coverage_score"])
            dt_val = er.get("delta_t_s")
            dt_str = f"{float(dt_val):.2f}s" if dt_val is not None and np.isfinite(float(dt_val)) else "N/A"
            fig.add_trace(
                go.Scatter(
                    x=[dx, ax],
                    y=[dy, ay],
                    mode="lines",
                    line=dict(color=f"rgba(56, 189, 248, {0.35 + 0.6 * sc:.2f})", width=2.5),
                    hoverinfo="text",
                    text=f"Coverage {did} -> {aid}: score={sc:.2f}, dt={dt_str}",
                    showlegend=False,
                )
            )

    def _add_team(df: pl.DataFrame, name: str, color: str, border_col: str) -> None:
        if df.is_empty():
            return
        xs = df["x_norm"].to_list()
        ys = df["y_norm"].to_list()
        vxs = df["vx_norm"].fill_null(0.0).to_list() if "vx_norm" in df.columns else [0.0] * len(xs)
        vys = df["vy_norm"].fill_null(0.0).to_list() if "vy_norm" in df.columns else [0.0] * len(ys)
        nums = [str(r.get("number") or r["player_id"]) for r in df.iter_rows(named=True)]
        det = [bool(r.get("is_detected")) for r in df.iter_rows(named=True)]
        symbols = ["circle" if d else "circle-open" for d in det]
        hovers = []
        for r in df.iter_rows(named=True):
            sp_raw = r.get("speed")
            sp_val = float(sp_raw) if sp_raw is not None and np.isfinite(float(sp_raw)) else 0.0
            hovers.append(
                f"{r.get('short_name') or r['player_id']} ({r.get('role_acronym') or '?'})<br>"
                f"detected={r.get('is_detected')} | speed={sp_val:.1f} m/s"
            )
        # Velocity vectors
        vx_lines_x, vx_lines_y = [], []
        for x, y, vx, vy in zip(xs, ys, vxs, vys):
            if x is None or y is None:
                continue
            vx_lines_x.extend([x, x + 0.4 * vx, None])
            vx_lines_y.extend([y, y + 0.4 * vy, None])
        fig.add_trace(
            go.Scatter(
                x=vx_lines_x,
                y=vx_lines_y,
                mode="lines",
                line=dict(color=color, width=1.6),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=name,
                text=nums,
                textposition="middle center",
                textfont=dict(size=10, color="#FFFFFF", family="sans-serif"),
                marker=dict(size=18, color=color, symbol=symbols, line=dict(color=border_col, width=1.8)),
                hovertext=hovers,
                hoverinfo="text",
            )
        )

    _add_team(att, "Attacking (+x)", "#10B981", "#ECFDF5")
    _add_team(dfn, "Defending", "#EF4444", "#FEF2F2")

    if highlight_attacker_id is not None and highlight_attacker_id in pos_lookup:
        hx, hy = pos_lookup[highlight_attacker_id]
        fig.add_trace(
            go.Scatter(
                x=[hx],
                y=[hy],
                mode="markers",
                name="Highlighted Attacker",
                marker=dict(size=29, color="rgba(250,204,21,0.16)", line=dict(color="#FACC15", width=2.5)),
                hoverinfo="skip",
            )
        )

    bx, by = frame_row.get("ball_x_norm"), frame_row.get("ball_y_norm")
    if bx is not None and by is not None:
        fig.add_trace(
            go.Scatter(
                x=[bx],
                y=[by],
                mode="markers",
                name="Ball",
                marker=dict(size=13, color="#FACC15", symbol="circle", line=dict(color="#0F172A", width=2.0)),
            )
        )

    phase = (frame_row.get("team_out_of_possession_phase_type") or "unknown").replace("_", " ").title()
    ts = frame_row.get("timestamp") or ""
    fig.update_layout(
        title=dict(
            text=f"Frame {frame_row.get('frame')}  |  {ts}  |  Phase: {phase}",
            x=0.01,
            y=0.96,
            xanchor="left",
            yanchor="top",
            font=dict(size=14, color="#F1F5F9"),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(11, 17, 26, 0.85)",
            bordercolor="#1E293B",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def plot_tactical_timeline(
    attacker_states: pl.DataFrame,
    attacker_id: int,
    frame_start: int,
    frame_end: int,
    handover_row: dict[str, Any] | None = None,
) -> go.Figure:
    """Plot the temporal coverage & Handover Clock trace around an attacker handover window."""
    sub = attacker_states.filter(
        (pl.col("attacker_id") == attacker_id)
        & (pl.col("frame") >= frame_start - 20)
        & (pl.col("frame") <= frame_end + 20)
    ).sort("frame")

    fig = go.Figure()
    if sub.is_empty():
        return fig

    frames = sub["frame"].to_list()
    scores = sub["max_coverage_score"].to_list()
    n_cov = sub["n_covering_defenders"].to_list()
    dist = sub["nearest_defender_dist_m"].to_list()

    fig.add_trace(
        go.Scatter(
            x=frames,
            y=scores,
            mode="lines+markers",
            name="Max Coverage Score",
            line=dict(color="#38BDF8", width=2.5),
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=frames,
            y=[min(1.0, c / 2.0) for c in n_cov],
            mode="lines",
            name="Covering Defenders (0.5 = 1, 1.0 = 2+)",
            line=dict(color="#10B981", width=2.0, dash="dot"),
            text=[f"n={c}, nearest={d:.1f}m" for c, d in zip(n_cov, dist)],
            hoverinfo="x+text",
        )
    )
    fig.add_hline(
        y=0.50,
        line_dash="dash",
        line_color="rgba(226, 232, 240, 0.55)",
        line_width=1.5,
        annotation_text="Effective Coverage Threshold (0.50)",
        annotation_position="bottom right",
        annotation_font=dict(size=11, color="#CBD5E1"),
        annotation_bgcolor="rgba(11, 17, 26, 0.80)",
    )

    if handover_row is not None:
        raw_type = str(handover_row.get("handover_type") or "exposure")
        label_type = raw_type.replace("_", " ").title()
        obs_dur = float(handover_row.get("gap_duration") or 0.0)
        cap_raw = handover_row.get("gap_duration_capped_s")
        cap_dur = float(cap_raw) if cap_raw is not None else min(obs_dur, 5.0)
        cens_raw = str(handover_row.get("censoring_status") or "")
        cens_short = {
            "observed_complete": "Observed <=5.0s",
            "observed_long_complete": "Long >5.0s",
            "right_censored_segment_end": "Right-Censored",
        }.get(cens_raw, cens_raw)
        dur_text = (
            f"obs {obs_dur:.1f}s · cap {cap_dur:.1f}s"
            if obs_dur > cap_dur + 1e-6
            else f"obs {obs_dur:.1f}s (= cap)"
        )
        cens_suffix = f" · {cens_short}" if cens_short else ""
        fig.add_vrect(
            x0=handover_row["frame_start"],
            x1=handover_row["frame_end"],
            fillcolor="rgba(239, 68, 68, 0.22)",
            line_color="rgba(248, 113, 113, 0.75)",
            line_width=1.5,
            annotation_text=f"{label_type} ({dur_text}{cens_suffix})",
            annotation_position="top left",
            annotation_font=dict(size=11, color="#FCA5A5"),
            annotation_bgcolor="rgba(11, 17, 26, 0.85)",
        )

    fig.update_layout(
        title=dict(
            text=f"Retrospective Handover Clock Timeline — Attacker {attacker_id}",
            x=0.01,
            y=0.96,
            xanchor="left",
            yanchor="top",
            font=dict(size=15, color="#F1F5F9"),
        ),
        xaxis_title="Tracking Frame (10 FPS)",
        yaxis_title="Coverage Score / Scaled Defenders",
        yaxis=dict(range=[-0.06, 1.18], gridcolor="rgba(148, 163, 184, 0.14)"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
        plot_bgcolor="#0E1621",
        paper_bgcolor="#0B111A",
        template="plotly_dark",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(11, 17, 26, 0.85)",
            bordercolor="#1E293B",
            borderwidth=1,
            font=dict(size=11),
        ),
        margin=dict(l=56, r=24, t=72, b=76),
    )
    return fig
