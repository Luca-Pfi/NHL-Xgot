"""Streamlit front end: move the shot around the offensive zone and read off xGOT-lite.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from xgot.model import NET_X, XGotModel, geometry

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "xgot_model.json"
REPORTS = ROOT / "reports"

# Rink geometry (ft). Attacked net at x = +89, centre ice at x = 0.
BLUE_LINE = 25.0
END_BOARDS = 100.0
HALF_WIDTH = 42.5
CORNER_R = 28.0
POST_Y = 3.0  # net mouth is 6 ft wide
NET_DEPTH = 40 / 12

# Sequential blue ramp (light = near zero).
HEAT = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK = "#8a8f98"  # rink markings: neutral and recessive
POS, NEG = "#257de0", "#dc3c3d"

SHOT_TYPES = {
    "Wrist": "wrist", "Snap": "snap", "Slap": "slap", "Backhand": "backhand",
    "Tip-in": "tip-in", "Deflection": "deflected", "Wrap-around": "wrap-around",
}
CONTEXTS = {
    "Nothing special (cycle / set play)": ("none", 30, 10),
    "Rebound: teammate's shot on goal just before": ("rebound", 3, 2),
    "Rush: puck was outside the zone just before": ("rush", 4, 3),
    "Off a turnover (takeaway / giveaway)": ("turnover", 4, 2),
    "Off a faceoff": ("faceoff", 3, 2),
}
STRENGTHS = {"5 on 5": "5v5", "Power play": "pp", "Shorthanded": "sh", "4 on 4 / 3 on 3": "ev_other"}
SCORES = {"Tied": "tied", "Leading": "leading", "Trailing": "trailing"}


@st.cache_resource
def load_model() -> XGotModel:
    return XGotModel.load(MODEL_PATH)


@st.cache_data
def load_csv(name: str) -> pd.DataFrame | None:
    path = REPORTS / name
    return pd.read_csv(path) if path.exists() else None


def inside_rink(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True where (x, y) is on the ice of the attacking half (rounded corners)."""
    ay = np.abs(y)
    in_box = (x <= END_BOARDS) & (ay <= HALF_WIDTH)
    cx, cy = END_BOARDS - CORNER_R, HALF_WIDTH - CORNER_R
    in_corner_zone = (x > cx) & (ay > cy)
    in_corner = (x - cx) ** 2 + (ay - cy) ** 2 <= CORNER_R**2
    return in_box & (~in_corner_zone | in_corner)


def open_net_degrees(x: float, y: float) -> float:
    """How much of the 6 ft mouth the shooter can see, in degrees (0 from behind)."""
    if x >= NET_X:
        return 0.0
    a1 = math.atan2(POST_Y - y, NET_X - x)
    a2 = math.atan2(-POST_Y - y, NET_X - x)
    return math.degrees(abs(a1 - a2))


def shot_frame(x, y, shot_type, context, secs, rac, strength, score_state) -> dict:
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    dist, angle = geometry(x, y)
    n = len(x)
    return {
        "dist": dist, "angle": angle,
        "shot_type": np.repeat(shot_type, n), "context": np.repeat(context, n),
        "secs_since_prev": np.repeat(float(secs), n), "rebound_angle_change": np.repeat(float(rac), n),
        "strength": np.repeat(strength, n), "score_state": np.repeat(score_state, n),
    }


def rink_figure(model: XGotModel, sx: float, sy: float, settings: dict, zmax: float) -> go.Figure:
    # Heat map of xGOT-lite over the zone for the current (non-location) settings.
    ys = np.arange(-HALF_WIDTH, HALF_WIDTH + 0.01, 0.5)
    xs = np.arange(BLUE_LINE, END_BOARDS + 0.01, 0.5)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    z = model.xgot(shot_frame(gx.ravel(), gy.ravel(), **settings)).reshape(gx.shape)
    in_net = (gx >= NET_X) & (gx <= NET_X + NET_DEPTH) & (np.abs(gy) <= POST_Y)
    z = np.where(inside_rink(gx, gy) & ~in_net, z, np.nan)
    depth = NET_X - xs

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        x=ys, y=xs, z=z, zmin=0, zmax=zmax, zsmooth=False,
        colorscale=[[i / (len(HEAT) - 1), c] for i, c in enumerate(HEAT)],
        colorbar=dict(title=dict(text="xGOT", side="right"), tickformat=".0%", thickness=12, len=0.75),
        customdata=np.repeat(depth[:, None], len(ys), axis=1),
        hovertemplate="xGOT %{z:.1%}<br>%{customdata:.0f} ft out, %{x:.0f} ft across<extra></extra>",
    ))

    # Boards (attacking half with rounded corners) and lines.
    cy = HALF_WIDTH - CORNER_R
    cx = END_BOARDS - CORNER_R
    t = np.linspace(0, math.pi / 2, 30)
    left_arc_y = -(cy + CORNER_R * np.cos(t))
    left_arc_x = cx + CORNER_R * np.sin(t)
    bx = np.concatenate([[BLUE_LINE], left_arc_x, left_arc_x[::-1], [BLUE_LINE, BLUE_LINE]])
    by = np.concatenate([[-HALF_WIDTH], left_arc_y, -left_arc_y[::-1], [HALF_WIDTH, -HALF_WIDTH]])
    fig.add_trace(go.Scatter(x=by, y=bx, mode="lines", line=dict(color=INK, width=2), hoverinfo="skip"))
    goal_line_half = cy + math.sqrt(CORNER_R**2 - (NET_X - cx) ** 2)
    fig.add_trace(go.Scatter(x=[-goal_line_half, goal_line_half], y=[NET_X, NET_X], mode="lines",
                             line=dict(color=INK, width=1.5), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[-HALF_WIDTH, HALF_WIDTH], y=[BLUE_LINE, BLUE_LINE], mode="lines",
                             line=dict(color=INK, width=5), hoverinfo="skip"))
    for fy in (-22.0, 22.0):  # faceoff circles + dots
        a = np.linspace(0, 2 * math.pi, 80)
        fig.add_trace(go.Scatter(x=fy + 15 * np.cos(a), y=69 + 15 * np.sin(a), mode="lines",
                                 line=dict(color=INK, width=1.2), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[fy], y=[69], mode="markers", marker=dict(color=INK, size=7), hoverinfo="skip"))

    # Crease: arc of radius 6 cut by lines 4 ft either side of centre.
    a = np.linspace(-math.asin(4 / 6), math.asin(4 / 6), 40)
    crease_y = np.concatenate([[-4], 6 * np.sin(a), [4]])
    crease_x = np.concatenate([[NET_X], NET_X - 6 * np.cos(a), [NET_X]])
    fig.add_trace(go.Scatter(x=crease_y, y=crease_x, mode="lines", fill="toself",
                             fillcolor="rgba(138,143,152,0.18)", line=dict(color=INK, width=1.2), hoverinfo="skip"))
    # Net.
    fig.add_trace(go.Scatter(
        x=[-POST_Y, -POST_Y, POST_Y, POST_Y], y=[NET_X, NET_X + NET_DEPTH, NET_X + NET_DEPTH, NET_X],
        mode="lines", line=dict(color="#4a4f57", width=3), hoverinfo="skip",
    ))

    # Shooting window from the puck to the two posts.
    if sx < NET_X:
        fig.add_trace(go.Scatter(x=[sy, -POST_Y, POST_Y, sy], y=[sx, NET_X, NET_X, sx], mode="lines",
                                 fill="toself", fillcolor="rgba(25,25,25,0.10)",
                                 line=dict(color="rgba(25,25,25,0.45)", width=1, dash="dot"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=[sy], y=[sx], mode="markers",
        marker=dict(size=16, color="#191919", line=dict(color="#ffffff", width=2)),
        hovertemplate="Shot<extra></extra>",
    ))

    fig.update_layout(
        showlegend=False, height=640, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[-HALF_WIDTH - 1, HALF_WIDTH + 1], visible=False, fixedrange=True),
        yaxis=dict(range=[BLUE_LINE - 1.5, END_BOARDS + 1], visible=False, scaleanchor="x",
                   scaleratio=1, fixedrange=True),
    )
    return fig


def simulator_tab(model: XGotModel) -> None:
    left, right = st.columns([1, 1.7], gap="large")
    with left:
        st.subheader("Shot")
        depth = st.slider("Feet out from the goal line", -10, 64, 20,
                          help="Negative = behind the net. The blue line is 64 ft out.")
        lateral = st.slider("Feet left (−) / right (+) of the net", -40, 40, 8)
        shot_label = st.selectbox("Shot type", list(SHOT_TYPES), index=0)
        ctx_label = st.selectbox("What happened just before", list(CONTEXTS))
        context, secs_max, secs_default = CONTEXTS[ctx_label]
        secs = st.slider("Seconds since the previous event", 0, secs_max, secs_default,
                         key=f"secs_{context}",
                         help="Play-by-play clocks tick in whole seconds. Rebounds/faceoffs only "
                              "count within 3 s, rushes/turnovers within 4 s.")
        rac = 0
        if context == "rebound":
            rac = st.slider("Rebound angle change (°)", 0, 90, 20,
                            help="How far the puck moved across the net between the first shot and this one.")
        strength = STRENGTHS[st.radio("Strength", list(STRENGTHS), horizontal=True)]
        score_state = SCORES[st.radio("Shooting team is", list(SCORES), horizontal=True)]

    sx, sy = NET_X - depth, float(lateral)
    settings = dict(shot_type=SHOT_TYPES[shot_label], context=context, secs=secs, rac=rac,
                    strength=strength, score_state=score_state)
    pred = {k: float(v[0]) for k, v in model.predict(shot_frame(sx, sy, **settings)).items()}
    dist, angle = (float(v[0]) for v in geometry(np.array([sx]), np.array([sy])))

    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("xGOT-lite", f"{pred['xgot']:.1%}", help="P(goal | shot reaches the net)")
        m2.metric("P(on net)", f"{pred['p_on_net']:.1%}", help="P(shot reaches the net | attempt)")
        m3.metric("xG (pre-shot)", f"{pred['xg']:.1%}", help="P(on net) × xGOT-lite")
        st.caption(
            f"Distance {dist:.0f} ft · angle {angle:.0f}° · open net {open_net_degrees(sx, sy):.1f}° of view. "
            "Heat map = xGOT-lite anywhere in the zone with the same shot settings (colour tops out at 30%)."
        )
        if not inside_rink(np.array([sx]), np.array([sy]))[0]:
            st.warning("That spot is outside the rink's rounded corner. Move the puck back onto the ice.")
        st.plotly_chart(rink_figure(model, sx, sy, settings, zmax=0.30), width="stretch",
                        config={"displayModeBar": False})


def goalies_tab() -> None:
    g = load_csv("goalies_2025_26.csv")
    if g is None:
        st.info("Run `python -m xgot.leaderboards` to build this table.")
        return
    st.subheader("Goals saved above expected, 2025-26")
    st.caption("GSAx = Σ xGOT-lite on shots on net faced − goals allowed. Goalies with ≥ 500 shots on net. "
               "League total re-anchored to zero for the season. Empty-net and shootout shots excluded.")
    show = pd.concat([g.head(10), g.tail(10)]).sort_values("gsax")
    fig = go.Figure(go.Bar(
        x=show["gsax"], y=show["goalie"], orientation="h",
        marker=dict(color=np.where(show["gsax"] >= 0, POS, NEG), cornerradius=4),
        customdata=show[["shots_on_net", "goals_allowed", "xgot"]],
        hovertemplate="%{y}<br>GSAx %{x:+.1f}<br>%{customdata[0]} shots on net · "
                      "%{customdata[1]} GA · %{customdata[2]:.1f} xGOT<extra></extra>",
    ))
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="GSAx (goals)",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", bargap=0.25)
    fig.update_xaxes(zeroline=True, zerolinecolor=INK, gridcolor="rgba(138,143,152,0.2)")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.dataframe(
        g.drop(columns=["goalie_id"]), hide_index=True, width="stretch",
        column_config={
            "goalie": "Goalie", "shots_on_net": "Shots on net", "goals_allowed": "GA",
            "xgot": st.column_config.NumberColumn("xGOT", format="%.1f"),
            "gsax": st.column_config.NumberColumn("GSAx", format="%+.1f"),
            "gsax_per_100": st.column_config.NumberColumn("GSAx / 100 shots", format="%+.2f"),
            "sv_pct": st.column_config.NumberColumn("Sv%", format="%.3f"),
            "expected_sv_pct": st.column_config.NumberColumn("Expected Sv%", format="%.3f"),
        },
    )


def shooters_tab() -> None:
    s = load_csv("shooters_2025_26.csv")
    if s is None:
        st.info("Run `python -m xgot.leaderboards` to build this table.")
        return
    st.subheader("Shooters: accuracy vs finishing, 2025-26")
    st.caption("Goals − xG = accuracy added + finishing added. Accuracy = hitting the net more than expected "
               "(valued at each shot's xGOT). Finishing = beating the goalie more than expected once on net. "
               "Players with ≥ 100 unblocked attempts.")
    q = st.text_input("Filter by name", "")
    if q:
        s = s[s["shooter"].str.contains(q, case=False, na=False)]
    st.dataframe(
        s.drop(columns=["shooter_id"]), hide_index=True, width="stretch", height=560,
        column_config={
            "shooter": "Shooter", "attempts": "Unblocked attempts", "on_net": "On net",
            "expected_on_net": st.column_config.NumberColumn("Expected on net", format="%.1f"),
            "goals": "Goals", "xg": st.column_config.NumberColumn("xG", format="%.1f"),
            "accuracy_added": st.column_config.NumberColumn("Accuracy added", format="%+.1f"),
            "finishing_added": st.column_config.NumberColumn("Finishing added", format="%+.1f"),
            "goals_minus_xg": st.column_config.NumberColumn("Goals − xG", format="%+.1f"),
        },
    )


def method_tab(model: XGotModel) -> None:
    meta = model.params.get("meta", {})
    oos = meta.get("out_of_sample", {})
    st.subheader("What this is")
    st.markdown(
        "Football xGOT uses where the ball ended up in the goal mouth. The public NHL API doesn't record "
        "where a shot hit the net, so this is **xGOT-lite**: the probability of a goal *given that the "
        "shot reached the net*, from what happened before the shot. Two logistic regressions:"
    )
    st.latex(r"P(\text{on net}) = \sigma(\alpha_0 + f_1(\text{shot}))")
    st.latex(r"\text{xGOT}_{\text{lite}} = P(\text{goal}\mid\text{on net}) = \sigma(\beta_0 + f_2(\text{shot}))")
    st.latex(r"\text{xG} = P(\text{on net}) \times \text{xGOT}_{\text{lite}}")
    st.markdown(
        "Each *f* is a sum of restricted cubic splines on distance, angle and seconds since the previous "
        "event, plus shot type, play context, strength and score state. Full formula in the README."
    )
    if oos:
        st.subheader(f"Out-of-sample check (trained on earlier seasons, tested on {oos['test_season']}-"
                     f"{(oos['test_season'] + 1) % 100:02d})")
        rows = {
            "Stage 1: P(on net)": oos["two_stage_logit"]["stage1_on_net"],
            "Stage 2: xGOT-lite": oos["two_stage_logit"]["stage2_xgot_lite"],
            "xG (all attempts)": oos["two_stage_logit"]["xg_all_attempts"],
            "xGOT-lite, distance + angle only": oos["baseline_dist_angle"]["stage2_xgot_lite"],
            "xGOT-lite, gradient boosting": oos["gradient_boosting"]["stage2_xgot_lite"],
        }
        st.dataframe(pd.DataFrame(rows).T[["n", "base_rate", "mean_pred", "auc", "log_loss", "brier"]],
                     width="stretch")
    if meta:
        st.caption(f"Final model fit on {', '.join(meta['seasons'])}: {meta['n_attempts']:,} unblocked "
                   f"attempts, {meta['n_on_net']:,} on net, {meta['n_goals']:,} goals.")


def main() -> None:
    st.set_page_config(page_title="Hockey xGOT-lite", page_icon="🏒", layout="wide")
    st.title("Hockey xGOT-lite")
    st.caption("Expected goals on target, rebuilt for hockey from the public NHL play-by-play. "
               "Move the puck with the sliders.")
    model = load_model()
    t1, t2, t3, t4 = st.tabs(["Shot simulator", "Goalies (GSAx)", "Shooters", "How it works"])
    with t1:
        simulator_tab(model)
    with t2:
        goalies_tab()
    with t3:
        shooters_tab()
    with t4:
        method_tab(model)


main()
