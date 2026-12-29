"""
Streamlit dashboard for the MARL-IoTP live demo.
Compact interactive design for conference presentation.

Uses the Gymnasium-style MarlIoTPEdgeEnv (env.py) for step-by-step simulation.

Run with:
    PYTHONPATH=. streamlit run demo/marl_iotp_live/app.py

Live illustrative Gymnasium-style simulator based on paper parameters
— not real-time neural-network execution and not live MAPPO training.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from demo.marl_iotp_live.env import (
    DISCLAIMER, MODEL_NAMES, MODELS, OFFLOAD_TARGETS, SCENARIOS,
)
from demo.marl_iotp_live.policies import POLICY_ORDER, make_policy
from demo.marl_iotp_live.sim import (
    create_env_from_scenario, run_policy_comparison,
)

# ── page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MARL-IoTP Live Demo",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
.block-container {
    padding-top: 0.5rem !important; padding-bottom: 0.3rem !important;
    padding-left: 1.1rem !important; padding-right: 1.1rem !important;
}
[data-testid="stSidebar"] { min-width: 218px !important; max-width: 218px !important; }
[data-testid="stSidebar"] .block-container { padding-top: 0.8rem !important; }
[data-testid="stMetric"] {
    background: #1a1e2e; border-radius: 6px;
    padding: 0.35rem 0.45rem !important; margin-bottom: 0.15rem !important;
}
[data-testid="stMetricValue"] { font-size: 1.0rem !important; }
[data-testid="stMetricLabel"] { font-size: 0.62rem !important; }
[data-testid="stMetricDelta"] { font-size: 0.58rem !important; }
.stTabs [data-baseweb="tab-list"] { gap: 2px; }
.stTabs [data-baseweb="tab"] { padding: 3px 10px !important; font-size: 0.76rem !important; }
h1 { font-size: 1.15rem !important; margin: 0 0 0.05rem 0 !important; }
h2 { font-size: 0.92rem !important; margin: 0.1rem 0 !important; }
h3 { font-size: 0.82rem !important; margin: 0.1rem 0 !important; }
div[data-testid="stVerticalBlock"] > div { margin-bottom: 0.1rem !important; }
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
header[data-testid="stHeader"] { display: none; }
.disc  { font-size: 0.70rem; color: #777; font-style: italic; }
.notice { font-size: 0.78rem; background: #0d1f2d;
          border-left: 3px solid #4a9eff; padding: 0.4rem 0.6rem;
          border-radius: 4px; line-height: 1.4; }
.evt { font-family: monospace; font-size: 0.70rem; color: #9ab; margin: 1px 0; }
</style>
""", unsafe_allow_html=True)

# ── constants ─────────────────────────────────────────────────────────────────

MODEL_COLORS: Dict[str, str] = {
    "MobileNet-Tiny":  "#636EFA",
    "MobileNet-Small": "#FFA15A",
    "MobileNet-Large": "#00CC96",
    "ResNet-Edge":     "#AB63FA",
}
MODEL_SHORT: Dict[str, str] = {
    "MobileNet-Tiny":  "Tiny",
    "MobileNet-Small": "Small",
    "MobileNet-Large": "Large",
    "ResNet-Edge":     "ResNet",
}
OFFLOAD_COLORS: Dict[str, str] = {
    "local": "#888888",
    "edge":  "#00CC96",
    "cloud": "#EF553B",
}
PALETTE: Dict[str, str] = {
    "Random":                      "#EF553B",
    "Greedy":                      "#FF7F0E",
    "NoCommunication":             "#636EFA",
    "MARL-IoTP-style Coordinated": "#00CC96",
}

DEFAULT_SCENARIO = "poor_channel"
DEFAULT_POLICY   = "MARL-IoTP-style Coordinated"
SPEED_STEPS: Dict[str, int]   = {"Slow (2)": 2,  "Normal (5)": 5,  "Fast (15)": 15}
SPEED_DELAY: Dict[str, float] = {"Slow (2)": 0.25, "Normal (5)": 0.12, "Fast (15)": 0.04}

WHAT_TO_NOTICE: Dict[str, str] = {
    "normal_load": (
        "Under normal load all policies meet deadlines. Notice how **Greedy** saturates the "
        "edge with heavy models — while the coordinated policy balances accuracy and energy."
    ),
    "congestion": (
        "High server load forces model down-selection. **Greedy** overloads the edge, spiking "
        "latency. The coordinated policy detects congestion early and shifts to lighter models."
    ),
    "poor_channel": (
        "Poor wireless channel makes offloading costly. Watch the coordinated policy "
        "**shift to local execution and lighter models** for low-SNR devices. "
        "This is the paper's core claim: perception model choice must be part of edge orchestration."
    ),
    "scalability_50_devices": (
        "50 devices stress the edge. Focus on **Jain's Fairness Index** — "
        "the coordinated policy uses attention weights to distribute load, preventing device "
        "starvation that appears in no-communication baselines."
    ),
}


# ── system diagram ────────────────────────────────────────────────────────────

def make_system_diagram(info: Dict[str, Any]) -> go.Figure:
    """Build Plotly dynamic system diagram from env info dict."""
    device_table: List[Dict] = info.get("device_table", [])
    server_table: List[Dict] = info.get("server_table", [])
    n_devices   = info.get("n_devices", len(device_table))
    n_servers   = info.get("n_edge_servers", len(server_table))

    MAX_DISP = 12
    n_disp   = min(n_devices, MAX_DISP)
    # last-step results for connection lines
    step_results: List[Dict] = info.get("step_results", [])
    by_dev: Dict[int, Dict] = {r["device_id"]: r for r in step_results}

    X_DEV, X_EDGE, X_CLOUD = 1.0, 5.0, 8.6
    H = 9.0
    dev_ys  = [H * (i + 0.5) / n_disp   for i in range(n_disp)]
    srv_ys  = [H * (j + 0.5) / max(n_servers, 1) for j in range(n_servers)]
    cloud_y = H / 2.0

    shapes: list = []
    traces: list = []
    annotations: list = []

    # connection lines from last step
    for i in range(n_disp):
        r   = by_dev.get(i)
        dev = device_table[i] if i < len(device_table) else {}
        if r is None:
            continue
        dy   = dev_ys[i]
        attn = max(float(r.get("attention", 1.0 / max(n_devices, 1))), 1e-4)
        lw   = 1.2 + attn * 7.0

        ot = r.get("offload", "edge")
        if ot == "edge":
            srv_i = i % max(n_servers, 1)
            shapes.append(dict(
                type="line",
                x0=X_DEV + 0.23, y0=dy,
                x1=X_EDGE - 0.40, y1=srv_ys[srv_i],
                line=dict(color="#00CC96", width=lw),
                layer="below",
            ))
        elif ot == "cloud":
            shapes.append(dict(
                type="line",
                x0=X_DEV + 0.23, y0=dy,
                x1=X_CLOUD - 0.48, y1=cloud_y,
                line=dict(color="#EF553B", width=lw, dash="dot"),
                layer="below",
            ))
        else:  # local
            shapes.append(dict(
                type="line",
                x0=X_DEV - 0.30, y0=dy - 0.25,
                x1=X_DEV - 0.30, y1=dy + 0.25,
                line=dict(color="#888888", width=2.0),
                layer="below",
            ))

    # edge→cloud backbone
    shapes.append(dict(
        type="line",
        x0=X_EDGE + 0.40, y0=cloud_y,
        x1=X_CLOUD - 0.48, y1=cloud_y,
        line=dict(color="#7050c0", width=1.2, dash="dash"),
        layer="below",
    ))

    # device nodes
    for i in range(n_disp):
        dev   = device_table[i] if i < len(device_table) else {}
        r     = by_dev.get(i)
        model = dev.get("model", "MobileNet-Small")
        color = MODEL_COLORS.get(model, "#888")
        short = MODEL_SHORT.get(model, "?")
        tip = (
            f"<b>Device {i}</b><br>"
            f"Model: {model}<br>"
            f"SNR: {dev.get('snr_db', 0):.1f} dB<br>"
            f"Battery: {dev.get('battery', 0):.2f}<br>"
            f"Queue: {dev.get('queue', 0)}<br>"
            + (
                f"Offload: {r['offload']}<br>"
                f"Latency: {r['latency_ms']:.1f} ms<br>"
                f"Attn: {r['attention']:.3f}"
                if r else "No task this step"
            )
        )
        traces.append(go.Scatter(
            x=[X_DEV], y=[dev_ys[i]],
            mode="markers+text",
            marker=dict(size=26, color=color, line=dict(color="white", width=1.5)),
            text=[f"D{i}"],
            textposition="middle center",
            textfont=dict(color="white", size=9, family="monospace"),
            hovertemplate=tip + "<extra></extra>",
            showlegend=False,
        ))
        annotations.append(dict(
            x=X_DEV + 0.42, y=dev_ys[i],
            text=f"<span style='font-size:9px;color:{color}'>{short}</span>",
            showarrow=False, xref="x", yref="y", font=dict(size=9),
        ))

    # edge server boxes
    for j in range(n_servers):
        srv  = server_table[j] if j < len(server_table) else {}
        load = float(srv.get("load", 0.5))
        lcol = "#00CC96" if load < 0.50 else ("#FFA500" if load < 0.75 else "#EF553B")

        shapes.extend([
            dict(type="rect",
                 x0=X_EDGE - 0.40, y0=srv_ys[j] - 0.44,
                 x1=X_EDGE + 0.40, y1=srv_ys[j] + 0.44,
                 fillcolor="#162a1e", line=dict(color="#4a9a5a", width=1.5)),
            dict(type="rect",
                 x0=X_EDGE - 0.30, y0=srv_ys[j] - 0.24,
                 x1=X_EDGE + 0.30, y1=srv_ys[j] - 0.10,
                 fillcolor="#0d1810", line=dict(color="rgba(0,0,0,0)", width=0)),
            dict(type="rect",
                 x0=X_EDGE - 0.30, y0=srv_ys[j] - 0.24,
                 x1=X_EDGE - 0.30 + 0.60 * load, y1=srv_ys[j] - 0.10,
                 fillcolor=lcol, line=dict(color="rgba(0,0,0,0)", width=0)),
        ])
        traces.append(go.Scatter(
            x=[X_EDGE], y=[srv_ys[j] + 0.12],
            mode="text", text=[f"S{j}"],
            textfont=dict(color="white", size=10),
            hovertemplate=f"<b>Server {j}</b><br>Load: {load:.0%}<extra></extra>",
            showlegend=False,
        ))
        annotations.append(dict(
            x=X_EDGE, y=srv_ys[j] - 0.34,
            text=f"<span style='font-size:8px;color:{lcol}'>{load:.0%}</span>",
            showarrow=False, xref="x", yref="y",
        ))

    # cloud box
    shapes.append(dict(
        type="rect",
        x0=X_CLOUD - 0.50, y0=cloud_y - 1.0,
        x1=X_CLOUD + 0.50, y1=cloud_y + 1.0,
        fillcolor="#1a1228", line=dict(color="#7050c0", width=1.5),
    ))
    traces.append(go.Scatter(
        x=[X_CLOUD], y=[cloud_y],
        mode="text", text=["☁<br>Cloud"],
        textfont=dict(color="#b090e0", size=12),
        showlegend=False,
        hovertemplate="Cloud backend<br>High capacity, high latency<extra></extra>",
    ))

    for xpos, label, col in [
        (X_DEV, "IoT Devices", "#7fa8d4"),
        (X_EDGE, "Edge Servers", "#7fd49a"),
        (X_CLOUD, "Cloud", "#b090e0"),
    ]:
        annotations.append(dict(
            x=xpos, y=H + 0.55,
            text=f"<b>{label}</b>",
            showarrow=False, xref="x", yref="y",
            font=dict(color=col, size=11),
        ))

    if n_devices > MAX_DISP:
        annotations.append(dict(
            x=X_DEV, y=-0.55,
            text=f"showing {MAX_DISP} of {n_devices} devices",
            showarrow=False, xref="x", yref="y",
            font=dict(color="#555", size=9),
        ))

    # legend entries
    for mn, col in MODEL_COLORS.items():
        traces.append(go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(size=9, color=col),
            name=MODEL_SHORT[mn], showlegend=True,
        ))
    for tgt, col in OFFLOAD_COLORS.items():
        traces.append(go.Scatter(
            x=[None], y=[None], mode="lines",
            line=dict(color=col, width=2, dash="dot" if tgt == "cloud" else "solid"),
            name=tgt, showlegend=True,
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        shapes=shapes, annotations=annotations,
        paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
        margin=dict(l=5, r=5, t=12, b=5),
        height=310,
        xaxis=dict(visible=False, range=[-0.3, 9.8]),
        yaxis=dict(visible=False, range=[-0.9, H + 0.9]),
        legend=dict(
            orientation="h", x=0.0, y=-0.04,
            font=dict(size=9, color="white"),
            bgcolor="rgba(0,0,0,0)", itemwidth=50,
        ),
    )
    return fig


# ── chart helpers ─────────────────────────────────────────────────────────────

def _layout(fig: go.Figure, h: int = 230) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
        font=dict(color="white", size=10),
        margin=dict(l=5, r=5, t=5, b=30), height=h,
    )
    return fig


def _model_mix_pie(model_mix: Dict[str, float], h: int = 230) -> go.Figure:
    if not model_mix:
        return go.Figure()
    fig = px.pie(
        names=list(model_mix.keys()), values=list(model_mix.values()),
        color=list(model_mix.keys()), color_discrete_map=MODEL_COLORS, hole=0.42,
    )
    fig.update_traces(textinfo="percent+label", textfont_size=9, showlegend=False)
    return _layout(fig, h)


def _model_mix_area(step_history: List[Dict], h: int = 230) -> go.Figure:
    if not step_history:
        return go.Figure()
    rows = []
    for h_entry in step_history:
        row = {"Step": h_entry["step"]}
        for mn in MODEL_NAMES:
            row[mn] = h_entry.get("model_mix", {}).get(mn, 0.0)
        rows.append(row)
    df = pd.DataFrame(rows)
    fig = px.area(df, x="Step", y=MODEL_NAMES, color_discrete_map=MODEL_COLORS)
    fig.update_layout(
        yaxis=dict(range=[0, 1], title="Fraction"),
        xaxis_title="Step",
        legend=dict(orientation="h", y=-0.35, font=dict(size=8)),
    )
    return _layout(fig, h)


def _offload_bar(offload_mix: Dict[str, float], h: int = 230) -> go.Figure:
    targets = list(OFFLOAD_TARGETS)
    fracs   = [offload_mix.get(t, 0.0) for t in targets]
    fig = go.Figure(go.Bar(
        x=targets, y=fracs,
        marker_color=[OFFLOAD_COLORS[t] for t in targets],
        text=[f"{f*100:.1f}%" for f in fracs],
        textposition="outside", textfont=dict(size=10),
    ))
    fig.update_layout(yaxis=dict(range=[0, 1.15], title="Fraction"), xaxis_title="Target")
    return _layout(fig, h)


def _attention_bar(device_table: List[Dict], n_devices: int, h: int = 230) -> go.Figure:
    devs = device_table[:20]
    if not devs:
        return go.Figure()
    ids  = [f"D{d['id']}" for d in devs]
    vals = [float(d.get("attention", 1.0 / max(n_devices, 1))) for d in devs]
    fig = go.Figure(go.Bar(
        x=ids, y=vals,
        marker=dict(color=vals, colorscale="Viridis", showscale=False),
        text=[f"{v:.3f}" for v in vals],
        textposition="outside", textfont=dict(size=8),
    ))
    fig.update_layout(xaxis_title="Device", yaxis_title="Current Attention Weight")
    return _layout(fig, h)


def _reward_sparkline(step_history: List[Dict], h: int = 72) -> go.Figure:
    if len(step_history) < 2:
        return go.Figure()
    series = [h_entry["reward"] for h_entry in step_history]
    fig = go.Figure(go.Scatter(
        y=series, mode="lines",
        line=dict(color="#00CC96", width=1.5),
        fill="tozeroy", fillcolor="rgba(0,204,150,0.12)",
    ))
    fig.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
        margin=dict(l=0, r=0, t=0, b=0), height=h,
        showlegend=False,
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


def _compare_bar(
    results: Dict[str, Dict[str, Any]], metric_key: str, h: int = 230
) -> go.Figure:
    METRIC_MAP = {
        "Cumulative Reward":  lambda r: r["cumulative_reward"],
        "Mean Latency (ms)":  lambda r: r["latency"],
        "Mean Accuracy":      lambda r: r["accuracy"],
        "Deadline Success %": lambda r: r["deadline_success"] * 100,
        "Jain's Fairness":    lambda r: r["fairness"],
        "Mean Energy (mJ)":   lambda r: r["energy"] * 1000,
    }
    fn = METRIC_MAP.get(metric_key, lambda r: r["cumulative_reward"])
    names  = list(results.keys())
    xlbls  = ["MARL-IoTP" if "MARL" in n else n.split(" ")[0] for n in names]
    values = [fn(results[n]) for n in names]
    colors = [PALETTE.get(n, "#aaa") for n in names]
    fig = go.Figure(go.Bar(
        x=xlbls, y=values,
        marker_color=colors,
        text=[f"{v:.2f}" for v in values],
        textposition="outside", textfont=dict(size=10),
    ))
    fig.update_layout(yaxis_title=metric_key, xaxis_title="")
    return _layout(fig, h)


# ── simulation helpers ────────────────────────────────────────────────────────

def _state_key(scenario: str, seed: int, policy_name: str) -> str:
    return f"{scenario}|{seed}|{policy_name}"


def _needs_reset(scenario: str, seed: int, policy_name: str) -> bool:
    return st.session_state.get("_skey") != _state_key(scenario, seed, policy_name)


def init_sim(scenario: str, seed: int, policy_name: str, max_steps: int) -> None:
    env    = create_env_from_scenario(scenario, seed=seed, max_steps=max_steps)
    policy = make_policy(policy_name, seed=seed)
    obs, info = env.reset(seed=seed)
    policy.reset(seed=seed)

    st.session_state._skey    = _state_key(scenario, seed, policy_name)
    st.session_state.env      = env
    st.session_state.policy   = policy
    st.session_state.obs      = obs
    st.session_state.info     = info
    st.session_state.running  = False
    st.session_state.terminated = False


def advance(n_steps: int) -> None:
    env         = st.session_state.env
    policy      = st.session_state.policy
    obs: np.ndarray = st.session_state.obs
    info: Dict      = st.session_state.info

    for _ in range(n_steps):
        if st.session_state.terminated:
            st.session_state.running = False
            break
        actions, attn = policy.act(obs, info)
        obs, _reward, terminated, _truncated, info = env.step(actions, attn)
        if terminated:
            st.session_state.terminated = True
            st.session_state.running    = False
            break

    st.session_state.obs  = obs
    st.session_state.info = info


def get_comparison(scenario: str, steps: int, seed: int) -> Dict[str, Dict[str, Any]]:
    ckey = f"cmp|{scenario}|{steps}|{seed}"
    if ckey not in st.session_state:
        pb = st.progress(0, text="Running all 4 policies…")
        result = run_policy_comparison(scenario, steps=steps, seed=seed)
        pb.empty()
        st.session_state[ckey] = result
    return st.session_state[ckey]


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 📡 MARL-IoTP Controls")

    scenario = st.selectbox(
        "Scenario",
        options=list(SCENARIOS.keys()),
        index=list(SCENARIOS.keys()).index(DEFAULT_SCENARIO),
        format_func=lambda s: s.replace("_", " ").title(),
        key="sb_scenario",
    )
    policy_name = st.selectbox(
        "Live policy",
        options=POLICY_ORDER,
        index=POLICY_ORDER.index(DEFAULT_POLICY),
        key="sb_policy",
    )
    steps = st.slider("Max steps", 30, 300, 120, 10, key="sb_steps")
    seed  = int(st.number_input("Seed", 0, 9999, 42, key="sb_seed"))
    speed = st.selectbox("Speed", list(SPEED_STEPS.keys()), index=1, key="sb_speed")

    st.divider()

    cr, cs, crst = st.columns(3)
    run_btn  = cr.button("▶ Run",  use_container_width=True, type="primary")
    step_btn = cs.button("↓ Step", use_container_width=True)
    rst_btn  = crst.button("↺",    use_container_width=True, help="Reset")

    pause_btn  = st.button("⏸ Pause", use_container_width=True)

    run10_btn  = st.button("▶▶ Run 10 Steps", use_container_width=True)
    end_btn    = st.button("⏩ Run to End",   use_container_width=True)

    st.divider()

    with st.expander("📋 Presenter script", expanded=False):
        st.markdown("""
**0–1 min** `poor_channel` → model-resource coupling.

**1–2 min** Run `Greedy` → high accuracy, high latency.

**2–3 min** Run `NoCommunication` → no coordination.

**3–4 min** Run `MARL-IoTP` → balanced, adaptive behaviour.

**4–5 min** `scalability_50_devices` → watch fairness.

> *Perception model choice is an operational decision.*

**Note:** MARL-IoTP-style is a heuristic, not the trained MAPPO.
        """)

    with st.expander("ℹ️ Policy guide", expanded=False):
        st.markdown("""
| Policy | Behaviour |
|---|---|
| **Random** | Lower bound |
| **Greedy** | Max accuracy, always edge |
| **NoCom.** | Per-device, no messages |
| **MARL-IoTP** | Attention-weighted coordination |

MARL-IoTP aims for **balance** — not max in any single metric.
        """)

    st.markdown(
        f"<p class='disc'>{DISCLAIMER}</p>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# STATE MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════

if _needs_reset(scenario, seed, policy_name) or rst_btn:
    init_sim(scenario, seed, policy_name, steps)

if run_btn:
    if st.session_state.get("terminated"):
        init_sim(scenario, seed, policy_name, steps)
    st.session_state.running = True

if pause_btn:
    st.session_state.running = False

if step_btn and not st.session_state.get("running"):
    if not st.session_state.get("terminated"):
        advance(1)

if run10_btn:
    if not st.session_state.get("terminated"):
        advance(10)

if end_btn:
    while not st.session_state.get("terminated"):
        advance(SPEED_STEPS["Fast (15)"])

# Auto-advance
if st.session_state.get("running") and not st.session_state.get("terminated"):
    advance(SPEED_STEPS[speed])
    time.sleep(SPEED_DELAY[speed])
    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# FETCH STATE
# ══════════════════════════════════════════════════════════════════════════════

info: Dict[str, Any]  = st.session_state.get("info", {})
cur_step: int         = info.get("step", 0)
max_steps: int        = info.get("max_steps", steps)
is_running: bool      = st.session_state.get("running", False)
terminated: bool      = st.session_state.get("terminated", False)

# Summary metrics from info
lat      = info.get("latency", 0.0)
acc      = info.get("accuracy", 0.0)
dead     = info.get("deadline_success", 0.0)
fair     = info.get("fairness", 1.0)
reward   = info.get("cumulative_reward", 0.0)
energy   = info.get("energy", 0.0)
thru     = info.get("throughput", 0.0)
events   = info.get("event_log", [])
step_hist = info.get("step_history", [])


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════

hc1, hc2 = st.columns([5, 2])
with hc1:
    st.markdown("## 📡 MARL-IoTP Live Demo: Perception-Aware Edge Orchestration")
    st.markdown(
        "<p style='font-size:0.82rem;color:#aaa;margin:0'>"
        "Perception is not only an AI task — in edge systems, perception is an "
        "<b>operational decision</b>.</p>",
        unsafe_allow_html=True,
    )
with hc2:
    status_icon = "🟢" if is_running else ("✅" if terminated else ("⏸" if cur_step > 0 else "⬜"))
    status_text = "Running…" if is_running else ("Done" if terminated else ("Paused" if cur_step > 0 else "Ready"))
    st.markdown(
        f"<div style='text-align:right;font-size:0.82rem'>"
        f"{status_icon} <b>Step {cur_step}/{max_steps}</b> · {status_text}</div>",
        unsafe_allow_html=True,
    )
    st.progress(min(cur_step / max(max_steps, 1), 1.0))

st.markdown(
    f"<p class='disc'>{DISCLAIMER}</p>",
    unsafe_allow_html=True,
)
st.markdown("<hr style='margin:0.3rem 0'>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — Diagram (left) + KPIs + events (right)
# ══════════════════════════════════════════════════════════════════════════════

col_d, col_k = st.columns([6, 4], gap="small")

with col_d:
    st.markdown(
        f"**System State** — `{scenario.replace('_',' ').title()}` "
        f"· policy: `{policy_name.split(' ')[0]}`"
    )
    if info:
        fig_diag = make_system_diagram(info)
    else:
        cfg = SCENARIOS[scenario]
        _dummy_info: Dict[str, Any] = {
            "device_table": [
                {"id": i, "model": "MobileNet-Small", "offload": "edge",
                 "snr_db": cfg["channel_snr_mean_db"], "battery": 0.8,
                 "queue": 0, "attention": 1.0 / cfg["n_devices"]}
                for i in range(min(cfg["n_devices"], 12))
            ],
            "server_table": [
                {"id": j, "load": cfg["base_server_load"], "queue": 0}
                for j in range(cfg["n_edge_servers"])
            ],
            "n_devices": cfg["n_devices"],
            "n_edge_servers": cfg["n_edge_servers"],
            "step_results": [],
        }
        fig_diag = make_system_diagram(_dummy_info)
    st.plotly_chart(fig_diag, use_container_width=True, config=dict(displayModeBar=False))
    st.markdown(
        f"<div class='notice'>💡 <b>What to notice:</b> {WHAT_TO_NOTICE[scenario]}</div>",
        unsafe_allow_html=True,
    )

with col_k:
    has_data = cur_step > 0 and bool(info)

    st.markdown("**Live KPIs**")
    if has_data:
        k1a, k1b = st.columns(2)
        k1a.metric("Avg Latency",  f"{lat:.1f} ms")
        k1b.metric("Sim. Accuracy", f"{acc:.3f}")

        k2a, k2b = st.columns(2)
        k2a.metric("Deadline %",   f"{dead*100:.1f}%")
        k2b.metric("Jain's Fair.",  f"{fair:.3f}")

        k3a, k3b = st.columns(2)
        k3a.metric("Cum. Reward",  f"{reward:.1f}")
        k3b.metric("Energy",       f"{energy*1000:.2f} mJ")

        k4a, _ = st.columns(2)
        k4a.metric("Throughput",   f"{thru:.2f} t/s")

        spark = _reward_sparkline(step_hist)
        if spark.data:
            st.markdown(
                "<p style='font-size:0.7rem;color:#666;margin:0.15rem 0 0 0'>reward / step</p>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(spark, use_container_width=True, config=dict(displayModeBar=False))

        if "MARL-IoTP" in policy_name:
            st.markdown(
                "<p class='disc'>MARL-IoTP-style aims for balance — "
                "it may not lead in every individual metric.</p>",
                unsafe_allow_html=True,
            )
    else:
        st.info("Press **▶ Run** to start, or **↓ Step** to advance one step.", icon="▶️")
        cfg = SCENARIOS[scenario]
        st.markdown(f"""
| Setting | Value |
|---|---|
| Devices | {cfg['n_devices']} |
| Edge servers | {cfg['n_edge_servers']} |
| Base load | {cfg['base_server_load']:.0%} |
| Channel SNR | {cfg['channel_snr_mean_db']:.0f} ± {cfg['channel_snr_std_db']:.0f} dB |
| Deadline | {cfg['deadline_ms']:.0f} ms |
        """)

    # Live event log
    if events:
        st.markdown("<p style='font-size:0.70rem;color:#778;margin:0.3rem 0 0.1rem 0'><b>Event log:</b></p>",
                    unsafe_allow_html=True)
        for ev in events[:5]:
            st.markdown(f"<div class='evt'>› {ev}</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# BOTTOM TABS
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("<hr style='margin:0.3rem 0'>", unsafe_allow_html=True)

CHART_H = 235
tab_mix, tab_off, tab_attn, tab_cmp = st.tabs([
    "📊 Model Mix", "🔀 Offload Mix", "🎯 Attention", "⚖️ Policy Compare"
])

with tab_mix:
    if step_hist:
        cx1, cx2 = st.columns(2)
        with cx1:
            st.plotly_chart(
                _model_mix_pie(info.get("model_mix", {}), CHART_H),
                use_container_width=True, config=dict(displayModeBar=False),
            )
        with cx2:
            st.plotly_chart(
                _model_mix_area(step_hist, CHART_H),
                use_container_width=True, config=dict(displayModeBar=False),
            )
    else:
        st.caption("Run the simulation to see model mix.")

with tab_off:
    if step_hist:
        cx1, cx2 = st.columns([1, 2])
        with cx1:
            st.plotly_chart(
                _offload_bar(info.get("offload_mix", {}), CHART_H),
                use_container_width=True, config=dict(displayModeBar=False),
            )
        with cx2:
            st.markdown(
                "<p style='font-size:0.78rem;padding-top:0.5rem'>"
                "<b>grey</b> = local compute (device runs the model)<br>"
                "<b>green</b> = edge offload (fast server, needs good channel)<br>"
                "<b>red</b> = cloud offload (high capacity, higher latency)<br><br>"
                "Under <b>poor_channel</b>, the coordinated policy increases local "
                "execution to avoid expensive retransmissions."
                "</p>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("Run the simulation to see offload distribution.")

with tab_attn:
    if step_hist:
        st.markdown(
            "<p style='font-size:0.78rem'>"
            "Attention weight reflects how urgently a device needs resources. "
            "Higher weight → high deadline urgency, poor channel, or long queue. "
            "Uniform weights appear for non-MARL policies."
            "</p>",
            unsafe_allow_html=True,
        )
        if "MARL-IoTP" not in policy_name:
            st.warning(
                f"Policy `{policy_name.split(' ')[0]}` uses uniform attention. "
                "Switch to MARL-IoTP-style for meaningful attention data.",
                icon="⚠️",
            )
        device_table = info.get("device_table", [])
        n_dev_info   = info.get("n_devices", len(device_table))
        st.plotly_chart(
            _attention_bar(device_table, n_dev_info, CHART_H),
            use_container_width=True, config=dict(displayModeBar=False),
        )
    else:
        st.caption("Run the simulation to see attention weights.")

with tab_cmp:
    st.markdown(
        "<p style='font-size:0.78rem'>"
        "Runs all 4 policies for the full episode. Cached per scenario/steps/seed. "
        "<b>MARL-IoTP-style aims for balanced operation</b> — advantage shows in fairness "
        "and adaptive model selection under stress."
        "</p>",
        unsafe_allow_html=True,
    )
    if st.button("▶ Run Full Policy Comparison", key="btn_cmp"):
        with st.spinner("Running all 4 policies…"):
            get_comparison(scenario, steps, seed)

    ckey = f"cmp|{scenario}|{steps}|{seed}"
    if ckey in st.session_state:
        cmp_results = st.session_state[ckey]

        metric_sel = st.selectbox(
            "Metric",
            ["Cumulative Reward", "Mean Latency (ms)", "Mean Accuracy",
             "Deadline Success %", "Jain's Fairness", "Mean Energy (mJ)"],
            key="cmp_metric",
        )
        st.plotly_chart(
            _compare_bar(cmp_results, metric_sel, CHART_H),
            use_container_width=True, config=dict(displayModeBar=False),
        )

        rows = []
        for pname, res in cmp_results.items():
            short = "MARL-IoTP" if "MARL" in pname else pname.split(" ")[0]
            rows.append({
                "Policy":    short,
                "Latency":   f"{res['latency']:.1f} ms",
                "Accuracy":  f"{res['accuracy']:.3f}",
                "Deadline":  f"{res['deadline_success']*100:.1f}%",
                "Fairness":  f"{res['fairness']:.3f}",
                "Reward":    f"{res['cumulative_reward']:.1f}",
                "Energy":    f"{res['energy']*1000:.2f} mJ",
            })
        st.dataframe(
            pd.DataFrame(rows).set_index("Policy"),
            use_container_width=True,
        )
        st.caption(
            "MARL-IoTP-style is an attention-inspired heuristic, not the trained MAPPO. "
            "Performance advantage varies by scenario."
        )
    else:
        st.caption("Click the button above to run the comparison.")
