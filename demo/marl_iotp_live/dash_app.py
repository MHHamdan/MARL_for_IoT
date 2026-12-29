"""
Browser-backup Dash visualizer for the MARL-IoTP live conference demo.

Run:
    python -m demo.marl_iotp_live.dash_app \\
        --scenario paper_default --policy coordinated --seed 42

Then open the printed URL in a browser.

Live illustrative Gymnasium-style simulator based on paper parameters
— not real-time neural-network execution and not live MAPPO training.
"""

from __future__ import annotations

import argparse
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_TESTING = os.environ.get("MARL_TESTING") == "1"

from demo.marl_iotp_live.env import (
    DISCLAIMER, SCENARIO_LABEL_DISCLAIMER,
    MODEL_NAMES, MODELS, OFFLOAD_TARGETS, SCENARIOS,
    assign_devices_to_servers,
)
from demo.marl_iotp_live.policies import POLICY_ORDER, POLICY_ALIASES, make_policy
from demo.marl_iotp_live.sim import create_env_from_scenario, run_policy_comparison

# ── global simulation state ────────────────────────────────────────────────────

_lock  = threading.Lock()

_state: Dict[str, Any] = {
    "env":         None,
    "policy":      None,
    "obs":         None,
    "info":        {},
    "running":     False,
    "terminated":  False,
    "scenario":    "paper_default",
    "policy_name": "MARL-IoTP-style Coordinated",
    "seed":        42,
    "max_steps":   200,
    "rewards":     [],
    "cmp_cache":   {},   # scenario -> comparison results
}


def _init_sim(scenario: str, policy_name: str, seed: int, max_steps: int) -> None:
    env = create_env_from_scenario(scenario, seed=seed, max_steps=max_steps)
    pol = make_policy(policy_name, seed=seed)
    obs, info = env.reset(seed=seed)
    pol.reset(seed=seed)
    with _lock:
        _state["env"]         = env
        _state["policy"]      = pol
        _state["obs"]         = obs
        _state["info"]        = info
        _state["running"]     = False
        _state["terminated"]  = False
        _state["scenario"]    = scenario
        _state["policy_name"] = policy_name
        _state["seed"]        = seed
        _state["max_steps"]   = max_steps
        _state["rewards"]     = []


def _step_once() -> None:
    with _lock:
        if _state["terminated"] or _state["env"] is None:
            return
        pol = _state["policy"]
        obs = _state["obs"]
        info = _state["info"]
    actions, attn = pol.act(obs, info)
    with _lock:
        obs2, rew, term, _, info2 = _state["env"].step(actions, attn)
        _state["obs"]        = obs2
        _state["info"]       = info2
        _state["terminated"] = term
        _state["rewards"].append(rew)
        if term:
            _state["running"] = False


# ── Dash layout & callbacks ────────────────────────────────────────────────────

def _build_app(args: argparse.Namespace):
    import dash
    from dash import Input, Output, State, callback_context, dcc, html
    import plotly.graph_objects as go

    _init_sim(args.scenario, _resolve_policy(args.policy), args.seed, args.steps)

    app = dash.Dash(
        __name__,
        title="MARL-IoTP Live Demo",
        suppress_callback_exceptions=True,
    )

    DARK = "#0d1117"
    DARK2 = "#161b22"
    PANEL = "#1c2333"
    FG    = "#c9d1d9"
    BLUE  = "#4a9eff"
    GREEN = "#00CC96"
    RED   = "#EF553B"
    DIM   = "#7090b0"
    BORDER = "#30394a"

    MODEL_CLR = {
        "MobileNet-Tiny":  "#636EFA",
        "MobileNet-Small": "#FFA15A",
        "MobileNet-Large": "#00CC96",
        "ResNet-Edge":     "#AB63FA",
    }
    OFF_CLR = {"local": "#6699BB", "edge": "#00CC96", "cloud": "#EF553B"}

    def _kpi_card(label: str, val_id: str) -> html.Div:
        return html.Div([
            html.Div(label, style={"fontSize": "11px", "color": DIM}),
            html.Div("—", id=val_id, style={"fontSize": "18px", "fontWeight": "700", "color": FG}),
        ], style={
            "background": PANEL, "borderRadius": "8px",
            "padding": "10px 14px", "minWidth": "130px", "flexGrow": "1",
            "border": f"1px solid {BORDER}",
        })

    def _btn(label: str, bid: str, color: str = BLUE) -> html.Button:
        return html.Button(label, id=bid, n_clicks=0, style={
            "background": color, "color": "#fff", "border": "none",
            "borderRadius": "6px", "padding": "7px 18px", "cursor": "pointer",
            "fontWeight": "600", "fontSize": "13px",
        })

    app.layout = html.Div(style={
        "background": DARK, "color": FG,
        "fontFamily": "monospace", "minHeight": "100vh",
        "padding": "0",
    }, children=[

        # ── top bar ──────────────────────────────────────────────────────────
        html.Div(style={
            "background": DARK2, "padding": "10px 20px",
            "borderBottom": f"1px solid {BORDER}",
            "display": "flex", "alignItems": "center", "gap": "20px",
            "flexWrap": "wrap",
        }, children=[
            html.Span("📡 MARL-IoTP Live Demo", style={
                "fontWeight": "700", "fontSize": "16px", "color": BLUE,
            }),
            html.Div([
                dcc.Dropdown(
                    id="dd-scenario",
                    options=[
                        {
                            "label": (
                                k.replace("_", " ").title()
                                + (" ★" if SCENARIOS[k]["scenario_type"] == "paper" else " [illus.]")
                            ),
                            "value": k,
                        }
                        for k in SCENARIOS
                    ],
                    value=args.scenario,
                    clearable=False,
                    style={"width": "260px", "color": "#111"},
                ),
                html.Div(SCENARIO_LABEL_DISCLAIMER,
                         style={"fontSize": "9px", "color": DIM,
                                "maxWidth": "260px", "lineHeight": "1.3"}),
            ], style={"display": "flex", "flexDirection": "column", "gap": "3px"}),
            dcc.Dropdown(
                id="dd-policy",
                options=[{"label": p, "value": p} for p in POLICY_ORDER],
                value=_resolve_policy(args.policy),
                clearable=False,
                style={"width": "280px", "color": "#111"},
            ),
            html.Div([
                html.Label("Speed (ms/step)", style={"fontSize": "11px", "color": DIM}),
                html.Div(
                    dcc.Slider(id="sl-speed", min=200, max=2000, step=200, value=800,
                               marks={200: "fast", 1000: "med", 2000: "slow"},
                               tooltip={"placement": "bottom"}),
                    style={"width": "160px"},
                ),
            ], style={"display": "flex", "flexDirection": "column", "gap": "2px"}),
            _btn("▶ Start",  "btn-start", "#00cc96"),
            _btn("⏸ Pause", "btn-pause", "#f0a500"),
            _btn("↓ Step",  "btn-step",  BLUE),
            _btn("↺ Reset", "btn-reset", "#6e7681"),
            html.Span(id="lbl-status", children="PAUSED", style={
                "fontSize": "13px", "color": "#f0a500", "fontWeight": "700",
            }),
        ]),

        # ── KPI strip ────────────────────────────────────────────────────────
        html.Div(id="kpi-strip", style={
            "display": "flex", "gap": "10px",
            "padding": "10px 18px", "flexWrap": "wrap",
        }, children=[
            _kpi_card("Avg Latency",     "kpi-latency"),
            _kpi_card("Sim. Accuracy",   "kpi-accuracy"),
            _kpi_card("Deadline %",      "kpi-deadline"),
            _kpi_card("Jain's Fair.",    "kpi-fairness"),
            _kpi_card("Cum. Reward",     "kpi-reward"),
            _kpi_card("Avg Energy (mJ)", "kpi-energy"),
            _kpi_card("Step",            "kpi-step"),
        ]),

        # ── main row: diagram + reward sparkline ─────────────────────────────
        html.Div(style={"display": "flex", "gap": "10px", "padding": "0 18px"}, children=[
            dcc.Graph(id="graph-diagram", style={"flex": "3"},
                      config={"displayModeBar": False}),
            dcc.Graph(id="graph-reward",  style={"flex": "1"},
                      config={"displayModeBar": False}),
        ]),

        # ── bottom charts row ────────────────────────────────────────────────
        html.Div(style={
            "display": "flex", "gap": "10px",
            "padding": "0 18px 10px 18px", "flexWrap": "wrap",
        }, children=[
            dcc.Graph(id="graph-model-mix",   style={"flex": "1", "minWidth": "200px"},
                      config={"displayModeBar": False}),
            dcc.Graph(id="graph-offload-mix", style={"flex": "1", "minWidth": "200px"},
                      config={"displayModeBar": False}),
            html.Div(id="evt-log", style={
                "flex": "2", "minWidth": "280px",
                "background": PANEL, "borderRadius": "8px",
                "padding": "10px 14px", "fontSize": "12px",
                "border": f"1px solid {BORDER}",
                "maxHeight": "180px", "overflowY": "auto",
            }),
        ]),

        # ── disclaimer ────────────────────────────────────────────────────────
        html.Div(DISCLAIMER, style={
            "textAlign": "center", "color": DIM, "fontSize": "11px",
            "padding": "6px 20px 10px",
            "borderTop": f"1px solid {BORDER}",
        }),

        dcc.Interval(id="interval", interval=800, n_intervals=0, disabled=True),
    ])

    # ── helpers ───────────────────────────────────────────────────────────────

    def _system_diagram(info: Dict) -> go.Figure:
        dtab: List[Dict] = info.get("device_table", [])
        stab: List[Dict] = info.get("server_table", [])
        n_dev         = len(dtab)
        n_srv         = len(stab)
        cl            = info.get("cloud_load", 0.2)
        scenario_type = info.get("scenario_type", "paper")

        fig = go.Figure()
        shp: List[Dict] = []

        CLOUD_X0, CLOUD_X1 = 6.3, 8.7
        CLOUD_Y0, CLOUD_Y1 = 3.0, 7.0
        CLOUD_YC = 5.0

        def _draw_cloud() -> None:
            cl_c = GREEN if cl < 0.45 else ("orange" if cl < 0.70 else RED)
            shp.append(dict(
                type="rect", x0=CLOUD_X0, y0=CLOUD_Y0, x1=CLOUD_X1, y1=CLOUD_Y1,
                fillcolor="#14092a", line_color="#9050d0", line_width=2))
            bar_w = (CLOUD_X1 - CLOUD_X0 - 0.30) * cl
            shp.append(dict(
                type="rect",
                x0=CLOUD_X0+0.15, y0=CLOUD_Y0+0.30,
                x1=CLOUD_X0+0.15+bar_w, y1=CLOUD_Y0+0.70,
                fillcolor=cl_c, line_color="rgba(0,0,0,0)"))
            fig.add_annotation(x=(CLOUD_X0+CLOUD_X1)/2, y=CLOUD_YC+0.60,
                text="☁ Cloud", showarrow=False,
                font={"color": "#c090f0", "size": 12, "family": "monospace"})
            fig.add_annotation(x=(CLOUD_X0+CLOUD_X1)/2, y=CLOUD_YC-0.10,
                text=f"Load {cl:.0%}", showarrow=False,
                font={"color": DIM, "size": 9})
            fig.add_annotation(x=(CLOUD_X0+CLOUD_X1)/2, y=9.70,
                text="Cloud", showarrow=False,
                font={"color": "#c090f0", "size": 11, "family": "monospace"})

        fig.update_layout(
            paper_bgcolor=DARK, plot_bgcolor=DARK,
            margin={"l": 10, "r": 10, "t": 30, "b": 10},
            height=340, showlegend=False,
            xaxis={"visible": False, "range": [0, 10]},
            yaxis={"visible": False, "range": [0, 10]},
        )

        # ── CLUSTER VIEW  (N > 20 — e.g. paper_scalability_50) ───────────────
        if n_dev > 20:
            CSIZ = 10
            n_cl = (n_dev + CSIZ - 1) // CSIZ
            CL_NAMES = ["A", "B", "C", "D", "E", "F"][:n_cl]
            CX0, CX1 = 0.10, 3.40
            SX0, SX1 = 4.20, 5.80
            cys = ([9.0 - i * 8.0 / (n_cl - 1) for i in range(n_cl)]
                   if n_cl > 1 else [5.0])
            srv_ys = ([7.5, 5.0, 2.5] if n_srv == 3
                      else [5.0+(s-n_srv/2+0.5)*8.0/n_srv for s in range(n_srv)])
            c2s = [min(i * n_srv // n_cl, n_srv - 1) for i in range(n_cl)]

            _draw_cloud()
            fig.add_annotation(x=(CX0+CX1)/2, y=9.70,
                text="Device Groups (10 each)", showarrow=False,
                font={"color": BLUE, "size": 10, "family": "monospace"})
            fig.add_annotation(x=(SX0+SX1)/2, y=9.70,
                text="Edge Servers", showarrow=False,
                font={"color": "#50c888", "size": 10, "family": "monospace"})
            fig.add_annotation(x=4.50, y=9.45,
                text=f"★ {n_dev} IoT devices · {n_cl} groups of {CSIZ} · scalability scenario",
                showarrow=False, font={"color": FG, "size": 9}, xanchor="center")

            for ci, (cname, cy) in enumerate(zip(CL_NAMES, cys)):
                d0 = ci * CSIZ
                d1 = min(d0 + CSIZ, n_dev)
                cdevs = dtab[d0:d1]
                nc = len(cdevs)
                mcnt: Dict[str, int] = {}
                ocnt: Dict[str, int] = {}
                snr_s = q_s = 0.0
                active = False
                for d in cdevs:
                    mn = d.get("model", "MobileNet-Small")
                    ot = d.get("offload", "edge")
                    mcnt[mn] = mcnt.get(mn, 0) + 1
                    ocnt[ot] = ocnt.get(ot, 0) + 1
                    snr_s += d.get("snr_db", 20.0)
                    q_s   += d.get("queue", 0)
                    if d.get("has_task", False):
                        active = True
                dom_m = (max(mcnt, key=lambda k: mcnt[k])
                         if mcnt else "MobileNet-Small")
                dom_o = max(ocnt, key=lambda k: ocnt[k]) if ocnt else "edge"
                a_snr = snr_s / max(nc, 1)
                a_q   = q_s   / max(nc, 1)

                shp.append(dict(
                    type="rect", x0=CX0, y0=cy-0.72, x1=CX1, y1=cy+0.72,
                    fillcolor="rgba(20,28,45,0.9)",
                    line_color=(BLUE if active else "#404860"), line_width=1.5))
                fig.add_annotation(x=CX0+0.10, y=cy+0.50,
                    text=f"Group {cname}  D{d0}–D{d1-1}",
                    showarrow=False, font={"size": 8, "color": "#c9d1d9"},
                    xanchor="left")

                # model colour bar
                xb = CX0 + 0.10
                for mn in MODEL_NAMES:
                    cnt = mcnt.get(mn, 0)
                    if cnt == 0:
                        continue
                    w = (cnt / nc) * (CX1 - CX0 - 0.20)
                    shp.append(dict(
                        type="rect", x0=xb, y0=cy+0.26, x1=xb+w, y1=cy+0.40,
                        fillcolor=MODEL_CLR.get(mn, "#888"),
                        line_color="rgba(0,0,0,0)"))
                    xb += w

                m_txt = "  ".join(
                    f"{mn.split('-')[-1]}:{v/nc*100:.0f}%"
                    for mn, v in mcnt.items())
                o_txt = "  ".join(
                    f"{ot}:{v/nc*100:.0f}%" for ot, v in ocnt.items())
                fig.add_annotation(x=CX0+0.10, y=cy+0.10,
                    text=m_txt, showarrow=False,
                    font={"size": 7, "color": "#90b0c0"}, xanchor="left")
                fig.add_annotation(x=CX0+0.10, y=cy-0.14,
                    text=o_txt, showarrow=False,
                    font={"size": 7, "color": "#9090a0"}, xanchor="left")
                fig.add_annotation(x=CX0+0.10, y=cy-0.42,
                    text=f"SNR {a_snr:.0f} dB  Q̄={a_q:.1f}",
                    showarrow=False, font={"size": 7, "color": DIM},
                    xanchor="left")

                srv_y = srv_ys[c2s[ci]] if c2s[ci] < len(srv_ys) else CLOUD_YC
                a_col = (GREEN if dom_o == "edge" else
                         (RED if dom_o == "cloud" else "#6699BB"))
                a_dsh = "solid" if dom_o == "edge" else "dash"
                shp.append(dict(
                    type="line", x0=CX1, y0=cy, x1=SX0, y1=srv_y,
                    line=dict(color=a_col, width=1.5, dash=a_dsh),
                    layer="below"))

            for j, s in enumerate(stab):
                if j >= len(srv_ys):
                    break
                sy   = srv_ys[j]
                load = s.get("load", 0.3)
                lc   = GREEN if load < 0.45 else ("orange" if load < 0.70 else RED)
                shp.append(dict(
                    type="rect", x0=SX0, y0=sy-0.55, x1=SX1, y1=sy+0.55,
                    fillcolor="#0c2a1a", line_color="#40a060", line_width=2))
                bf = SX0 + (SX1 - SX0) * load
                shp.append(dict(
                    type="rect", x0=SX0+0.05, y0=sy-0.12,
                    x1=bf-0.05, y1=sy+0.12,
                    fillcolor=lc, line_color="rgba(0,0,0,0)"))
                fig.add_annotation(x=(SX0+SX1)/2, y=sy+0.32,
                    text=f"S{j} {load:.0%}", showarrow=False,
                    font={"color": "#a0d0b0", "size": 9})
                shp.append(dict(
                    type="line", x0=SX1, y0=sy, x1=CLOUD_X0, y1=CLOUD_YC,
                    line=dict(color="#5a3090", width=1.5, dash="dot"),
                    layer="below"))

            fig.update_layout(
                title={"text": "System Architecture — Grouped View  (★ = paper config)",
                       "font": {"color": DIM, "size": 12}, "x": 0.02},
                shapes=shp)
            return fig

        # ── LANE VIEW  (N ≤ 20 — paper_default / illustrative) ───────────────
        # One horizontal lane per edge server; devices laid out in a 2-row grid.
        # Paper default: D0–D6 → S0, D7–D13 → S1, D14–D19 → S2
        DEV_XL, DEV_XR = 0.22, 3.25
        SRV_X0, SRV_X1 = 4.00, 5.70
        R = 0.27
        LANE_YCS = [8.0, 5.0, 2.0]

        def _xs(n_r: int) -> List[float]:
            if n_r == 0:
                return []
            if n_r == 1:
                return [(DEV_XL + DEV_XR) / 2]
            return [DEV_XL + k * (DEV_XR - DEV_XL) / (n_r - 1) for k in range(n_r)]

        _draw_cloud()

        fig.add_annotation(x=(DEV_XL+DEV_XR)/2, y=9.70, text="IoT Devices",
            showarrow=False,
            font={"color": BLUE, "size": 11, "family": "monospace"})
        fig.add_annotation(x=(SRV_X0+SRV_X1)/2, y=9.70, text="Edge Servers",
            showarrow=False,
            font={"color": "#50c888", "size": 11, "family": "monospace"})
        star = "★" if scenario_type == "paper" else "▲"
        fig.add_annotation(x=4.50, y=9.45,
            text=(f"{star} {n_dev} IoT devices · {n_srv} edge servers · 1 cloud"
                  "  (★ = paper config)"),
            showarrow=False, font={"color": FG, "size": 9}, xanchor="center")

        srv_groups = assign_devices_to_servers(n_dev, n_srv)

        for j, grp in enumerate(srv_groups):
            if j >= n_srv:
                break
            yc   = LANE_YCS[j]
            s    = stab[j] if j < len(stab) else {}
            load = s.get("load", 0.3)
            n_d  = len(grp)

            # lane background stripe
            shp.append(dict(
                type="rect", x0=0.08, y0=yc-1.05, x1=8.80, y1=yc+1.05,
                fillcolor="rgba(28,36,52,0.35)",
                line_color="rgba(50,70,110,0.5)", line_width=1, layer="below"))

            top_n = (n_d + 1) // 2
            bot_n = n_d - top_n
            dev_pos = (
                [(x, yc + (0.40 if bot_n > 0 else 0.0)) for x in _xs(top_n)]
                + [(x, yc - 0.40) for x in _xs(bot_n)]
            )

            for k, dev_idx in enumerate(grp):
                if dev_idx >= len(dtab):
                    continue
                d     = dtab[dev_idx]
                dx, dy = dev_pos[k]
                col   = MODEL_CLR.get(d.get("model", "MobileNet-Small"), "#888")
                ot    = d.get("offload", "edge")
                has_t = d.get("has_task", False)
                met   = d.get("met_deadline", True)
                lw    = 2.0 if has_t else 1.0
                lc    = "red" if (has_t and not met) else ("#eee" if has_t else "#555")

                shp.append(dict(
                    type="circle",
                    x0=dx-R, y0=dy-R, x1=dx+R, y1=dy+R,
                    fillcolor=col, line_color=lc, line_width=lw, layer="above"))
                fig.add_annotation(x=dx, y=dy, text=f"D{dev_idx}",
                    showarrow=False, font={"size": 7, "color": "#fff"})

                if ot == "edge":
                    shp.append(dict(
                        type="line", x0=dx+R, y0=dy, x1=SRV_X0, y1=yc,
                        line=dict(color=GREEN, width=0.9), layer="below"))
                elif ot == "cloud":
                    shp.append(dict(
                        type="line", x0=dx+R, y0=dy, x1=CLOUD_X0, y1=CLOUD_YC,
                        line=dict(color=RED, width=0.9, dash="dash"), layer="below"))
                else:
                    shp.append(dict(
                        type="circle",
                        x0=dx-R*1.7, y0=dy-R*0.9, x1=dx-R*1.0, y1=dy+R*0.9,
                        line=dict(color="#6699BB", width=1.5),
                        fillcolor="rgba(0,0,0,0)", layer="below"))

            if grp:
                fig.add_annotation(x=0.12, y=yc+0.82,
                    text=f"D{grp[0]}–D{grp[-1]}",
                    showarrow=False, font={"size": 8, "color": DIM}, xanchor="left")

            lc_s = GREEN if load < 0.45 else ("orange" if load < 0.70 else RED)
            shp.append(dict(
                type="rect", x0=SRV_X0, y0=yc-0.55, x1=SRV_X1, y1=yc+0.55,
                fillcolor="#0c2a1a", line_color="#40a060", line_width=2))
            bf = SRV_X0 + (SRV_X1 - SRV_X0) * load
            shp.append(dict(
                type="rect", x0=SRV_X0+0.06, y0=yc-0.12,
                x1=bf-0.06, y1=yc+0.12,
                fillcolor=lc_s, line_color="rgba(0,0,0,0)"))
            fig.add_annotation(x=(SRV_X0+SRV_X1)/2, y=yc+0.30,
                text=f"S{j} {load:.0%}", showarrow=False,
                font={"color": "#a0d0b0", "size": 9, "family": "monospace"})
            fig.add_annotation(x=(SRV_X0+SRV_X1)/2, y=yc-0.33,
                text=f"{s.get('active_tasks', 0)} active",
                showarrow=False, font={"color": DIM, "size": 8})

            # edge → cloud connector
            shp.append(dict(
                type="line", x0=SRV_X1, y0=yc, x1=CLOUD_X0, y1=CLOUD_YC,
                line=dict(color="#5a3090", width=1.5, dash="dot"), layer="below"))

        fig.add_annotation(x=0.12, y=0.38,
            text="● model color  — edge  -- cloud  ○ local  ★ paper config",
            showarrow=False, font={"color": DIM, "size": 7}, xanchor="left")

        fig.update_layout(
            title={"text": "System Architecture — Lane View  (★ = paper config)",
                   "font": {"color": DIM, "size": 12}, "x": 0.02},
            shapes=shp)
        return fig

    def _reward_fig(rewards: List[float]) -> go.Figure:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=rewards, mode="lines", line={"color": GREEN, "width": 1.8},
            fill="tozeroy", fillcolor="rgba(0,204,150,0.12)",
            name="reward/step",
        ))
        fig.update_layout(
            paper_bgcolor=DARK, plot_bgcolor=DARK,
            margin={"l": 40, "r": 10, "t": 30, "b": 30},
            height=310,
            title={"text": "Reward / step", "font": {"color": DIM, "size": 13}, "x": 0.05},
            xaxis={"color": DIM, "gridcolor": BORDER},
            yaxis={"color": DIM, "gridcolor": BORDER},
        )
        return fig

    def _mix_bar(title: str, mix: Dict[str, float], color_map: Dict) -> go.Figure:
        labels = list(mix.keys())
        vals   = [mix[l] for l in labels]
        colors = [color_map.get(l, "#888") for l in labels]
        fig = go.Figure(go.Bar(
            x=vals, y=[""] * len(labels), orientation="h",
            marker_color=colors, text=[f"{v*100:.0f}%" for v in vals],
            textposition="inside",
        ))
        fig.update_layout(
            paper_bgcolor=DARK, plot_bgcolor=DARK,
            barmode="stack",
            margin={"l": 10, "r": 10, "t": 30, "b": 10}, height=160,
            title={"text": title, "font": {"color": DIM, "size": 12}, "x": 0.04},
            xaxis={"visible": False},
            yaxis={"visible": False},
        )
        return fig

    # ── callbacks ──────────────────────────────────────────────────────────────

    @app.callback(
        Output("interval", "disabled"),
        Output("interval", "interval"),
        Input("btn-start", "n_clicks"),
        Input("btn-pause", "n_clicks"),
        State("sl-speed", "value"),
        prevent_initial_call=True,
    )
    def _toggle_run(n_start, n_pause, speed):
        ctx = callback_context.triggered_id
        if ctx == "btn-start":
            with _lock:
                _state["running"] = True
            return False, speed
        with _lock:
            _state["running"] = False
        return True, speed

    @app.callback(
        Output("interval", "n_intervals"),
        Input("btn-step", "n_clicks"),
        prevent_initial_call=True,
    )
    def _manual_step(n):
        _step_once()
        return n

    @app.callback(
        Output("interval", "disabled", allow_duplicate=True),
        Input("btn-reset", "n_clicks"),
        State("dd-scenario", "value"),
        State("dd-policy",   "value"),
        prevent_initial_call=True,
    )
    def _reset(n, scenario, policy_name):
        with _lock:
            seed      = _state["seed"]
            max_steps = _state["max_steps"]
        _init_sim(scenario, policy_name, seed, max_steps)
        return True

    @app.callback(
        Output("interval", "disabled", allow_duplicate=True),
        Input("dd-scenario", "value"),
        Input("dd-policy",   "value"),
        prevent_initial_call=True,
    )
    def _on_change(scenario, policy_name):
        with _lock:
            seed      = _state["seed"]
            max_steps = _state["max_steps"]
        _init_sim(scenario, policy_name, seed, max_steps)
        return True

    @app.callback(
        Output("interval", "interval", allow_duplicate=True),
        Input("sl-speed", "value"),
        prevent_initial_call=True,
    )
    def _speed_change(v):
        return v

    # ── main update callback ───────────────────────────────────────────────────

    @app.callback(
        Output("graph-diagram",   "figure"),
        Output("graph-reward",    "figure"),
        Output("graph-model-mix", "figure"),
        Output("graph-offload-mix","figure"),
        Output("evt-log",         "children"),
        Output("kpi-latency",     "children"),
        Output("kpi-accuracy",    "children"),
        Output("kpi-deadline",    "children"),
        Output("kpi-fairness",    "children"),
        Output("kpi-reward",      "children"),
        Output("kpi-energy",      "children"),
        Output("kpi-step",        "children"),
        Output("lbl-status",      "children"),
        Output("lbl-status",      "style"),
        Input("interval",         "n_intervals"),
        Input("btn-step",         "n_clicks"),
        Input("btn-reset",        "n_clicks"),
        Input("dd-scenario",      "value"),
        Input("dd-policy",        "value"),
    )
    def _update(_n_int, _n_step, _n_reset, _sc, _pol):
        ctx = callback_context.triggered_id
        if ctx == "interval":
            with _lock:
                if _state["running"] and not _state["terminated"]:
                    pass  # step was already scheduled via interval
            _step_once()

        with _lock:
            info     = dict(_state["info"])
            rewards  = list(_state["rewards"])
            running  = _state["running"]
            term     = _state["terminated"]

        mm  = info.get("model_mix",    {mn: 0.0 for mn in MODEL_NAMES})
        om  = info.get("offload_mix",  {t: 0.0 for t in OFFLOAD_TARGETS})
        evs = info.get("event_log",    [])
        step = info.get("step", 0)
        ms   = info.get("max_steps", _state["max_steps"])

        diag  = _system_diagram(info)
        rplot = _reward_fig(rewards)
        mplot = _mix_bar("Model Mix",  mm, MODEL_CLR)
        oplot = _mix_bar("Offload Mix", om, OFF_CLR)

        evt_children = [
            html.Div(f"› {ev}", style={"marginBottom": "4px", "color": DIM})
            for ev in evs[:8]
        ] or [html.Div("No events yet", style={"color": DIM})]

        lat  = info.get("latency",          0)
        acc  = info.get("accuracy",         0)
        dead = info.get("deadline_success", 0)
        fair = info.get("fairness",         1)
        rew  = info.get("cumulative_reward",0)
        eng  = info.get("energy",           0)

        def _color(v, lo, hi, invert=False):
            good = v >= hi if not invert else v <= lo
            bad  = v <= lo if not invert else v >= hi
            return GREEN if good else (RED if bad else "#f0a500")

        lat_c  = _color(lat,  120, 60, invert=True)
        dead_c = _color(dead, 0.6, 0.85)
        fair_c = _color(fair, 0.6, 0.80)
        rew_c  = GREEN

        def _kv(v, fmt, color):
            return html.Span(fmt % v, style={"color": color})

        status = "DONE" if term else ("RUNNING" if running else "PAUSED")
        status_c = DIM if term else (GREEN if running else "#f0a500")
        status_style = {"fontSize": "13px", "fontWeight": "700", "color": status_c}

        return (
            diag, rplot, mplot, oplot,
            evt_children,
            _kv(lat,  "%.1f ms", lat_c),
            _kv(acc,  "%.3f",    FG),
            _kv(dead*100, "%.1f%%", dead_c),
            _kv(fair, "%.3f",    fair_c),
            _kv(rew,  "%.1f",    rew_c),
            _kv(eng*1000, "%.2f mJ", FG),
            html.Span(f"{step}/{ms}", style={"color": DIM}),
            status, status_style,
        )

    return app


# ── utilities ─────────────────────────────────────────────────────────────────

def _resolve_policy(name: str) -> str:
    return POLICY_ALIASES.get(name, name)


# ── entry point ────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MARL-IoTP browser backup Dash visualizer"
    )
    parser.add_argument("--scenario",  default="paper_default", choices=list(SCENARIOS))
    parser.add_argument("--policy",    default="coordinated",
                        help="Policy alias: random|greedy|nocom|coordinated|marl")
    parser.add_argument("--seed",      type=int, default=42)
    parser.add_argument("--steps",     type=int, default=200)
    parser.add_argument("--port",      type=int, default=8050)
    parser.add_argument("--host",      default="0.0.0.0")
    parser.add_argument("--debug",     action="store_true")
    return parser.parse_args()


def main() -> None:
    if _TESTING:
        print("MARL_TESTING=1 — skipping server, imports OK")
        return
    args = _parse_args()
    print(f"[MARL-IoTP] {DISCLAIMER}")
    print(f"[MARL-IoTP] Dash browser backup starting…")
    print(f"[MARL-IoTP] scenario={args.scenario}  policy={args.policy}"
          f"  seed={args.seed}  steps={args.steps}")
    print(f"[MARL-IoTP] Open: http://{args.host}:{args.port}/")
    app = _build_app(args)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
