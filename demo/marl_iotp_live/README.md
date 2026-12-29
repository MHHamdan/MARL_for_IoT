# MARL-IoTP Live Demo

**MARL-IoTP Live Demo: Perception-Aware Edge Orchestration**

> ⚠️ **Live illustrative simulator based on paper parameters — not real-time neural-network execution.**
> The MARL-IoTP-style policy is an attention-inspired coordination heuristic, not the full trained MAPPO model.

This demo accompanies the paper:

> *MARL-IoTP: Perception-Aware Multi-Agent Reinforcement Learning for IoT Edge Orchestration*

It demonstrates the core thesis:
> *"Perception is not only an AI task; in edge systems, perception is an operational decision."*

---

## Narrated walkthrough video

[`assets/marl_iotp_demo.mp4`](assets/marl_iotp_demo.mp4) — a 3.5-minute narrated tour rendered directly from this simulator by
[`scripts/render_marl_iotp_video.py`](../../scripts/render_marl_iotp_video.py).

---

## Demo modes

| Mode | When to use |
|---|---|
| **Local pygame visualizer** (`visualizer.py`) | **Best for conference** — full-screen 1600×900 animation, no browser needed |
| **Browser Dash app** (`dash_app.py`) | Remote access, projector driven from a browser tab |
| **Streamlit dashboard** (`app.py`) | Interactive multi-tab exploration with policy compare |
| **Terminal CLI** (`cli.py`) | Fallback — Wi-Fi is down, browser unavailable, or encoding issues |

---

## Recommended conference scenario

`illustrative_poor_channel` gives the clearest story:
- The coordinated policy shifts to **local execution + lighter models** when channel SNR is poor.
- This directly illustrates the paper's claim: perception model choice must be part of edge orchestration.
- In a 120-step run (seed 42) it has the lowest average latency: 25.3 ms vs 31.9 (NoCommunication), 46.0 (Greedy), 94.9 (Random).

`paper_scalability_50` gives the best **fairness** story:
- 50 devices competing for edge resources.
- Jain's Fairness Index separates coordinated from non-coordinated policies most clearly.
- In a 120-step run (seed 42): reward 123.7 vs −79.8 (NoCommunication) vs −195.2 (Greedy); fairness 0.89 vs 0.47 (NoCommunication).

---

## Quick start — local (no container)

```bash
pip install -r demo/marl_iotp_live/requirements.txt

# ── Mode 1: Local pygame window (recommended for conference) ─────────────────
PYTHONPATH=. python -m demo.marl_iotp_live.visualizer \
    --scenario illustrative_poor_channel --policy coordinated --fps 8 --seed 42 --steps 280

# or via helper script:
bash scripts/run_marl_iotp_visualizer.sh

# Keyboard controls:
#   Space  pause/resume   →  step once    R  reset
#   1-4    switch scenario  P  cycle policy  C  compare snapshot  Q  quit

# ── Mode 2: Browser Dash app (remote / projector) ────────────────────────────
PYTHONPATH=. python -m demo.marl_iotp_live.dash_app \
    --scenario illustrative_poor_channel --policy coordinated --seed 42 --port 8050
# then open http://localhost:8050  (or http://<your-ip>:8050)

# or via helper script:
MARL_HOST=172.24.50.21 bash scripts/run_marl_iotp_dash.sh

# ── Mode 3: Streamlit interactive dashboard ──────────────────────────────────
PYTHONPATH=. streamlit run demo/marl_iotp_live/app.py \
    --server.port 8502 --server.address 0.0.0.0

# ── Mode 4: Terminal CLI fallback ────────────────────────────────────────────
python -m demo.marl_iotp_live.cli --scenario illustrative_poor_channel --policy coordinated --steps 120 --seed 42 --plain
python -m demo.marl_iotp_live.cli --scenario illustrative_poor_channel --policy coordinated --steps 120 --seed 42 --live
python -m demo.marl_iotp_live.cli --scenario paper_scalability_50 --compare --steps 120 --seed 42 --plain
```

---

## Quick start — Podman container

### Build

```bash
git clone https://github.com/MHHamdan/MARL_for_IoT.git
cd MARL_for_IoT

podman build -f demo/marl_iotp_live/Containerfile -t marl-iotp-demo .
```

### Run — Streamlit dashboard

```bash
podman run --rm -p 8501:8501 marl-iotp-demo
# then open http://localhost:8501
```

### Run — bound to a specific IP (remote access)

```bash
podman run -d --name marl-iotp-live -p 172.24.50.21:8501:8501 marl-iotp-demo
# open http://172.24.50.21:8501 in local browser
```

### Run — terminal fallback (no browser needed)

```bash
# Coordinated policy, plain ASCII
podman run --rm marl-iotp-demo \
  python -m demo.marl_iotp_live.cli \
  --scenario illustrative_poor_channel --policy coordinated --steps 120 --seed 42 --plain

# Compare all 4 policies
podman run --rm marl-iotp-demo \
  python -m demo.marl_iotp_live.cli \
  --scenario paper_scalability_50 --compare --steps 120 --seed 42 --plain

# Animated Rich Live mode
podman run --rm -it marl-iotp-demo \
  python -m demo.marl_iotp_live.cli \
  --scenario illustrative_poor_channel --policy coordinated --steps 120 --seed 42 --live
```

### Helper scripts

```bash
bash scripts/build_marl_iotp_demo.sh
bash scripts/run_marl_iotp_demo.sh --mode web
bash scripts/run_marl_iotp_demo.sh --mode cli --scenario illustrative_poor_channel --steps 120 --seed 42
```

---

## Dashboard overview (A4-style compact layout)

```
┌─────────────────────────────────────────────────────────────────────────┐
│ 📡 MARL-IoTP Live Demo                               Step N/M  Status  │
│ "Perception is not only an AI task..."                [progress bar]   │
├──────────────┬──────────────────────────────┬──────────────────────────┤
│  SIDEBAR     │ System Diagram (Plotly)       │ Live KPIs               │
│  Scenario    │  Devices → Edge → Cloud       │  Latency / Accuracy      │
│  Policy      │  colour = model choice        │  Deadline / Fairness     │
│  Steps/Seed  │  line width = attention wt    │  Reward / Energy         │
│  Speed       │  bar = server load            │  [reward sparkline]      │
│  ▶ Run       │ "What to notice" box          │                          │
│  ↓ Step      ├──────────────────────────────┴──────────────────────────┤
│  ↺ Reset     │  [Model Mix] [Offload] [Attention] [Policy Compare]      │
│  ⏸ Pause    │  compact charts ~235px height                            │
│  Presenter   └──────────────────────────────────────────────────────────┤
│  script      │  disclaimer                                              │
└──────────────┴──────────────────────────────────────────────────────────┘
```

### Interactive controls

| Control | Action |
|---|---|
| **▶ Run** | Continuous simulation (stops at max steps) |
| **↓ Step** | Advance exactly 1 step |
| **↺ Reset** | Reset simulation (keeps scenario/seed) |
| **⏸ Pause** | Pause continuous run |
| **Speed** | Slow (2/tick) / Normal (5/tick) / Fast (15/tick) |
| **Scenario** | Switch scenario — auto-resets simulation |
| **Policy** | Switch live policy — auto-resets simulation |
| **▶ Run Full Comparison** | Runs all 4 policies (cached per scenario/seed) |

---

## Paper-consistent configuration

| Parameter | Value | Source |
|---|---|---|
| Default IoT devices N | 20 | Paper Table IV default |
| Edge servers M | 3 | Paper default |
| Cloud servers | 1 | Paper system model |
| Device CPU | 1.5 GHz | Paper Table I |
| Device battery | 5000 mAh | Paper Table I |
| Device Tx power | 20 dBm | Paper Table I |
| Device queue capacity | 10 | Paper Table I |
| Server CPU | 3.0 GHz | Paper Table I |
| Server cores | 8 | Paper Table I |
| Server RAM | 16 GB | Paper Table I |
| Server max concurrent tasks | 10 | Paper Table I |
| Channel bandwidth | 20 MHz | Paper channel model |
| Noise power N₀ | −100 dBm | Paper channel model |
| Path-loss exponent α | 3.5 | Paper channel model |
| Path-loss PL₀ at d₀=1m | 30 dB | Paper channel model |
| Task arrival probability p | 0.3 | Paper task model |
| Episode length | 200 steps × 100 ms | Paper training config |
| Base task data size | 150 KB | Paper task model |
| Scene complexity | N(1.0, 0.3) | Paper task model |
| Reward W_lat / W_eng / W_acc | 0.4 / 0.3 / 0.3 | Paper reward |
| Deadline penalty λ | 10 | Paper reward |
| T_max (normalization) | 100 ms | Paper reward |
| Learned message dimension | 8 | Paper architecture |
| Attention heads | 2 | Paper architecture |

**Perception models (paper Table II):**

| Model | Accuracy | Compute | Latency factor |
|---|---|---|---|
| MobileNet-Tiny  | 0.65 | 50 MFLOPS  | 0.3 |
| MobileNet-Small | 0.75 | 150 MFLOPS | 0.5 |
| MobileNet-Large | 0.85 | 300 MFLOPS | 0.8 |
| ResNet-Edge     | 0.92 | 500 MFLOPS | 1.0 |

---

## Demo scenario interpretation

| Scenario | Type | Devices | Description |
|---|---|---|---|
| `paper_default` | **Paper** | 20 | Follows paper's default N=20, M=3, one cloud server, moderate load |
| `paper_scalability_50` | **Paper** | 50 | Follows paper's 10–50 device scalability evaluation range |
| `illustrative_poor_channel` | Illustrative | 20 | Stress scenario derived from paper's Rayleigh/path-loss model with larger device distances. **Not a separate paper result.** |
| `illustrative_congestion` | Illustrative | 20 | Stress scenario derived from paper's edge server capacity model with elevated base load. **Not a separate paper result.** |

> `paper_default` and `paper_scalability_50` correspond to paper-reported experimental setups.
> `illustrative_poor_channel` and `illustrative_congestion` are live-demo stress cases that use the same physical model (path-loss α=3.5, queue cap=10, reward weights 0.4/0.3/0.3) but are not separately reported experiments in the paper.

---

## Policy descriptions

| Policy | Behaviour | Honest note |
|---|---|---|
| **Random** | Uniform random model + offload | Lower bound |
| **Greedy** | Always ResNet-Edge + edge | Highest accuracy, worst latency/energy under load |
| **NoCommunication (IPPO-like)** | Per-device heuristic, no inter-agent messages | Can match MARL-IoTP on reward in light scenarios |
| **MARL-IoTP-style Coordinated** | Attention-weighted coordination heuristic | Aims for balance — not max in any single metric |

> **MARL-IoTP-style is an illustrative heuristic, not the trained MAPPO model from the paper.**
> It exhibits qualitatively similar adaptive behaviour: lighter models under poor channel/high load,
> attention-weighted fairness, and load-aware offloading.

---

## 5-Minute Presenter Script

> **Setup**: Start the pygame visualizer before the talk:
> ```bash
> PYTHONPATH=. python -m demo.marl_iotp_live.visualizer \
>     --scenario illustrative_poor_channel --policy coordinated --fps 8 --seed 42 --steps 280
> ```
> Press **Space** to pause at any moment. Press **C** for the policy comparison table.

### Minute 0–1: The Coupled Decision

*"In traditional AI pipelines, perception model selection is a pure accuracy decision.
But on IoT edge devices, the choice is coupled with available compute resources, wireless channel quality, and server load."*

- Show the pygame window with `illustrative_poor_channel` running. Point to the device circle colours:
  **blue = Tiny, orange = Small, green = Large, purple = ResNet**.
- Explain the four models: Tiny (18ms local / 0.65 acc) → ResNet-Edge (160ms local / 0.92 acc).
- Point to arrow thickness — that is the attention weight. Thick = urgent device.
- "Choosing ResNet-Edge when the channel is poor and the server is overloaded is the wrong operational decision."

### Minute 1–2: Greedy Baseline

*"What happens if we always pick the highest-accuracy model?"*

- Press **P** to cycle to `Greedy`, or press **R** to reset then press **1-4** for scenario.
- Press **Space** to run. Watch: all devices → purple (ResNet), all arrows to edge.
- Point to the KPI panel: Deadline % drops, latency climbs.
- "Greedy achieves high accuracy but pays latency — the server is overloaded."

### Minute 2–3: No-Communication Baseline

*"What if each device makes a local decision independently, without coordination?"*

- Press **P** to cycle to `NoCommunication`. Press **R** then **Space**.
- Watch: devices make independent choices, attention weights are all equal (bottom strip).
- "Independent decisions miss global resource state — no load balancing."

### Minute 3–4: MARL-IoTP-Style Coordinated Policy

*"Now the devices broadcast their state — queue length, deadline urgency, channel SNR — and receive attention-weighted coordination signals."*

- Press **P** to cycle to `MARL-IoTP-style Coordinated`. Press **R** then **Space**.
- Watch: device colours shift to blue/orange (Tiny/Small) when SNR labels show low dB.
- Attention weights in the bottom strip become unequal — high-urgency devices get more.
- Press **C** for the policy comparison overlay → MARL-IoTP leads on Reward; Greedy leads on raw accuracy.
- "Balance across all metrics is the target — perception as an operational decision."

### Minute 4–5: Stress Test — Scalability

*"Does coordination hold under scale?"*

- Press **4** (scenario 4 = `paper_scalability_50`). Press **Space**.
- Show 5 grouped cluster cards (A–E, 10 devices each) with model-mix bars and offload %; server load bars vary.
- KPI panel: Jain's Fairness Index for MARL-IoTP stays above 0.8.
- Press **C** → compare table shows coordinated wins on Fairness vs Random/Greedy.
- "Without coordination, some devices are chronically under-served. The attention mechanism distributes resources fairly."

---

## Running tests

```bash
python -m pytest demo/marl_iotp_live/tests/ -q
```

114 tests covering the full Gymnasium-compatible interface:
- `env.reset()` returns `(obs: float32, info: dict)` with step=0
- `env.step()` returns `(obs, reward, terminated, truncated, info)` 5-tuple
- `terminated=True` at max_steps
- `observation_space.shape` matches obs shape; `action_space.shape` = `(n_devices, 2)`
- All required `info` dict keys present after reset and step
- `device_table` / `server_table` structure and field names
- Determinism: same seed → identical results across calls
- All 4 scenarios run without error
- All 4 policies: `act()` returns correct shapes, attn sums to 1.0
- Policy alias resolution via `make_policy()` (7 aliases)
- Greedy always picks ResNet-Edge + edge
- MARL-IoTP beats Random on cumulative reward (paper_default)
- Congestion forces lighter model selection (lower avg MFLOPs)
- Fairness ∈ [0, 1] for all policies
- No torch/tensorflow imported
- CLI `--plain`: runs, no Unicode box chars, MODEL DISTRIBUTION header
- CLI `--compare`: all 4 policy names in output
- CLI `--live --plain`: runs without error
- Module imports clean (no circular, no missing)
- Phase 8 enriched `device_table` fields: `has_task`, `latency_ms`, `accuracy_val`, `energy_j`, `reward_contribution`, `met_deadline`, `assigned_server_id`
- Phase 8 enriched `server_table` fields: `active_tasks`, `assigned_devices`, `cpu_load` alias
- `visualizer` import with `MARL_TESTING=1` guard (no window opened)
- `dash_app` import with `MARL_TESTING=1` guard (no server started)
- `env.step()` changes step counter, cumulative reward, and obs
- `assign_devices_to_servers(N, M)` produces exactly N device IDs, no duplicates
- Paper Default device_table has all 20 IDs present with no duplicates
- Paper Scalability 50 device_table has all 50 IDs present
- Scenario type field (`scenario_type`) propagated correctly through info dict

---

## Visualization mapping to the paper

### Paper Default (N=20, M=3) — Lane View

The Dash system diagram shows **3 horizontal lanes**, one per edge server:

```
Lane 0:  D0–D6   (7 devices) ──→  Edge Server 0  ··→  Cloud
Lane 1:  D7–D13  (7 devices) ──→  Edge Server 1  ··→  Cloud
Lane 2:  D14–D19 (6 devices) ──→  Edge Server 2  ··→  Cloud
```

- Device grouping follows `assign_devices_to_servers(20, 3)` → [7, 7, 6]
- All 20 devices visible as labelled circles coloured by selected perception model
- Arrow colour: **green solid** = edge offload, **red dashed** = cloud, **blue loop** = local
- Count badge: `★ 20 IoT devices · 3 edge servers · 1 cloud`
- `★` marks paper-aligned configuration; `▲` marks illustrative stress scenarios

### Paper Scalability 50 (N=50) — Grouped Cluster View

Drawing 50 individual circles is unreadable at conference scale. The diagram instead shows **5 cluster cards** (Groups A–E, 10 devices each):

```
Group A: D0–D9   ──→  Edge S0
Group B: D10–D19 ──→  Edge S0
Group C: D20–D29 ──→  Edge S1
Group D: D30–D39 ──→  Edge S1
Group E: D40–D49 ──→  Edge S2
```

Each card displays:
- **Model mix colour bar** (MobileNet-Tiny/Small/Large/ResNet-Edge proportions)
- **Model % breakdown** and **offload % breakdown** (local/edge/cloud)
- **Average SNR** and **average queue pressure** Q̄

Count badge: `★ 50 IoT devices · 5 groups of 10 · scalability scenario`

### Illustrative stress scenarios (N=20)

Use the same lane layout as Paper Default but with `▲` marker instead of `★` to indicate they are not additional paper-reported results — they are derived stress cases.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| **Port 8501 in use** | `podman run --rm -p 8502:8501 marl-iotp-demo` then open `localhost:8502` |
| **Browser not available** | Use CLI: `python -m demo.marl_iotp_live.cli --scenario illustrative_poor_channel --steps 120 --plain` |
| **Terminal shows garbled boxes** | Add `--plain` flag to CLI — uses ASCII `+`, `-`, `=`, `#` only |
| **Import error outside container** | Run from repo root: `PYTHONPATH=. streamlit run demo/marl_iotp_live/app.py` |
| **Docker instead of Podman** | Replace `podman` with `docker` in all commands |
| **Simulation looks too fast** | Set Speed to `Slow (2)` in sidebar |
| **Dashboard scrolls too much** | Use the compact sidebar controls; all content fits ~1 screen at 1280×800 |
| **Policy Compare is slow** | Results are cached per scenario/seed — only computes once |

---

## File structure

```
demo/marl_iotp_live/
├── __init__.py
├── env.py            # MarlIoTPEdgeEnv — Gymnasium-compatible environment
│                     #   reset(seed) → (obs, info)
│                     #   step(action, attn) → (obs, reward, terminated, truncated, info)
├── policies.py       # RandomPolicy, GreedyPolicy, NoCommunicationPolicy,
│                     #   CoordinatedMARLIoTPPolicy  (act(obs, info) API)
├── sim.py            # Thin wrappers: create_env_from_scenario, run_episode,
│                     #   run_policy_comparison
├── visualizer.py     # Local pygame visualizer (1600×900, keyboard controls)
├── dash_app.py       # Browser Dash backup (dcc.Interval, threading.Lock)
├── app.py            # Streamlit dashboard (compact interactive, Gymnasium-backed)
├── cli.py            # Terminal CLI (--policy alias, --live, --compare, --plain)
├── metrics.py        # EpisodeMetrics, TaskResult, compute_reward (unchanged)
├── requirements.txt  # numpy, plotly, streamlit, rich, pygame, dash
├── Containerfile     # Podman/Docker image
├── tests/
│   ├── __init__.py
│   └── test_demo.py  # 114 tests (Gymnasium API + CLI + Phase 8 + paper-consistency + viz)
└── README.md

scripts/
├── render_marl_iotp_video.py      # narrated explainer video (headless pygame + TTS)
├── build_marl_iotp_demo.sh
├── run_marl_iotp_demo.sh
├── run_marl_iotp_visualizer.sh   # pygame demo launcher
└── run_marl_iotp_dash.sh         # Dash browser backup launcher
```

---

## Paper reference

```bibtex
@inproceedings{hamdan2026marliotp,
  title={MARL-IoTP: Heterogeneous Multi-Agent Learning for Perception-Aware Edge Orchestration},
  author={Hamdan, Mohammed and Bali, Ahmed and Ghaleb, Fares and Cheriet, Mohamed},
  booktitle={International Conference on Pattern Recognition and Artificial Intelligence (ICPRAI)},
  year={2026},
  publisher={Springer}
}
```
