# MARL-IoTP: Heterogeneous Multi-Agent Learning for Perception-Aware Edge Orchestration

A heterogeneous multi-agent reinforcement learning framework that jointly optimizes **perception model selection at IoT devices** and **compute orchestration at edge servers**, coordinated through learned inter-agent communication.

> **Core idea:** on an IoT edge network, perception is not only an AI task — choosing *which* model runs *where* is an operational decision coupled to compute, channel quality and server load.

---

## ▶ Watch the live simulation (3 min, narrated in the author's voice)

<p align="center">
  <a href="demo/marl_iotp_live/assets/marl_iotp_demo.mp4">
    <img src="demo/marl_iotp_live/assets/marl_iotp_demo_preview.gif" alt="MARL-IoTP live simulation: IoT devices pick perception models and offload targets under a poor wireless channel" width="900">
  </a>
  <br>
  <em>Click the preview for the full narrated video
  (<a href="demo/marl_iotp_live/assets/marl_iotp_demo.mp4">MP4</a>).
  Device colour = chosen model · line = where the task runs · line width = attention weight.</em>
</p>

The video walks through the problem, the contribution, and four live runs of the simulator in [`demo/marl_iotp_live/`](demo/marl_iotp_live/): the coordinated policy under a poor wireless channel, the greedy baseline, a 50-device scalability run, and a side-by-side policy comparison. It is rendered straight from the simulator by [`scripts/render_marl_iotp_video.py`](scripts/render_marl_iotp_video.py), so every number on screen comes from the code.

---

## Contribution at a glance

| # | Contribution | What it does |
|---|---|---|
| 1 | **Heterogeneous agents** | *Perception agents* (IoT devices) choose a perception model and an offload target (local / edge / cloud); *orchestration agents* (edge servers) allocate compute and bandwidth. Each role has its own observation and action space. |
| 2 | **Learned communication** | Devices emit learned **8-dim messages**; servers aggregate a variable number of them with **2-head attention**, so urgent devices (tight deadline, long queue, weak channel) get more weight. |
| 3 | **CTDE with MAPPO** | A centralised critic sees everything during training; at deployment every agent acts only on its local observation and received messages. |
| 4 | **Live simulator + demo** | A Gymnasium-compatible simulator with the paper's parameters, four policies, and four front-ends (pygame, Dash, Streamlit, terminal) for showing the idea live. |

<p align="center">
  <img src="docs/system_architecture.png" alt="MARL-IoTP architecture: IoT perception agents, edge orchestration agents, multi-head attention, centralised critic" width="760">
</p>

```mermaid
flowchart LR
    subgraph Devices["IoT devices — perception agents"]
        D1["Device i<br/>obs: queue, deadline, SNR, battery"]
    end
    subgraph Edge["Edge servers — orchestration agents"]
        A["2-head attention<br/>over device messages"] --> O["Allocate CPU / bandwidth"]
    end
    D1 -- "8-dim learned message" --> A
    D1 -- "action: model ∈ {Tiny, Small, Large, ResNet}<br/>+ target ∈ {local, edge, cloud}" --> ENV[(IoT–edge environment)]
    O --> ENV
    ENV -- "reward: latency 0.4 · energy 0.3 · accuracy 0.3<br/>− 10 × deadline miss" --> C["Centralised critic<br/>(training only)"]
```

---

## Key results (paper, trained MAPPO model)

| Method | Reward | Latency (ms) | Accuracy | Deadline violations |
|---|---|---|---|---|
| Random | -1500.2 | 210.5 | 35.1% | 45.8 |
| Greedy | -950.4 | 168.2 | 55.8% | 28.4 |
| IPPO | -680.5 | 142.8 | 72.3% | 18.2 |
| MADDPG | -520.3 | 125.4 | 78.5% | 12.8 |
| **MARL-IoTP** | **-403.7** | **100.9** | **90.4%** | **0** |

**Ablations:** learned communication **+38%** reward · attention **+22%** over mean pooling · keeps **78.5%** accuracy at 50 devices (5× scale).

---

## Live simulation

The simulator in [`demo/marl_iotp_live/`](demo/marl_iotp_live/) makes the coupled decision visible. Each step, every device picks a model and a target; the environment computes Shannon-capacity transmission time, local/edge compute time, queueing, energy and accuracy, then the reward.

### Measured in the simulator (seed 42, 120 steps)

Reproduce with `python -m demo.marl_iotp_live.cli --scenario <name> --compare --steps 120 --seed 42 --plain`.

**`paper_scalability_50`** — 50 devices compete for 3 edge servers:

| Policy | Reward | Latency (ms) | Deadlines met | Jain's fairness | Sim. accuracy |
|---|---|---|---|---|---|
| Random | -2346.6 | 88.6 | 88.3% | 0.76 | 0.790 |
| Greedy (always ResNet + edge) | -195.2 | 92.5 | 99.9% | 0.73 | **0.920** |
| No communication (IPPO-like) | -79.8 | 76.4 | 100% | 0.47 | 0.882 |
| **MARL-IoTP-style coordinated** | **123.7** | **37.6** | **100%** | **0.89** | 0.746 |

**`illustrative_poor_channel`** — 20 devices, long distances, weak SNR:

| Policy | Reward | Latency (ms) | Deadlines met | Jain's fairness | Sim. accuracy |
|---|---|---|---|---|---|
| Random | -1060.4 | 94.9 | 86.5% | 0.82 | 0.798 |
| Greedy | 61.2 | 46.0 | 100% | 0.90 | **0.920** |
| No communication | **78.5** | 31.9 | 100% | **0.96** | 0.818 |
| **MARL-IoTP-style coordinated** | 77.4 | **25.3** | 100% | 0.91 | 0.728 |

**Reading the numbers.** Under contention (50 devices), coordination wins clearly: highest reward, latency cut by ~60% vs. greedy, and fairness held at 0.89 while uncoordinated agents fall to 0.47. Under a weak channel with spare capacity, the coordinated policy gets the lowest latency by moving low-SNR devices to light, local models, and ties no-communication on reward. In both, it gives up some raw accuracy to keep the whole system fast and fair, which is the trade-off the reward is designed around.

> **Scope:** the live demo uses the paper's physical parameters, but its coordinated policy is an **attention-inspired heuristic**, not the trained MAPPO network. The paper's numbers above come from the trained model in `training/` and `algorithms/`.

### Scenarios and policies

| Scenario | Devices | What it shows |
|---|---|---|
| `paper_default` | 20 | Paper default setting (N=20, M=3, 1 cloud) |
| `paper_scalability_50` | 50 | Paper scalability range; fairness under contention |
| `illustrative_poor_channel` | 20 | Stress case: weak links push devices to light local models |
| `illustrative_congestion` | 20 | Stress case: busy edge servers push lighter models |

| Policy | Behaviour |
|---|---|
| Random | Uniform random model + target (lower bound) |
| Greedy | Always ResNet-Edge, always offload to edge |
| NoCommunication | Per-device heuristic, no messages (IPPO-like) |
| MARL-IoTP-style Coordinated | Attention-weighted, load- and channel-aware coordination |

### Run it

```bash
pip install -r demo/marl_iotp_live/requirements.txt

# pygame window (1600×900) — Space pause · → step · R reset · 1-4 scenario · P policy · C compare · Q quit
bash scripts/run_marl_iotp_visualizer.sh

# browser dashboard (Dash) on http://localhost:8050
bash scripts/run_marl_iotp_dash.sh

# Streamlit dashboard
PYTHONPATH=. streamlit run demo/marl_iotp_live/app.py

# terminal, no GUI needed
python -m demo.marl_iotp_live.cli --scenario paper_scalability_50 --compare --steps 120 --seed 42 --plain

# container (Podman or Docker)
bash scripts/build_marl_iotp_demo.sh && podman run --rm -p 8501:8501 marl-iotp-demo

# tests (114)
python -m pytest demo/marl_iotp_live/tests/ -q
```

Re-render the narrated video (uses ElevenLabs when `ELEVENLABS_API_KEY` is set, otherwise `edge-tts`):

```bash
PYTHONPATH=. python scripts/render_marl_iotp_video.py
```

See [`demo/marl_iotp_live/README.md`](demo/marl_iotp_live/README.md) for the presenter script, dashboard layout and troubleshooting.

---

## Repository structure

```
MARL_for_IoT/
├── configs/            # YAML configs (default, mappo, maddpg)
├── envs/               # Training environment: iot_env, edge_server, network_model, perception_task
├── agents/             # perception_agent, orchestration_agent, communication
├── algorithms/         # mappo (main), maddpg, baselines, networks, buffer
├── training/           # train.py
├── evaluation/         # evaluate.py, run_baselines.py
├── experiments/        # paper reproduction: main, baselines, ablation, scalability
├── demo/marl_iotp_live/ # live simulator + pygame / Dash / Streamlit / CLI front-ends + tests
├── scripts/            # train/evaluate/reproduce + demo launchers + video renderer
├── results/            # experiment outputs
├── figures/            # figure generation + paper figures
└── docs/               # architecture and result figures
```

## Installation

```bash
git clone https://github.com/MHHamdan/MARL_for_IoT.git
cd MARL_for_IoT
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -e .    # optional
```

Requires Python 3.8+, PyTorch 2.0+ (CUDA 11.7+ for GPU training), NumPy, Gymnasium, PyYAML, Matplotlib.

## Training and evaluation

```bash
# Train (20 devices, 3 servers by default)
python training/train.py --config configs/mappo.yaml

# Custom setting
python training/train.py --config configs/mappo.yaml \
    --num_devices 30 --num_servers 4 --episodes 5000 --seed 42

# Evaluate and compare baselines
python evaluation/evaluate.py --checkpoint results/checkpoints/best_model/
python evaluation/run_baselines.py

# Reproduce all paper experiments
bash scripts/reproduce_all.sh
```

## Environment details

| IoT device | | Edge server | |
|---|---|---|---|
| CPU | 1.5 GHz ARM | CPU | 3.0 GHz, 8 cores |
| Battery | 5000 mAh | Memory | 16 GB |
| Tx power | 20 dBm | Max concurrent tasks | 10 |
| Max queue | 10 tasks | | |

| Perception model | Accuracy | Latency factor | FLOPs (M) |
|---|---|---|---|
| MobileNet-Tiny | 65% | 0.3 | 50 |
| MobileNet-Small | 75% | 0.5 | 150 |
| MobileNet-Large | 85% | 0.8 | 300 |
| ResNet-Edge | 92% | 1.0 | 500 |

**Network:** 20 MHz bandwidth, path-loss exponent 3.5 (urban), Rayleigh fading.

**Tasks:** video-frame inference workloads, ~150 KB base size scaled by scene complexity N(1.0, 0.3); compute derived from model FLOPs; deadlines inversely proportional to frame rate.

**Perception accuracy** is taken from published MobileNet/EfficientNet benchmarks with stochastic variation from scene complexity and allocated resources; models are not executed, which isolates the MARL optimisation from any specific model implementation.

**Latency** is computed from first principles: Shannon-capacity transmission, cycles ÷ allocated CPU frequency, and queueing from server load.

## Configuration

Key hyperparameters in `configs/mappo.yaml`:

```yaml
gamma: 0.99            # discount
gae_lambda: 0.95
clip_epsilon: 0.2
lr: 0.0003
ppo_epochs: 10
hidden_dim: 128
message_dim: 8         # learned communication
attention_heads: 2
reward_weights:
  latency: 0.4
  energy: 0.3
  accuracy: 0.3
```

## Scope and extensions

- **Current scope:** simulation-based, physics-based networking and compute models, tested up to 50 devices and 5 edge servers.
- **Possible extensions:** real perception models (TensorFlow Lite, ONNX Runtime), hardware-in-the-loop with real IoT devices, other channel models (Rician, 5G NR).

## Citation

```bibtex
@inproceedings{hamdan2026marliotp,
  title={MARL-IoTP: Heterogeneous Multi-Agent Learning for Perception-Aware Edge Orchestration},
  author={Hamdan, Mohammed and Bali, Ahmed and Ghaleb, Fares and Cheriet, Mohamed},
  booktitle={International Conference on Pattern Recognition and Artificial Intelligence (ICPRAI)},
  year={2026},
  publisher={Springer}
}
```

## References

- [MAPPO](https://arxiv.org/abs/2103.01955) — Multi-Agent PPO
- [MADDPG](https://arxiv.org/abs/1706.02275) — Multi-Agent DDPG
- [MobileNets](https://arxiv.org/abs/1704.04861) — Efficient CNNs

## License

MIT License. For questions, please open a GitHub issue.
