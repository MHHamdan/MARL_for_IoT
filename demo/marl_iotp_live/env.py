"""
Gymnasium-style multi-agent environment for IoT edge orchestration.

Live illustrative Gymnasium-style simulator based on paper parameters
— not real-time neural-network execution and not live MAPPO training.

Public API (Gymnasium-compatible, no gymnasium dependency required):
    env = MarlIoTPEdgeEnv(config)
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(actions, attn)

Action format (simplified demo heuristic):
    list of (model_idx, offload_idx) tuples, one per device.
    model_idx   ∈ {0=MobileNet-Tiny, 1=MobileNet-Small,
                    2=MobileNet-Large, 3=ResNet-Edge}
    offload_idx ∈ {0=local, 1=edge, 2=cloud}

Paper action space (full CTDE MAPPO, not implemented in demo):
    Perception agent  : (model_idx, frame_rate ∈ [0.1, 1.0])
    Orchestration agent: (offload_target, rho_j ∈ [0,1], beta_j ∈ [0,1])
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── disclaimer ────────────────────────────────────────────────────────────────

DISCLAIMER = (
    "Live illustrative Gymnasium-style simulator based on paper parameters"
    " — not real-time neural-network execution and not live MAPPO training."
)

SCENARIO_LABEL_DISCLAIMER = (
    "Default and scalability settings follow the paper. "
    "Poor-channel and congestion modes are illustrative stress scenarios "
    "derived from the paper's channel/load model."
)

# ── paper-consistent physical constants ───────────────────────────────────────

# IoT device (paper Table I)
DEVICE_CPU_GHZ      = 1.5           # paper: 1.5 GHz
DEVICE_CPU_HZ       = DEVICE_CPU_GHZ * 1e9
DEVICE_POWER_W      = 0.200         # ≈200 mW processing power
DEVICE_BATTERY_MAH  = 5000          # paper: 5000 mAh
DEVICE_TX_POWER_DBM = 20.0          # paper: 20 dBm
DEVICE_TX_POWER_W   = 10 ** (DEVICE_TX_POWER_DBM / 10) / 1000   # 100 mW
DEVICE_QUEUE_CAP    = 10            # paper: queue capacity 10

# Edge server (paper Table I)
SERVER_CPU_GHZ      = 3.0           # paper: 3.0 GHz
SERVER_CPU_HZ       = SERVER_CPU_GHZ * 1e9
SERVER_CORES        = 8             # paper: 8 cores
SERVER_RAM_GB       = 16            # paper: 16 GB
SERVER_MAX_TASKS    = 10            # paper: 10 concurrent tasks

# Wireless channel model (paper — Rayleigh fading + distance-dependent path loss)
CH_PL0_DB           = 30.0          # path loss at d0
CH_D0_M             = 1.0           # reference distance (m)
CH_ALPHA            = 3.5           # path loss exponent
CH_BW_HZ            = 20e6          # bandwidth: 20 MHz
CH_N0_DBM           = -100.0        # total noise power (dBm)
CH_TX_PWR_DBM       = 20.0          # device transmit power (dBm) = DEVICE_TX_POWER_DBM
CH_BACKHAUL_MS      = 50.0          # fixed cloud backhaul latency (ms)
CH_CLOUD_RATE_BPS   = 100e6         # cloud uplink data rate (100 Mbps)

# Task / workload model (paper)
TASK_BASE_DATA_BITS     = 150e3 * 8     # 150 KB → bits
TASK_SCENE_CPLX_MEAN    = 1.0
TASK_SCENE_CPLX_STD     = 0.3
TASK_ARRIVAL_PROB       = 0.3           # paper: p = 0.3
EPISODE_STEPS           = 200           # paper: 200 time steps
STEP_DURATION_MS        = 100.0         # paper: 100 ms per step

# Reward formulation (paper)
W_LAT               = 0.4              # latency weight
W_ENG               = 0.3              # energy weight
W_ACC               = 0.3              # accuracy weight
DEADLINE_PENALTY    = 10.0             # lambda
T_MAX_MS            = 100.0            # normalization constant
E_REF_J             = 0.10             # energy normalization reference (J)

# MARL architecture constants (paper)
MSG_DIM             = 8               # learned message dimension
ATTN_HEADS          = 2               # multi-head attention heads
PERC_OBS_DIM        = 16              # perception agent observation dim
ORCH_OBS_DIM        = 32              # orchestration agent observation dim
ATTN_KEY_DIM        = 64              # d_k for attention

# Observation normalization ceiling for SNR
SNR_OBS_NORM        = 40.0            # normalize SNR to [0, 1] over 0–40 dB range

# ── model catalogue (paper Table II) ─────────────────────────────────────────

MODELS: Dict[str, Dict] = {
    "MobileNet-Tiny": {
        "accuracy":       0.65,
        "mflops":         50,
        "latency_factor": 0.3,
    },
    "MobileNet-Small": {
        "accuracy":       0.75,
        "mflops":         150,
        "latency_factor": 0.5,
    },
    "MobileNet-Large": {
        "accuracy":       0.85,
        "mflops":         300,
        "latency_factor": 0.8,
    },
    "ResNet-Edge": {
        "accuracy":       0.92,
        "mflops":         500,
        "latency_factor": 1.0,
    },
}

MODEL_NAMES:    List[str] = ["MobileNet-Tiny", "MobileNet-Small", "MobileNet-Large", "ResNet-Edge"]
OFFLOAD_TARGETS: List[str] = ["local", "edge", "cloud"]

# ── scenario definitions ──────────────────────────────────────────────────────
# scenario_type "paper"        → follows paper-reported experiment
# scenario_type "illustrative" → illustrative stress scenario derived from
#                                 the paper's channel/load model; NOT an
#                                 additional paper result

SCENARIOS: Dict[str, Dict] = {
    "paper_default": {
        "description": (
            "Paper default setup: N=20 devices, M=3 edge servers, one cloud server, "
            "moderate channel and load (follows paper Table IV default configuration)"
        ),
        "scenario_type":    "paper",
        "n_devices":         20,
        "n_edge_servers":     3,
        "base_server_load":   0.35,
        "d_range_m":         (30.0, 120.0),   # device–server distance → SNR via path-loss
        "deadline_ms":        200.0,
        "task_arrival_prob":  TASK_ARRIVAL_PROB,   # paper: 0.3
    },
    "paper_scalability_50": {
        "description": (
            "Paper scalability evaluation: 50 devices, M=3 edge servers, one cloud server "
            "(follows paper's 10–50 device scalability range)"
        ),
        "scenario_type":    "paper",
        "n_devices":         50,
        "n_edge_servers":     3,
        "base_server_load":   0.55,
        "d_range_m":         (30.0, 150.0),
        "deadline_ms":        200.0,
        "task_arrival_prob":  TASK_ARRIVAL_PROB,
    },
    "illustrative_poor_channel": {
        "description": (
            "[Illustrative stress scenario] Degraded SNR / Rayleigh fading conditions "
            "derived from the paper's path-loss model (alpha=3.5, larger device distances). "
            "NOT an additional paper-reported experiment."
        ),
        "scenario_type":    "illustrative",
        "n_devices":         20,
        "n_edge_servers":     3,
        "base_server_load":   0.40,
        "d_range_m":         (80.0, 250.0),   # farther devices → worse SNR
        "deadline_ms":        200.0,
        "task_arrival_prob":  TASK_ARRIVAL_PROB,
    },
    "illustrative_congestion": {
        "description": (
            "[Illustrative stress scenario] High edge-server load derived from the paper's "
            "server capacity and queue model. "
            "NOT an additional paper-reported experiment."
        ),
        "scenario_type":    "illustrative",
        "n_devices":         20,
        "n_edge_servers":     3,
        "base_server_load":   0.78,
        "d_range_m":         (30.0, 120.0),
        "deadline_ms":        200.0,
        "task_arrival_prob":  TASK_ARRIVAL_PROB,
    },
}


def assign_devices_to_servers(n_devices: int, n_servers: int) -> List[List[int]]:
    """
    Assign devices to edge servers as evenly as possible.

    Paper default (N=20, M=3) → [[0..6], [7..13], [14..19]] (counts: 7, 7, 6)
    Paper scalability (N=50, M=3) → [[0..16], [17..33], [34..49]] (counts: 17, 17, 16)
    """
    base  = n_devices // n_servers
    extra = n_devices % n_servers
    groups: List[List[int]] = []
    start = 0
    for s in range(n_servers):
        count = base + (1 if s < extra else 0)
        groups.append(list(range(start, start + count)))
        start += count
    return groups


# ── minimal space spec ────────────────────────────────────────────────────────

class _SpaceSpec:
    """Minimal Gymnasium-compatible space description."""
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)

    def __repr__(self) -> str:
        return f"SpaceSpec({self.__dict__})"


# ─────────────────────────────────────────────────────────────────────────────
# Environment
# ─────────────────────────────────────────────────────────────────────────────

class MarlIoTPEdgeEnv:
    """
    Gymnasium-compatible multi-agent environment for MARL-IoTP live demo.

    Paper system model:
        N = 20 IoT devices (default), M = 3 edge servers, 1 cloud server.
        Each device generates perception tasks with Bernoulli arrival p = 0.3.
        Rayleigh fading + distance-dependent path-loss wireless channel.
        Reward: r = -W_LAT*(T/T_max) - W_ENG*(E/E_ref) + W_ACC*A - lambda*1[T>D]

    Joint observation per step (simplified for demo heuristic):
        n_devices × 5  + n_edge_servers + 2  features
        (Paper: perception agent obs_dim=16; orchestration agent obs_dim=32)

    Action (simplified demo heuristic):
        (model_idx, offload_idx) per device.
        (Paper: perception agent selects model + frame_rate;
                orchestration agent selects offload_target + rho + beta)

    NOT real-time neural-network execution. NOT live MAPPO training.
    """

    metadata = {"render_modes": ["dict", "human"]}

    def __init__(self, config: Dict[str, Any]) -> None:
        cfg = dict(config)
        self.scenario_name:  str   = cfg.get("scenario_name", "paper_default")
        self.scenario_type:  str   = cfg.get("scenario_type", "paper")
        self.n_devices:      int   = cfg["n_devices"]
        self.n_edge_servers: int   = cfg["n_edge_servers"]
        self.base_load:      float = cfg["base_server_load"]
        self.d_range_m:      tuple = cfg.get("d_range_m", (30.0, 120.0))
        self.deadline_ms:    float = cfg["deadline_ms"]
        self.arrival_prob:   float = cfg["task_arrival_prob"]
        self.max_steps:      int   = cfg.get("max_steps", EPISODE_STEPS)
        self._init_seed:     int   = cfg.get("seed", 42)

        # Joint observation: 5 features per device + 1 per server + cloud_load + time
        n_obs = self.n_devices * 5 + self.n_edge_servers + 2
        self._obs_spec = _SpaceSpec(
            type="Box", shape=(n_obs,), low=0.0, high=1.0, dtype="float32",
        )
        self._act_spec = _SpaceSpec(
            type="MultiDiscrete",
            nvec=[len(MODEL_NAMES), len(OFFLOAD_TARGETS)] * self.n_devices,
            shape=(self.n_devices, 2),
        )

        # State (all initialised in reset())
        self._rng:           random.Random  = random.Random(self._init_seed)
        self._dev_dist:      List[float]    = []   # device–server distances (m)
        self._snr_mean:      List[float]    = []   # per-device SNR mean from path-loss
        self._snr:           List[float]    = []
        self._battery:       List[float]    = []
        self._queue:         List[int]      = []
        self._cpu_util:      List[float]    = []
        self._model:         List[str]      = []
        self._offload:       List[str]      = []
        self._attn:          List[float]    = []
        self._dev_reward:    List[float]    = []
        self._srv_load:      List[float]    = []
        self._srv_queue:     List[int]      = []
        self._cloud_load:    float          = 0.2
        self._step_count:    int            = 0
        self._cum_reward:    float          = 0.0
        self._cum_tasks:     int            = 0
        self._total_lat:     float          = 0.0
        self._total_acc:     float          = 0.0
        self._total_eng:     float          = 0.0
        self._total_dead:    int            = 0
        self._event_log:     List[str]      = []
        self._step_history:  List[Dict]     = []
        self._last_task_map:    Dict[int, Dict]      = {}
        self._last_srv_assigns: Dict[int, List[int]] = {}

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    @property
    def observation_space(self) -> _SpaceSpec:
        return self._obs_spec

    @property
    def action_space(self) -> _SpaceSpec:
        return self._act_spec

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            self._init_seed = seed
        self._rng = random.Random(self._init_seed)

        self._step_count = 0
        self._cum_reward = 0.0
        self._cum_tasks  = 0
        self._total_lat  = 0.0
        self._total_acc  = 0.0
        self._total_eng  = 0.0
        self._total_dead = 0
        self._event_log  = []
        self._step_history    = []
        self._last_task_map   = {}
        self._last_srv_assigns = {s: [] for s in range(self.n_edge_servers)}

        # Assign random distances to devices → derive per-device SNR mean
        d_lo, d_hi = self.d_range_m
        self._dev_dist  = [self._rng.uniform(d_lo, d_hi) for _ in range(self.n_devices)]
        self._snr_mean  = [self._path_loss_snr(d) for d in self._dev_dist]
        # Initialize actual SNR with small Rayleigh fading perturbation
        self._snr       = [
            max(1.0, min(55.0, m + self._rng.gauss(0, 3.0)))
            for m in self._snr_mean
        ]

        self._battery  = [
            self._rng.uniform(0.5, 1.0) for _ in range(self.n_devices)
        ]
        self._queue    = [0] * self.n_devices
        self._cpu_util = [self._rng.uniform(0.1, 0.35) for _ in range(self.n_devices)]
        self._model    = ["MobileNet-Small"] * self.n_devices
        self._offload  = ["edge"] * self.n_devices
        self._attn     = [1.0 / self.n_devices] * self.n_devices
        self._dev_reward = [0.0] * self.n_devices

        self._srv_load  = [
            max(0.05, min(0.95, self.base_load + self._rng.uniform(-0.05, 0.05)))
            for _ in range(self.n_edge_servers)
        ]
        self._srv_queue = [0] * self.n_edge_servers
        self._cloud_load = 0.2

        obs  = self._obs()
        info = self._info(step_results=[], events=[])
        return obs, info

    def step(
        self,
        action,
        attention_weights: Optional[List[float]] = None,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Advance the environment by one 100-ms time step.

        Args:
            action: list of (model_idx, offload_idx) per device.
            attention_weights: optional per-device weights (sum to 1.0).

        Returns:
            obs, reward, terminated, truncated, info
        """
        if attention_weights is not None and len(attention_weights) == self.n_devices:
            self._attn = list(attention_weights)

        actions = self._parse_action(action)

        # AR(1) Gauss-Markov channel update (alpha=0.9 per paper)
        for i in range(self.n_devices):
            fading_innov = self._rng.gauss(0, 3.0)
            self._snr[i] = max(1.0, min(55.0,
                0.9 * self._snr[i] + 0.1 * self._snr_mean[i] + fading_innov
            ))

        # Bernoulli task arrivals (p = 0.3 per paper)
        active = [
            i for i in range(self.n_devices)
            if self._rng.random() < self.arrival_prob
        ]

        # Least-loaded edge server for task placement
        best_srv  = min(range(self.n_edge_servers), key=lambda s: self._srv_load[s])
        best_load = self._srv_load[best_srv]

        step_results: List[Dict] = []
        events:       List[str]  = []
        total_reward              = 0.0

        for i in active:
            m_idx, o_idx = actions[i]
            name    = MODEL_NAMES[m_idx]
            offload = OFFLOAD_TARGETS[o_idx]
            model   = MODELS[name]

            # Scene complexity: N(1.0, 0.3) clipped to [0.5, 2.0] (paper)
            scene_cplx = max(0.5, min(2.0,
                self._rng.gauss(TASK_SCENE_CPLX_MEAN, TASK_SCENE_CPLX_STD)
            ))

            lat    = self._latency(model, offload, self._snr[i], best_load, scene_cplx)
            energy = self._energy(model, offload, self._snr[i], scene_cplx)
            met    = lat <= self.deadline_ms
            r      = self._reward(lat, model["accuracy"], energy, met)
            total_reward += r

            prev = self._model[i]
            self._model[i]    = name
            self._offload[i]  = offload
            self._queue[i]    = max(0, min(DEVICE_QUEUE_CAP,
                self._queue[i] - 1 + self._rng.randint(0, 1)
            ))
            self._battery[i]  = max(0.05, self._battery[i] - energy / 3.0)
            self._cpu_util[i] = (
                min(0.9, self._rng.uniform(0.3, 0.7)) if offload == "local"
                else self._rng.uniform(0.05, 0.25)
            )
            self._dev_reward[i] += r

            self._total_lat  += lat
            self._total_acc  += model["accuracy"]
            self._total_eng  += energy
            self._total_dead += 1 if met else 0
            self._cum_tasks  += 1

            if self._snr[i] < 8.0 and offload == "local":
                events.append(
                    f"Step {self._step_count+1}: poor SNR ({self._snr[i]:.1f} dB)"
                    f" → D{i} runs {name.split('-')[-1]} locally"
                )
            elif not met:
                events.append(
                    f"Step {self._step_count+1}: D{i} missed deadline"
                    f" ({lat:.0f} ms > {self.deadline_ms:.0f} ms)"
                )
            elif prev != name:
                events.append(
                    f"Step {self._step_count+1}: D{i} switched"
                    f" {prev.split('-')[-1]} → {name.split('-')[-1]}"
                )

            vis_srv = i % self.n_edge_servers if offload == "edge" else -1

            step_results.append({
                "device_id":        i,
                "model_name":       name,
                "offload":          offload,
                "latency_ms":       lat,
                "accuracy":         model["accuracy"],
                "energy_j":         energy,
                "met_deadline":     met,
                "reward":           r,
                "snr_db":           self._snr[i],
                "attention":        self._attn[i],
                "scene_complexity": scene_cplx,
                "assigned_server_id": vis_srv,
            })

        # Update server loads (exponential smoothing + task pressure)
        n_edge  = sum(1 for r in step_results if r["offload"] == "edge")
        n_cloud = sum(1 for r in step_results if r["offload"] == "cloud")
        for s in range(self.n_edge_servers):
            noise = self._rng.gauss(0, 0.02)
            delta = n_edge * 0.015 / self.n_edge_servers
            self._srv_load[s] = max(0.05, min(0.98,
                self._srv_load[s] * 0.92 + delta + noise
            ))
            # Illustrative congestion: enforce minimum server load
            if self.scenario_name == "illustrative_congestion":
                self._srv_load[s] = max(self._srv_load[s], 0.60)
        self._cloud_load = max(0.05, min(0.95,
            self._cloud_load * 0.95 + n_cloud * 0.008
        ))

        self._last_task_map    = {r["device_id"]: r for r in step_results}
        self._last_srv_assigns = {s: [] for s in range(self.n_edge_servers)}
        for r in step_results:
            sid = r.get("assigned_server_id", -1)
            if 0 <= sid < self.n_edge_servers:
                self._last_srv_assigns[sid].append(r["device_id"])

        if best_load > 0.75 and n_edge > 0:
            events.append(
                f"Step {self._step_count+1}: edge load {best_load:.0%}"
                f" → {n_edge} task(s) queued"
            )

        self._event_log   = (events + self._event_log)[:6]
        self._cum_reward += total_reward
        self._step_count += 1

        if step_results:
            n_s = len(step_results)
            s_l = sum(r["latency_ms"]  for r in step_results) / n_s
            s_a = sum(r["accuracy"]    for r in step_results) / n_s
            s_e = sum(r["energy_j"]    for r in step_results) / n_s
            s_d = sum(1 for r in step_results if r["met_deadline"]) / n_s
        else:
            s_l = s_a = s_e = s_d = 0.0

        mc: Dict[str, float] = {};  oc: Dict[str, float] = {}
        tot = max(len(step_results), 1)
        for r in step_results:
            mc[r["model_name"]] = mc.get(r["model_name"], 0) + 1
            oc[r["offload"]]    = oc.get(r["offload"], 0) + 1
        self._step_history.append({
            "step": self._step_count,
            "latency": s_l, "accuracy": s_a, "energy": s_e, "deadline": s_d,
            "reward": total_reward,
            "server_load": sum(self._srv_load) / self.n_edge_servers,
            "model_mix":   {k: v/tot for k, v in mc.items()},
            "offload_mix": {k: v/tot for k, v in oc.items()},
            "n_active":    len(step_results),
        })

        terminated = self._step_count >= self.max_steps
        obs  = self._obs()
        info = self._info(step_results=step_results, events=events)
        return obs, total_reward, terminated, False, info

    def render(self, mode: str = "dict") -> Dict:
        return self._info(step_results=[], events=[])

    def close(self) -> None:
        pass

    # ── public helpers ────────────────────────────────────────────────────────

    @property
    def server_loads(self) -> List[float]:
        return list(self._srv_load)

    # ── private ───────────────────────────────────────────────────────────────

    def _path_loss_snr(self, d_m: float) -> float:
        """
        SNR (dB) from distance using paper's Rayleigh fading + path-loss model.
        PL(d) = PL0 + 10*alpha*log10(d/d0)
        SNR = P_tx - PL(d) - N0
        """
        pl_db  = CH_PL0_DB + 10.0 * CH_ALPHA * math.log10(max(d_m, CH_D0_M) / CH_D0_M)
        rx_dbm = CH_TX_PWR_DBM - pl_db
        return rx_dbm - CH_N0_DBM    # N0 is total noise in the 20 MHz band

    def _channel_rate_bps(self, snr_db: float) -> float:
        """Shannon capacity C = B * log2(1 + SNR_linear)."""
        snr_lin = 10 ** (snr_db / 10.0)
        return CH_BW_HZ * math.log2(1.0 + snr_lin)

    def _obs(self) -> np.ndarray:
        vec: List[float] = []
        for i in range(self.n_devices):
            vec.extend([
                min(self._snr[i] / SNR_OBS_NORM, 1.0),        # SNR (0–40 dB → 0–1)
                min(self._queue[i] / DEVICE_QUEUE_CAP, 1.0),   # queue (0–10 → 0–1)
                self._battery[i],                               # battery (0–1)
                min(self._cpu_util[i], 1.0),                    # CPU utilization
                min(self._queue[i] / DEVICE_QUEUE_CAP, 1.0),   # urgency proxy
            ])
        for s in range(self.n_edge_servers):
            vec.append(self._srv_load[s])
        vec.append(self._cloud_load)
        vec.append(self._step_count / max(self.max_steps, 1))
        return np.array(vec, dtype=np.float32)

    def _info(self, step_results: List[Dict], events: List[str]) -> Dict:
        n_tasks    = max(self._cum_tasks, 1)
        hist_lat   = self._total_lat  / n_tasks
        hist_acc   = self._total_acc  / n_tasks
        hist_eng   = self._total_eng  / n_tasks
        hist_dead  = self._total_dead / n_tasks
        throughput = self._cum_tasks  / max(self._step_count, 1)

        vals = self._dev_reward
        s1   = sum(vals);  s2 = sum(v * v for v in vals)
        n_d  = self.n_devices
        fairness = (s1 ** 2 / (n_d * s2)) if s2 > 0.0 else 1.0

        mc: Dict[str, float] = {};  oc: Dict[str, float] = {}
        for h in self._step_history:
            for mn, frac in h["model_mix"].items():
                mc[mn] = mc.get(mn, 0.0) + frac
            for ot, frac in h["offload_mix"].items():
                oc[ot] = oc.get(ot, 0.0) + frac
        n_h = max(len(self._step_history), 1)
        model_mix   = {k: v / n_h for k, v in mc.items()}
        offload_mix = {k: v / n_h for k, v in oc.items()}

        if step_results:
            n_s = len(step_results)
            s_l = sum(r["latency_ms"]  for r in step_results) / n_s
            s_a = sum(r["accuracy"]    for r in step_results) / n_s
            s_e = sum(r["energy_j"]    for r in step_results) / n_s
            s_d = sum(1 for r in step_results if r["met_deadline"]) / n_s
            s_r = sum(r["reward"]      for r in step_results)
        else:
            s_l = s_a = s_e = s_d = s_r = 0.0

        device_table = []
        for i in range(self.n_devices):
            task = self._last_task_map.get(i, {})
            device_table.append({
                "id":                  i,
                "snr_db":              round(self._snr[i], 1),
                "battery":             round(self._battery[i], 2),
                "queue":               self._queue[i],
                "cpu_util":            round(self._cpu_util[i], 2),
                "model":               self._model[i],
                "offload":             self._offload[i],
                "attention":           round(self._attn[i], 5),
                "urgency":             round(min(self._queue[i] / DEVICE_QUEUE_CAP, 1.0), 2),
                "distance_m":          round(self._dev_dist[i], 1) if self._dev_dist else 0.0,
                # task-level fields
                "has_task":            i in self._last_task_map,
                "latency_ms":          round(task.get("latency_ms",   0.0), 2),
                "accuracy_val":        round(task.get("accuracy",     0.0), 4),
                "energy_j":            round(task.get("energy_j",     0.0), 6),
                "reward_contribution": round(task.get("reward",       0.0), 3),
                "met_deadline":        bool(task.get("met_deadline",  False)),
                "assigned_server_id":  task.get("assigned_server_id", -1),
                "scene_complexity":    round(task.get("scene_complexity", 0.0), 2),
            })

        server_table = []
        for s in range(self.n_edge_servers):
            assigned = list(self._last_srv_assigns.get(s, []))
            server_table.append({
                "id":               s,
                "load":             round(self._srv_load[s], 3),
                "cpu_load":         round(self._srv_load[s], 3),  # alias
                "queue":            self._srv_queue[s],
                "active_tasks":     len(assigned),
                "assigned_devices": assigned,
                "cpu_freq_ghz":     SERVER_CPU_GHZ,
                "cores":            SERVER_CORES,
                "max_tasks":        SERVER_MAX_TASKS,
            })

        cloud_server = {
            "n_servers":  1,
            "load":       round(self._cloud_load, 3),
            "backhaul_ms": CH_BACKHAUL_MS,
        }

        return {
            # Simulation state
            "step":          self._step_count,
            "max_steps":     self.max_steps,
            "device_table":  device_table,
            "server_table":  server_table,
            "cloud_server":  cloud_server,
            "cloud_load":    round(self._cloud_load, 3),
            "attention_weights": list(self._attn),
            # Step-level metrics
            "step_latency":          round(s_l, 2),
            "step_accuracy":         round(s_a, 4),
            "step_energy":           round(s_e, 6),
            "step_deadline_success": round(s_d, 4),
            "step_reward":           round(s_r, 3),
            "step_results":          step_results,
            # Cumulative / episode-average metrics
            "latency":          round(hist_lat,  2),
            "accuracy":         round(hist_acc,  4),
            "energy":           round(hist_eng,  6),
            "deadline_success": round(hist_dead, 4),
            "fairness":         round(fairness,  4),
            "throughput":       round(throughput, 3),
            "cumulative_reward": round(self._cum_reward, 2),
            # Distribution history
            "model_mix":        model_mix,
            "offload_mix":      offload_mix,
            "step_history":     self._step_history,
            # Events
            "event_log":        list(self._event_log[:5]),
            # Meta
            "scenario_name":    self.scenario_name,
            "scenario_type":    self.scenario_type,
            "n_devices":        self.n_devices,
            "n_edge_servers":   self.n_edge_servers,
            "n_cloud_servers":  1,
        }

    def _parse_action(self, action) -> List[Tuple[int, int]]:
        if action is None:
            return [(1, 1)] * self.n_devices
        if isinstance(action, np.ndarray):
            arr = action.reshape(self.n_devices, 2)
            return [(int(arr[i, 0]), int(arr[i, 1])) for i in range(self.n_devices)]
        result = []
        for a in action:
            if isinstance(a, (list, tuple)):
                result.append((int(a[0]), int(a[1])))
            else:
                result.append((int(a), 1))
        return result

    def _latency(
        self,
        model: Dict,
        offload: str,
        snr_db: float,
        srv_load: float,
        scene_cplx: float,
    ) -> float:
        """
        Compute task latency from paper-consistent physical model.

        Local:  T = (mflops × scene_cplx) / device_cpu (single-threaded)
        Edge:   T = tx_time(SNR) + compute(multi-core, load-dependent)
        Cloud:  T = tx_time(backhaul) + compute_time + CH_BACKHAUL_MS
        """
        mflops     = model["mflops"]
        data_bits  = TASK_BASE_DATA_BITS * scene_cplx

        if offload == "local":
            compute_s = mflops * 1e6 * scene_cplx / DEVICE_CPU_HZ
            jitter    = self._rng.gauss(0, 0.04) * compute_s
            return max(3.0, (compute_s + jitter) * 1000)

        # Channel throughput (Shannon)
        rate_bps = self._channel_rate_bps(snr_db)
        tx_ms    = (data_bits / rate_bps) * 1000

        if offload == "edge":
            # Multi-core server; queueing delay grows with load
            compute_ms = mflops * 1e6 * scene_cplx / (SERVER_CPU_HZ * SERVER_CORES) * 1000
            qf = 1.0 + 4.0 * srv_load ** 2
            jitter = self._rng.gauss(0, 1.5)
            return max(2.0, tx_ms + compute_ms * qf + jitter)

        # Cloud: fixed backhaul + cloud compute (same multi-core base as edge)
        tx_cloud_ms  = (data_bits / CH_CLOUD_RATE_BPS) * 1000
        compute_ms   = mflops * 1e6 * scene_cplx / (SERVER_CPU_HZ * SERVER_CORES) * 1000
        backhaul_jitter = self._rng.gauss(0, 5.0)
        return max(5.0, tx_cloud_ms + compute_ms + CH_BACKHAUL_MS + backhaul_jitter)

    def _energy(
        self,
        model: Dict,
        offload: str,
        snr_db: float,
        scene_cplx: float,
    ) -> float:
        """
        Compute energy consumption from paper-consistent physical model.

        Local:  E = P_device × compute_time  (processing power)
        Edge/Cloud: E = P_tx × tx_time       (transmission energy dominates)
        """
        mflops    = model["mflops"]
        data_bits = TASK_BASE_DATA_BITS * scene_cplx

        if offload == "local":
            compute_s = mflops * 1e6 * scene_cplx / DEVICE_CPU_HZ
            return max(1e-4, DEVICE_POWER_W * compute_s)

        if offload == "edge":
            rate_bps = self._channel_rate_bps(snr_db)
            tx_s     = data_bits / rate_bps
            return max(1e-4, DEVICE_TX_POWER_W * tx_s)

        # Cloud: longer transmission over backhaul
        tx_s = data_bits / CH_CLOUD_RATE_BPS
        return max(1e-4, DEVICE_TX_POWER_W * tx_s)

    @staticmethod
    def _reward(lat: float, acc: float, energy: float, met: bool) -> float:
        """
        Paper reward formula:
            r = -W_LAT*(T/T_max) - W_ENG*(E/E_ref) + W_ACC*A - lambda*1[T>D]

        where T_max=100ms (normalization), E_ref=0.1J, lambda=10.
        """
        return (
            -W_LAT * min(lat    / T_MAX_MS,  3.0)
            - W_ENG * min(energy / E_REF_J,  2.0)
            + W_ACC * acc
            - DEADLINE_PENALTY * (0.0 if met else 1.0)
        )
