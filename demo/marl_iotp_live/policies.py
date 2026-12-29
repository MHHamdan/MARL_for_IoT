"""
Policy implementations for the MARL-IoTP live demo.

Gymnasium-compatible API (no gymnasium dependency required):
    policy = make_policy("coordinated", seed=42)
    policy.reset(seed=42)
    actions, attn = policy.act(obs, info)
    # actions : list[(model_idx: int, offload_idx: int)]
    #           model_idx   ∈ {0=Tiny, 1=Small, 2=Large, 3=ResNet}
    #           offload_idx ∈ {0=local, 1=edge, 2=cloud}
    # attn    : list[float]  summing to 1.0

CLI aliases (--policy flag):
    random, greedy, nocom / nocomm / ippo, coordinated / marl
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from demo.marl_iotp_live.env import MODEL_NAMES, OFFLOAD_TARGETS

# ── name tables ───────────────────────────────────────────────────────────────

POLICY_ALIASES: Dict[str, str] = {
    "random":      "Random",
    "greedy":      "Greedy",
    "nocom":       "NoCommunication",
    "nocomm":      "NoCommunication",
    "ippo":        "NoCommunication",
    "coordinated": "MARL-IoTP-style Coordinated",
    "marl":        "MARL-IoTP-style Coordinated",
}

POLICY_ORDER: List[str] = [
    "Random",
    "Greedy",
    "NoCommunication",
    "MARL-IoTP-style Coordinated",
]

# Kept for old imports.
ALL_POLICIES: Dict[str, str] = {n: n for n in POLICY_ORDER}


# ── helpers ───────────────────────────────────────────────────────────────────

def _n_dev(obs: np.ndarray, info: Optional[Dict]) -> int:
    if info and "n_devices" in info:
        return int(info["n_devices"])
    return max(1, len(obs) // 5)


def _n_srv(info: Optional[Dict]) -> int:
    if info and "n_edge_servers" in info:
        return int(info["n_edge_servers"])
    return 3


def _uniform(n: int) -> List[float]:
    return [1.0 / n] * n


def _norm(w: List[float]) -> List[float]:
    s = sum(w)
    if s < 1e-9:
        return _uniform(len(w))
    return [v / s for v in w]


def _dev_obs(obs: np.ndarray, i: int) -> Tuple[float, float, float, float, float]:
    """Return (snr_norm, queue_norm, battery, cpu_util, urgency).
    snr_norm is normalized over 0–40 dB (SNR_OBS_NORM=40)."""
    s = i * 5
    return (float(obs[s]), float(obs[s+1]), float(obs[s+2]),
            float(obs[s+3]), float(obs[s+4]))


def _best_srv_load(obs: np.ndarray, info: Optional[Dict]) -> Tuple[float, float]:
    """Return (best_edge_load, cloud_load)."""
    if info and "server_table" in info:
        loads = [s["load"] for s in info["server_table"]]
        best = min(loads) if loads else 0.5
        cloud = float(info.get("cloud_load", 0.3))
        return best, cloud
    n = _n_dev(obs, info)
    ns = _n_srv(info)
    start = n * 5
    srv = [float(obs[start + s]) for s in range(ns) if start + s < len(obs)]
    best = min(srv) if srv else 0.5
    cloud = float(obs[start + ns]) if start + ns < len(obs) else 0.3
    return best, cloud


# ── base class ────────────────────────────────────────────────────────────────

class _BasePolicy:
    name: str = "Policy"

    def reset(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)

    def act(
        self, obs: np.ndarray, info: Optional[Dict] = None,
    ) -> Tuple[List[Tuple[int, int]], List[float]]:
        raise NotImplementedError


# ── Random ────────────────────────────────────────────────────────────────────

class RandomPolicy(_BasePolicy):
    name = "Random"

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._rng = random.Random(seed)

    def act(
        self, obs: np.ndarray, info: Optional[Dict] = None,
    ) -> Tuple[List[Tuple[int, int]], List[float]]:
        n = _n_dev(obs, info)
        actions = [
            (self._rng.randint(0, len(MODEL_NAMES) - 1),
             self._rng.randint(0, len(OFFLOAD_TARGETS) - 1))
            for _ in range(n)
        ]
        return actions, _uniform(n)


# ── Greedy ────────────────────────────────────────────────────────────────────

class GreedyPolicy(_BasePolicy):
    """Always ResNet-Edge + edge. Highest accuracy, ignores cost/load."""
    name = "Greedy"

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        pass

    def act(
        self, obs: np.ndarray, info: Optional[Dict] = None,
    ) -> Tuple[List[Tuple[int, int]], List[float]]:
        n = _n_dev(obs, info)
        resnet = MODEL_NAMES.index("ResNet-Edge")
        edge   = OFFLOAD_TARGETS.index("edge")
        return [(resnet, edge)] * n, _uniform(n)


# ── NoCommunication (IPPO-like) ───────────────────────────────────────────────

class NoCommunicationPolicy(_BasePolicy):
    """Per-device reactive heuristic; no inter-agent coordination."""
    name = "NoCommunication"

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._rng = random.Random(seed)

    def act(
        self, obs: np.ndarray, info: Optional[Dict] = None,
    ) -> Tuple[List[Tuple[int, int]], List[float]]:
        n = _n_dev(obs, info)
        actions: List[Tuple[int, int]] = []
        for i in range(n):
            snr_norm, queue_norm, battery, cpu_util, urgency = _dev_obs(obs, i)
            snr_db = snr_norm * 40.0   # SNR_OBS_NORM = 40 dB

            if snr_db < 8.0:               # very poor channel
                m = 0                      # Tiny
            elif snr_db < 12.0 or battery < 0.25:
                m = 1                      # Small
            elif battery > 0.6 and urgency < 0.4:
                m = 3                      # ResNet
            else:
                m = 2                      # Large

            if snr_db < 6.0:
                o = 0                      # local
            elif cpu_util > 0.70:
                o = 2                      # cloud
            else:
                o = 1                      # edge

            actions.append((m, o))
        return actions, _uniform(n)


# ── MARL-IoTP-style Coordinated ───────────────────────────────────────────────

class CoordinatedMARLIoTPPolicy(_BasePolicy):
    """
    Attention-inspired coordination heuristic.

    Devices broadcast (queue_length, deadline_urgency, SNR); the coordinator
    assigns attention weights and steers each device's model + offload decision
    toward the global objective (fairness + deadline + energy balance).

    This is an illustrative heuristic, NOT the trained MAPPO model from the paper.
    """
    name = "MARL-IoTP-style Coordinated"

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._rng = random.Random(seed)

    def act(
        self, obs: np.ndarray, info: Optional[Dict] = None,
    ) -> Tuple[List[Tuple[int, int]], List[float]]:
        n = _n_dev(obs, info)
        best_load, cloud_load = _best_srv_load(obs, info)

        # Attention: urgency + queue pressure + poor channel
        raw_attn = []
        feats = []
        for i in range(n):
            snr_norm, queue_norm, battery, cpu_util, urgency = _dev_obs(obs, i)
            w = urgency * 0.35 + queue_norm * 0.35 + max(0.0, 1.0 - snr_norm) * 0.30
            raw_attn.append(max(w, 0.01))
            feats.append((snr_norm, snr_norm * 40.0, battery, cpu_util, urgency))

        attn = _norm(raw_attn)
        actions: List[Tuple[int, int]] = []

        for i in range(n):
            snr_norm, snr_db, battery, cpu_util, urgency = feats[i]
            da = attn[i]

            # Model: lighter under poor channel or congested servers
            if snr_db < 8.0 or best_load > 0.80:
                m = 0                              # Tiny
            elif snr_db < 12.0 or best_load > 0.65 or battery < 0.20:
                m = 1                              # Small
            elif urgency > 0.6 and best_load < 0.50:
                m = 2                              # Large
            elif da > (1.5 / n) and battery > 0.5 and best_load < 0.45:
                m = 3                              # ResNet
            else:
                m = 1                              # Small

            # Offload: local if terrible channel/dying battery; else edge/cloud
            if snr_db < 6.0 or battery < 0.12:
                o = 0                              # local
            elif best_load < 0.60 and snr_db >= 10.0:
                o = 1                              # edge
            elif cloud_load < 0.75 and snr_db >= 8.0:
                o = 2                              # cloud
            else:
                o = 0                              # local

            actions.append((m, o))

        return actions, attn


# ── backward-compat alias ─────────────────────────────────────────────────────

CoordinatedMARLIoTP = CoordinatedMARLIoTPPolicy


# ── factory ───────────────────────────────────────────────────────────────────

_REGISTRY: Dict[str, type] = {
    "Random":                       RandomPolicy,
    "Greedy":                       GreedyPolicy,
    "NoCommunication":              NoCommunicationPolicy,
    "MARL-IoTP-style Coordinated":  CoordinatedMARLIoTPPolicy,
}


def make_policy(name: str, seed: int = 42) -> _BasePolicy:
    """Resolve alias or full name → return an initialised policy instance."""
    resolved = POLICY_ALIASES.get(name, name)
    cls = _REGISTRY.get(resolved)
    if cls is None:
        raise ValueError(
            f"Unknown policy '{name}'. "
            f"Known: {list(_REGISTRY)} | aliases: {list(POLICY_ALIASES)}"
        )
    return cls(seed=seed)  # type: ignore[call-arg]
