"""
Metrics calculations for the MARL-IoTP live demo.

Illustrative simulator companion to the paper:
  "MARL-IoTP: Perception-Aware Multi-Agent Reinforcement Learning for IoT Edge Orchestration"

All values are simulated based on paper parameters — not real neural-network execution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List


@dataclass
class TaskResult:
    device_id: int
    step: int
    model_name: str
    offload_target: str       # "local" | "edge" | "cloud"
    latency_ms: float
    accuracy: float
    energy_j: float
    deadline_ms: float
    met_deadline: bool
    reward: float
    server_load: float        # fraction [0,1]
    channel_snr_db: float
    attention_weight: float   # device's attention weight in coordination


@dataclass
class EpisodeMetrics:
    results: List[TaskResult] = field(default_factory=list)

    # ── aggregate properties ────────────────────────────────────────────────

    @property
    def mean_latency(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.latency_ms for r in self.results) / len(self.results)

    @property
    def mean_accuracy(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.accuracy for r in self.results) / len(self.results)

    @property
    def mean_energy(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.energy_j for r in self.results) / len(self.results)

    @property
    def deadline_success_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.met_deadline) / len(self.results)

    @property
    def cumulative_reward(self) -> float:
        return sum(r.reward for r in self.results)

    @property
    def throughput_tasks_per_step(self) -> float:
        """Tasks completed per simulation step."""
        if not self.results:
            return 0.0
        steps = max(r.step for r in self.results) + 1 if self.results else 1
        return len(self.results) / steps

    @property
    def jains_fairness_index(self) -> float:
        """Jain's fairness index computed over per-device cumulative rewards."""
        per_device: dict[int, float] = {}
        for r in self.results:
            per_device[r.device_id] = per_device.get(r.device_id, 0.0) + r.reward
        values = list(per_device.values())
        if not values:
            return 1.0
        n = len(values)
        sum_x = sum(values)
        sum_x2 = sum(v * v for v in values)
        if sum_x2 == 0.0:
            return 1.0
        return (sum_x ** 2) / (n * sum_x2)

    # ── model / offload distribution ────────────────────────────────────────

    @property
    def model_distribution(self) -> dict[str, float]:
        if not self.results:
            return {}
        counts: dict[str, int] = {}
        for r in self.results:
            counts[r.model_name] = counts.get(r.model_name, 0) + 1
        total = len(self.results)
        return {k: v / total for k, v in counts.items()}

    @property
    def offload_distribution(self) -> dict[str, float]:
        if not self.results:
            return {}
        counts: dict[str, int] = {}
        for r in self.results:
            counts[r.offload_target] = counts.get(r.offload_target, 0) + 1
        total = len(self.results)
        return {k: v / total for k, v in counts.items()}

    # ── per-step time series ────────────────────────────────────────────────

    def latency_series(self) -> list[float]:
        by_step: dict[int, list[float]] = {}
        for r in self.results:
            by_step.setdefault(r.step, []).append(r.latency_ms)
        return [sum(v) / len(v) for _, v in sorted(by_step.items())]

    def reward_series(self) -> list[float]:
        by_step: dict[int, float] = {}
        for r in self.results:
            by_step[r.step] = by_step.get(r.step, 0.0) + r.reward
        return [v for _, v in sorted(by_step.items())]

    def server_load_series(self) -> list[float]:
        by_step: dict[int, list[float]] = {}
        for r in self.results:
            by_step.setdefault(r.step, []).append(r.server_load)
        return [sum(v) / len(v) for _, v in sorted(by_step.items())]

    def attention_series(self) -> dict[int, list[float]]:
        """Per-device attention weight over time."""
        by_device: dict[int, dict[int, float]] = {}
        for r in self.results:
            by_device.setdefault(r.device_id, {})[r.step] = r.attention_weight
        result = {}
        for dev, step_map in by_device.items():
            result[dev] = [v for _, v in sorted(step_map.items())]
        return result

    # ── summary dict (for Rich table / JSON export) ─────────────────────────

    def summary(self) -> dict:
        return {
            "mean_latency_ms": round(self.mean_latency, 2),
            "mean_accuracy": round(self.mean_accuracy, 4),
            "mean_energy_j": round(self.mean_energy, 4),
            "deadline_success_rate": round(self.deadline_success_rate, 4),
            "jains_fairness_index": round(self.jains_fairness_index, 4),
            "cumulative_reward": round(self.cumulative_reward, 2),
            "throughput_tasks_per_step": round(self.throughput_tasks_per_step, 4),
            "model_distribution": {k: round(v, 3) for k, v in self.model_distribution.items()},
            "offload_distribution": {k: round(v, 3) for k, v in self.offload_distribution.items()},
        }


def compute_reward(
    latency_ms: float,
    accuracy: float,
    energy_j: float,
    met_deadline: bool,
    deadline_ms: float,
    w_acc: float = 0.4,
    w_lat: float = 0.35,
    w_eng: float = 0.15,
    w_dead: float = 0.10,
    lat_norm: float = 200.0,
    eng_norm: float = 0.05,
) -> float:
    """
    Composite reward balancing accuracy, latency, energy, and deadline adherence.
    Normalized to roughly [-1, 1].
    """
    acc_term = w_acc * accuracy
    lat_term = -w_lat * min(latency_ms / lat_norm, 2.0)
    eng_term = -w_eng * min(energy_j / eng_norm, 2.0)
    dead_term = w_dead * (1.0 if met_deadline else -1.0)
    return acc_term + lat_term + eng_term + dead_term
