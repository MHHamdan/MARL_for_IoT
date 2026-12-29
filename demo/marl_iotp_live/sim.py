"""
Thin wrapper module for the MARL-IoTP live demo.

Provides high-level helpers that wire env.py + policies.py together.
All physics and state live in MarlIoTPEdgeEnv (env.py).

Public API:
    cfg  = get_scenario_config(name)
    env  = create_env_from_scenario(name, seed, max_steps)
    result = run_episode(env, policy)
    cmp  = run_policy_comparison(scenario, steps, seed)

Re-exports from env.py for backward compatibility:
    MODELS, MODEL_NAMES, OFFLOAD_TARGETS, SCENARIOS, DISCLAIMER
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from demo.marl_iotp_live.env import (
    DISCLAIMER,
    MODEL_NAMES,
    MODELS,
    OFFLOAD_TARGETS,
    SCENARIOS,
    MarlIoTPEdgeEnv,
)

# ── scenario helpers ──────────────────────────────────────────────────────────


def get_scenario_config(name: str, seed: int = 42, max_steps: int = 200) -> Dict[str, Any]:
    """Return a fully populated config dict for the named scenario."""
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Valid: {list(SCENARIOS)}")
    cfg: Dict[str, Any] = dict(SCENARIOS[name])
    cfg["scenario_name"] = name
    cfg["seed"] = seed
    cfg["max_steps"] = max_steps
    return cfg


def create_env_from_scenario(
    name: str, seed: int = 42, max_steps: int = 200
) -> MarlIoTPEdgeEnv:
    """Create a MarlIoTPEdgeEnv pre-configured for the named scenario."""
    return MarlIoTPEdgeEnv(get_scenario_config(name, seed=seed, max_steps=max_steps))


# ── episode runner ────────────────────────────────────────────────────────────


def run_episode(
    env: MarlIoTPEdgeEnv,
    policy,
    steps: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Reset env + policy, run one full episode, return aggregate results.

    Args:
        env:    Configured MarlIoTPEdgeEnv (not yet reset).
        policy: Policy with .reset(seed) and .act(obs, info) API.
        steps:  Override max_steps if provided.
        seed:   Seed for env.reset() and policy.reset().

    Returns:
        Dict with cumulative_reward, latency, accuracy, energy,
        deadline_success, fairness, throughput, model_mix, offload_mix,
        step_history, n_steps.
    """
    eff_seed = seed if seed is not None else env._init_seed
    obs, info = env.reset(seed=eff_seed)
    policy.reset(seed=eff_seed)

    terminated = truncated = False
    step = 0
    max_s = steps if steps is not None else env.max_steps
    last_info: Dict = info

    while not (terminated or truncated) and step < max_s:
        actions, attn = policy.act(obs, info)
        obs, _reward, terminated, truncated, info = env.step(actions, attn)
        last_info = info
        step += 1

    return {
        "cumulative_reward":  last_info.get("cumulative_reward", 0.0),
        "latency":            last_info.get("latency", 0.0),
        "accuracy":           last_info.get("accuracy", 0.0),
        "energy":             last_info.get("energy", 0.0),
        "deadline_success":   last_info.get("deadline_success", 0.0),
        "fairness":           last_info.get("fairness", 1.0),
        "throughput":         last_info.get("throughput", 0.0),
        "model_mix":          last_info.get("model_mix", {}),
        "offload_mix":        last_info.get("offload_mix", {}),
        "step_history":       last_info.get("step_history", []),
        "n_steps":            step,
    }


# ── multi-policy comparison ───────────────────────────────────────────────────


def run_policy_comparison(
    scenario: str,
    steps: int = 120,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """
    Run all four policies on the same scenario/seed and return results dict.

    Returns:
        {policy_name: {cumulative_reward, latency, accuracy, ...}}
    """
    from demo.marl_iotp_live.policies import POLICY_ORDER, make_policy

    results: Dict[str, Dict[str, Any]] = {}
    for pname in POLICY_ORDER:
        env    = create_env_from_scenario(scenario, seed=seed, max_steps=steps)
        policy = make_policy(pname, seed=seed)
        results[pname] = run_episode(env, policy, steps=steps, seed=seed)
    return results
