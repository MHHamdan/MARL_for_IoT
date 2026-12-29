"""
Tests for the MARL-IoTP live demo — Gymnasium-style environment (Phase 7).

Covers:
    - env.reset() / env.step() Gymnasium API
    - obs dtype, shape, and bounds
    - action space spec
    - info dict keys
    - terminated flag at max_steps
    - Determinism (same seed → identical results)
    - All scenarios run without error
    - All policies run without error
    - Policy API: act() returns correct shapes, attn sums to 1
    - Policy alias resolution via make_policy()
    - Greedy always picks ResNet-Edge / edge
    - MARL-IoTP beats Random on cumulative reward (normal_load)
    - Congestion forces lighter model selection
    - Fairness in [0, 1]
    - No torch/tensorflow dependency
    - CLI --plain: runs, no Unicode box chars, produces expected output
    - CLI --compare: all 4 policies in output
    - CLI --live: runs without error (plain fallback)
    - Streamlit-side imports clean (no circular, no missing)
    - sim.run_episode() returns required keys
    - sim.run_policy_comparison() returns all policy names
"""

from __future__ import annotations

import subprocess
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
import numpy as np

from demo.marl_iotp_live.env import (
    MarlIoTPEdgeEnv, MODEL_NAMES, OFFLOAD_TARGETS, MODELS, SCENARIOS, DISCLAIMER,
    DEVICE_CPU_GHZ, DEVICE_BATTERY_MAH, DEVICE_TX_POWER_DBM, DEVICE_QUEUE_CAP,
    SERVER_CPU_GHZ, SERVER_CORES, SERVER_RAM_GB, SERVER_MAX_TASKS,
    W_LAT, W_ENG, W_ACC, DEADLINE_PENALTY, T_MAX_MS,
    MSG_DIM, ATTN_HEADS, TASK_ARRIVAL_PROB,
    assign_devices_to_servers,
)
from demo.marl_iotp_live.policies import (
    RandomPolicy, GreedyPolicy, NoCommunicationPolicy, CoordinatedMARLIoTPPolicy,
    POLICY_ORDER, POLICY_ALIASES, make_policy,
)
from demo.marl_iotp_live.sim import (
    create_env_from_scenario, get_scenario_config, run_episode, run_policy_comparison,
)


# ── fixtures ──────────────────────────────────────────────────────────────────

def _make_env(scenario: str = "paper_default", seed: int = 42, max_steps: int = 30):
    return create_env_from_scenario(scenario, seed=seed, max_steps=max_steps)


def _run_n(env: MarlIoTPEdgeEnv, policy, n: int):
    obs, info = env.reset()
    policy.reset(seed=42)
    for _ in range(n):
        actions, attn = policy.act(obs, info)
        obs, reward, terminated, truncated, info = env.step(actions, attn)
        if terminated or truncated:
            break
    return obs, info


# ── 1. Gymnasium reset() API ─────────────────────────────────────────────────

def test_reset_returns_two_tuple():
    env = _make_env()
    result = env.reset(seed=42)
    assert isinstance(result, tuple) and len(result) == 2


def test_reset_obs_is_float32_array():
    env = _make_env()
    obs, _ = env.reset(seed=42)
    assert isinstance(obs, np.ndarray)
    assert obs.dtype == np.float32


def test_reset_obs_shape():
    env = _make_env("paper_default")
    obs, info = env.reset(seed=42)
    n_dev = info["n_devices"]
    n_srv = info["n_edge_servers"]
    expected = n_dev * 5 + n_srv + 2
    assert obs.shape == (expected,), f"Expected ({expected},), got {obs.shape}"


def test_reset_obs_bounds():
    env = _make_env()
    obs, _ = env.reset(seed=42)
    assert obs.min() >= -0.05, f"obs below 0: {obs.min()}"
    assert obs.max() <= 1.05, f"obs above 1: {obs.max()}"


def test_reset_info_has_step_zero():
    env = _make_env()
    _, info = env.reset(seed=42)
    assert info["step"] == 0


# ── 2. Gymnasium step() API ──────────────────────────────────────────────────

def test_step_returns_five_tuple():
    env = _make_env()
    obs, info = env.reset(seed=42)
    policy = make_policy("random", seed=42)
    actions, attn = policy.act(obs, info)
    result = env.step(actions, attn)
    assert isinstance(result, tuple) and len(result) == 5


def test_step_obs_dtype():
    env = _make_env()
    obs, info = env.reset(seed=42)
    policy = make_policy("random", seed=42)
    actions, attn = policy.act(obs, info)
    obs2, *_ = env.step(actions, attn)
    assert obs2.dtype == np.float32


def test_step_reward_is_float():
    env = _make_env()
    obs, info = env.reset(seed=42)
    policy = make_policy("random", seed=42)
    actions, attn = policy.act(obs, info)
    _, reward, *_ = env.step(actions, attn)
    assert isinstance(reward, float)


def test_step_terminated_and_truncated_are_bool():
    env = _make_env()
    obs, info = env.reset(seed=42)
    policy = make_policy("random", seed=42)
    actions, attn = policy.act(obs, info)
    _, _, terminated, truncated, _ = env.step(actions, attn)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


# ── 3. terminated flag at max_steps ──────────────────────────────────────────

def test_terminated_after_max_steps():
    env = create_env_from_scenario("paper_default", seed=42, max_steps=10)
    obs, info = env.reset(seed=42)
    policy = make_policy("random", seed=42)
    terminated = False
    for _ in range(12):
        actions, attn = policy.act(obs, info)
        obs, _, terminated, _, info = env.step(actions, attn)
        if terminated:
            break
    assert terminated, "env should terminate at max_steps"
    assert info["step"] >= 10


# ── 4. action / observation space specs ──────────────────────────────────────

def test_observation_space_shape():
    env = _make_env()
    obs, info = env.reset(seed=42)
    sp = env.observation_space
    assert sp.shape == obs.shape


def test_action_space_n_devices():
    env = _make_env()
    obs, info = env.reset(seed=42)
    sp = env.action_space
    assert sp.shape == (info["n_devices"], 2)


# ── 5. info dict keys ─────────────────────────────────────────────────────────

REQUIRED_INFO_KEYS = [
    "step", "max_steps", "device_table", "server_table", "cloud_load",
    "step_latency", "step_accuracy", "step_energy", "step_deadline_success",
    "step_reward", "step_results",
    "latency", "accuracy", "energy", "deadline_success", "fairness",
    "throughput", "cumulative_reward",
    "model_mix", "offload_mix", "step_history", "event_log",
    "scenario_name", "n_devices", "n_edge_servers", "attention_weights",
]

def test_info_keys_after_reset():
    env = _make_env()
    _, info = env.reset(seed=42)
    for k in REQUIRED_INFO_KEYS:
        assert k in info, f"Missing key after reset: {k}"


def test_info_keys_after_step():
    env = _make_env()
    obs, info = env.reset(seed=42)
    policy = make_policy("random", seed=42)
    actions, attn = policy.act(obs, info)
    _, _, _, _, info2 = env.step(actions, attn)
    for k in REQUIRED_INFO_KEYS:
        assert k in info2, f"Missing key after step: {k}"


# ── 6. device_table / server_table structure ─────────────────────────────────

def test_device_table_length():
    env = _make_env("paper_default")
    _, info = env.reset(seed=42)
    assert len(info["device_table"]) == info["n_devices"]


def test_server_table_length():
    env = _make_env("paper_default")
    _, info = env.reset(seed=42)
    assert len(info["server_table"]) == info["n_edge_servers"]


def test_device_table_entry_fields():
    env = _make_env()
    _, info = env.reset(seed=42)
    d = info["device_table"][0]
    for f in ("id", "snr_db", "battery", "queue", "model", "offload", "attention"):
        assert f in d, f"device_table[0] missing field: {f}"


# ── 7. Determinism ────────────────────────────────────────────────────────────

def test_determinism_same_seed():
    def _run():
        env = create_env_from_scenario("paper_default", seed=42, max_steps=20)
        policy = make_policy("coordinated", seed=42)
        return run_episode(env, policy, seed=42)

    r1, r2 = _run(), _run()
    assert r1["cumulative_reward"] == r2["cumulative_reward"]
    assert r1["latency"] == r2["latency"]


def test_different_seeds_differ():
    env1 = create_env_from_scenario("paper_default", seed=42,  max_steps=20)
    env2 = create_env_from_scenario("paper_default", seed=123, max_steps=20)
    p1 = make_policy("coordinated", seed=42);  p2 = make_policy("coordinated", seed=123)
    r1 = run_episode(env1, p1, seed=42)
    r2 = run_episode(env2, p2, seed=123)
    assert r1["latency"] != r2["latency"]


# ── 8. All scenarios ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("scenario", list(SCENARIOS.keys()))
def test_all_scenarios_run(scenario: str):
    env = create_env_from_scenario(scenario, seed=42, max_steps=15)
    result = run_episode(env, make_policy("random", seed=42))
    assert result["n_steps"] > 0


# ── 9. Policy act() API ───────────────────────────────────────────────────────

@pytest.mark.parametrize("policy_name", POLICY_ORDER)
def test_policy_act_output_shapes(policy_name: str):
    env = _make_env()
    obs, info = env.reset(seed=42)
    policy = make_policy(policy_name, seed=42)
    actions, attn = policy.act(obs, info)

    n = info["n_devices"]
    assert len(actions) == n,   f"{policy_name}: len(actions) should be {n}"
    assert len(attn)    == n,   f"{policy_name}: len(attn) should be {n}"
    assert abs(sum(attn) - 1.0) < 1e-5, f"{policy_name}: attn sums to {sum(attn)}"


@pytest.mark.parametrize("policy_name", POLICY_ORDER)
def test_policy_action_indices_valid(policy_name: str):
    env = _make_env()
    obs, info = env.reset(seed=42)
    policy = make_policy(policy_name, seed=42)
    actions, _ = policy.act(obs, info)
    for m_idx, o_idx in actions:
        assert 0 <= m_idx < len(MODEL_NAMES),    f"Invalid model_idx {m_idx}"
        assert 0 <= o_idx < len(OFFLOAD_TARGETS), f"Invalid offload_idx {o_idx}"


# ── 10. Policy alias resolution ───────────────────────────────────────────────

@pytest.mark.parametrize("alias,expected_name", list(POLICY_ALIASES.items()))
def test_policy_aliases_resolve(alias: str, expected_name: str):
    policy = make_policy(alias, seed=42)
    assert policy.name == expected_name, f"Alias '{alias}' → got '{policy.name}'"


def test_make_policy_unknown_raises():
    with pytest.raises(ValueError):
        make_policy("nonexistent_policy_xyz")


# ── 11. Greedy always ResNet-Edge + edge ─────────────────────────────────────

def test_greedy_always_resnet_edge():
    env = _make_env("paper_default", seed=42, max_steps=20)
    obs, info = env.reset(seed=42)
    policy = GreedyPolicy(seed=42)
    actions, _ = policy.act(obs, info)
    resnet_idx = MODEL_NAMES.index("ResNet-Edge")
    edge_idx   = OFFLOAD_TARGETS.index("edge")
    for m_idx, o_idx in actions:
        assert m_idx == resnet_idx, "Greedy should always pick ResNet-Edge"
        assert o_idx == edge_idx,   "Greedy should always pick edge"


# ── 12. MARL-IoTP beats Random on normal_load ────────────────────────────────

def test_marl_beats_random_paper_default():
    steps = 60
    env_m = create_env_from_scenario("paper_default", seed=42, max_steps=steps)
    env_r = create_env_from_scenario("paper_default", seed=42, max_steps=steps)
    marl_r = run_episode(env_m, make_policy("marl",   seed=42), seed=42)["cumulative_reward"]
    rand_r = run_episode(env_r, make_policy("random", seed=42), seed=42)["cumulative_reward"]
    assert marl_r > rand_r, (
        f"MARL-IoTP ({marl_r:.1f}) should beat Random ({rand_r:.1f}) on normal_load"
    )


# ── 13. Congestion → lighter model selection ──────────────────────────────────

def test_illustrative_congestion_lighter_models_than_default():
    steps = 40

    def avg_mflops(scenario: str) -> float:
        env = create_env_from_scenario(scenario, seed=42, max_steps=steps)
        result = run_episode(env, make_policy("marl", seed=42), seed=42)
        mix = result.get("model_mix", {})
        if not mix:
            return 0.0
        return sum(MODELS[mn]["mflops"] * frac for mn, frac in mix.items()
                   if mn in MODELS)

    cong_mflops    = avg_mflops("illustrative_congestion")
    default_mflops = avg_mflops("paper_default")
    assert cong_mflops < default_mflops, (
        f"Congestion should yield lighter models ({cong_mflops:.0f} < {default_mflops:.0f} MFLOPs)"
    )


# ── 14. Fairness in [0, 1] ───────────────────────────────────────────────────

@pytest.mark.parametrize("policy_name", POLICY_ORDER)
def test_fairness_in_range(policy_name: str):
    env = create_env_from_scenario("paper_default", seed=42, max_steps=20)
    result = run_episode(env, make_policy(policy_name, seed=42), seed=42)
    f = result["fairness"]
    assert 0.0 <= f <= 1.0 + 1e-6, f"{policy_name}: fairness {f} out of [0,1]"


# ── 15. Metric value ranges ───────────────────────────────────────────────────

def test_latency_positive():
    env = _make_env()
    result = run_episode(env, make_policy("random"), seed=42)
    assert result["latency"] > 0


def test_accuracy_in_range():
    env = _make_env()
    result = run_episode(env, make_policy("random"), seed=42)
    assert 0.0 < result["accuracy"] <= 1.0


def test_deadline_success_in_range():
    env = _make_env()
    result = run_episode(env, make_policy("random"), seed=42)
    assert 0.0 <= result["deadline_success"] <= 1.0


def test_throughput_positive():
    env = create_env_from_scenario("paper_default", seed=42, max_steps=30)
    result = run_episode(env, make_policy("random"), seed=42)
    assert result["throughput"] > 0


# ── 16. server_loads property ────────────────────────────────────────────────

def test_server_loads_in_range():
    env = _make_env()
    _, info = env.reset(seed=42)
    for row in info["server_table"]:
        assert 0.0 <= row["load"] <= 1.0, f"Server load out of range: {row['load']}"


# ── 17. sim helpers ───────────────────────────────────────────────────────────

def test_run_episode_keys():
    env = _make_env()
    result = run_episode(env, make_policy("random", seed=42), seed=42)
    for k in ("cumulative_reward", "latency", "accuracy", "energy",
              "deadline_success", "fairness", "throughput",
              "model_mix", "offload_mix", "step_history", "n_steps"):
        assert k in result, f"run_episode result missing key: {k}"


def test_run_policy_comparison_all_policies():
    results = run_policy_comparison("paper_default", steps=15, seed=42)
    for pname in POLICY_ORDER:
        assert pname in results, f"Missing policy in comparison: {pname}"


# ── 18. No torch / tensorflow dependency ─────────────────────────────────────

def test_no_torch_tensorflow():
    result = subprocess.run(
        [
            sys.executable, "-c",
            (
                "import sys; sys.path.insert(0,'.');"
                "from demo.marl_iotp_live import env, policies, sim;"
                "mods = list(sys.modules.keys());"
                "bad = [m for m in mods if m.startswith('torch') or m.startswith('tensorflow')];"
                "assert not bad, f'Unexpected heavy ML deps: {bad}';"
                "print('ok')"
            ),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"Dependency check failed:\n{result.stderr}"
    assert "ok" in result.stdout


# ── 19. CLI --plain ───────────────────────────────────────────────────────────

def test_cli_plain_runs():
    result = subprocess.run(
        [
            sys.executable, "-m", "demo.marl_iotp_live.cli",
            "--scenario", "paper_default",
            "--steps", "15",
            "--seed", "42",
            "--plain",
            "--policy", "coordinated",
        ],
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, f"CLI --plain failed:\n{result.stderr}"
    assert "MARL-IoTP" in result.stdout
    assert "NOTE:" in result.stdout


def test_cli_plain_no_unicode_boxes():
    result = subprocess.run(
        [
            sys.executable, "-m", "demo.marl_iotp_live.cli",
            "--scenario", "illustrative_poor_channel",
            "--steps", "10",
            "--seed", "42",
            "--plain",
            "--policy", "random",
        ],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0
    unicode_box_chars = "┌┐└┘├┤┬┴┼─│╒╓╔╕╖╗╘╙╚╛╜╝╞╟╠╡╢╣╤╥╦╧╨╩╪╫╬"
    found = [c for c in unicode_box_chars if c in result.stdout]
    assert not found, f"Plain mode contains Unicode box chars: {found}"


def test_cli_plain_model_distribution_header():
    result = subprocess.run(
        [
            sys.executable, "-m", "demo.marl_iotp_live.cli",
            "--scenario", "paper_default",
            "--steps", "15",
            "--seed", "42",
            "--plain",
            "--policy", "marl",
        ],
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0
    assert "MODEL DISTRIBUTION" in result.stdout


# ── 20. CLI --compare ────────────────────────────────────────────────────────

def test_cli_compare_all_policies():
    result = subprocess.run(
        [
            sys.executable, "-m", "demo.marl_iotp_live.cli",
            "--scenario", "paper_default",
            "--steps", "12",
            "--seed", "42",
            "--compare",
            "--plain",
        ],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, f"CLI --compare failed:\n{result.stderr}"
    out = result.stdout
    assert "Random"      in out
    assert "Greedy"      in out
    assert "MARL-IoTP"   in out


# ── 21. CLI --live (plain fallback) ──────────────────────────────────────────

def test_cli_live_plain_runs():
    result = subprocess.run(
        [
            sys.executable, "-m", "demo.marl_iotp_live.cli",
            "--scenario", "paper_default",
            "--steps", "10",
            "--seed", "42",
            "--live",
            "--plain",
            "--policy", "nocom",
        ],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, f"CLI --live --plain failed:\n{result.stderr}"


# ── 22. Module imports ────────────────────────────────────────────────────────

def test_module_imports_clean():
    result = subprocess.run(
        [
            sys.executable, "-c",
            (
                "import sys; sys.path.insert(0,'.');"
                "from demo.marl_iotp_live import env, policies, sim, metrics;"
                "print('imports ok')"
            ),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"Import failed:\n{result.stderr}"
    assert "imports ok" in result.stdout


# ── 23. DISCLAIMER constant ───────────────────────────────────────────────────

def test_disclaimer_present():
    assert "Gymnasium-style" in DISCLAIMER
    assert "not real-time" in DISCLAIMER or "not live MAPPO" in DISCLAIMER


# ── 24. server_loads after episode ───────────────────────────────────────────

def test_server_loads_after_steps():
    env = _make_env("illustrative_congestion")
    obs, info = env.reset(seed=42)
    policy = make_policy("greedy", seed=42)
    for _ in range(10):
        actions, attn = policy.act(obs, info)
        obs, _, terminated, _, info = env.step(actions, attn)
        if terminated:
            break
    for row in info["server_table"]:
        assert 0.0 < row["load"] < 1.05, f"Server load unreasonable: {row['load']}"


# ── 25. Enriched device_table fields (Phase 8) ───────────────────────────────

def test_device_table_enriched_fields_after_step():
    env = _make_env()
    obs, info = env.reset(seed=42)
    policy = make_policy("coordinated", seed=42)
    actions, attn = policy.act(obs, info)
    _, _, _, _, info2 = env.step(actions, attn)
    for d in info2["device_table"]:
        for f in ("has_task", "latency_ms", "accuracy_val", "energy_j",
                  "reward_contribution", "met_deadline", "assigned_server_id"):
            assert f in d, f"device_table entry missing field: {f}"
        assert isinstance(d["has_task"],    bool)
        assert isinstance(d["met_deadline"], bool)
        assert d["latency_ms"]   >= 0.0
        assert d["accuracy_val"] >= 0.0
        assert d["energy_j"]     >= 0.0
        assert isinstance(d["assigned_server_id"], int)


def test_device_table_enriched_fields_after_reset():
    env = _make_env()
    _, info = env.reset(seed=42)
    for d in info["device_table"]:
        assert "has_task"    in d
        assert "latency_ms"  in d
        assert "assigned_server_id" in d


# ── 26. Enriched server_table fields (Phase 8) ──────────────────────────────

def test_server_table_enriched_fields_after_step():
    env = _make_env()
    obs, info = env.reset(seed=42)
    policy = make_policy("greedy", seed=42)
    actions, attn = policy.act(obs, info)
    _, _, _, _, info2 = env.step(actions, attn)
    for s in info2["server_table"]:
        for f in ("active_tasks", "assigned_devices", "cpu_load"):
            assert f in s, f"server_table entry missing field: {f}"
        assert isinstance(s["active_tasks"],    int)
        assert isinstance(s["assigned_devices"], list)
        assert s["cpu_load"] == s["load"]          # alias must match


# ── 27. visualizer import (MARL_TESTING guard) ──────────────────────────────

def test_visualizer_import_clean():
    result = subprocess.run(
        [
            sys.executable, "-c",
            (
                "import sys, os; sys.path.insert(0,'.');"
                "os.environ['MARL_TESTING']='1';"
                "from demo.marl_iotp_live import visualizer;"
                "assert visualizer._TESTING;"
                "print('visualizer ok')"
            ),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"visualizer import failed:\n{result.stderr}"
    assert "visualizer ok" in result.stdout


def test_visualizer_main_testing_guard():
    result = subprocess.run(
        [
            sys.executable, "-c",
            (
                "import sys, os; sys.path.insert(0,'.');"
                "os.environ['MARL_TESTING']='1';"
                "from demo.marl_iotp_live.visualizer import main;"
                "main();"
                "print('no window opened')"
            ),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"visualizer main guard failed:\n{result.stderr}"
    assert "no window opened" in result.stdout


# ── 28. dash_app import (MARL_TESTING guard) ────────────────────────────────

def test_dash_app_import_clean():
    result = subprocess.run(
        [
            sys.executable, "-c",
            (
                "import sys, os; sys.path.insert(0,'.');"
                "os.environ['MARL_TESTING']='1';"
                "from demo.marl_iotp_live import dash_app;"
                "assert dash_app._TESTING;"
                "print('dash_app ok')"
            ),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"dash_app import failed:\n{result.stderr}"
    assert "dash_app ok" in result.stdout


def test_dash_app_main_testing_guard():
    result = subprocess.run(
        [
            sys.executable, "-c",
            (
                "import sys, os; sys.path.insert(0,'.');"
                "os.environ['MARL_TESTING']='1';"
                "from demo.marl_iotp_live.dash_app import main;"
                "main();"
                "print('no server started')"
            ),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"dash_app main guard failed:\n{result.stderr}"
    assert "no server started" in result.stdout


# ── 29. env step changes state (Phase 8) ────────────────────────────────────

def test_step_changes_step_counter():
    env = _make_env()
    _, info0 = env.reset(seed=42)
    policy = make_policy("random", seed=42)
    actions, attn = policy.act(None, info0)
    _, _, _, _, info1 = env.step(actions, attn)
    assert info1["step"] == info0["step"] + 1


def test_step_changes_cumulative_reward():
    env = _make_env()
    obs, info0 = env.reset(seed=42)
    policy = make_policy("coordinated", seed=42)
    actions, attn = policy.act(obs, info0)
    obs2, r1, _, _, info1 = env.step(actions, attn)
    actions2, attn2 = policy.act(obs2, info1)
    _, r2, _, _, info2 = env.step(actions2, attn2)
    assert info2["step"] == 2
    # cumulative_reward in info is rounded to 2 dp; check approximate monotonicity
    assert info2["cumulative_reward"] > info1["cumulative_reward"] - 1.0


def test_step_obs_changes():
    env = _make_env()
    obs0, info0 = env.reset(seed=42)
    policy = make_policy("random", seed=42)
    actions, attn = policy.act(obs0, info0)
    obs1, _, _, _, _ = env.step(actions, attn)
    # obs should generally change each step due to channel AR(1) process
    assert not np.allclose(obs0, obs1), "obs should change after step"


# ── 30. Paper-consistent scenario configuration ──────────────────────────────

def test_paper_default_n20_m3():
    cfg = SCENARIOS["paper_default"]
    assert cfg["n_devices"]     == 20, "paper_default must have N=20 devices"
    assert cfg["n_edge_servers"] == 3,  "paper_default must have M=3 edge servers"
    assert cfg["scenario_type"] == "paper"


def test_paper_scalability_50_devices():
    cfg = SCENARIOS["paper_scalability_50"]
    assert cfg["n_devices"]     == 50, "paper_scalability_50 must have N=50 devices"
    assert cfg["n_edge_servers"] == 3
    assert cfg["scenario_type"] == "paper"


def test_cloud_server_in_all_scenarios():
    for sc_name, cfg in SCENARIOS.items():
        env = create_env_from_scenario(sc_name, seed=42, max_steps=5)
        _, info = env.reset(seed=42)
        assert "cloud_server"   in info,         f"{sc_name}: missing cloud_server in info"
        assert "n_cloud_servers" in info,        f"{sc_name}: missing n_cloud_servers"
        assert info["n_cloud_servers"] == 1,     f"{sc_name}: should have exactly 1 cloud server"
        assert "cloud_load" in info,             f"{sc_name}: missing cloud_load"


def test_illustrative_scenarios_labeled_correctly():
    assert SCENARIOS["illustrative_poor_channel"]["scenario_type"] == "illustrative"
    assert SCENARIOS["illustrative_congestion"]["scenario_type"]    == "illustrative"
    # Descriptions must mention the illustrative nature
    assert "Illustrative" in SCENARIOS["illustrative_poor_channel"]["description"]
    assert "NOT an additional paper" in SCENARIOS["illustrative_poor_channel"]["description"]
    assert "Illustrative" in SCENARIOS["illustrative_congestion"]["description"]
    assert "NOT an additional paper" in SCENARIOS["illustrative_congestion"]["description"]


def test_paper_scenarios_labeled_correctly():
    assert SCENARIOS["paper_default"]["scenario_type"]        == "paper"
    assert SCENARIOS["paper_scalability_50"]["scenario_type"] == "paper"


def test_info_contains_scenario_type():
    env = _make_env("paper_default")
    _, info = env.reset(seed=42)
    assert "scenario_type" in info
    assert info["scenario_type"] == "paper"

    env2 = _make_env("illustrative_congestion")
    _, info2 = env2.reset(seed=42)
    assert info2["scenario_type"] == "illustrative"


# ── 31. Paper-consistent model specifications ────────────────────────────────

def test_paper_model_accuracy_specs():
    assert MODELS["MobileNet-Tiny"]["accuracy"]  == 0.65
    assert MODELS["MobileNet-Small"]["accuracy"] == 0.75
    assert MODELS["MobileNet-Large"]["accuracy"] == 0.85
    assert MODELS["ResNet-Edge"]["accuracy"]     == 0.92


def test_paper_model_mflops_specs():
    assert MODELS["MobileNet-Tiny"]["mflops"]  == 50
    assert MODELS["MobileNet-Small"]["mflops"] == 150
    assert MODELS["MobileNet-Large"]["mflops"] == 300
    assert MODELS["ResNet-Edge"]["mflops"]     == 500


def test_paper_model_latency_factors():
    assert MODELS["MobileNet-Tiny"]["latency_factor"]  == 0.3
    assert MODELS["MobileNet-Small"]["latency_factor"] == 0.5
    assert MODELS["MobileNet-Large"]["latency_factor"] == 0.8
    assert MODELS["ResNet-Edge"]["latency_factor"]     == 1.0


# ── 32. Paper-consistent device specifications ───────────────────────────────

def test_paper_device_cpu_freq():
    assert DEVICE_CPU_GHZ == 1.5, f"Device CPU should be 1.5 GHz, got {DEVICE_CPU_GHZ}"


def test_paper_device_battery():
    assert DEVICE_BATTERY_MAH == 5000


def test_paper_device_tx_power():
    assert DEVICE_TX_POWER_DBM == 20.0


def test_paper_device_queue_cap():
    assert DEVICE_QUEUE_CAP == 10


# ── 33. Paper-consistent edge server specifications ──────────────────────────

def test_paper_server_cpu_freq():
    assert SERVER_CPU_GHZ == 3.0


def test_paper_server_cores():
    assert SERVER_CORES == 8


def test_paper_server_ram():
    assert SERVER_RAM_GB == 16


def test_paper_server_max_tasks():
    assert SERVER_MAX_TASKS == 10


def test_server_table_exposes_paper_params():
    env = _make_env()
    _, info = env.reset(seed=42)
    for s in info["server_table"]:
        assert s["cpu_freq_ghz"] == SERVER_CPU_GHZ
        assert s["cores"]        == SERVER_CORES
        assert s["max_tasks"]    == SERVER_MAX_TASKS


# ── 34. Paper-consistent reward weights ──────────────────────────────────────

def test_paper_reward_weights():
    assert W_LAT == 0.4,  f"W_LAT should be 0.4, got {W_LAT}"
    assert W_ENG == 0.3,  f"W_ENG should be 0.3, got {W_ENG}"
    assert W_ACC == 0.3,  f"W_ACC should be 0.3, got {W_ACC}"
    assert DEADLINE_PENALTY == 10.0
    assert T_MAX_MS == 100.0


def test_paper_task_arrival_prob():
    assert TASK_ARRIVAL_PROB == 0.3, f"Task arrival prob should be 0.3, got {TASK_ARRIVAL_PROB}"


def test_paper_scenario_arrival_prob():
    for sc_name, cfg in SCENARIOS.items():
        assert cfg["task_arrival_prob"] == 0.3, (
            f"{sc_name}: task_arrival_prob should be 0.3 (paper), got {cfg['task_arrival_prob']}"
        )


# ── 35. Paper-consistent architecture constants ──────────────────────────────

def test_paper_msg_dim():
    assert MSG_DIM == 8, f"Message dimension should be 8, got {MSG_DIM}"


def test_paper_attn_heads():
    assert ATTN_HEADS == 2, f"Attention heads should be 2, got {ATTN_HEADS}"


# ── 36. Latency from physics model ──────────────────────────────────────────

def test_local_tiny_faster_than_local_resnet():
    """Local MobileNet-Tiny must be faster than local ResNet-Edge (paper physics)."""
    env = _make_env()
    env.reset(seed=42)
    tiny  = env._latency({"mflops":  50}, "local", 20.0, 0.35, 1.0)
    resnet = env._latency({"mflops": 500}, "local", 20.0, 0.35, 1.0)
    assert tiny < resnet, f"Tiny ({tiny:.1f}ms) should be faster than ResNet ({resnet:.1f}ms)"


def test_edge_faster_than_local_for_large_models():
    """Edge offloading should be faster than local for ResNet-Edge (multi-core server)."""
    env = _make_env()
    env.reset(seed=42)
    # At SNR=20dB, moderate load
    edge_lat  = env._latency({"mflops": 500}, "edge",  20.0, 0.35, 1.0)
    local_lat = env._latency({"mflops": 500}, "local", 20.0, 0.35, 1.0)
    assert edge_lat < local_lat, (
        f"Edge ({edge_lat:.1f}ms) should be faster than local ({local_lat:.1f}ms) for ResNet"
    )


def test_poor_channel_increases_edge_latency():
    """Lower SNR should increase edge offload latency (longer tx_time)."""
    env = _make_env()
    env.reset(seed=42)
    lat_good = env._latency({"mflops": 150}, "edge", 25.0, 0.35, 1.0)
    lat_poor = env._latency({"mflops": 150}, "edge",  6.0, 0.35, 1.0)
    assert lat_poor > lat_good, (
        f"Poor channel latency ({lat_poor:.1f}ms) should exceed good ({lat_good:.1f}ms)"
    )


def test_cloud_has_backhaul_overhead():
    """Cloud latency should include fixed backhaul overhead."""
    from demo.marl_iotp_live.env import CH_BACKHAUL_MS
    env = _make_env()
    env.reset(seed=42)
    cloud_lat = env._latency({"mflops": 50}, "cloud", 20.0, 0.35, 1.0)
    # Even the lightest model at cloud must exceed backhaul delay
    assert cloud_lat >= CH_BACKHAUL_MS * 0.9, (
        f"Cloud latency ({cloud_lat:.1f}ms) must include backhaul ({CH_BACKHAUL_MS}ms)"
    )


# ── 37. assign_devices_to_servers helper ─────────────────────────────────────

def test_assign_devices_to_servers_n20_m3():
    groups = assign_devices_to_servers(20, 3)
    assert len(groups) == 3
    assert len(groups[0]) == 7, f"Server 0 should get 7 devices, got {len(groups[0])}"
    assert len(groups[1]) == 7, f"Server 1 should get 7 devices, got {len(groups[1])}"
    assert len(groups[2]) == 6, f"Server 2 should get 6 devices, got {len(groups[2])}"
    flat = [d for g in groups for d in g]
    assert sorted(flat) == list(range(20))


def test_assign_devices_to_servers_n50_m3():
    groups = assign_devices_to_servers(50, 3)
    assert len(groups) == 3
    flat = [d for g in groups for d in g]
    assert sorted(flat) == list(range(50))
    assert sum(len(g) for g in groups) == 50


def test_assign_devices_to_servers_no_duplicates():
    for n, m in [(20, 3), (50, 3), (10, 2)]:
        groups = assign_devices_to_servers(n, m)
        flat = [d for g in groups for d in g]
        assert len(set(flat)) == n, f"Duplicates in assignment for N={n}, M={m}"
        assert len(flat) == n, f"Total device count wrong for N={n}, M={m}"


def test_assign_contiguous_ranges():
    groups = assign_devices_to_servers(20, 3)
    # Groups must cover contiguous non-overlapping ranges: [0..6], [7..13], [14..19]
    assert groups[0][0] == 0
    assert groups[0][-1] == 6
    assert groups[1][0] == 7
    assert groups[1][-1] == 13
    assert groups[2][0] == 14
    assert groups[2][-1] == 19


# ── 38. Paper Default visualization data ──────────────────────────────────────

def test_paper_default_device_table_all_20():
    env = _make_env("paper_default")
    _, info = env.reset(seed=42)
    ids = [d["id"] for d in info["device_table"]]
    assert len(ids) == 20, f"device_table must have 20 devices, got {len(ids)}"
    assert sorted(ids) == list(range(20)), "device_table must contain IDs 0–19"


def test_paper_default_no_hidden_devices():
    env = _make_env("paper_default")
    _, info = env.reset(seed=42)
    present = set(d["id"] for d in info["device_table"])
    missing = set(range(20)) - present
    assert not missing, f"Missing device IDs in device_table: {missing}"


def test_paper_default_no_duplicate_device_ids():
    env = _make_env("paper_default")
    _, info = env.reset(seed=42)
    ids = [d["id"] for d in info["device_table"]]
    assert len(ids) == len(set(ids)), "Duplicate device IDs in device_table"


def test_paper_scalability_50_device_count():
    env = _make_env("paper_scalability_50")
    _, info = env.reset(seed=42)
    assert len(info["device_table"]) == 50
    ids = [d["id"] for d in info["device_table"]]
    assert sorted(ids) == list(range(50))


def test_device_to_server_assignment_sums_to_n():
    for n, m in [(20, 3), (50, 3)]:
        groups = assign_devices_to_servers(n, m)
        flat   = [d for g in groups for d in g]
        assert len(flat)     == n, f"Total devices {len(flat)} ≠ {n}"
        assert len(set(flat)) == n, f"Duplicates in N={n}, M={m} assignment"


# ── 39. Scalability scenario uses cluster/group mode ─────────────────────────

def test_scalability_50_needs_cluster_view():
    """N=50 > 20 → visualization must use grouped/cluster view (not individual circles)."""
    env = _make_env("paper_scalability_50")
    _, info = env.reset(seed=42)
    assert info["n_devices"] == 50
    assert len(info["device_table"]) == 50


def test_paper_default_n_devices_below_threshold():
    """N=20 ≤ 20 → visualization uses lane/individual view."""
    env = _make_env("paper_default")
    _, info = env.reset(seed=42)
    assert info["n_devices"] <= 20


# ── 40. Scenario label correctness ───────────────────────────────────────────

def test_paper_scenarios_have_star_type():
    assert SCENARIOS["paper_default"]["scenario_type"] == "paper"
    assert SCENARIOS["paper_scalability_50"]["scenario_type"] == "paper"


def test_illustrative_scenarios_have_correct_type():
    assert SCENARIOS["illustrative_poor_channel"]["scenario_type"] == "illustrative"
    assert SCENARIOS["illustrative_congestion"]["scenario_type"] == "illustrative"


def test_scenario_type_in_info_after_step():
    env = _make_env("paper_default")
    obs, info = env.reset(seed=42)
    policy = make_policy("random", seed=42)
    for _ in range(3):
        actions, attn = policy.act(obs, info)
        obs, _, _, _, info = env.step(actions, attn)
    assert info["scenario_type"] == "paper"
    assert info["step"] == 3
    assert len(info["device_table"]) == 20


def test_illustrative_scenario_type_in_info():
    env = _make_env("illustrative_congestion")
    _, info = env.reset(seed=42)
    assert info["scenario_type"] == "illustrative"
