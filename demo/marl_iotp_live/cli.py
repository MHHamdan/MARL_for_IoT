"""
Terminal demo for the MARL-IoTP live demo.

Usage examples:
    python -m demo.marl_iotp_live.cli --scenario poor_channel --policy coordinated --steps 120 --seed 42 --plain
    python -m demo.marl_iotp_live.cli --scenario poor_channel --policy coordinated --steps 120 --seed 42 --live
    python -m demo.marl_iotp_live.cli --scenario scalability_50_devices --compare --steps 120 --seed 42 --plain

Live illustrative Gymnasium-style simulator based on paper parameters
— not real-time neural-network execution and not live MAPPO training.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Dict

from rich import box as rich_box
from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from demo.marl_iotp_live.env import DISCLAIMER, MODEL_NAMES, SCENARIOS
from demo.marl_iotp_live.policies import POLICY_ALIASES, POLICY_ORDER, make_policy
from demo.marl_iotp_live.sim import create_env_from_scenario

DISCLAIMER_RICH  = f"[dim italic]{DISCLAIMER}[/dim italic]"
DISCLAIMER_PLAIN = f"NOTE: {DISCLAIMER}"

BAR_RICH  = "█"
BAR_PLAIN = "#"

_ALL_ALIASES = list(POLICY_ALIASES.keys()) + POLICY_ORDER


# ── console factory ───────────────────────────────────────────────────────────

def make_console(plain: bool) -> Console:
    if plain:
        return Console(highlight=False, markup=False, no_color=True)
    return Console()


# ── ASCII helpers ─────────────────────────────────────────────────────────────

def _bar(frac: float, width: int = 20) -> str:
    n = int(frac * width)
    return BAR_PLAIN * n + "." * (width - n)


def _rule(char: str = "=", width: int = 72) -> str:
    return char * width


def _sep(width: int = 72) -> str:
    return "-" * width


# ── single-policy run ─────────────────────────────────────────────────────────

def _run_one(
    scenario: str,
    steps: int,
    seed: int,
    policy_name: str,
    console: Console,
    plain: bool,
    delay: float = 0.0,
    live_mode: bool = False,
) -> Dict:
    """Run one episode; return final info dict."""
    env    = create_env_from_scenario(scenario, seed=seed, max_steps=steps)
    policy = make_policy(policy_name, seed=seed)
    obs, info = env.reset(seed=seed)
    policy.reset(seed=seed)

    terminated = truncated = False

    if live_mode and not plain:
        return _run_live(env, policy, obs, info, steps, delay, console)

    if plain:
        print(f"  Running {policy_name} / {scenario} ({steps} steps)…", flush=True)
        step = 0
        while not (terminated or truncated) and step < steps:
            actions, attn = policy.act(obs, info)
            obs, _r, terminated, truncated, info = env.step(actions, attn)
            step += 1
            if step % 20 == 0:
                print(f"    step {step}/{steps}", flush=True)
            if delay > 0:
                time.sleep(delay)
    else:
        prog = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        )
        with prog:
            tid = prog.add_task(f"[{policy_name}] {scenario}", total=steps)
            while not (terminated or truncated):
                actions, attn = policy.act(obs, info)
                obs, _r, terminated, truncated, info = env.step(actions, attn)
                prog.advance(tid)
                if delay > 0:
                    time.sleep(delay)

    return info


def _run_live(env, policy, obs, info, steps: int, delay: float, console: Console) -> Dict:
    """Rich Live animated step-by-step terminal output."""
    terminated = truncated = False

    def _make_table(i: Dict) -> Table:
        tbl = Table(box=rich_box.ROUNDED, show_header=True, header_style="bold cyan")
        tbl.add_column("Step",     width=6)
        tbl.add_column("Lat ms",   justify="right", width=8)
        tbl.add_column("Acc",      justify="right", width=6)
        tbl.add_column("Dead%",    justify="right", width=7)
        tbl.add_column("Fair",     justify="right", width=6)
        tbl.add_column("Reward",   justify="right", width=8)
        tbl.add_column("SrvLoad",  justify="right", width=8)
        srv_load = sum(s["load"] for s in i.get("server_table", [])) / max(
            len(i.get("server_table", [1])), 1
        )
        tbl.add_row(
            str(i.get("step", 0)),
            f"{i.get('latency', 0):.1f}",
            f"{i.get('accuracy', 0):.3f}",
            f"{i.get('deadline_success', 0)*100:.1f}%",
            f"{i.get('fairness', 1):.3f}",
            f"{i.get('cumulative_reward', 0):.2f}",
            f"{srv_load:.2f}",
        )
        return tbl

    with Live(console=console, refresh_per_second=10) as live:
        while not (terminated or truncated):
            actions, attn = policy.act(obs, info)
            obs, _r, terminated, truncated, info = env.step(actions, attn)
            evts = info.get("event_log", [])

            evt_text = Text()
            for ev in evts[:4]:
                evt_text.append(f"› {ev}\n", style="dim")

            live.update(
                Group(
                    Panel(
                        DISCLAIMER_RICH,
                        title=f"[bold]MARL-IoTP Live — Step {info.get('step')}/{steps}[/bold]",
                        border_style="blue",
                    ),
                    evt_text,
                    _make_table(info),
                )
            )
            if delay > 0:
                time.sleep(delay)
            else:
                time.sleep(0.05)
    return info


# ── print helpers ─────────────────────────────────────────────────────────────

def _print_summary(
    all_results: Dict[str, Dict],
    console: Console,
    plain: bool,
) -> None:
    if plain:
        print()
        print(_rule())
        print("POLICY COMPARISON SUMMARY")
        print(_rule())
        hdr = (
            f"{'Policy':<34} {'Lat(ms)':>8} {'Acc':>6} {'Dead%':>7}"
            f" {'Fairn':>7} {'Reward':>8} {'Enrg(mJ)':>9}"
        )
        print(hdr)
        print(_sep())
        for name, r in all_results.items():
            print(
                f"{name:<34} "
                f"{r['latency']:>8.1f} "
                f"{r['accuracy']:>6.3f} "
                f"{r['deadline_success']*100:>7.1f} "
                f"{r['fairness']:>7.3f} "
                f"{r['cumulative_reward']:>8.1f} "
                f"{r['energy']*1000:>9.2f}"
            )
        print(_rule())
        print()
        print(DISCLAIMER_PLAIN)
        return

    tbl = Table(
        title="Policy Comparison Summary",
        show_header=True, header_style="bold magenta",
        box=rich_box.ROUNDED,
    )
    tbl.add_column("Policy",        style="cyan", width=34)
    tbl.add_column("Latency (ms)",  justify="right")
    tbl.add_column("Accuracy",      justify="right")
    tbl.add_column("Deadline %",    justify="right")
    tbl.add_column("Jain's Fair.",  justify="right")
    tbl.add_column("Cum. Reward",   justify="right")
    tbl.add_column("Energy (mJ)",   justify="right")

    for name, r in all_results.items():
        style = "bold green" if "MARL-IoTP" in name else ""
        tbl.add_row(
            name,
            f"{r['latency']:.1f}",
            f"{r['accuracy']:.3f}",
            f"{r['deadline_success']*100:.1f}%",
            f"{r['fairness']:.3f}",
            f"{r['cumulative_reward']:.1f}",
            f"{r['energy']*1000:.2f}",
            style=style,
        )
    console.print()
    console.print(tbl)
    console.print()
    console.print(DISCLAIMER_RICH)


def _print_model_dist(
    model_mix: Dict[str, float],
    policy_name: str,
    console: Console,
    plain: bool,
) -> None:
    if plain:
        print()
        print(f"MODEL DISTRIBUTION -- {policy_name}")
        print(_sep())
        for mn, frac in sorted(model_mix.items(), key=lambda x: -x[1]):
            print(f"  {mn:<22} {frac*100:5.1f}%  [{_bar(frac)}]")
        return

    tbl = Table(title=f"Model Distribution -- {policy_name}", box=rich_box.SIMPLE)
    tbl.add_column("Model", style="cyan")
    tbl.add_column("Usage %", justify="right")
    tbl.add_column("Bar")
    for mn, frac in sorted(model_mix.items(), key=lambda x: -x[1]):
        bar = BAR_RICH * int(frac * 24)
        tbl.add_row(mn, f"{frac*100:.1f}%", f"[green]{bar}[/green]")
    console.print(tbl)


def _print_offload_dist(
    offload_mix: Dict[str, float],
    policy_name: str,
    console: Console,
    plain: bool,
) -> None:
    if plain:
        print()
        print(f"OFFLOAD DISTRIBUTION -- {policy_name}")
        print(_sep())
        for tgt, frac in sorted(offload_mix.items(), key=lambda x: -x[1]):
            print(f"  {tgt:<10} {frac*100:5.1f}%  [{_bar(frac)}]")
        return

    tbl = Table(title=f"Offload Distribution -- {policy_name}", box=rich_box.SIMPLE)
    tbl.add_column("Target", style="cyan")
    tbl.add_column("Usage %", justify="right")
    for tgt, frac in sorted(offload_mix.items(), key=lambda x: -x[1]):
        tbl.add_row(tgt, f"{frac*100:.1f}%")
    console.print(tbl)


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="MARL-IoTP Terminal Demo — illustrative Gymnasium-style simulator"
    )
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        default="paper_default",
        help="Simulation scenario (default: paper_default)",
    )
    parser.add_argument("--steps", type=int, default=120, help="Steps per episode")
    parser.add_argument("--seed",  type=int, default=42,  help="Random seed")
    parser.add_argument(
        "--policy",
        default="coordinated",
        help=(
            "Policy to run. Aliases: random, greedy, nocom, coordinated, marl. "
            "Also accepts full names. (default: coordinated)"
        ),
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run all 4 policies and show comparison table.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Animated step-by-step terminal output (Rich Live). Ignored with --plain.",
    )
    parser.add_argument(
        "--delay", type=float, default=0.0,
        help="Seconds to sleep between steps (useful with --live).",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="ASCII-only output; avoids Unicode box-drawing for encoding-limited terminals.",
    )
    args = parser.parse_args()

    con = make_console(args.plain)

    # Banner
    if args.plain:
        print()
        print(_rule())
        print("  MARL-IoTP Live Demo: Perception-Aware Edge Orchestration")
        print(_rule())
        print()
        print(DISCLAIMER_PLAIN)
        print()
    else:
        con.rule("[bold blue]MARL-IoTP Live Demo: Perception-Aware Edge Orchestration[/bold blue]")
        con.print(DISCLAIMER_RICH, justify="center")
        con.print()

    cfg = SCENARIOS[args.scenario]
    if args.plain:
        print(f"Scenario    : {args.scenario}")
        print(f"Description : {cfg['description']}")
        print(f"Devices     : {cfg['n_devices']}  |  Edge Servers: {cfg['n_edge_servers']}")
        print(f"Steps       : {args.steps}  |  Seed: {args.seed}")
        print()
    else:
        con.print(Panel(
            f"[bold]Scenario:[/bold] [cyan]{args.scenario}[/cyan]\n"
            f"[bold]Description:[/bold] {cfg['description']}\n"
            f"[bold]Devices:[/bold] {cfg['n_devices']}  |  "
            f"[bold]Edge Servers:[/bold] {cfg['n_edge_servers']}  |  "
            f"[bold]Steps:[/bold] {args.steps}  |  "
            f"[bold]Seed:[/bold] {args.seed}",
            title="Configuration",
        ))
        con.print()

    # Resolve policies to run
    if args.compare:
        policies_to_run = POLICY_ORDER
    else:
        # Resolve alias → full name
        resolved = POLICY_ALIASES.get(args.policy, args.policy)
        if resolved not in POLICY_ORDER:
            print(
                f"ERROR: Unknown policy '{args.policy}'. "
                f"Valid aliases: {list(POLICY_ALIASES)}\n"
                f"Full names: {POLICY_ORDER}",
                file=sys.stderr,
            )
            sys.exit(1)
        policies_to_run = [resolved]

    all_results: Dict[str, Dict] = {}

    for policy_name in policies_to_run:
        if args.plain:
            print(f"Running: {policy_name}")
        else:
            con.print(f"[bold yellow]Running:[/bold yellow] {policy_name}")

        result = _run_one(
            scenario=args.scenario,
            steps=args.steps,
            seed=args.seed,
            policy_name=policy_name,
            console=con,
            plain=args.plain,
            delay=args.delay,
            live_mode=args.live,
        )
        all_results[policy_name] = result

        r = result
        line = (
            f"  Lat {r['latency']:.1f} ms | "
            f"Acc {r['accuracy']:.3f} | "
            f"Deadline {r['deadline_success']*100:.1f}% | "
            f"Reward {r['cumulative_reward']:.1f}"
        )
        if args.plain:
            print(line)
        else:
            con.print(line)

    # Summary table (always when compare; single policy only if verbose enough)
    if args.compare or len(policies_to_run) > 1:
        _print_summary(all_results, con, args.plain)

    # Detailed breakdown for MARL-IoTP (or whatever single policy was run)
    focus = "MARL-IoTP-style Coordinated"
    if focus not in all_results:
        focus = policies_to_run[-1]
    r = all_results[focus]

    if args.plain:
        print()
        print(_rule())
        print(f"{focus} -- Detailed Breakdown")
        print(_rule())
    else:
        con.print()
        con.rule(f"[bold green]{focus} -- Detailed Breakdown[/bold green]")

    _print_model_dist(r.get("model_mix", {}),   focus, con, args.plain)
    _print_offload_dist(r.get("offload_mix", {}), focus, con, args.plain)

    # Footer
    if args.plain:
        print()
        print(_rule())
        print("Demo Complete")
        print(_rule())
        print(DISCLAIMER_PLAIN)
    else:
        con.print()
        con.rule("[bold blue]Demo Complete[/bold blue]")
        con.print(DISCLAIMER_RICH, justify="center")


if __name__ == "__main__":
    main()
