#!/usr/bin/env python
"""
Render the narrated MARL-IoTP explainer video from the live simulator.

Every simulator shot is produced by driving the real pygame Visualizer
headlessly (SDL dummy driver); the comparison numbers are computed by
`run_policy_comparison` at render time, so the video always matches the code.

Narration backend:
  * ElevenLabs   if ELEVENLABS_API_KEY (or ~/.config/elevenlabs/api_key) is set
                 and the key has the `text_to_speech` permission
  * edge-tts     fallback (pip install edge-tts)

Usage:
    PYTHONPATH=. python scripts/render_marl_iotp_video.py \
        --out demo/marl_iotp_live/assets/marl_iotp_demo.mp4
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

from demo.marl_iotp_live import visualizer as V  # noqa: E402
from demo.marl_iotp_live.sim import run_policy_comparison  # noqa: E402

# ── canvas layout ─────────────────────────────────────────────────────────────

CW, CH = 1920, 1080
FPS = 30
HEAD_H = 90                      # chapter bar above the simulator
SIM_X, SIM_Y = 0, HEAD_H         # 1600×900 simulator surface
SIDE_X = V.W                     # 320 px explainer column
CAP_Y = HEAD_H + V.H             # 90 px caption strip
GAP_S = 0.55                     # silence after each narration segment

BG = (10, 13, 19)
PANEL = (17, 22, 32)
FG = (230, 234, 242)
DIM = (128, 138, 160)
ACCENT = (74, 158, 255)
GREEN = (0, 204, 150)
ORANGE = (255, 161, 90)
RED = (239, 85, 59)
VIOLET = (171, 99, 250)
POLICY_CLR = {
    "Random": RED, "Greedy": (255, 127, 14),
    "NoCommunication": (99, 110, 250), "MARL-IoTP-style Coordinated": GREEN,
}
POLICY_SHORT = {
    "Random": "Random", "Greedy": "Greedy",
    "NoCommunication": "No-Comm (IPPO-like)",
    "MARL-IoTP-style Coordinated": "MARL-IoTP (coordinated)",
}

REPO_URL = "github.com/MHHamdan/MARL_for_IoT"


# ── fonts ─────────────────────────────────────────────────────────────────────

_FONT_DIRS = [Path.home() / ".fonts" / "inter", Path("/usr/share/fonts/truetype/inter")]


def _font(size: int, weight: str = "Regular") -> pygame.font.Font:
    for d in _FONT_DIRS:
        p = d / f"Inter-{weight}.ttf"
        if p.exists():
            return pygame.font.Font(str(p), size)
    return pygame.font.SysFont("dejavusans", size, bold=weight != "Regular")


class Fonts:
    def __init__(self) -> None:
        self.hero = _font(72, "Bold")
        self.h1 = _font(48, "Bold")
        self.h2 = _font(32, "SemiBold")
        self.body = _font(28)
        self.side_h = _font(22, "SemiBold")
        self.side = _font(18)
        self.cap = _font(26, "Medium") if (_FONT_DIRS[0] / "Inter-Medium.ttf").exists() else _font(26)
        self.small = _font(18)
        self.num = _font(40, "Bold")


# ── narration (TTS) ───────────────────────────────────────────────────────────

def _elevenlabs_key() -> Optional[str]:
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not key:
        p = Path.home() / ".config" / "elevenlabs" / "api_key"
        if p.exists():
            key = p.read_text().strip()
    return key or None


def _tts_elevenlabs(text: str, out: Path, key: str, voice: str) -> None:
    req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=mp3_44100_128",
        data=json.dumps({
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {"stability": 0.55, "similarity_boost": 0.8, "style": 0.1,
                               "use_speaker_boost": True},
        }).encode(),
        headers={"xi-api-key": key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        out.write_bytes(r.read())


def _tts_edge(text: str, out: Path, voice: str) -> None:
    import edge_tts
    asyncio.run(edge_tts.Communicate(text, voice, rate="-4%").save(str(out)))


def _cached(tts: Callable[[str, Path], None], tag: str, retries: int = 6) -> Callable[[str, Path], None]:
    """Cache narration per (backend, voice, text) and retry transient TTS failures."""
    cache = Path.home() / ".cache" / "marl_iotp_tts"
    cache.mkdir(parents=True, exist_ok=True)

    def run(text: str, out: Path) -> None:
        hit = cache / (hashlib.sha1(f"{tag}|{text}".encode()).hexdigest() + ".mp3")
        if not hit.exists():
            for attempt in range(retries):
                try:
                    tts(text, hit)
                    break
                except Exception as e:  # network TTS services drop connections under load
                    hit.unlink(missing_ok=True)
                    if attempt == retries - 1:
                        raise
                    wait = 5 * 2 ** attempt
                    print(f"[video] TTS attempt {attempt + 1} failed ({type(e).__name__}); retry in {wait}s")
                    time.sleep(wait)
        shutil.copyfile(hit, out)
    return run


# How acronyms should be spoken (captions keep the written form).
_SPOKEN = [
    ("MARL-IoTP", "Marl I.O.T.P."),
    ("MARL for IoT", "Marl for I.O.T."),
    ("MADDPG", "M.A.D.D.P.G."),
    ("MAPPO", "MAP-oh"),
    ("IPPO", "I.P.P.O."),
    ("IoT", "I.O.T."),
]


def _spoken(text: str) -> str:
    for written, said in _SPOKEN:
        text = text.replace(written, said)
    return text


def pick_tts(args) -> Callable[[str, Path], None]:
    tts = _pick_backend(args)
    return lambda t, o: tts(_spoken(t), o)


def _pick_backend(args) -> Callable[[str, Path], None]:
    key = _elevenlabs_key()
    if key and args.tts in ("auto", "elevenlabs"):
        probe = Path(tempfile.mkstemp(suffix=".mp3")[1])
        try:
            _tts_elevenlabs("Test.", probe, key, args.eleven_voice)
            print("[video] narration: ElevenLabs")
            return _cached(lambda t, o: _tts_elevenlabs(t, o, key, args.eleven_voice),
                           f"eleven|{args.eleven_voice}")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:200]
            if args.tts == "elevenlabs":
                sys.exit(f"[video] ElevenLabs failed: {e.code} {msg}")
            print(f"[video] ElevenLabs unavailable ({e.code}: {msg}) — falling back to edge-tts")
        finally:
            probe.unlink(missing_ok=True)
    print(f"[video] narration: edge-tts ({args.edge_voice})")
    return _cached(lambda t, o: _tts_edge(t, o, args.edge_voice), f"edge|{args.edge_voice}")


# ── audio helpers ─────────────────────────────────────────────────────────────

def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def to_wav(src: Path, dst: Path) -> float:
    subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-i", str(src),
                    "-ac", "1", "-ar", "44100", "-sample_fmt", "s16", str(dst)], check=True)
    with wave.open(str(dst)) as w:
        return w.getnframes() / w.getframerate()


# ── storyboard ────────────────────────────────────────────────────────────────

@dataclass
class Scene:
    kind: str                         # "card" | "sim" | "compare"
    chapter: str
    narration: str
    draw: Optional[Callable] = None   # for cards / compare
    scenario: str = ""
    policy: str = ""
    side: List[str] = field(default_factory=list)
    duration: float = 0.0
    wav: Optional[Path] = None


def _wrap(text: str, font, width: int) -> List[str]:
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if font.size(t)[0] <= width:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _text(s, text, font, color, x, y, anchor="topleft"):
    surf = font.render(text, True, color)
    r = surf.get_rect(**{anchor: (x, y)})
    s.blit(surf, r)
    return r


def _round(s, color, rect, r=14):
    pygame.draw.rect(s, color, rect, border_radius=r)


def card_title(s, F, t):
    s.fill(BG)
    _text(s, "MARL-IoTP", F.hero, ACCENT, CW // 2, 330, "center")
    _text(s, "Heterogeneous Multi-Agent Learning for", F.h2, FG, CW // 2, 430, "center")
    _text(s, "Perception-Aware Edge Orchestration", F.h2, FG, CW // 2, 475, "center")
    _text(s, "Live simulation walkthrough", F.body, DIM, CW // 2, 580, "center")
    _text(s, REPO_URL, F.small, DIM, CW // 2, 980, "center")


def card_problem(s, F, t):
    s.fill(BG)
    _text(s, "The coupled decision", F.h1, FG, 160, 130)
    _text(s, "Perception is not only an AI task — at the edge it is an operational decision.",
          F.body, DIM, 160, 205)
    models = [("MobileNet-Tiny", "65%", "50 MFLOPs", (99, 110, 250)),
              ("MobileNet-Small", "75%", "150 MFLOPs", ORANGE),
              ("MobileNet-Large", "85%", "300 MFLOPs", GREEN),
              ("ResNet-Edge", "92%", "500 MFLOPs", VIOLET)]
    for i, (n, acc, fl, c) in enumerate(models):
        x = 160 + i * 410
        _round(s, PANEL, (x, 300, 380, 200))
        pygame.draw.circle(s, c, (x + 40, 345), 14)
        _text(s, n, F.h2, FG, x + 66, 328)
        _text(s, f"accuracy {acc}", F.body, FG, x + 30, 395)
        _text(s, fl, F.body, DIM, x + 30, 440)
    costs = [("Compute", "heavier model → slower on a 1.5 GHz device"),
             ("Channel", "offloading over a weak Rayleigh-faded link costs time"),
             ("Load", "edge servers hold at most 10 concurrent tasks")]
    for i, (h, d) in enumerate(costs):
        y = 580 + i * 90
        _round(s, PANEL, (160, y, 1600, 70))
        _text(s, h, F.h2, ORANGE, 190, y + 16)
        _text(s, d, F.body, FG, 420, y + 19)


def card_contrib(s, F, t):
    s.fill(BG)
    _text(s, "Contribution", F.h1, FG, 160, 130)
    items = [
        ("1", "Heterogeneous agents",
         "Perception agents (IoT devices) choose the model + offload target; "
         "orchestration agents (edge servers) allocate compute."),
        ("2", "Learned communication",
         "Devices emit 8-dim messages; servers aggregate them with 2-head attention, "
         "so urgent devices get more weight."),
        ("3", "CTDE with MAPPO",
         "Centralised critic during training, fully decentralised execution "
         "at deployment."),
    ]
    for i, (n, h, d) in enumerate(items):
        y = 260 + i * 220
        _round(s, PANEL, (160, y, 1600, 190))
        pygame.draw.circle(s, ACCENT, (240, y + 95), 42)
        _text(s, n, F.h1, BG, 240, y + 95, "center")
        _text(s, h, F.h2, FG, 320, y + 35)
        for j, line in enumerate(_wrap(d, F.body, 1380)):
            _text(s, line, F.body, DIM, 320, y + 90 + j * 38)


def make_compare_card(title: str, subtitle: str, res: Dict[str, Dict]):
    metrics = [("Cumulative reward", "cumulative_reward", "{:.0f}", True),
               ("Avg latency (ms)", "latency", "{:.1f}", False),
               ("Deadlines met", "deadline_success", "{:.0%}", True),
               ("Jain's fairness", "fairness", "{:.2f}", True),
               ("Sim. accuracy", "accuracy", "{:.3f}", True)]

    def draw(s, F, t):
        s.fill(BG)
        _text(s, title, F.h1, FG, 160, 90)
        _text(s, subtitle, F.body, DIM, 160, 160)
        pols = list(res.keys())
        col_w = 300
        x0 = 560
        for k, p in enumerate(pols):
            _text(s, POLICY_SHORT[p], F.side_h, POLICY_CLR[p], x0 + k * col_w + col_w // 2, 250, "center")
        for i, (lab, key, fmt, higher) in enumerate(metrics):
            y = 300 + i * 125
            _round(s, PANEL, (160, y, 1600, 105))
            _text(s, lab, F.h2, FG, 190, y + 34)
            vals = [res[p][key] for p in pols]
            best = max(vals) if higher else min(vals)
            lo, hi = min(vals), max(vals)
            for k, (p, v) in enumerate(zip(pols, vals)):
                cx = x0 + k * col_w + col_w // 2
                c = POLICY_CLR[p] if v == best else FG
                _text(s, fmt.format(v), F.num if v == best else F.h2, c, cx, y + 40, "center")
                # reveal bar grows in over the first second
                frac = 0.0 if hi == lo else (v - lo) / (hi - lo)
                frac = frac if higher else 1 - frac
                bw = int((col_w - 80) * max(0.04, frac) * min(1.0, t / 1.0))
                _round(s, POLICY_CLR[p], (cx - (col_w - 80) // 2, y + 78, bw, 8), 4)
        _text(s, "Same scenario, same seed (42), 120 steps — computed live by run_policy_comparison()",
              F.small, DIM, 160, 960)
    return draw


def card_paper(s, F, t):
    s.fill(BG)
    _text(s, "Paper results — trained MAPPO model", F.h1, FG, 160, 110)
    _text(s, "20 devices · 3 edge servers · 1 cloud (reported in the paper)", F.body, DIM, 160, 180)
    rows = [("Random", "-1500.2", "210.5", "35.1%", "45.8"),
            ("Greedy", "-950.4", "168.2", "55.8%", "28.4"),
            ("IPPO", "-680.5", "142.8", "72.3%", "18.2"),
            ("MADDPG", "-520.3", "125.4", "78.5%", "12.8"),
            ("MARL-IoTP", "-403.7", "100.9", "90.4%", "0")]
    hdr = ["Method", "Reward", "Latency (ms)", "Accuracy", "Violations"]
    xs = [190, 640, 960, 1280, 1560]
    for x, h in zip(xs, hdr):
        _text(s, h, F.side_h, DIM, x, 270)
    for i, r in enumerate(rows):
        y = 310 + i * 92
        hl = r[0] == "MARL-IoTP"
        _round(s, (14, 40, 34) if hl else PANEL, (160, y, 1600, 78))
        for x, v in zip(xs, r):
            _text(s, v, F.h2, GREEN if hl else FG, x, y + 20)
    _text(s, "Ablations:  learned communication +38% reward  ·  attention +22% vs mean pooling",
          F.body, ACCENT, 160, 800)
    _text(s, "Scales to 50 devices while keeping 78.5% accuracy", F.body, DIM, 160, 850)


def card_outro(s, F, t):
    s.fill(BG)
    _text(s, "Run it yourself", F.h1, FG, CW // 2, 230, "center")
    cmds = ["pip install -r demo/marl_iotp_live/requirements.txt",
            "bash scripts/run_marl_iotp_visualizer.sh",
            "python -m demo.marl_iotp_live.cli --scenario paper_scalability_50 --compare --plain"]
    mono = pygame.font.SysFont("dejavusansmono", 26)
    for i, c in enumerate(cmds):
        y = 340 + i * 90
        _round(s, PANEL, (200, y, 1520, 66))
        _text(s, "$ " + c, mono, GREEN, 230, y + 18)
    _text(s, REPO_URL, F.h2, ACCENT, CW // 2, 700, "center")
    for i, line in enumerate([
        "The live demo is an illustrative simulator built on the paper's parameters.",
        "Its coordinated policy is an attention-inspired heuristic, not the trained MAPPO network.",
    ]):
        _text(s, line, F.small, DIM, CW // 2, 860 + i * 32, "center")


def build_storyboard(cmp_poor: Dict, cmp_50: Dict) -> List[Scene]:
    M = "MARL-IoTP-style Coordinated"
    pc, pg = cmp_poor[M], cmp_poor["Greedy"]
    sc, sg, sn = cmp_50[M], cmp_50["Greedy"], cmp_50["NoCommunication"]
    return [
        Scene("card", "", (
            "MARL-IoTP. Heterogeneous multi-agent reinforcement learning "
            "for perception-aware edge orchestration. Here is the idea, shown in a live simulation."),
            draw=card_title),
        Scene("card", "", (
            "On an IoT edge network, choosing a perception model is not only an accuracy choice. "
            "A heavier network is more accurate, but it costs compute on a small device, "
            "transmission time over a wireless channel that may be weak, "
            "and capacity on edge servers that may already be busy. "
            "So perception becomes an operational decision."),
            draw=card_problem),
        Scene("card", "", (
            "MARL-IoTP makes that decision with two kinds of learning agents. "
            "Perception agents on the devices pick a model and where to run it. "
            "Orchestration agents on the edge servers allocate compute. "
            "Devices send learned eight-dimensional messages, which the servers combine with attention. "
            "Training is centralised, execution is fully decentralised."),
            draw=card_contrib),
        Scene("sim", "Live simulator · poor wireless channel", (
            "This is the simulator in the repository, running live. "
            "IoT devices on the left, three edge servers in the middle, the cloud on the right. "
            "Each device's colour is the model it picked: blue is Tiny, orange Small, green Large, "
            "and purple ResNet. Lines show where each task runs, and thicker lines mean higher attention. "
            "In this poor-channel scenario, the coordinated policy moves weak-signal devices to light models "
            "run locally, and sends the rest to the least-loaded edge server."),
            scenario="illustrative_poor_channel", policy=M,
            side=["Policy: MARL-IoTP coordinated",
                  "Low-SNR devices → Tiny / Small, run locally",
                  "Good-SNR devices → least-loaded edge server",
                  "Line width = attention weight"]),
        Scene("sim", "Baseline · Greedy (always the most accurate model)", (
            "Now the greedy baseline: always the most accurate model, always offloaded. "
            "Every device turns purple and the servers fill up. "
            f"Accuracy is the highest, but latency nearly doubles, from {pc['latency']:.0f} "
            f"to {pg['latency']:.0f} milliseconds."),
            scenario="illustrative_poor_channel", policy="Greedy",
            side=["Policy: Greedy",
                  "Every device runs ResNet-Edge",
                  "Every task is offloaded",
                  "Accuracy up, latency up"]),
        Scene("sim", "Scalability · 50 devices, same 3 edge servers", (
            "Next, fifty devices share the same three edge servers. "
            "The window lists the first thirteen devices, and the server load bars now climb much higher. "
            "Edge capacity is contested, and this is where coordination matters most."),
            scenario="paper_scalability_50", policy=M,
            side=["50 devices · 3 edge servers",
                  "D0–D12 shown, the other 37 summarised",
                  "Watch the server load bars climb",
                  "Edge capacity is now contested"]),
        Scene("compare", "", (
            "Same scenario and seed, all four policies. "
            f"The coordinated policy gets the highest reward, {sc['cumulative_reward']:.0f}, "
            f"against {sg['cumulative_reward']:.0f} for greedy. "
            f"It cuts latency from {sg['latency']:.0f} to {sc['latency']:.0f} milliseconds, meets every deadline, "
            f"and keeps fairness at {sc['fairness']:.2f}, while agents that do not communicate "
            f"drop to {sn['fairness']:.2f}. "
            "It gives up a little raw accuracy to keep the whole system fast and fair."),
            draw=make_compare_card("50 devices · policy comparison",
                                   "paper_scalability_50 scenario, live simulator", cmp_50)),
        Scene("card", "", (
            "With the full trained model, the paper reports 90.4 percent accuracy, "
            "about 101 milliseconds of latency, and zero deadline violations, "
            "ahead of MADDPG, IPPO, greedy and random. "
            "Learned communication adds 38 percent reward, and attention another 22 percent "
            "over mean pooling."),
            draw=card_paper),
        Scene("card", "", (
            "One note on scope: the live demo uses the paper's parameters, "
            "but its coordinated policy is an attention-inspired heuristic, not the trained network. "
            "The training code, the baselines and this simulator are all open source "
            "in the MARL for IoT repository on GitHub."),
            draw=card_outro),
    ]


# ── rendering ─────────────────────────────────────────────────────────────────

def _sentences(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]


def draw_caption(s, F, scene: Scene, t: float) -> None:
    sents = _sentences(scene.narration)
    total = sum(len(x) for x in sents)
    speech = max(0.1, scene.duration - GAP_S)
    acc, cur = 0.0, sents[-1]
    for x in sents:
        acc += len(x) / total * speech
        if t < acc:
            cur = x
            break
    lines = _wrap(cur, F.cap, CW - 240)[:2]
    pygame.draw.rect(s, (6, 8, 12), (0, CAP_Y, CW, CH - CAP_Y))
    y0 = CAP_Y + (CH - CAP_Y) // 2 - (len(lines) * 34) // 2
    for i, line in enumerate(lines):
        _text(s, line, F.cap, FG, CW // 2, y0 + i * 34 + 17, "center")


def draw_chrome(s, F, scene: Scene) -> None:
    pygame.draw.rect(s, BG, (0, 0, CW, HEAD_H))
    _text(s, "MARL-IoTP", F.h2, ACCENT, 32, HEAD_H // 2, "midleft")
    _text(s, scene.chapter, F.h2, FG, 260, HEAD_H // 2, "midleft")
    pygame.draw.rect(s, PANEL, (SIDE_X, HEAD_H, CW - SIDE_X, V.H))
    _text(s, "What to notice", F.side_h, ACCENT, SIDE_X + 24, HEAD_H + 30)
    y = HEAD_H + 80
    for item in scene.side:
        for j, line in enumerate(_wrap(item, F.side, CW - SIDE_X - 64)):
            if j == 0:
                pygame.draw.circle(s, GREEN, (SIDE_X + 30, y + 11), 4)
            _text(s, line, F.side, FG, SIDE_X + 44, y)
            y += 26
        y += 18
    y = HEAD_H + V.H - 200
    _text(s, "Model colour", F.side_h, DIM, SIDE_X + 24, y)
    for i, (name, c) in enumerate(V.MODEL_CLR.items()):
        pygame.draw.circle(s, c, (SIDE_X + 34, y + 50 + i * 32), 9)
        _text(s, name, F.side, FG, SIDE_X + 54, y + 40 + i * 32)


def render(scenes: List[Scene], out_video: Path, args) -> None:
    pygame.init()
    pygame.display.set_mode((1, 1))
    F = Fonts()
    canvas = pygame.Surface((CW, CH))
    sim_surf = pygame.Surface((V.W, V.H))

    ff = subprocess.Popen([
        _ffmpeg(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CW}x{CH}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf), "-tune", "animation",
        "-pix_fmt", "yuv420p", str(out_video)], stdin=subprocess.PIPE)

    for idx, sc in enumerate(scenes):
        n_frames = int(round(sc.duration * FPS))
        print(f"[video] scene {idx + 1}/{len(scenes)} {sc.kind:<7} {sc.duration:5.1f}s")
        viz = None
        if sc.kind == "sim":
            ns = argparse.Namespace(scenario=sc.scenario, policy=sc.policy,
                                    fps=FPS, steps=args.steps, seed=args.seed)
            viz = V.Visualizer(ns)
            viz._fonts()
            viz._init_sim()
            viz.running = True
        for f in range(n_frames):
            t = f / FPS
            if viz is not None:
                # spread exactly `steps` env steps over the speaking part of the scene
                target = min(args.steps, int(args.steps * t / max(0.1, sc.duration - GAP_S)) + 1)
                while viz.info.get("step", 0) < target and not viz.terminated:
                    viz._step_once()
                viz.draw(sim_surf)
                canvas.fill(BG)
                canvas.blit(sim_surf, (SIM_X, SIM_Y))
                draw_chrome(canvas, F, sc)
            else:
                sc.draw(canvas, F, t)  # type: ignore[misc]
            draw_caption(canvas, F, sc, t)
            # 0.3 s fade in/out per scene
            fade = min(1.0, t / 0.3, (sc.duration - t) / 0.3)
            if fade < 1.0:
                veil = pygame.Surface((CW, CH))
                veil.set_alpha(int(255 * (1 - max(0.0, fade))))
                canvas.blit(veil, (0, 0))
            ff.stdin.write(pygame.image.tobytes(canvas, "RGB"))  # type: ignore[union-attr]
    ff.stdin.close()  # type: ignore[union-attr]
    ff.wait()
    pygame.quit()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="demo/marl_iotp_live/assets/marl_iotp_demo.mp4")
    ap.add_argument("--gif", default="demo/marl_iotp_live/assets/marl_iotp_demo_preview.gif",
                    help="short README preview GIF ('' to skip)")
    ap.add_argument("--tts", choices=["auto", "elevenlabs", "edge"], default="auto")
    ap.add_argument("--eleven-voice", default="onwK4e9ZLuTAKqWW03F9")   # "Daniel", steady broadcaster
    ap.add_argument("--edge-voice", default="en-US-AndrewMultilingualNeural")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--crf", type=int, default=24)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="marl_video_"))

    print("[video] computing policy comparisons ...")
    cmp_poor = run_policy_comparison("illustrative_poor_channel", args.steps, args.seed)
    cmp_50 = run_policy_comparison("paper_scalability_50", args.steps, args.seed)
    scenes = build_storyboard(cmp_poor, cmp_50)

    tts = pick_tts(args)
    for i, sc in enumerate(scenes):
        mp3, wav = work / f"s{i}.mp3", work / f"s{i}.wav"
        tts(sc.narration, mp3)
        sc.duration = to_wav(mp3, wav) + GAP_S
        sc.wav = wav

    narration = work / "narration.wav"
    with wave.open(str(narration), "wb") as outw:
        outw.setnchannels(1)
        outw.setsampwidth(2)
        outw.setframerate(44100)
        for sc in scenes:
            with wave.open(str(sc.wav)) as w:
                outw.writeframes(w.readframes(w.getnframes()))
            gap_frames = int(round(sc.duration * FPS)) / FPS - (sc.duration - GAP_S)
            outw.writeframes(b"\x00\x00" * int(round(gap_frames * 44100)))

    silent = work / "video.mp4"
    render(scenes, silent, args)

    subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-i", str(silent), "-i", str(narration),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest",
                    "-movflags", "+faststart", str(out)], check=True)
    total = sum(s.duration for s in scenes)
    print(f"[video] wrote {out}  ({total:.0f}s, {out.stat().st_size / 1e6:.1f} MB)")

    if args.gif:
        # preview = the live poor-channel shot (scene 4), 10 s, 960 px wide
        start = sum(s.duration for s in scenes[:3]) + 1.0
        palette = work / "pal.png"
        flt = "fps=12,scale=960:-1:flags=lanczos"
        subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", "10",
                        "-i", str(silent), "-vf", f"{flt},palettegen=max_colors=96", str(palette)], check=True)
        subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", "10",
                        "-i", str(silent), "-i", str(palette), "-lavfi",
                        f"{flt}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4", args.gif], check=True)
        print(f"[video] wrote {args.gif}  ({Path(args.gif).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
