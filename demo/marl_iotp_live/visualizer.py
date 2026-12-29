"""
Local animated visualizer for the MARL-IoTP live conference demo.

Uses pygame for a 1600×900 presentation window.
Falls back to a matplotlib animation if pygame is unavailable.

Run:
    python -m demo.marl_iotp_live.visualizer \\
        --scenario poor_channel --policy coordinated --fps 8 --seed 42 --steps 280

Keyboard:
    Space      pause / resume
    →          step one frame
    R          reset
    1-4        switch scenario
    P          cycle policy
    C          compare snapshot (all 4 policies)
    Esc / Q    quit

Live illustrative Gymnasium-style simulator based on paper parameters
— not real-time neural-network execution and not live MAPPO training.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── test guard: import is safe; only main() opens a window ───────────────────
_TESTING = os.environ.get("MARL_TESTING") == "1"

try:
    import pygame
    import pygame.gfxdraw
    HAS_PYGAME = True
except ImportError:
    HAS_PYGAME = False

from demo.marl_iotp_live.env import (
    DISCLAIMER, MODEL_NAMES, MODELS, OFFLOAD_TARGETS, SCENARIOS,
)
from demo.marl_iotp_live.policies import POLICY_ORDER, make_policy
from demo.marl_iotp_live.sim import (
    create_env_from_scenario, run_policy_comparison,
)

# ── colour palette ────────────────────────────────────────────────────────────

BG        = (13,  17,  23)
BG2       = (20,  25,  36)
FG        = (220, 225, 235)
DIM       = (110, 118, 138)
ACCENT    = (74,  158, 255)
BORDER    = (40,  50,  70)
PANEL_BG  = (18,  23,  34)

MODEL_CLR: Dict[str, Tuple[int,int,int]] = {
    "MobileNet-Tiny":  (99,  110, 250),
    "MobileNet-Small": (255, 161, 90),
    "MobileNet-Large": (0,   204, 150),
    "ResNet-Edge":     (171, 99,  250),
}
MODEL_ABBR: Dict[str, str] = {
    "MobileNet-Tiny": "Tiny",  "MobileNet-Small": "Small",
    "MobileNet-Large": "Large", "ResNet-Edge": "ResNet",
}

EDGE_CLR  = (0,   204, 150)
CLOUD_CLR = (239, 85,  59)
LOCAL_CLR = (102, 153, 187)

POLICY_CLR = {
    "Random":                      (239, 85,  59),
    "Greedy":                      (255, 127, 14),
    "NoCommunication":             (99,  110, 250),
    "MARL-IoTP-style Coordinated": (0,   204, 150),
}

# ── layout constants ──────────────────────────────────────────────────────────

W, H       = 1600, 900
TOP_H      = 58
BOT_H      = 155
MAIN_Y     = TOP_H
MAIN_H     = H - TOP_H - BOT_H   # 687
BOT_Y      = H - BOT_H

# x-centres / bounds of the three main columns
DEV_CX     = 145      # device circle centres
SRV_LX     = 440      # server box left edge
SRV_W      = 200      # server box width
SRV_RX     = SRV_LX + SRV_W
CLO_LX     = 830      # cloud box left edge
CLO_W      = 160
CLO_RX     = CLO_LX + CLO_W
KPI_X      = 1035     # KPI panel x start
KPI_W      = W - KPI_X - 20

MAX_DEV    = 13       # max device rows to display

# ── helpers ───────────────────────────────────────────────────────────────────

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))

def _lerp_clr(a: Tuple, b: Tuple, t: float) -> Tuple:
    t = _clamp(t, 0, 1)
    return tuple(int(a[i] + (b[i]-a[i])*t) for i in range(3))

def _alpha(color: Tuple, a: int) -> Tuple:
    return color[:3] + (a,)

def _txt(surf, text: str, font, color, x: int, y: int, align: str = "left") -> None:
    s = font.render(text, True, color)
    r = s.get_rect()
    if align == "center":
        r.center = (x, y)
    elif align == "right":
        r.right, r.centery = x, y
    else:
        r.topleft = (x, y)
    surf.blit(s, r)

def _fill_rect(surf, color, rect, radius: int = 6) -> None:
    pygame.draw.rect(surf, color, rect, border_radius=radius)

def _border_rect(surf, color, rect, w: int = 1, radius: int = 6) -> None:
    pygame.draw.rect(surf, color, rect, w, border_radius=radius)

def _dashed_line(
    surf, color,
    start: Tuple[float,float], end: Tuple[float,float],
    width: int = 1, dash: int = 9, gap: int = 5,
) -> None:
    dx, dy = end[0]-start[0], end[1]-start[1]
    dist = math.hypot(dx, dy)
    if dist < 1:
        return
    ux, uy = dx/dist, dy/dist
    pos, on = 0.0, True
    while pos < dist:
        seg = min(dash if on else gap, dist - pos)
        if on:
            x1 = int(start[0] + ux*pos);  y1 = int(start[1] + uy*pos)
            x2 = int(start[0] + ux*(pos+seg)); y2 = int(start[1] + uy*(pos+seg))
            pygame.draw.line(surf, color, (x1,y1), (x2,y2), width)
        pos += seg
        on  = not on

def _arrow(
    surf, color,
    start: Tuple[float,float], end: Tuple[float,float],
    width: int = 2, tip: int = 9, dashed: bool = False,
    glow: bool = False,
) -> None:
    s = (int(start[0]), int(start[1]))
    e = (int(end[0]),   int(end[1]))
    if glow:
        gc = _lerp_clr(color, (255,255,255), 0.3)
        if dashed:
            _dashed_line(surf, gc, s, e, width+3)
        else:
            pygame.draw.line(surf, gc, s, e, width+3)
    if dashed:
        _dashed_line(surf, color, s, e, width)
    else:
        pygame.draw.line(surf, color, s, e, width)
    # tip
    dx, dy = end[0]-start[0], end[1]-start[1]
    dist = math.hypot(dx, dy)
    if dist < 1:
        return
    ang = math.atan2(dy, dx)
    p1  = (int(e[0] - tip*math.cos(ang-0.42)), int(e[1] - tip*math.sin(ang-0.42)))
    p2  = (int(e[0] - tip*math.cos(ang+0.42)), int(e[1] - tip*math.sin(ang+0.42)))
    pygame.draw.polygon(surf, color, [e, p1, p2])

def _circle(surf, color, cx: int, cy: int, r: int, glow: bool = False) -> None:
    if glow:
        gs = pygame.Surface((r*2+12, r*2+12), pygame.SRCALPHA)
        gc = _alpha(_lerp_clr(color,(255,255,255),0.25), 70)
        pygame.draw.circle(gs, gc, (r+6, r+6), r+6)
        surf.blit(gs, (cx-r-6, cy-r-6))
    pygame.draw.circle(surf, color, (cx, cy), r)

def _load_color(load: float) -> Tuple[int,int,int]:
    if load < 0.45:
        return (0, 200, 120)
    if load < 0.70:
        return (255, 180, 0)
    return (239, 85, 59)

def _sparkline(
    surf, x: int, y: int, w: int, h: int,
    values: List[float], color, bg=PANEL_BG, label: str = "",
) -> None:
    _fill_rect(surf, bg, (x, y, w, h))
    _border_rect(surf, BORDER, (x, y, w, h))
    if label and pygame.font.get_init():
        pass  # drawn by caller
    if len(values) < 2:
        return
    n   = min(len(values), w - 6)
    vs  = values[-n:]
    lo, hi = min(vs), max(vs)
    if hi == lo:
        hi = lo + 0.001
    px, py, pw, ph = x+3, y+3, w-6, h-6
    # zero line
    if lo < 0 < hi:
        zy = int(py + ph * (hi / (hi-lo)))
        pygame.draw.line(surf, BORDER, (px, zy), (px+pw, zy), 1)
    pts = [
        (int(px + i*pw/(n-1)), int(py + ph*(1-(v-lo)/(hi-lo))))
        for i, v in enumerate(vs)
    ]
    pygame.draw.lines(surf, color, False, pts, 2)
    # fill under curve (alpha surface)
    fill_pts = [(px, py+ph)] + pts + [(px+pw, py+ph)]
    fill_surf = pygame.Surface((pw+1, ph+1), pygame.SRCALPHA)
    fp = [(p[0]-px, p[1]-py) for p in fill_pts]
    fc = _alpha(color, 40)
    pygame.draw.polygon(fill_surf, fc, fp)
    surf.blit(fill_surf, (px, py))

def _hbar(
    surf, x: int, y: int, w: int, h: int,
    items: List[Tuple[float, Tuple]],   # (fraction, color)
    bg=PANEL_BG,
) -> None:
    _fill_rect(surf, bg, (x, y, w, h))
    _border_rect(surf, BORDER, (x, y, w, h))
    bw_avail = w - 6
    cx = x + 3
    for frac, color in items:
        bw = int(frac * bw_avail)
        if bw < 1:
            continue
        _fill_rect(surf, color, (cx, y+4, bw, h-8), radius=3)
        cx += bw


# ══════════════════════════════════════════════════════════════════════════════
# Main Visualizer
# ══════════════════════════════════════════════════════════════════════════════

class Visualizer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.scenarios  = list(SCENARIOS.keys())
        self.pol_names  = POLICY_ORDER
        self.fps        = args.fps
        self.max_steps  = args.steps
        self.seed       = args.seed

        # resolve initial scenario / policy indices
        sc = args.scenario
        self.sc_idx  = self.scenarios.index(sc) if sc in self.scenarios else 2
        pn = _resolve_policy(args.policy)
        self.pol_idx = self.pol_names.index(pn) if pn in self.pol_names else 3

        self.running     = False
        self.terminated  = False
        self.alive       = True
        self.cmp_mode    = False
        self.cmp_results: Dict[str, Dict] = {}
        self.pulse       = 0.0

        self.obs:          Optional[np.ndarray] = None
        self.info:         Dict[str, Any]        = {}
        self.step_rewards: List[float]           = []

        self._env    = None
        self._policy = None

        # Fonts (initialized in run())
        self.f_title = self.f_label = self.f_small = self.f_tiny = None

    # ── simulation ────────────────────────────────────────────────────────────

    def _init_sim(self) -> None:
        sc  = self.scenarios[self.sc_idx]
        pn  = self.pol_names[self.pol_idx]
        env = create_env_from_scenario(sc, seed=self.seed, max_steps=self.max_steps)
        pol = make_policy(pn, seed=self.seed)
        obs, info = env.reset(seed=self.seed)
        pol.reset(seed=self.seed)
        self._env        = env
        self._policy     = pol
        self.obs         = obs
        self.info        = info
        self.step_rewards = []
        self.running     = False
        self.terminated  = False
        self.cmp_mode    = False

    def _step_once(self) -> None:
        if self.terminated or self._env is None:
            return
        actions, attn = self._policy.act(self.obs, self.info)
        self.obs, reward, self.terminated, _, self.info = self._env.step(actions, attn)
        self.step_rewards.append(reward)
        if self.terminated:
            self.running = False

    def _run_compare(self) -> None:
        sc = self.scenarios[self.sc_idx]
        self.cmp_results = run_policy_comparison(sc, self.max_steps, self.seed)
        self.cmp_mode    = True

    # ── events ────────────────────────────────────────────────────────────────

    def _handle_events(self) -> None:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.alive = False
            elif ev.type == pygame.KEYDOWN:
                self._on_key(ev.key)

    def _on_key(self, k: int) -> None:
        if k in (pygame.K_ESCAPE, pygame.K_q):
            self.alive = False
        elif k == pygame.K_SPACE:
            if self.cmp_mode:
                self.cmp_mode = False
            elif not self.terminated:
                self.running = not self.running
        elif k == pygame.K_RIGHT:
            if not self.terminated and not self.cmp_mode:
                self._step_once()
        elif k == pygame.K_r:
            self._init_sim()
        elif k == pygame.K_1:
            self.sc_idx = 0;  self._init_sim()
        elif k == pygame.K_2:
            self.sc_idx = 1;  self._init_sim()
        elif k == pygame.K_3:
            self.sc_idx = 2;  self._init_sim()
        elif k == pygame.K_4:
            self.sc_idx = 3;  self._init_sim()
        elif k == pygame.K_p:
            self.pol_idx = (self.pol_idx + 1) % len(self.pol_names)
            self._init_sim()
        elif k == pygame.K_c:
            self.running = False
            self._run_compare()

    # ── drawing ───────────────────────────────────────────────────────────────

    def _fonts(self) -> None:
        self.f_title = pygame.font.SysFont("monospace", 17, bold=True)
        self.f_label = pygame.font.SysFont("monospace", 13, bold=False)
        self.f_small = pygame.font.SysFont("monospace", 11)
        self.f_tiny  = pygame.font.SysFont("monospace",  9)

    def draw(self, screen) -> None:
        screen.fill(BG)
        self.pulse += 0.06
        if self.cmp_mode:
            self._draw_compare(screen)
            return
        self._draw_top_bar(screen)
        self._draw_diagram(screen)
        self._draw_kpi(screen)
        self._draw_bottom(screen)

    # ── top bar ───────────────────────────────────────────────────────────────

    def _draw_top_bar(self, screen) -> None:
        pygame.draw.rect(screen, (16, 21, 32), (0, 0, W, TOP_H))
        pygame.draw.line(screen, BORDER, (0, TOP_H-1), (W, TOP_H-1))

        sc   = self.scenarios[self.sc_idx]
        pn   = self.pol_names[self.pol_idx]
        step = self.info.get("step", 0)
        ms   = self.info.get("max_steps", self.max_steps)
        st   = ("DONE" if self.terminated else ("RUNNING" if self.running else "PAUSED"))
        stc  = (DIM if self.terminated else (EDGE_CLR if self.running else (255,200,80)))

        _txt(screen, "MARL-IoTP Live Demo", self.f_title, ACCENT, 14, TOP_H//2, "left")
        _txt(screen, f"│ {sc.replace('_',' ').title()}",self.f_label, DIM,    250, TOP_H//2)
        _txt(screen, f"│ {_short_policy(pn)}",          self.f_label, FG,     530, TOP_H//2)
        _txt(screen, f"│ Step {step}/{ms}",             self.f_label, FG,     760, TOP_H//2)
        _txt(screen, f"│ {st}",                         self.f_label, stc,    930, TOP_H//2)
        # disclaimer right-aligned on its own row (avoids overlapping the status)
        _txt(screen, DISCLAIMER, self.f_tiny, DIM, W-12, 12, "right")

    # ── main diagram ──────────────────────────────────────────────────────────

    def _draw_diagram(self, screen) -> None:
        info = self.info
        if not info:
            return
        dtab: List[Dict] = info.get("device_table", [])
        stab: List[Dict] = info.get("server_table", [])
        n_dev  = info.get("n_devices", len(dtab))
        n_srv  = info.get("n_edge_servers", len(stab))
        cl     = info.get("cloud_load", 0.2)

        n_disp = min(n_dev, MAX_DEV)
        dh     = MAIN_H / n_disp
        dev_r  = int(_clamp(dh * 0.34, 16, 28))
        dev_ys = [int(MAIN_Y + dh*(i+0.5)) for i in range(n_disp)]

        sh     = MAIN_H / n_srv
        srv_bh = int(_clamp(sh*0.68, 60, 140))
        srv_ys = [int(MAIN_Y + sh*(j+0.5)) for j in range(n_srv)]

        cloud_y = H // 2

        # ── arrows (behind nodes) ─────────────────────────────────────────────
        for i in range(n_disp):
            d  = dtab[i] if i < len(dtab) else {}
            ot = d.get("offload", "edge")
            has_task = d.get("has_task", False)
            attn = float(d.get("attention", 1.0/n_dev))
            lw   = max(1, int(1.5 + attn * 8))
            glow = has_task

            dev_rx = DEV_CX + dev_r
            dy     = dev_ys[i]

            if ot == "edge":
                sid = d.get("assigned_server_id", i % n_srv)
                if sid < 0:
                    sid = i % n_srv
                sid = min(sid, n_srv-1)
                sy  = srv_ys[sid]
                _arrow(screen, EDGE_CLR, (dev_rx, dy), (SRV_LX, sy), lw, glow=glow)
            elif ot == "cloud":
                _arrow(screen, CLOUD_CLR,
                       (dev_rx, dy), (CLO_LX, cloud_y),
                       lw, dashed=True, glow=glow)
            else:  # local
                # small loop arc at left of device
                lx = DEV_CX - dev_r - 4
                pygame.draw.arc(screen, LOCAL_CLR,
                    (lx-16, dy-16, 32, 32), 0, math.pi, lw)

        # edge→cloud backbone
        if n_srv > 0:
            _arrow(screen, (100,70,180),
                   (SRV_RX, srv_ys[n_srv//2]), (CLO_LX, cloud_y),
                   1, dashed=True)

        # ── cloud box ─────────────────────────────────────────────────────────
        cl_color = _load_color(cl)
        bx, by, bw, bh = CLO_LX, cloud_y-80, CLO_W, 160
        _fill_rect(screen, (20, 15, 42), (bx, by, bw, bh))
        _border_rect(screen, (100,70,180), (bx, by, bw, bh), 2)
        _txt(screen, "☁ Cloud", self.f_label, (180,140,240), bx+bw//2, by+32, "center")
        # cloud load bar
        bar_w = bw - 20
        _fill_rect(screen, BORDER, (bx+10, by+55, bar_w, 12))
        _fill_rect(screen, cl_color, (bx+10, by+55, int(bar_w*cl), 12))
        _txt(screen, f"Load {cl:.0%}", self.f_tiny, DIM, bx+bw//2, by+75, "center")
        # legend
        _txt(screen, "── edge   - - cloud   ◉ local", self.f_tiny, DIM, CLO_LX, BOT_Y-16)

        # ── servers ───────────────────────────────────────────────────────────
        for j in range(n_srv):
            s   = stab[j] if j < len(stab) else {}
            sl  = s.get("load", 0.5)
            sc_ = _load_color(sl)
            at  = s.get("active_tasks", 0)
            sy  = srv_ys[j]
            bx  = SRV_LX
            byt = sy - srv_bh//2
            _fill_rect(screen, (12, 35, 22), (bx, byt, SRV_W, srv_bh))
            _border_rect(screen, (40,100,60), (bx, byt, SRV_W, srv_bh), 2)
            _txt(screen, f"S{j}",      self.f_label, FG,  bx+SRV_W//2, byt+14, "center")
            _txt(screen, f"{at} task{'s'if at!=1 else ''}",
                 self.f_small, DIM, bx+SRV_W//2, byt+30, "center")
            # load bar bg
            lb_x, lb_y, lb_w, lb_h = bx+12, byt+srv_bh-28, SRV_W-24, 14
            _fill_rect(screen, BORDER,  (lb_x, lb_y, lb_w, lb_h))
            _fill_rect(screen, sc_,     (lb_x, lb_y, int(lb_w*sl), lb_h))
            _txt(screen, f"{sl:.0%}", self.f_tiny, sc_, bx+SRV_W//2, byt+srv_bh-8, "center")

        # ── devices ───────────────────────────────────────────────────────────
        for i in range(n_disp):
            d     = dtab[i] if i < len(dtab) else {}
            model = d.get("model", "MobileNet-Small")
            col   = MODEL_CLR.get(model, (120,120,120))
            has_t = d.get("has_task", False)
            met   = d.get("met_deadline", True)
            snr   = d.get("snr_db", 15.0)
            bat   = d.get("battery", 0.8)
            dy    = dev_ys[i]

            # glow when active
            _circle(screen, col, DEV_CX, dy, dev_r, glow=has_t)
            # border: red if missed deadline
            bc = (220, 60, 60) if (has_t and not met) else (255,255,255)
            pygame.draw.circle(screen, bc, (DEV_CX, dy), dev_r, 2)
            # label
            _txt(screen, f"D{i}", self.f_small, (255,255,255), DEV_CX, dy, "center")
            # model abbr
            _txt(screen, MODEL_ABBR.get(model,"?"), self.f_tiny, col, DEV_CX+dev_r+4, dy-5)
            # SNR indicator
            snr_col = EDGE_CLR if snr >= 12 else ((255,180,0) if snr >= 8 else CLOUD_CLR)
            _txt(screen, f"{snr:.0f}dB", self.f_tiny, snr_col, DEV_CX+dev_r+4, dy+7)
            # battery mini bar
            bw_ = 26
            _fill_rect(screen, BORDER,  (DEV_CX-dev_r-3-bw_, dy-4, bw_, 8))
            bc2 = (60,200,100) if bat > 0.4 else ((255,160,0) if bat > 0.2 else CLOUD_CLR)
            _fill_rect(screen, bc2, (DEV_CX-dev_r-3-bw_, dy-4, int(bw_*bat), 8))

        # overflow label
        if n_dev > MAX_DEV:
            _txt(screen, f"…+{n_dev-MAX_DEV} more devices",
                 self.f_tiny, DIM, DEV_CX, BOT_Y-16, "center")

        # column headers
        _txt(screen, "IoT Devices",  self.f_small, ACCENT, DEV_CX,       MAIN_Y+4, "center")
        _txt(screen, "Edge Servers", self.f_small, (100,200,130),
             SRV_LX+SRV_W//2, MAIN_Y+4, "center")
        _txt(screen, "Cloud",        self.f_small, (160,120,220),
             CLO_LX+CLO_W//2,  MAIN_Y+4, "center")

    # ── KPI panel ─────────────────────────────────────────────────────────────

    def _draw_kpi(self, screen) -> None:
        info = self.info
        x, y, w = KPI_X, MAIN_Y+2, KPI_W

        def kpi(label: str, val: str, color=FG, note: str = "") -> None:
            nonlocal y
            _fill_rect(screen, PANEL_BG, (x, y, w, 46), radius=5)
            _border_rect(screen, BORDER, (x, y, w, 46), radius=5)
            _txt(screen, label, self.f_tiny,  DIM,   x+8,   y+8)
            _txt(screen, val,   self.f_label, color, x+8,   y+26)
            if note:
                _txt(screen, note, self.f_tiny, DIM,  x+w-8, y+30, "right")
            y += 50

        lat   = info.get("latency", 0)
        acc   = info.get("accuracy", 0)
        dead  = info.get("deadline_success", 0)
        fair  = info.get("fairness", 1)
        rew   = info.get("cumulative_reward", 0)
        eng   = info.get("energy", 0)
        thru  = info.get("throughput", 0)

        lat_c  = EDGE_CLR  if lat  < 120 else ((255,180,0) if lat  < 180 else CLOUD_CLR)
        dead_c = EDGE_CLR  if dead > 0.85 else ((255,180,0) if dead > 0.6  else CLOUD_CLR)
        fair_c = EDGE_CLR  if fair > 0.80 else ((255,180,0) if fair > 0.6  else CLOUD_CLR)

        kpi("Avg Latency",      f"{lat:.1f} ms",        lat_c)
        kpi("Sim. Accuracy",    f"{acc:.3f}",            FG)
        kpi("Deadline %",       f"{dead*100:.1f}%",      dead_c)
        kpi("Jain's Fairness",  f"{fair:.3f}",           fair_c)
        kpi("Cumul. Reward",    f"{rew:.1f}",            ACCENT)
        kpi("Avg Energy",       f"{eng*1000:.2f} mJ",    FG)
        kpi("Throughput",       f"{thru:.2f} task/step", DIM)

        # keyboard cheat-sheet
        y += 6
        for key, desc in [
            ("Space", "pause/resume"), ("→", "step"), ("R", "reset"),
            ("1-4", "scenario"), ("P", "policy"), ("C", "compare"), ("Q", "quit"),
        ]:
            _fill_rect(screen, PANEL_BG, (x, y, w, 20), radius=3)
            _txt(screen, f"[{key}]", self.f_tiny, ACCENT, x+6,    y+10)
            _txt(screen, desc,       self.f_tiny, DIM,    x+52,   y+10)
            y += 22

        # policy name below
        y += 4
        pn = self.pol_names[self.pol_idx]
        _txt(screen, f"Policy: {_short_policy(pn)}", self.f_small, EDGE_CLR, x+8, y)

    # ── bottom strip ─────────────────────────────────────────────────────────

    def _draw_bottom(self, screen) -> None:
        pygame.draw.line(screen, BORDER, (0, BOT_Y), (W, BOT_Y))
        info = self.info
        step_hist = info.get("step_history", [])
        model_mix = info.get("model_mix", {})
        offload_mix = info.get("offload_mix", {})
        events = info.get("event_log", [])

        by = BOT_Y + 8
        bh = BOT_H - 16

        # reward sparkline
        if self.step_rewards:
            _sparkline(screen, 8, by, 360, bh, self.step_rewards, EDGE_CLR)
            _txt(screen, "Cumul. Reward/step", self.f_tiny, DIM, 12, by+4)

        # model mix bar
        mix_items = [
            (model_mix.get(mn, 0.0), MODEL_CLR.get(mn, (120,120,120)))
            for mn in MODEL_NAMES
        ]
        _hbar(screen, 378, by, 240, bh, mix_items)
        _txt(screen, "Model Mix", self.f_tiny, DIM, 382, by+4)
        # legend
        lx = 382
        for mn in MODEL_NAMES:
            if model_mix.get(mn, 0) > 0.02:
                c = MODEL_CLR[mn]
                pygame.draw.rect(screen, c, (lx, by+bh-18, 8, 8))
                _txt(screen, MODEL_ABBR[mn], self.f_tiny, DIM, lx+10, by+bh-14)
                lx += 45

        # offload mix bar
        off_colors = {"local": LOCAL_CLR, "edge": EDGE_CLR, "cloud": CLOUD_CLR}
        off_items = [(offload_mix.get(t, 0.0), off_colors[t]) for t in OFFLOAD_TARGETS]
        _hbar(screen, 628, by, 220, bh, off_items)
        _txt(screen, "Offload Mix", self.f_tiny, DIM, 632, by+4)
        # legend
        lx = 632
        for t, c in off_colors.items():
            if offload_mix.get(t, 0) > 0.01:
                pygame.draw.rect(screen, c, (lx, by+bh-18, 8, 8))
                _txt(screen, t, self.f_tiny, DIM, lx+10, by+bh-14)
                lx += 55

        # event log
        ex = 858
        _fill_rect(screen, PANEL_BG, (ex, by, W-ex-8, bh))
        _border_rect(screen, BORDER, (ex, by, W-ex-8, bh))
        _txt(screen, "Events", self.f_tiny, DIM, ex+6, by+4)
        for k, ev in enumerate(events[:5]):
            _txt(screen, f"› {ev}", self.f_tiny, (140,160,180), ex+6, by+18+k*24)

    # ── compare overlay ───────────────────────────────────────────────────────

    def _draw_compare(self, screen) -> None:
        screen.fill((10, 13, 20))
        _txt(screen, "Policy Comparison Snapshot", self.f_title, ACCENT, W//2, 40, "center")
        sc = self.scenarios[self.sc_idx]
        _txt(screen, f"Scenario: {sc.replace('_',' ').title()}  |  Seed: {self.seed}  |  Steps: {self.max_steps}",
             self.f_small, DIM, W//2, 68, "center")

        if not self.cmp_results:
            _txt(screen, "Running…", self.f_label, FG, W//2, H//2, "center")
            return

        cols  = ["Latency(ms)", "Accuracy", "Deadline%", "Fairness", "Reward", "Energy(mJ)"]
        keys  = ["latency","accuracy","deadline_success","fairness","cumulative_reward","energy"]
        col_w = 155
        header_y = 110
        row_h    = 62
        x0       = (W - (len(cols)+1)*col_w)//2

        # header
        _txt(screen, "Policy", self.f_small, DIM, x0+5, header_y)
        for ci, c in enumerate(cols):
            _txt(screen, c, self.f_small, DIM, x0+(ci+1)*col_w, header_y, "center")
        pygame.draw.line(screen, BORDER, (x0, header_y+16), (x0+(len(cols)+1)*col_w, header_y+16))

        rows = list(self.cmp_results.items())
        for ri, (pname, res) in enumerate(rows):
            ry  = header_y + 26 + ri*row_h
            col = POLICY_CLR.get(pname, FG)
            if "MARL-IoTP" in pname:
                _fill_rect(screen, (15,30,20), (x0, ry-4, (len(cols)+1)*col_w, row_h-4))
            sn = "MARL-IoTP" if "MARL" in pname else pname.split()[0]
            _txt(screen, sn, self.f_label, col, x0+5, ry+14)

            vals = {
                "latency":           res.get("latency",0),
                "accuracy":          res.get("accuracy",0),
                "deadline_success":  res.get("deadline_success",0),
                "fairness":          res.get("fairness",1),
                "cumulative_reward": res.get("cumulative_reward",0),
                "energy":            res.get("energy",0),
            }
            for ci, key in enumerate(keys):
                v = vals[key]
                if key == "deadline_success":
                    txt = f"{v*100:.1f}%"
                elif key == "energy":
                    txt = f"{v*1000:.2f}"
                elif key == "accuracy":
                    txt = f"{v:.3f}"
                elif key == "latency":
                    txt = f"{v:.1f}"
                else:
                    txt = f"{v:.2f}"
                _txt(screen, txt, self.f_label, FG, x0+(ci+1)*col_w, ry+14, "center")

        # bar chart: reward
        chart_x, chart_y, chart_w, chart_h = x0, header_y+28+len(rows)*row_h+20, (len(cols)+1)*col_w, 180
        _txt(screen, "Cumulative Reward", self.f_small, DIM, chart_x, chart_y-16)
        max_r = max(abs(res.get("cumulative_reward",0)) for res in self.cmp_results.values()) or 1
        bw = chart_w // len(rows) - 10
        for ri, (pname, res) in enumerate(rows):
            bx = chart_x + ri*(bw+10)
            rv = res.get("cumulative_reward",0)
            frac = rv / max_r if max_r > 0 else 0
            bh = max(4, int(abs(frac)*chart_h*0.8))
            by = chart_y + chart_h - bh if rv >= 0 else chart_y + chart_h
            col = POLICY_CLR.get(pname, FG)
            _fill_rect(screen, col, (bx, by, bw, bh), radius=4)
            sn = "MARL" if "MARL" in pname else pname.split()[0]
            _txt(screen, sn, self.f_tiny, DIM, bx+bw//2, chart_y+chart_h+12, "center")
            _txt(screen, f"{rv:.0f}", self.f_tiny, col, bx+bw//2, by-14, "center")

        _txt(screen, "Press any key to return", self.f_small, DIM, W//2, H-30, "center")

    # ── main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        if _TESTING:
            return

        if not HAS_PYGAME:
            _run_matplotlib(self)
            return

        # Detect headless environment (SSH without X forwarding)
        if sys.platform.startswith("linux"):
            display = os.environ.get("DISPLAY", "") or os.environ.get("WAYLAND_DISPLAY", "")
            if not display:
                _print_headless_help(self)
                return

        try:
            pygame.init()
            if not pygame.display.get_init():
                raise RuntimeError("pygame display subsystem failed to init")
            pygame.display.set_caption("MARL-IoTP Live Demo")
            screen = pygame.display.set_mode((W, H))
        except Exception as e:
            print(f"[MARL-IoTP] pygame display error: {e}")
            _print_headless_help(self)
            return
        self._fonts()
        self._init_sim()
        clock = pygame.time.Clock()

        while self.alive:
            self._handle_events()
            if self.running and not self.terminated:
                self._step_once()
            self.draw(screen)
            pygame.display.flip()
            clock.tick(self.fps)

        pygame.quit()


# ── headless helper ──────────────────────────────────────────────────────────

def _print_headless_help(viz: "Visualizer") -> None:
    """Called when no display is available (headless SSH server)."""
    args_sc  = viz.scenarios[viz.sc_idx]
    # Use short alias for readability in suggested commands
    _pol_map = {
        "Random": "random", "Greedy": "greedy",
        "NoCommunication": "nocom",
        "MARL-IoTP-style Coordinated": "coordinated",
    }
    args_pol = _pol_map.get(viz.pol_names[viz.pol_idx], "coordinated")
    seed     = viz.seed
    steps    = viz.max_steps

    print()
    print("=" * 72)
    print("  MARL-IoTP: No local display detected (headless/SSH server)")
    print("=" * 72)
    print()
    print("  The pygame visualizer requires a local monitor attached to this")
    print("  machine.  You are connected via SSH without X11 forwarding.")
    print()
    print("  ── Option 1 (recommended): Dash browser app ─────────────────────")
    print(f"  PYTHONPATH=. python -m demo.marl_iotp_live.dash_app \\")
    print(f"      --scenario {args_sc} --policy {args_pol} \\")
    print(f"      --seed {seed} --steps {steps} --host 0.0.0.0 --port 8050")
    print()
    print("  Then open http://<your-server-ip>:8050 in your local browser.")
    print()
    print("  ── Option 2: Streamlit dashboard ────────────────────────────────")
    print(f"  PYTHONPATH=. streamlit run demo/marl_iotp_live/app.py \\")
    print(f"      --server.port 8502 --server.address 0.0.0.0")
    print()
    print("  ── Option 3: Terminal CLI (no browser needed) ───────────────────")
    print(f"  PYTHONPATH=. python -m demo.marl_iotp_live.cli \\")
    print(f"      --scenario {args_sc} --policy {args_pol} \\")
    print(f"      --seed {seed} --steps {steps} --live --plain")
    print()
    print("  ── Option 4: Run pygame on your local laptop ────────────────────")
    print("  git clone / rsync this repo to your laptop, then:")
    print(f"  python -m demo.marl_iotp_live.visualizer \\")
    print(f"      --scenario {args_sc} --policy {args_pol} --fps 8 \\")
    print(f"      --seed {seed} --steps {steps}")
    print()
    print("=" * 72)


# ── matplotlib fallback ───────────────────────────────────────────────────────

def _run_matplotlib(viz: Visualizer) -> None:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.animation as anim
        import matplotlib.patches as mpatches
    except ImportError:
        print("Neither pygame nor matplotlib is available. Please install one.")
        sys.exit(1)

    viz._init_sim()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5),
                             facecolor="#0d1117",
                             gridspec_kw={"width_ratios": [2, 2, 1]})
    fig.suptitle(
        f"MARL-IoTP Live Demo — {viz.scenarios[viz.sc_idx].replace('_',' ').title()}",
        color="white", fontsize=13,
    )
    for ax in axes:
        ax.set_facecolor("#0d1117")
        for sp in ax.spines.values():
            sp.set_color("#2a3050")

    reward_line, = axes[2].plot([], [], color="#00CC96", lw=1.5)
    axes[2].set_title("Reward/step", color="#7090b0", fontsize=10)
    axes[2].tick_params(colors="grey")

    def _update(_frame):
        if viz.running and not viz.terminated:
            viz._step_once()

        info = viz.info
        dtab = info.get("device_table", [])
        stab = info.get("server_table", [])

        for ax in axes[:2]:
            ax.cla()
            ax.set_facecolor("#0d1117")

        # devices
        ax0 = axes[0]
        ax0.set_title("IoT Devices", color="#4a9eff", fontsize=10)
        ax0.set_xlim(0, 1); ax0.set_ylim(-0.5, len(dtab)-0.5)
        for i, d in enumerate(dtab[:12]):
            m = d.get("model","MobileNet-Small")
            c = [v/255 for v in MODEL_CLR.get(m,(120,120,120))]
            ax0.barh(len(dtab)-1-i, 1, color=c, alpha=0.7, height=0.6)
            ax0.text(0.02, len(dtab)-1-i,
                     f"D{i} {MODEL_ABBR.get(m,'?')} {d.get('offload','?')} SNR:{d.get('snr_db',0):.0f}",
                     va="center", fontsize=7, color="white")
        ax0.set_yticks([]); ax0.set_xticks([])

        # servers
        ax1 = axes[1]
        ax1.set_title("Edge Servers", color="#50c888", fontsize=10)
        ax1.set_xlim(0,1); ax1.set_ylim(-0.5, len(stab)-0.5)
        for j, s in enumerate(stab):
            l = s.get("load",0)
            c = [v/255 for v in _load_color(l)]
            ax1.barh(j, l, color=c, height=0.5)
            ax1.text(0.02, j, f"S{j}  {l:.0%}", va="center", fontsize=9, color="white")
        ax1.set_yticks([]); ax1.set_xticks([])

        # reward
        axes[2].cla()
        axes[2].set_facecolor("#0d1117")
        axes[2].set_title(
            f"Reward  cum={info.get('cumulative_reward',0):.1f}", color="#7090b0", fontsize=9
        )
        if viz.step_rewards:
            axes[2].plot(viz.step_rewards, color="#00CC96", lw=1.2)
        axes[2].tick_params(colors="grey")

        fig.suptitle(
            f"MARL-IoTP  {viz.scenarios[viz.sc_idx].replace('_',' ')} "
            f"| {_short_policy(viz.pol_names[viz.pol_idx])} "
            f"| step {info.get('step',0)}/{info.get('max_steps',viz.max_steps)}",
            color="white", fontsize=11,
        )
        return []

    ani = anim.FuncAnimation(fig, _update, interval=int(1000/viz.fps), blit=False, cache_frame_data=False)
    plt.tight_layout()
    try:
        plt.show()
    except Exception as e:
        print(f"Display error: {e}\nTry setting DISPLAY or use --mode cli")


# ── utilities ─────────────────────────────────────────────────────────────────

def _resolve_policy(name: str) -> str:
    from demo.marl_iotp_live.policies import POLICY_ALIASES
    return POLICY_ALIASES.get(name, name)


def _short_policy(name: str) -> str:
    if "MARL-IoTP" in name:
        return "MARL-IoTP Coord."
    if "NoComm" in name or "NoCom" in name:
        return "NoCommunication"
    return name.split()[0]


# ── entry point ───────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MARL-IoTP local animated visualizer (pygame / matplotlib)"
    )
    parser.add_argument("--scenario",    default="paper_default",  choices=list(SCENARIOS))
    parser.add_argument("--policy",      default="coordinated",
                        help="Policy alias: random|greedy|nocom|coordinated|marl")
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--steps",       type=int, default=280)
    parser.add_argument("--fps",         type=int, default=8)
    parser.add_argument("--width",       type=int, default=1600, help="Window width")
    parser.add_argument("--height",      type=int, default=900,  help="Window height")
    parser.add_argument("--record-gif",  action="store_true", help="(stub) record GIF")
    parser.add_argument("--record-mp4",  action="store_true", help="(stub) record MP4")
    return parser.parse_args()


def main() -> None:
    if _TESTING:
        print("MARL_TESTING=1 — skipping window, imports OK")
        return

    args = _parse_args()
    print(f"[MARL-IoTP] {DISCLAIMER}")
    print(f"[MARL-IoTP] backend: {'pygame' if HAS_PYGAME else 'matplotlib'}")
    print(f"[MARL-IoTP] scenario={args.scenario}  policy={args.policy}"
          f"  seed={args.seed}  steps={args.steps}  fps={args.fps}")
    print("[MARL-IoTP] Controls: Space=pause  →=step  R=reset  1-4=scenario  P=policy  C=compare  Q=quit")

    if args.record_gif or args.record_mp4:
        print("[MARL-IoTP] Note: --record-gif / --record-mp4 not yet implemented")

    viz = Visualizer(args)
    viz.run()


if __name__ == "__main__":
    main()
