#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
05_wavelet_quantile.py
======================
Time-frequency and distributional dependence between USD/IDR and IDX-Composite
(IHSG): wavelet coherence with phase (lead-lag) arrows and cone of influence,
and the cross-quantilogram (Han, Linton, Oka & Whang, 2016) for directional
quantile-to-quantile predictability with stationary-bootstrap inference.
Single three-panel figure (a-c).

Reads  : data/usdidr_jkse.csv
Writes : figs/05_wavelet_quantile.{pdf,png,eps}
         reports/05_wavelet_quantile.txt

Author : Sandy H. S. Herho
Date   : 2026-06-07
License: MIT
"""

from __future__ import annotations

import warnings
from datetime import datetime
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycwt

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #
SAMPLE_START = "2022-01-01"
SAMPLE_END = None
DJ = 1.0 / 12.0
WCT_MC_SIG = False          # MC significance is slow; off by default
WCT_MC_COUNT = 300
CQ_LAG = 1
CQ_GRID = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
CQ_BOOT = 500
CQ_BLOCK = 20
CQ_REPORT_PAIRS = [(0.05, 0.05), (0.95, 0.95),
                   (0.05, 0.95), (0.95, 0.05), (0.50, 0.50)]
SEED = 42
LABELS = {"USDIDR": "USD/IDR", "JKSE": "IHSG"}

BASE = Path(__file__).resolve().parent.parent
DATA_CSV = BASE / "data" / "usdidr_jkse.csv"
FIG_DIR = BASE / "figs"
REP_DIR = BASE / "reports"
SCRIPT = Path(__file__).name


# --------------------------------------------------------------------------- #
# Shared helpers                                                               #
# --------------------------------------------------------------------------- #
def set_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.edgecolor": "#333333", "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "savefig.dpi": 300, "figure.dpi": 120,
        "legend.frameon": False,
    })


def panel(ax, tag: str, x: float = 0.012, y: float = 0.97, color="black"):
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left", color=color)


def save_fig(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "eps"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)


class Reporter:
    def __init__(self, title: str):
        self.lines: list[str] = []
        self.rule("=")
        self.add(title)
        self.add("Author : Sandy H. S. Herho   |   License: MIT")
        self.add(f"Script : {SCRIPT}")
        self.add(f"Created: {datetime.now():%Y-%m-%d %H:%M:%S}")
        self.rule("=")

    def add(self, s: str = "") -> None:
        self.lines.append(s)

    def rule(self, ch: str = "-") -> None:
        self.lines.append(ch * 78)

    def head(self, s: str) -> None:
        self.add("")
        self.rule()
        self.add(s)
        self.rule()

    def save(self, name: str) -> None:
        REP_DIR.mkdir(parents=True, exist_ok=True)
        (REP_DIR / name).write_text("\n".join(self.lines) + "\n")


# --------------------------------------------------------------------------- #
# Data                                                                         #
# --------------------------------------------------------------------------- #
def load_returns():
    df = pd.read_csv(DATA_CSV, parse_dates=["Date"], index_col="Date")
    df = df.loc[SAMPLE_START:SAMPLE_END].dropna()
    return 100.0 * np.log(df).diff().dropna()


# --------------------------------------------------------------------------- #
# Cross-quantilogram                                                           #
# --------------------------------------------------------------------------- #
def _cq(x, y, ax_q, ay_q, k):
    psi_x = (x <= np.quantile(x, ax_q)).astype(float) - ax_q
    psi_y = (y <= np.quantile(y, ay_q)).astype(float) - ay_q
    num = np.mean(psi_x[:-k] * psi_y[k:])
    den = np.sqrt(np.mean(psi_x ** 2) * np.mean(psi_y ** 2))
    return num / den


def _stationary_boot_idx(n, b_rep, block, rng):
    p = 1.0 / block
    idx = np.empty((b_rep, n), dtype=int)
    for b in range(b_rep):
        i = rng.integers(0, n)
        for t in range(n):
            if t > 0:
                i = rng.integers(0, n) if rng.random() < p else (i + 1) % n
            idx[b, t] = i
    return idx


# --------------------------------------------------------------------------- #
# Single 3-panel figure                                                        #
# --------------------------------------------------------------------------- #
def make_figure(ret, rep: Reporter):
    cols = list(ret.columns)
    fig = plt.figure(figsize=(11.0, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.30,
                          wspace=0.28)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # ---- (a) wavelet coherence ------------------------------------------- #
    x = (ret[cols[0]] - ret[cols[0]].mean()).values
    y = (ret[cols[1]] - ret[cols[1]].mean()).values
    dt = 1.0 / 252.0
    wct, awct, coi, freq, _ = pycwt.wct(
        x, y, dt, dj=DJ, sig=WCT_MC_SIG, significance_level=0.95,
        mc_count=WCT_MC_COUNT if WCT_MC_SIG else 0)
    period = 1.0 / freq
    t = mdates.date2num(ret.index.to_pydatetime())

    rep.head("1. WAVELET COHERENCE (Morlet; period in years)")
    rep.add(f"  scales dj={DJ:.4f}; periods {period.min():.3f}-"
            f"{period.max():.2f} yr; MC significance={WCT_MC_SIG}")
    for lo, hi, lab in [(0.0, 0.08, "<1 month"), (0.08, 0.5, "1-6 months"),
                        (0.5, 5.0, ">6 months")]:
        m = (period >= lo) & (period < hi)
        if m.any():
            rep.add(f"  mean coherence [{lab:>10}] = {np.nanmean(wct[m]):.4f}")
    rep.add(f"  global mean coherence = {np.nanmean(wct):.4f}")

    cf = ax_a.contourf(t, period, wct, levels=np.linspace(0, 1, 21),
                       cmap="viridis", extend="both")
    st = max(len(t) // 45, 1)
    sp = max(len(period) // 18, 1)
    ax_a.quiver(t[::st], period[::sp], np.cos(awct)[::sp, ::st],
                np.sin(awct)[::sp, ::st], color="white", scale=30,
                width=0.0015, headwidth=4)
    ax_a.plot(t, coi, color="white", lw=1.4)
    ax_a.fill_between(t, coi, period.max(), color="white", alpha=0.35,
                      hatch="x")
    ax_a.set_yscale("log")
    ax_a.set_ylim(period.max(), period.min())
    ax_a.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(
        lambda v, _: f"{v:g}"))
    ax_a.xaxis.set_major_locator(mdates.YearLocator())
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_a.set_xlabel("Date")
    ax_a.set_ylabel("period (years)")
    cb = fig.colorbar(cf, ax=ax_a, pad=0.02)
    cb.set_label("wavelet coherence")
    coi_h = plt.Line2D([], [], color="white", lw=1.4)
    edge_h = plt.Rectangle((0, 0), 1, 1, facecolor="white", alpha=0.5,
                           hatch="xx")
    leg = ax_a.legend([coi_h, edge_h], ["cone of influence",
                                        "edge-affected region"],
                      loc="lower left", fontsize=8.5, framealpha=0.6)
    leg.get_frame().set_facecolor("0.2")
    for txt in leg.get_texts():
        txt.set_color("white")
    panel(ax_a, "(a)", color="white")

    # ---- (b),(c) cross-quantilogram heatmaps ----------------------------- #
    x_fx, y_eq = ret[cols[0]].values, ret[cols[1]].values
    rng = np.random.default_rng(SEED)
    boot = _stationary_boot_idx(len(x_fx), CQ_BOOT, CQ_BLOCK, rng)
    band = 1.96 / np.sqrt(len(x_fx) - CQ_LAG)

    rep.head(f"2. CROSS-QUANTILOGRAM (lag k={CQ_LAG}, predictor -> response)")
    rep.add(f"  iid 95% band (guide) = +/-{band:.4f}; p-values via stationary "
            f"bootstrap (B={CQ_BOOT}, block={CQ_BLOCK}).")

    directions = [("USD/IDR -> IHSG", x_fx, y_eq, ax_b, "(b)"),
                  ("IHSG -> USD/IDR", y_eq, x_fx, ax_c, "(c)")]
    grids = []
    for dlabel, xp, yp, _, _ in directions:
        g = np.array([[_cq(xp, yp, axq, ay, CQ_LAG) for axq in CQ_GRID]
                      for ay in CQ_GRID])
        grids.append(g)
        rep.add("")
        rep.add(f"  >>> {dlabel}")
        for axq, ay in CQ_REPORT_PAIRS:
            obs = _cq(xp, yp, axq, ay, CQ_LAG)
            bvals = np.array([_cq(xp[boot[bb]], yp[boot[bb]], axq, ay, CQ_LAG)
                              for bb in range(CQ_BOOT)])
            pval = np.mean(np.abs(bvals - bvals.mean()) >= np.abs(obs))
            star = "*" if pval < 0.05 else " "
            rep.add(f"    pred q={axq:.2f}, resp q={ay:.2f}: CQ={obs:+.4f}  "
                    f"boot-p={pval:.3f}{star}")

    vmax = max(np.abs(g).max() for g in grids)
    im = None
    for (dlabel, _, _, axx, tag), g in zip(directions, grids):
        im = axx.imshow(g, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                        origin="lower")
        axx.set_xticks(range(len(CQ_GRID)))
        axx.set_yticks(range(len(CQ_GRID)))
        axx.set_xticklabels([f"{q:.2f}" for q in CQ_GRID], rotation=45,
                            fontsize=8)
        axx.set_yticklabels([f"{q:.2f}" for q in CQ_GRID], fontsize=8)
        axx.set_xlabel(f"predictor quantile [{dlabel.split(' -> ')[0]}]")
        axx.set_ylabel(f"response quantile [{dlabel.split(' -> ')[1]}]")
        for i in range(len(CQ_GRID)):
            for j in range(len(CQ_GRID)):
                if abs(g[i, j]) > band:
                    axx.text(j, i, "\u2022", ha="center", va="center",
                             fontsize=10, color="black")
        panel(axx, tag)
    cb2 = fig.colorbar(im, ax=[ax_b, ax_c], fraction=0.046, pad=0.04)
    cb2.set_label("cross-quantilogram  (\u2022 : |CQ| > iid band)")

    save_fig(fig, "05_wavelet_quantile")


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    set_style()
    ret = load_returns()
    rep = Reporter("WAVELET COHERENCE & CROSS-QUANTILOGRAM  (USD/IDR & IHSG)")
    rep.add(f"Sample : {ret.index[0].date()} -> {ret.index[-1].date()}  "
            f"(N={len(ret)})")
    make_figure(ret, rep)
    rep.head("FIGURE WRITTEN")
    rep.add("  figs/05_wavelet_quantile.[pdf|png|eps]")
    rep.add("  (a=wavelet coherence, b=CQ USD/IDR->IHSG, c=CQ IHSG->USD/IDR)")
    rep.save("05_wavelet_quantile.txt")
    print("05 done")


if __name__ == "__main__":
    main()
