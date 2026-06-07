#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
06_regime_connectedness.py
==========================
Nonlinear regime structure and system spillovers for USD/IDR & IDX-Composite
(IHSG): two-state Markov-switching (switching-variance) models giving smoothed
high-volatility regime probabilities, and Diebold-Yilmaz (2012, 2014)
connectedness on a four-node system (returns and |returns| of each series)
from a generalised FEVD, with a rolling-window total-connectedness index.
Single four-panel figure (a-d).

Reads  : data/usdidr_jkse.csv
Writes : figs/06_regime_connectedness.{pdf,png,eps}
         reports/06_regime_connectedness.txt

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
from statsmodels.tsa.api import VAR
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #
SAMPLE_START = "2022-01-01"
SAMPLE_END = None
N_REGIMES = 2
DY_LAG = 2
DY_HORIZON = 10
ROLL_WIN = 150
ROLL_STEP = 1
EVENTS = {"Inauguration": "2024-10-20", "MBG launch": "2025-01-06",
          "2026 budget": "2025-09-23"}
LABELS = {"USDIDR": "USD/IDR", "JKSE": "IHSG"}
COLORS = {"USDIDR": "#1f3b73", "JKSE": "#a6242b"}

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
        "axes.grid": True, "grid.color": "#dcdcdc", "grid.linewidth": 0.6,
        "xtick.direction": "in", "ytick.direction": "in",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "savefig.dpi": 300, "figure.dpi": 120,
        "legend.frameon": False,
    })


def panel(ax, tag: str, x: float = 0.02, y: float = 0.98, color="black"):
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left", color=color)


def save_fig(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "eps"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)


def event_lines(ax, index):
    lo, hi = index[0], index[-1]
    for name, d in EVENTS.items():
        ts = pd.Timestamp(d)
        if lo <= ts <= hi:
            ax.axvline(ts, color="#555555", ls=":", lw=1.0)
            ax.text(ts, ax.get_ylim()[1], f" {name}", rotation=90, va="top",
                    ha="left", fontsize=7, color="#555555")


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
# Markov-switching                                                             #
# --------------------------------------------------------------------------- #
def markov_switching(ret: pd.DataFrame, rep: Reporter) -> dict:
    rep.head(f"1. MARKOV-SWITCHING ({N_REGIMES}-state, switching variance)")
    probs = {}
    for c in ret.columns:
        res = MarkovRegression(ret[c], k_regimes=N_REGIMES, trend="c",
                               switching_variance=True).fit()
        var_by_regime = res.params[[f"sigma2[{k}]"
                                    for k in range(N_REGIMES)]].values
        hi = int(np.argmax(var_by_regime))
        rep.add(f">>> {LABELS[c]}   (logL = {res.llf:.2f})")
        for k in range(N_REGIMES):
            tag = " (high-vol)" if k == hi else " (low-vol)"
            rep.add(f"    regime {k}{tag:<11}: mean="
                    f"{res.params[f'const[{k}]']:+.4f}  "
                    f"std={np.sqrt(res.params[f'sigma2[{k}]']):.4f}")
        pmat = res.regime_transition[:, :, 0]
        rep.add("    transition matrix P[i->j]:")
        for i in range(N_REGIMES):
            rep.add("      " + "  ".join(f"{pmat[j, i]:.3f}"
                                         for j in range(N_REGIMES)))
        dur = res.expected_durations
        rep.add("    expected durations (days): "
                + ", ".join(f"r{k}={dur[k]:.1f}" for k in range(N_REGIMES)))
        rep.add("")
        probs[c] = pd.Series(res.smoothed_marginal_probabilities[hi],
                             index=ret.index, name=c)
    return probs


# --------------------------------------------------------------------------- #
# Diebold-Yilmaz connectedness                                                 #
# --------------------------------------------------------------------------- #
def gfevd(res, horizon: int) -> np.ndarray:
    sigma = np.asarray(res.sigma_u)
    phi = res.ma_rep(maxn=horizon)
    k = sigma.shape[0]
    sig_jj = np.diag(sigma)
    theta = np.zeros((k, k))
    denom = np.array([sum(phi[h][i, :] @ sigma @ phi[h][i, :]
                          for h in range(horizon)) for i in range(k)])
    for i in range(k):
        for j in range(k):
            num = sum((phi[h][i, :] @ sigma[:, j]) ** 2 for h in range(horizon))
            theta[i, j] = (num / sig_jj[j]) / denom[i]
    return theta / theta.sum(axis=1, keepdims=True)


def connectedness(ret: pd.DataFrame, rep: Reporter):
    nodes = pd.DataFrame({
        f"r:{LABELS[ret.columns[0]]}": ret.iloc[:, 0],
        f"r:{LABELS[ret.columns[1]]}": ret.iloc[:, 1],
        f"|r|:{LABELS[ret.columns[0]]}": ret.iloc[:, 0].abs(),
        f"|r|:{LABELS[ret.columns[1]]}": ret.iloc[:, 1].abs(),
    }).dropna()
    names = list(nodes.columns)
    k = len(names)

    theta = gfevd(VAR(nodes).fit(DY_LAG), DY_HORIZON)
    to_oth = 100.0 * (theta.sum(axis=0) - np.diag(theta))
    from_oth = 100.0 * (theta.sum(axis=1) - np.diag(theta))
    net = to_oth - from_oth
    total = 100.0 * (theta.sum() - np.trace(theta)) / k

    rep.head("2. DIEBOLD-YILMAZ CONNECTEDNESS (4-node generalised FEVD)")
    rep.add(f"  VAR lag={DY_LAG}, GFEVD horizon={DY_HORIZON} days")
    hdr = "  " + " " * 16 + "".join(f"{nm[:9]:>10}" for nm in names)
    rep.add(hdr)
    for i, nm in enumerate(names):
        rep.add(f"  {nm:<16}" + "".join(f"{100 * theta[i, j]:10.2f}"
                                        for j in range(k))
                + f"  | FROM={from_oth[i]:6.2f}")
    rep.add("  " + f"{'TO others':<16}"
            + "".join(f"{to_oth[j]:10.2f}" for j in range(k)))
    rep.add("  " + f"{'NET':<16}" + "".join(f"{net[j]:10.2f}" for j in range(k)))
    rep.add(f"  TOTAL CONNECTEDNESS INDEX = {total:.2f}%")

    idx = nodes.index
    roll_dates, roll_total = [], []
    for end in range(ROLL_WIN, len(nodes) + 1, ROLL_STEP):
        try:
            th = gfevd(VAR(nodes.iloc[end - ROLL_WIN:end]).fit(DY_LAG),
                       DY_HORIZON)
            roll_total.append(100.0 * (th.sum() - np.trace(th)) / k)
            roll_dates.append(idx[end - 1])
        except Exception:                                    # noqa: BLE001
            continue
    roll = pd.Series(roll_total, index=pd.DatetimeIndex(roll_dates))
    rep.add(f"  rolling total (win={ROLL_WIN}): mean={roll.mean():.2f}  "
            f"min={roll.min():.2f}  max={roll.max():.2f}")
    return theta, names, total, roll


# --------------------------------------------------------------------------- #
# Single 4-panel figure                                                        #
# --------------------------------------------------------------------------- #
def make_figure(ret, probs, conn):
    theta, names, total, roll = conn
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 8.0))

    # (a),(b) regime probabilities
    for col, (axx, c, tag) in enumerate(
            zip([ax[0, 0], ax[0, 1]], ret.columns, ["(a)", "(b)"])):
        p = probs[c]
        axx.plot(p.index, p.values, color=COLORS[c], lw=0.9,
                 label=f"{LABELS[c]} P(high-vol)")
        axx.fill_between(p.index, 0, 1, where=(p.values > 0.5),
                         color=COLORS[c], alpha=0.12, label="high-vol (P>0.5)")
        axx.set_ylim(0, 1)
        axx.set_ylabel("smoothed probability")
        axx.set_xlabel("Date")
        axx.xaxis.set_major_locator(mdates.YearLocator())
        axx.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        event_lines(axx, p.index)
        axx.plot([], [], color="#555555", ls=":", lw=1.0, label="policy events")
        axx.legend(loc="lower left", fontsize=8.0)
        panel(axx, tag)

    # (c) rolling total connectedness
    c_ax = ax[1, 0]
    c_ax.plot(roll.index, roll.values, color="#2a6f4e", lw=1.1,
              label=f"rolling total ({ROLL_WIN}-day)")
    c_ax.axhline(roll.mean(), color="#a6242b", ls="--", lw=1.0,
                 label=f"mean = {roll.mean():.1f}%")
    c_ax.set_ylabel("total connectedness (%)")
    c_ax.set_xlabel("Date")
    c_ax.xaxis.set_major_locator(mdates.YearLocator())
    c_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    event_lines(c_ax, roll.index)
    c_ax.plot([], [], color="#555555", ls=":", lw=1.0, label="policy events")
    c_ax.legend(loc="lower left", fontsize=8.0)
    panel(c_ax, "(c)")

    # (d) connectedness matrix heatmap
    d_ax = ax[1, 1]
    mat = 100.0 * theta
    im = d_ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=mat.max())
    d_ax.set_xticks(range(len(names)))
    d_ax.set_yticks(range(len(names)))
    d_ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7.5)
    d_ax.set_yticklabels(names, fontsize=7.5)
    for i in range(len(names)):
        for j in range(len(names)):
            d_ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center",
                      fontsize=7.5,
                      color="white" if mat[i, j] > mat.max() / 2 else "black")
    d_ax.set_xlabel("shock source (j)")
    d_ax.set_ylabel("receiver (i)")
    d_ax.grid(False)
    cb = fig.colorbar(im, ax=d_ax, fraction=0.046, pad=0.04)
    cb.set_label("variance share (%)")
    panel(d_ax, "(d)")

    fig.tight_layout()
    save_fig(fig, "06_regime_connectedness")


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    set_style()
    ret = load_returns()
    rep = Reporter("REGIME-SWITCHING & CONNECTEDNESS  (USD/IDR & IHSG)")
    rep.add(f"Sample : {ret.index[0].date()} -> {ret.index[-1].date()}  "
            f"(N={len(ret)})")
    probs = markov_switching(ret, rep)
    conn = connectedness(ret, rep)
    make_figure(ret, probs, conn)
    rep.head("FIGURE WRITTEN")
    rep.add("  figs/06_regime_connectedness.[pdf|png|eps]")
    rep.add("  (a=regime USD/IDR, b=regime IHSG, c=rolling connectedness, "
            "d=connectedness matrix)")
    rep.save("06_regime_connectedness.txt")
    print("06 done")


if __name__ == "__main__":
    main()
