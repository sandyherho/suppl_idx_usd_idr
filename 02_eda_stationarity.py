#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
02_eda_stationarity.py
======================
Exploratory analysis, distributional diagnostics, the unit-root battery
(ADF / Phillips-Perron / KPSS / DF-GLS / Zivot-Andrews-with-break) and
data-driven structural-break dating for the USD/IDR & IDX-Composite (IHSG)
system. Produces a single four-panel figure (a-d) and a numerical report.

Reads  : data/usdidr_jkse.csv
Writes : figs/02_eda_stationarity.{pdf,png,eps}
         reports/02_eda_stationarity.txt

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
import ruptures as rpt
from arch.unitroot import ADF, DFGLS, KPSS, PhillipsPerron
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf, zivot_andrews

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #
SAMPLE_START = "2022-01-01"
SAMPLE_END = None
N_BREAKS = 3
LB_LAGS = 20
ACF_LAGS = 30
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


def panel(ax, tag: str, x: float = 0.02, y: float = 0.98) -> None:
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left")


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
def load_data():
    df = pd.read_csv(DATA_CSV, parse_dates=["Date"], index_col="Date")
    df = df.loc[SAMPLE_START:SAMPLE_END].dropna()
    lev = np.log(df)
    ret = 100.0 * lev.diff().dropna()
    return df, lev, ret


# --------------------------------------------------------------------------- #
# Analysis                                                                     #
# --------------------------------------------------------------------------- #
def describe(ret: pd.DataFrame, rep: Reporter) -> None:
    rep.head("1. DESCRIPTIVE STATISTICS OF DAILY LOG-RETURNS (in %)")
    hdr = f"{'statistic':<18}" + "".join(f"{LABELS[c]:>14}" for c in ret.columns)
    rep.add(hdr)
    rep.add("-" * len(hdr))
    funcs = {
        "n": len, "mean": np.mean, "median": np.median, "std. dev.": np.std,
        "minimum": np.min, "maximum": np.max,
        "skewness": stats.skew, "ex. kurtosis": stats.kurtosis,
    }
    for name, fn in funcs.items():
        rep.add(f"{name:<18}" + "".join(f"{fn(ret[c]):>14.4f}"
                                        for c in ret.columns))
    rep.add("")
    for c in ret.columns:
        jb, jbp = stats.jarque_bera(ret[c])
        lb = acorr_ljungbox(ret[c], lags=[LB_LAGS], return_df=True)
        lb2 = acorr_ljungbox(ret[c] ** 2, lags=[LB_LAGS], return_df=True)
        a_stat, a_p, _, _ = het_arch(ret[c], nlags=LB_LAGS)
        rep.add(f"[{LABELS[c]}]")
        rep.add(f"  Jarque-Bera      stat={jb:12.4f}  p={jbp:7.4f}")
        rep.add(f"  Ljung-Box(r,{LB_LAGS})   stat={lb['lb_stat'].iloc[0]:12.4f}"
                f"  p={lb['lb_pvalue'].iloc[0]:7.4f}")
        rep.add(f"  Ljung-Box(r^2,{LB_LAGS}) stat={lb2['lb_stat'].iloc[0]:12.4f}"
                f"  p={lb2['lb_pvalue'].iloc[0]:7.4f}")
        rep.add(f"  ARCH-LM({LB_LAGS})       stat={a_stat:12.4f}  p={a_p:7.4f}")
        rep.add("")


def _fmt_cv(cv: dict) -> str:
    return ", ".join(f"{k}:{v:.3f}" for k, v in cv.items())


def unit_roots(lev, ret, rep: Reporter) -> None:
    rep.head("2. UNIT-ROOT / STATIONARITY BATTERY")
    rep.add("H0: ADF/PP/DF-GLS/ZA -> unit root; KPSS -> stationary.")
    for label, data, trend in [("LOG-LEVELS", lev, "ct"),
                               ("LOG-RETURNS", ret, "c")]:
        rep.add("")
        rep.add(f">>> {label}")
        for c in data.columns:
            x = data[c].values
            adf, pp = ADF(x, trend=trend), PhillipsPerron(x, trend=trend)
            kpss, dfgls = KPSS(x, trend=trend), DFGLS(x, trend=trend)
            za = zivot_andrews(x, trim=0.15,
                               regression="ct" if trend == "ct" else "c")
            rep.add(f"  [{LABELS[c]}]")
            rep.add(f"    ADF      stat={adf.stat:9.4f}  p={adf.pvalue:7.4f}")
            rep.add(f"    PP       stat={pp.stat:9.4f}  p={pp.pvalue:7.4f}")
            rep.add(f"    DF-GLS   stat={dfgls.stat:9.4f}  "
                    f"(cv {_fmt_cv(dfgls.critical_values)})")
            rep.add(f"    KPSS     stat={kpss.stat:9.4f}  p={kpss.pvalue:7.4f}")
            rep.add(f"    Zivot-Andrews stat={za[0]:9.4f}  p={za[1]:7.4f}  "
                    f"break={data.index[int(za[4])].date()}")
            rep.add("")


def structural_breaks(lev, rep: Reporter) -> dict:
    rep.head("3. DATA-DRIVEN STRUCTURAL BREAKS (Binseg, l2, bivariate)")
    z = (lev - lev.mean()) / lev.std()
    idx = rpt.Binseg(model="l2").fit(z.values).predict(n_bkps=N_BREAKS)[:-1]
    dates = [lev.index[i] for i in idx]
    for i, d in zip(idx, dates):
        rep.add(f"  break at obs {i:5d}  ->  {d.date()}")
    return {"dates": dates}


# --------------------------------------------------------------------------- #
# Single 4-panel figure                                                        #
# --------------------------------------------------------------------------- #
def make_figure(lev, ret, breaks):
    n = len(ret)
    ci = 1.96 / np.sqrt(n)
    lags = np.arange(1, ACF_LAGS + 1)
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 8.0))

    # (a) standardised log-levels with breaks
    a = ax[0, 0]
    zl = (lev - lev.mean()) / lev.std()
    for c in lev.columns:
        a.plot(zl.index, zl[c], color=COLORS[c], lw=1.0, label=LABELS[c])
    for d in breaks["dates"]:
        a.axvline(d, color="#555555", ls="--", lw=0.9)
    a.plot([], [], color="#555555", ls="--", lw=0.9, label="structural break")
    a.set_ylabel("standardised log-level")
    a.set_xlabel("Date")
    a.xaxis.set_major_locator(mdates.YearLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a.legend(loc="lower right", fontsize=8.5)
    panel(a, "(a)")

    # (b) log-returns
    b = ax[0, 1]
    for c in ret.columns:
        b.plot(ret.index, ret[c], color=COLORS[c], lw=0.6, label=LABELS[c])
    b.axhline(0, color="#999999", lw=0.6)
    b.set_ylabel("log-return (%)")
    b.set_xlabel("Date")
    b.xaxis.set_major_locator(mdates.YearLocator())
    b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    b.legend(loc="lower right", fontsize=8.5)
    panel(b, "(b)")

    # (c) normal Q-Q of standardised returns
    c_ax = ax[1, 0]
    allv = []
    for c in ret.columns:
        zr = ((ret[c] - ret[c].mean()) / ret[c].std()).values
        (osm, osr), _ = stats.probplot(zr, dist="norm")
        c_ax.scatter(osm, osr, s=5, color=COLORS[c], alpha=0.6,
                     label=LABELS[c])
        allv.extend([osm.min(), osm.max(), osr.min(), osr.max()])
    lim = [min(allv), max(allv)]
    c_ax.plot(lim, lim, color="black", lw=1.0, label="normal reference")
    c_ax.set_xlabel("theoretical quantiles")
    c_ax.set_ylabel("standardised empirical quantiles")
    c_ax.legend(loc="upper left", bbox_to_anchor=(0.06, 0.98), fontsize=8.5)
    panel(c_ax, "(c)")

    # (d) ACF of squared returns
    d_ax = ax[1, 1]
    width = 0.4
    for k, c in enumerate(ret.columns):
        a_sq = acf(ret[c] ** 2, nlags=ACF_LAGS, fft=True)[1:]
        d_ax.bar(lags + (k - 0.5) * width, a_sq, width=width,
                 color=COLORS[c], label=LABELS[c])
    d_ax.axhline(ci, color="#777777", ls="--", lw=0.8, label="95% bound")
    d_ax.axhline(-ci, color="#777777", ls="--", lw=0.8)
    d_ax.axhline(0, color="black", lw=0.6)
    d_ax.set_xlabel("lag")
    d_ax.set_ylabel("ACF of squared returns")
    d_ax.legend(loc="upper right", fontsize=8.5)
    panel(d_ax, "(d)")

    fig.tight_layout()
    save_fig(fig, "02_eda_stationarity")


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    set_style()
    df, lev, ret = load_data()

    rep = Reporter("EDA, STATIONARITY & STRUCTURAL BREAKS  (USD/IDR & IHSG)")
    rep.add(f"Sample : {df.index[0].date()} -> {df.index[-1].date()}  "
            f"(N levels={len(df)}, N returns={len(ret)})")
    describe(ret, rep)
    unit_roots(lev, ret, rep)
    breaks = structural_breaks(lev, rep)
    make_figure(lev, ret, breaks)
    rep.head("FIGURE WRITTEN")
    rep.add("  figs/02_eda_stationarity.[pdf|png|eps]  "
            "(a=levels, b=returns, c=Q-Q, d=ACF r^2)")
    rep.save("02_eda_stationarity.txt")
    print("02 done")


if __name__ == "__main__":
    main()
