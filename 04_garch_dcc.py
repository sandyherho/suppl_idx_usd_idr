#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_garch_dcc.py
===============
Volatility and time-varying dependence for USD/IDR & IDX-Composite (IHSG).
Univariate GARCH/EGARCH/GJR (Student-t) selected by BIC, then a robust
Engle (2002) DCC-GARCH(1,1) estimated by two-step Gaussian QMLE with MULTIPLE
random starts, an explicit likelihood-ratio test of DCC against constant
conditional correlation (CCC), and the profile log-likelihood surface over
(alpha, beta) to confirm the optimum. Single four-panel figure (a-d).

Reads  : data/usdidr_jkse.csv
Writes : figs/04_garch_dcc.{pdf,png,eps}   reports/04_garch_dcc.txt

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
from arch import arch_model
from scipy import stats
from scipy.optimize import minimize
from statsmodels.tsa.stattools import acf

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #
SAMPLE_START = "2022-01-01"
SAMPLE_END = None
ANNUALISE = np.sqrt(252.0)
ACF_LAGS = 30
DCC_STARTS = [(0.02, 0.95), (0.05, 0.90), (0.10, 0.80),
              (0.03, 0.96), (0.15, 0.70), (0.01, 0.98)]
GRID_N = 45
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
# Univariate GARCH family                                                      #
# --------------------------------------------------------------------------- #
def fit_univariate(series: pd.Series, rep: Reporter):
    specs = {"GARCH(1,1)": dict(vol="GARCH", p=1, q=1),
             "EGARCH(1,1)": dict(vol="EGARCH", p=1, o=1, q=1),
             "GJR-GARCH(1,1)": dict(vol="GARCH", p=1, o=1, q=1)}
    results = {}
    rep.add(f"  {'specification':<16}{'logL':>12}{'AIC':>12}{'BIC':>12}")
    for name, kw in specs.items():
        r = arch_model(series, mean="Constant", dist="t", **kw).fit(disp="off")
        results[name] = r
        rep.add(f"  {name:<16}{r.loglikelihood:12.2f}{r.aic:12.2f}"
                f"{r.bic:12.2f}")
    best = min(results, key=lambda k: results[k].bic)
    rep.add(f"  selected by BIC: {best}")
    return best, results[best]


# --------------------------------------------------------------------------- #
# DCC(1,1) two-step QMLE (robust)                                              #
# --------------------------------------------------------------------------- #
def dcc_neg_loglik(theta, z, qbar):
    a, b = theta
    if a < 0 or b < 0 or a + b >= 0.9999:
        return 1e10
    q = qbar.copy()
    acc = 0.0
    for t in range(z.shape[0]):
        if t > 0:
            q = (1.0 - a - b) * qbar + a * np.outer(z[t - 1], z[t - 1]) + b * q
        d = np.sqrt(np.diag(q))
        r = q / np.outer(d, d)
        det = r[0, 0] * r[1, 1] - r[0, 1] * r[1, 0]
        if det <= 0:
            return 1e10
        r_inv = np.array([[r[1, 1], -r[0, 1]], [-r[1, 0], r[0, 0]]]) / det
        zt = z[t]
        acc += np.log(det) + zt @ r_inv @ zt - zt @ zt
    return 0.5 * acc


def dcc_path(theta, z, qbar):
    a, b = theta
    q = qbar.copy()
    rho = np.empty(z.shape[0])
    for t in range(z.shape[0]):
        if t > 0:
            q = (1.0 - a - b) * qbar + a * np.outer(z[t - 1], z[t - 1]) + b * q
        d = np.sqrt(np.diag(q))
        rho[t] = q[0, 1] / (d[0] * d[1])
    return rho


def estimate_dcc(std_resid: pd.DataFrame, rep: Reporter):
    z = std_resid.values
    qbar = np.cov(z, rowvar=False)
    best = None
    for x0 in DCC_STARTS:
        r = minimize(dcc_neg_loglik, x0=np.array(x0), args=(z, qbar),
                     method="SLSQP", bounds=[(0.0, 0.5), (0.0, 0.999)],
                     constraints=[{"type": "ineq",
                                   "fun": lambda x: 0.9999 - x[0] - x[1]}],
                     options={"ftol": 1e-10, "maxiter": 500})
        if best is None or r.fun < best.fun:
            best = r
    a, b = best.x
    ll_dcc = -best.fun
    ll_ccc = -dcc_neg_loglik(np.array([0.0, 0.0]), z, qbar)
    lr = 2.0 * (ll_dcc - ll_ccc)
    lr_p = stats.chi2.sf(max(lr, 0.0), df=2)
    rho = dcc_path(best.x, z, qbar)

    rep.head("2. ROBUST DCC-GARCH(1,1) (multi-start QMLE + CCC test)")
    rep.add(f"  starts tried        = {len(DCC_STARTS)}")
    rep.add(f"  alpha (news)        = {a:.6f}")
    rep.add(f"  beta  (persistence) = {b:.6f}")
    rep.add(f"  alpha + beta        = {a + b:.6f}")
    rep.add(f"  DCC log-likelihood  = {ll_dcc:.4f}")
    rep.add(f"  CCC log-likelihood  = {ll_ccc:.4f}")
    rep.add(f"  LR (DCC vs CCC)     = {lr:.4f}  df=2  p={lr_p:.4f}")
    verdict = ("DCC dynamics significant" if lr_p < 0.05
               else "CCC adequate (no significant correlation dynamics)")
    rep.add(f"  verdict             : {verdict}")
    rep.add(f"  mean rho_t          = {rho.mean():.4f}")
    rep.add(f"  min / max rho_t     = {rho.min():.4f} / {rho.max():.4f}")
    rep.add(f"  std(rho_t)          = {rho.std():.5f}")
    return (a, b), pd.Series(rho, index=std_resid.index), (ll_dcc, ll_ccc,
                                                           lr, lr_p), qbar, z


def ll_surface(z, qbar):
    aa = np.linspace(0.0, 0.30, GRID_N)
    bb = np.linspace(0.0, 0.98, GRID_N)
    surf = np.full((GRID_N, GRID_N), np.nan)
    for ia, a in enumerate(aa):
        for ib, b in enumerate(bb):
            if a + b < 0.9999:
                val = dcc_neg_loglik(np.array([a, b]), z, qbar)
                if val < 1e9:
                    surf[ib, ia] = -val
    return aa, bb, surf


# --------------------------------------------------------------------------- #
# Single 4-panel figure                                                        #
# --------------------------------------------------------------------------- #
def make_figure(cond_vol, rho, std_resid, ab, surf_data):
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 8.0))

    # (a) annualised conditional volatility
    a = ax[0, 0]
    for c in cond_vol.columns:
        a.plot(cond_vol.index, cond_vol[c] * ANNUALISE, color=COLORS[c],
               lw=0.9, label=LABELS[c])
    a.set_ylabel("annualised conditional volatility (%)")
    a.set_xlabel("Date")
    a.xaxis.set_major_locator(mdates.YearLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a.legend(loc="upper left", bbox_to_anchor=(0.07, 0.98), fontsize=8.5)
    panel(a, "(a)")

    # (b) DCC dynamic conditional correlation
    b = ax[0, 1]
    b.plot(rho.index, rho.values, color="#2a6f4e", lw=1.0,
           label="DCC conditional correlation")
    b.axhline(rho.mean(), color="#a6242b", ls="--", lw=1.0,
              label=f"mean = {rho.mean():.3f}")
    b.axhline(0, color="black", lw=0.6)
    b.set_ylabel(r"$\rho_t$ (USD/IDR, IHSG)")
    b.set_xlabel("Date")
    b.xaxis.set_major_locator(mdates.YearLocator())
    b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    event_lines(b, rho.index)
    b.plot([], [], color="#555555", ls=":", lw=1.0, label="policy events")
    b.legend(loc="lower left", fontsize=8.5)
    panel(b, "(b)")

    # (c) DCC log-likelihood surface over (alpha, beta)
    c_ax = ax[1, 0]
    aa, bb, surf = surf_data
    cf = c_ax.contourf(aa, bb, surf, levels=25, cmap="viridis")
    c_ax.scatter([ab[0]], [ab[1]], marker="*", s=220, color="white",
                 edgecolor="black", zorder=5, label="QMLE optimum")
    c_ax.scatter([0], [0], marker="o", s=45, color="white",
                 edgecolor="black", zorder=5, label="CCC (a=b=0)")
    c_ax.set_xlabel(r"$\alpha$ (news)")
    c_ax.set_ylabel(r"$\beta$ (persistence)")
    cb = fig.colorbar(cf, ax=c_ax, fraction=0.046, pad=0.04)
    cb.set_label("DCC log-likelihood")
    c_ax.legend(loc="upper right", fontsize=8.5)
    panel(c_ax, "(c)", color="white")

    # (d) ACF of squared standardised residuals
    d_ax = ax[1, 1]
    ci = 1.96 / np.sqrt(len(std_resid))
    lags = np.arange(1, ACF_LAGS + 1)
    width = 0.4
    for k, c in enumerate(std_resid.columns):
        a_sq = acf(std_resid[c] ** 2, nlags=ACF_LAGS, fft=True)[1:]
        d_ax.bar(lags + (k - 0.5) * width, a_sq, width=width,
                 color=COLORS[c], label=LABELS[c])
    d_ax.axhline(ci, color="#777777", ls="--", lw=0.8, label="95% bound")
    d_ax.axhline(-ci, color="#777777", ls="--", lw=0.8)
    d_ax.axhline(0, color="black", lw=0.6)
    d_ax.set_xlabel("lag")
    d_ax.set_ylabel("ACF of squared std. residuals")
    d_ax.legend(loc="upper right", fontsize=8.5)
    panel(d_ax, "(d)")

    fig.tight_layout()
    save_fig(fig, "04_garch_dcc")


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    set_style()
    ret = load_returns()

    rep = Reporter("GARCH FAMILY & ROBUST DCC-GARCH  (USD/IDR & IHSG)")
    rep.add(f"Sample : {ret.index[0].date()} -> {ret.index[-1].date()}  "
            f"(N={len(ret)})")

    rep.head("1. UNIVARIATE GARCH-FAMILY SELECTION (Student-t)")
    cond_vol, std_resid = {}, {}
    for c in ret.columns:
        rep.add(f">>> {LABELS[c]}")
        _, res = fit_univariate(ret[c].rename(LABELS[c]), rep)
        cond_vol[c] = res.conditional_volatility
        std_resid[c] = res.std_resid
        rep.add("")
    cond_vol = pd.DataFrame(cond_vol)
    std_resid = pd.DataFrame(std_resid)

    ab, rho, lr_info, qbar, z = estimate_dcc(std_resid, rep)
    surf_data = ll_surface(z, qbar)
    make_figure(cond_vol, rho, std_resid, ab, surf_data)

    rep.head("FIGURE WRITTEN")
    rep.add("  figs/04_garch_dcc.[pdf|png|eps]")
    rep.add("  (a=cond. vol, b=DCC rho, c=log-lik surface, d=ACF std r^2)")
    rep.save("04_garch_dcc.txt")
    print(f"04 done: a={ab[0]:.4f} b={ab[1]:.4f} "
          f"LR-p={lr_info[3]:.4f}")


if __name__ == "__main__":
    main()
