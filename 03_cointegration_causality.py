#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_cointegration_causality.py
=============================
Long-run and conditional-mean dynamics of the USD/IDR & IDX-Composite (IHSG)
system: cointegration (Engle-Granger, Johansen, UECM bounds), a reduced-form
VAR (with VECM error-correction terms when cointegration is present), Granger
and Toda-Yamamoto causality, and ORDER-INVARIANT generalised impulse responses
(Pesaran-Shin, with recursive-residual bootstrap bands) and generalised
forecast-error-variance decompositions. The generalised tools remove the
sensitivity of orthogonalised IRF/FEVD to the Cholesky ordering.

Reads  : data/usdidr_jkse.csv
Writes : figs/03_cointegration_causality.{pdf,png,eps}
         reports/03_cointegration_causality.txt

Author : Sandy H. S. Herho
Date   : 2026-06-07
License: MIT
"""

from __future__ import annotations

import warnings
from datetime import datetime
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.ardl import UECM
from statsmodels.tsa.stattools import coint, grangercausalitytests
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #
SAMPLE_START = "2022-01-01"
SAMPLE_END = None
MAX_LAG = 10
IRF_HORIZON = 20
FEVD_REPORT = (1, 5, 10, 20)
BOOT_REPL = 400          # recursive-residual bootstrap reps for GIRF bands
DMAX = 1                 # Toda-Yamamoto augmentation
SEED = 42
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
# Cointegration                                                                #
# --------------------------------------------------------------------------- #
def cointegration(lev, k_diff, rep: Reporter) -> dict:
    rep.head("1. COINTEGRATION ANALYSIS (log-levels)")
    cols = list(lev.columns)
    rep.add(">>> Engle-Granger (residual-based ADF)")
    for a, b in [(cols[0], cols[1]), (cols[1], cols[0])]:
        t, p, cv = coint(lev[a], lev[b], trend="c")
        rep.add(f"  {LABELS[a]} on {LABELS[b]:<6}: stat={t:9.4f}  p={p:7.4f}")
    rep.add("")
    rep.add(">>> Johansen (trace & max-eigenvalue, det_order=0)")
    jo = coint_johansen(lev.values, det_order=0, k_ar_diff=max(k_diff, 1))
    cointegrated = False
    for r in range(len(cols)):
        tr, cv = jo.lr1[r], jo.cvt[r, 1]
        sig = "*" if tr > cv else " "
        rep.add(f"  r<={r}: trace={tr:8.3f} (cv5%={cv:7.3f}){sig}   "
                f"max-eig={jo.lr2[r]:8.3f} (cv5%={jo.cvm[r, 1]:7.3f})")
        if r == 0 and tr > cv:
            cointegrated = True
    rep.add(f"  => cointegration at 5% (trace, r=0 rejected): {cointegrated}")
    rep.add("")
    rep.add(">>> UECM bounds test (case 3: unrestricted intercept, no trend)")
    order = max(k_diff, 1)
    for dep, ex in [(cols[0], cols[1]), (cols[1], cols[0])]:
        try:
            uecm = UECM(lev[dep].values, lags=order,
                        exog=lev[[ex]].values, order=order, trend="c").fit()
            bt = uecm.bounds_test(case=3)
            rep.add(f"  dep={LABELS[dep]:<6}: F={float(bt.stat):7.4f}  "
                    f"I(0)cv5%={bt.crit_vals.loc[95.0, 'lower']:.3f}  "
                    f"I(1)cv5%={bt.crit_vals.loc[95.0, 'upper']:.3f}  "
                    f"p(lo/up)={bt.p_values['lower']:.3f}/"
                    f"{bt.p_values['upper']:.3f}")
        except Exception as exc:                              # noqa: BLE001
            rep.add(f"  dep={LABELS[dep]}: unavailable: {exc}")
    return {"cointegrated": cointegrated}


def vecm_ect(lev, k_diff, rep: Reporter):
    rep.head("2. VECM ERROR-CORRECTION (adjustment speeds, alpha)")
    res = VECM(lev, k_ar_diff=k_diff, coint_rank=1, deterministic="ci").fit()
    for i, c in enumerate(lev.columns):
        a, se = res.alpha[i, 0], res.stderr_alpha[i, 0]
        rep.add(f"  alpha[{LABELS[c]:<6}] = {a:9.4f}  (s.e.={se:.4f}, "
                f"t={a / se:6.2f})")


# --------------------------------------------------------------------------- #
# Causality                                                                    #
# --------------------------------------------------------------------------- #
def granger(ret, p, rep: Reporter) -> None:
    rep.head("3a. GRANGER CAUSALITY ON RETURNS (ssr chi-square, lag=p)")
    cols = list(ret.columns)
    for src, tgt in [(cols[0], cols[1]), (cols[1], cols[0])]:
        out = grangercausalitytests(ret[[tgt, src]], maxlag=[p], verbose=False)
        stat, pv = out[p][0]["ssr_chi2test"][:2]
        rep.add(f"  {LABELS[src]:<6} -> {LABELS[tgt]:<6}: chi2={stat:9.4f}  "
                f"p={pv:7.4f}  (lag={p})")


def toda_yamamoto(lev, p, rep: Reporter) -> None:
    rep.head(f"3b. TODA-YAMAMOTO CAUSALITY (levels, VAR({p}+{DMAX}))")
    cols = list(lev.columns)
    for src, tgt in [(cols[0], cols[1]), (cols[1], cols[0])]:
        d = pd.DataFrame(index=lev.index)
        for L in range(1, p + DMAX + 1):
            d[f"{tgt}_l{L}"] = lev[tgt].shift(L)
            d[f"{src}_l{L}"] = lev[src].shift(L)
        d = d.dropna()
        y = lev[tgt].loc[d.index]
        res = sm.OLS(y, sm.add_constant(d)).fit()
        restrict = [f"{src}_l{L}" for L in range(1, p + 1)]
        rmat = np.zeros((len(restrict), len(res.params)))
        idx = list(res.params.index)
        for i, nm in enumerate(restrict):
            rmat[i, idx.index(nm)] = 1.0
        wt = res.wald_test(rmat, use_f=False, scalar=True)
        rep.add(f"  {LABELS[src]:<6} -> {LABELS[tgt]:<6}: "
                f"chi2={float(wt.statistic):9.4f}  "
                f"p={float(wt.pvalue):7.4f}  (df={p})")


# --------------------------------------------------------------------------- #
# Generalised IRF / FEVD (order-invariant)                                     #
# --------------------------------------------------------------------------- #
def girf(res, horizon: int) -> np.ndarray:
    sigma = np.asarray(res.sigma_u)
    phi = res.ma_rep(maxn=horizon)               # (horizon+1, k, k)
    sd = np.sqrt(np.diag(sigma))
    k = sigma.shape[0]
    out = np.zeros((horizon + 1, k, k))          # [h, response i, shock j]
    for h in range(horizon + 1):
        for j in range(k):
            out[h, :, j] = (phi[h] @ sigma[:, j]) / sd[j]
    return out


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


def girf_bootstrap(data: pd.DataFrame, p: int, horizon: int,
                   reps: int, seed: int):
    res = VAR(data).fit(p)
    point = girf(res, horizon)
    coefs, intercept = res.coefs, res.intercept
    resid = np.asarray(res.resid)
    k = data.shape[1]
    t_n = len(data)
    y0 = data.values
    rng = np.random.default_rng(seed)
    boot = np.empty((reps, horizon + 1, k, k))
    for b in range(reps):
        e = resid[rng.integers(0, len(resid), size=t_n)]
        y = np.empty((t_n, k))
        y[:p] = y0[:p]
        for t in range(p, t_n):
            val = intercept.copy()
            for lag in range(p):
                val = val + coefs[lag] @ y[t - 1 - lag]
            y[t] = val + e[t]
        try:
            boot[b] = girf(VAR(y).fit(p), horizon)
        except Exception:                                    # noqa: BLE001
            boot[b] = point
    lo = np.percentile(boot, 2.5, axis=0)
    hi = np.percentile(boot, 97.5, axis=0)
    return res, point, lo, hi


# --------------------------------------------------------------------------- #
# Single 4-panel figure                                                        #
# --------------------------------------------------------------------------- #
def make_figure(ret, p, rep: Reporter):
    cols = list(ret.columns)
    res, point, lo, hi = girf_bootstrap(ret, p, IRF_HORIZON, BOOT_REPL, SEED)
    theta = gfevd(res, IRF_HORIZON)

    # report GFEVD
    rep.head("4. GENERALISED FEVD (order-invariant; share from each shock)")
    for i, resp in enumerate(cols):
        rep.add(f"  variable: {LABELS[resp]} (infinite-horizon, normalised)")
        rep.add(f"    {'shock':<10}" + "".join(f"{LABELS[c]:>12}" for c in cols))
        rep.add(f"    {'share':<10}"
                + "".join(f"{theta[i, j]:12.4f}" for j in range(len(cols))))
    rep.add("  Note: generalised IRF/FEVD are invariant to variable ordering.")

    h = np.arange(IRF_HORIZON + 1)
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 8.0))

    # (a) GIRF: shock IHSG -> response USD/IDR
    j, i = cols.index("JKSE"), cols.index("USDIDR")
    a = ax[0, 0]
    a.plot(h, point[:, i, j], color=COLORS["USDIDR"], lw=1.6,
           label="generalised IRF")
    a.fill_between(h, lo[:, i, j], hi[:, i, j], color=COLORS["USDIDR"],
                   alpha=0.20, label="95% bootstrap band")
    a.axhline(0, color="black", lw=0.6)
    a.set_xlabel("horizon (days)")
    a.set_ylabel("response of USD/IDR to IHSG shock (%)")
    a.legend(loc="upper right", fontsize=8.5)
    panel(a, "(a)")

    # (b) GIRF: shock USD/IDR -> response IHSG
    j2, i2 = cols.index("USDIDR"), cols.index("JKSE")
    b = ax[0, 1]
    b.plot(h, point[:, i2, j2], color=COLORS["JKSE"], lw=1.6,
           label="generalised IRF")
    b.fill_between(h, lo[:, i2, j2], hi[:, i2, j2], color=COLORS["JKSE"],
                   alpha=0.20, label="95% bootstrap band")
    b.axhline(0, color="black", lw=0.6)
    b.set_xlabel("horizon (days)")
    b.set_ylabel("response of IHSG to USD/IDR shock (%)")
    b.legend(loc="upper right", fontsize=8.5)
    panel(b, "(b)")

    # (c),(d) generalised FEVD over horizon, per response variable
    hs = np.arange(1, IRF_HORIZON + 1)
    theta_h = np.zeros((IRF_HORIZON, len(cols), len(cols)))
    for hh in range(1, IRF_HORIZON + 1):
        theta_h[hh - 1] = gfevd(res, hh)
    for col_ax, (axx, resp) in enumerate(zip([ax[1, 0], ax[1, 1]], cols)):
        i = cols.index(resp)
        bottom = np.zeros(IRF_HORIZON)
        for j, shock in enumerate(cols):
            share = theta_h[:, i, j]
            axx.bar(hs, share, bottom=bottom, width=0.9, color=COLORS[shock],
                    label=f"shock: {LABELS[shock]}")
            bottom += share
        axx.set_xlabel("horizon (days)")
        axx.set_ylabel(f"variance share of {LABELS[resp]}")
        axx.set_ylim(0, 1)
        axx.grid(False)
        axx.legend(loc="lower right", fontsize=8.5)
        panel(axx, "(c)" if col_ax == 0 else "(d)")

    fig.tight_layout()
    save_fig(fig, "03_cointegration_causality")


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    set_style()
    df, lev, ret = load_data()

    rep = Reporter("COINTEGRATION & CAUSALITY  (USD/IDR & IHSG)")
    rep.add(f"Sample : {df.index[0].date()} -> {df.index[-1].date()}  "
            f"(N={len(df)})")

    p_lev = max(int(VAR(lev).select_order(MAX_LAG).aic), 1)
    p_ret = max(int(VAR(ret).select_order(MAX_LAG).aic), 1)
    rep.add(f"VAR lag (AIC): levels p={p_lev}, returns p={p_ret}")

    info = cointegration(lev, max(p_lev - 1, 1), rep)
    if info["cointegrated"]:
        vecm_ect(lev, max(p_lev - 1, 1), rep)
    else:
        rep.head("2. VECM ERROR-CORRECTION")
        rep.add("  No cointegration at 5%; analysis proceeds in returns.")

    granger(ret, p_ret, rep)
    toda_yamamoto(lev, p_lev, rep)
    make_figure(ret, p_ret, rep)

    rep.head("FIGURE WRITTEN")
    rep.add("  figs/03_cointegration_causality.[pdf|png|eps]")
    rep.add("  (a=GIRF IHSG->USD/IDR, b=GIRF USD/IDR->IHSG, "
            "c=GFEVD USD/IDR, d=GFEVD IHSG)")
    rep.save("03_cointegration_causality.txt")
    print("03 done (cointegrated =", info["cointegrated"], ")")


if __name__ == "__main__":
    main()
