#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01_fetch_data.py
================
Retrieve daily USD/IDR exchange rate (``USDIDR=X``) and the IDX Composite /
IHSG / Jakarta Composite Index (``^JKSE``) from Yahoo Finance and write a
single, calendar-aligned CSV to ``./data``.

This is the ONLY script that accesses the network. Scripts 02-06 read the CSV
it produces and are otherwise fully independent of one another.

Output
------
data/usdidr_jkse.csv  with columns: Date, USDIDR, JKSE  (closing levels)

Author : Sandy H. S. Herho
Date   : 2026-06-07
License: MIT
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

# --------------------------------------------------------------------------- #
# Configuration (edit here)                                                    #
# --------------------------------------------------------------------------- #
TICKERS = {"USDIDR": "USDIDR=X", "JKSE": "^JKSE"}
START = "2015-01-01"          # download a long history; downstream scripts subset
END = None                    # None -> up to the most recent available session
MISSING_RULE = "inner"        # "inner": keep only sessions common to both series

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
OUT_CSV = DATA_DIR / "usdidr_jkse.csv"


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def fetch_close(ticker: str, start: str, end: str | None) -> pd.Series:
    """Download a single ticker and return its closing-price series."""
    raw = yf.download(ticker, start=start, end=end,
                      auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"No data returned for {ticker!r}.")
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
        close = close[ticker] if ticker in close.columns else close.iloc[:, 0]
    else:
        close = raw["Close"]
    close = close.dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    return close.rename(ticker)


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    series = {name: fetch_close(tk, START, END) for name, tk in TICKERS.items()}

    df = pd.concat(series.values(), axis=1, join=MISSING_RULE)
    df.columns = list(TICKERS.keys())
    df = df.dropna().sort_index()
    df.index.name = "Date"
    df = df[~df.index.duplicated(keep="last")]

    df.to_csv(OUT_CSV, date_format="%Y-%m-%d")

    print(f"Saved {len(df):,} aligned daily observations to {OUT_CSV}")
    print(f"Sample : {df.index[0].date()}  ->  {df.index[-1].date()}")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    main()
