"""Daily OHLCV bars from Yahoo Finance through yfinance. Bars are indexed by exchange-local trading date."""
from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


def fetch_prices(assets: list[dict], history_days: int) -> dict[str, pd.DataFrame]:
    import yfinance as yf  # lazy import

    out = {}
    for a in assets:
        df = yf.Ticker(a["ticker"]).history(period=f"{history_days}d", interval="1d", auto_adjust=False)
        if df.empty:
            log.warning("No price data for %s", a["ticker"])
            continue
        df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()  # already exchange-local
        out[a["ticker"]] = df.dropna(subset=["close"])
    return out
