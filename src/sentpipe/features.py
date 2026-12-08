"""Align social posts and news with daily price bars and build the model panel.

Alignment rule (no look-ahead): a post is assigned to the last trading bar whose local date is
on or before the post's local date. Everything attached to bar t was therefore public before
the close of bar t+1, which is the bar we predict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_FEATURES = ["ret_1", "ret_3", "vol_5", "range_pct", "vol_ratio"]
SOCIAL_FEATURES = ["s_wtd", "s_delta", "mention_surge", "bull_ratio", "news_sent", "news_n"]


def post_weight(df: pd.DataFrame) -> pd.Series:
    """Engagement and author weight. Missing follower counts fall back to a neutral weight of 1."""
    eng = 1 + np.log1p(df["likes"].fillna(0)) + 0.5 * np.log1p(df["reposts"].fillna(0)) \
        + 0.25 * np.log1p(df["views"].fillna(0))
    fol = df["followers"].astype(float).fillna(0)
    author = 1 + 0.15 * np.log10(1 + fol)
    holder = np.where(df["is_holder"].fillna(False).astype(bool), 1.3, 1.0)
    return eng * author * holder


def assign_bars(ts_utc: pd.Series, bar_index: pd.DatetimeIndex, tz: str) -> pd.Series:
    local_day = ts_utc.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    pos = bar_index.searchsorted(local_day.values, side="right") - 1
    out = pd.Series(pd.NaT, index=ts_utc.index, dtype="datetime64[ns]")
    ok = pos >= 0
    out[ok] = bar_index[pos[ok]]
    return out


def build_panel(assets: list[dict], prices: dict[str, pd.DataFrame], posts: pd.DataFrame,
                news: pd.DataFrame, window_days: int, today: pd.Timestamp) -> pd.DataFrame:
    """One row per (ticker, trading date) inside the social window."""
    frames = []
    for a in assets:
        px = prices.get(a["ticker"])
        if px is None or len(px) < 30:
            continue
        f = pd.DataFrame(index=px.index)
        f["close"] = px["close"]
        f["ret_1"] = px["close"].pct_change()
        f["ret_3"] = px["close"].pct_change(3)
        f["vol_5"] = f["ret_1"].rolling(5).std()
        f["range_pct"] = (px["high"] - px["low"]) / px["close"]
        f["vol_ratio"] = px["volume"] / px["volume"].rolling(20, min_periods=5).mean() - 1
        f["target_ret"] = px["close"].shift(-1) / px["close"] - 1

        p = posts[posts["ticker"] == a["ticker"]].copy()
        if len(p):
            p["bar"] = assign_bars(p["ts_utc"], px.index, a["tz"])
            p = p.dropna(subset=["bar"])
            p["w"] = post_weight(p)
            p["sw"] = p["sentiment"] * p["w"]
            p["bull"] = (p["sentiment"] > 0.1).astype(float)
            p["bear"] = (p["sentiment"] < -0.1).astype(float)
            g = p.groupby("bar")
            f["mentions"] = g.size()
            f["s_mean"] = g["sentiment"].mean()
            f["s_wtd"] = g["sw"].sum() / g["w"].sum()
            f["bull_ratio"] = g["bull"].mean()
            f["bear_ratio"] = g["bear"].mean()
            f["engagement"] = g["likes"].sum()
        for c in ["mentions", "s_mean", "s_wtd", "bull_ratio", "bear_ratio", "engagement"]:
            if c not in f:
                f[c] = 0.0
        f[["mentions", "s_mean", "s_wtd", "bull_ratio", "bear_ratio", "engagement"]] = \
            f[["mentions", "s_mean", "s_wtd", "bull_ratio", "bear_ratio", "engagement"]].fillna(0.0)

        # Surge vs the ticker's own earlier days only (shifted, so no future information).
        prior_mean = f["mentions"].expanding().mean().shift(1)
        f["mention_surge"] = (f["mentions"] / (1 + prior_mean) - 1).fillna(0.0)
        f["s_delta"] = f["s_wtd"].diff().fillna(0.0)

        n = news[news["ticker"] == a["ticker"]].copy() if len(news) else news
        f["news_sent"], f["news_n"] = 0.0, 0.0
        if len(n):
            n["bar"] = assign_bars(n["ts_utc"], px.index, a["tz"])
            n = n.dropna(subset=["bar"])
            gn = n.groupby("bar")
            f["news_sent"] = gn["sentiment"].mean()
            f["news_n"] = gn.size()
            f[["news_sent", "news_n"]] = f[["news_sent", "news_n"]].fillna(0.0)

        f["ticker"], f["exchange"] = a["ticker"], a["exchange"]
        f["date"] = f.index
        frames.append(f)
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True)
    start = today.normalize() - pd.Timedelta(days=window_days)
    panel = panel[panel["date"] >= start].dropna(subset=PRICE_FEATURES)
    panel["is_hk"] = (panel["exchange"] == "HKEX").astype(float)
    return panel.reset_index(drop=True)
