"""Support and resistance from swing points, with classic pivots as a fallback."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _swings(series: pd.Series, k: int, kind: str) -> list[float]:
    vals = series.values
    out = []
    for i in range(k, len(vals) - k):
        window = vals[i - k: i + k + 1]
        if kind == "high" and vals[i] == window.max():
            out.append(float(vals[i]))
        if kind == "low" and vals[i] == window.min():
            out.append(float(vals[i]))
    return out


def _cluster(levels: list[float], tol: float) -> list[tuple[float, int]]:
    """Merge levels within tol (fraction) of each other; return (mean level, touches)."""
    clusters: list[list[float]] = []
    for lv in sorted(levels):
        if clusters and abs(lv - np.mean(clusters[-1])) / np.mean(clusters[-1]) <= tol:
            clusters[-1].append(lv)
        else:
            clusters.append([lv])
    return [(float(np.mean(c)), len(c)) for c in clusters]


def support_resistance(px: pd.DataFrame, lookback: int = 120, k: int = 3, tol: float = 0.012) -> dict:
    d = px.tail(lookback)
    price = float(d["close"].iloc[-1])
    clusters = _cluster(_swings(d["high"], k, "high") + _swings(d["low"], k, "low"), tol)
    below = sorted([c for c in clusters if c[0] < price * 0.998], key=lambda c: -c[0])
    above = sorted([c for c in clusters if c[0] > price * 1.002], key=lambda c: c[0])

    last = d.iloc[-1]
    pivot = (last["high"] + last["low"] + last["close"]) / 3
    pivots = {"pivot": float(pivot), "s1": float(2 * pivot - last["high"]), "r1": float(2 * pivot - last["low"])}

    def at(lst, i, fb):
        return (lst[i][0], lst[i][1]) if len(lst) > i else (fb, 0)

    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["close"].shift()).abs(),
                    (d["low"] - d["close"].shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1]) if len(d) >= 14 else float(tr.mean())
    s1, s1n = at(below, 0, min(pivots["s1"], price - atr))
    s2, s2n = at(below, 1, s1 - atr)
    r1, r1n = at(above, 0, max(pivots["r1"], price + atr))
    r2, r2n = at(above, 1, r1 + atr)
    return {"s1": s1, "s2": s2, "r1": r1, "r2": r2, "s1_touches": s1n, "r1_touches": r1n,
            "pivot": pivots["pivot"], "atr14": atr,
            "dist_s1_pct": (price - s1) / price, "dist_r1_pct": (r1 - price) / price}
