"""Synthetic data so the whole pipeline (and report) can run without any API keys.

Everything produced here is fake. Crowd sentiment is generated from the SAME-day return plus noise,
which is how real crowds behave (they react to price). It carries no information about the next day,
so an honest model should show roughly zero skill on this data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import finalize_posts

BASE = {"0700.HK": 520, "9988.HK": 98, "1810.HK": 52, "3690.HK": 130, "0005.HK": 105,
        "005930.KS": 72000, "000660.KS": 190000, "035420.KS": 215000, "035720.KS": 41000, "373220.KS": 380000}
POS_T = {"en": ["{n} looking bullish, breakout soon", "buying more {n}, strong growth", "{n} beats expectations, upgrade incoming"],
         "ko": ["{n} 상승 가즈아 매수", "{n} 호재 반등 기대", "{n} 신고가 돌파 강세"],
         "zh": ["{n} 睇好 買入", "{n} 利好 突破新高", "{n} 反彈 大升"]}
NEG_T = {"en": ["{n} looks weak, sell now", "{n} bearish, downside risk", "{n} misses, downgrade and drop"],
         "ko": ["{n} 하락 손절 악재", "{n} 급락 매도 우려", "{n} 폭락 약세 공매도"],
         "zh": ["{n} 睇淡 沽", "{n} 利空 大跌", "{n} 暴跌 見頂"]}
NEU_T = ["{n} volume today", "anyone watching {n}?", "{n} earnings next week"]
LANG = {"lihkg": "zh", "naver": "ko", "telegram": "en"}


def demo_prices(assets: list[dict], today: pd.Timestamp, days: int = 180, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=today.normalize(), periods=days)
    out = {}
    for a in assets:
        r = rng.normal(0.0004, 0.017, len(idx))
        close = BASE[a["ticker"]] * np.exp(np.cumsum(r))
        close = close * BASE[a["ticker"]] / close[0] * (close[0] / close[0])
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, len(idx)))
        hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, len(idx))))
        lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, len(idx))))
        vol = rng.integers(2_000_000, 9_000_000, len(idx)).astype(float)
        out[a["ticker"]] = pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": vol}, index=idx)
    return out


def demo_posts(assets: list[dict], sources_by_ex: dict[str, list[str]], prices: dict[str, pd.DataFrame],
               today: pd.Timestamp, days: int = 10, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for a in assets:
        px = prices[a["ticker"]]
        ret = px["close"].pct_change()
        for src in sources_by_ex[a["exchange"]]:
            for d in pd.date_range(end=today.normalize(), periods=days):
                r = float(ret.get(d.normalize(), 0.0) or 0.0)
                for _ in range(rng.poisson(9)):
                    p_pos = float(np.clip(0.4 + 18 * r, 0.05, 0.9))
                    u = rng.random()
                    lang = LANG[src]
                    if u < p_pos * 0.7:
                        t = rng.choice(POS_T[lang])
                    elif u > 1 - (1 - p_pos) * 0.7:
                        t = rng.choice(NEG_T[lang])
                    else:
                        t = rng.choice(NEU_T)
                    ts = d + pd.Timedelta(hours=int(rng.integers(0, 24)), minutes=int(rng.integers(0, 60)))
                    ts = ts.tz_localize(a["tz"]).tz_convert("UTC")
                    rows.append({
                        "exchange": a["exchange"], "ticker": a["ticker"], "source": src,
                        "post_id": f"{src}-{a['ticker']}-{len(rows)}", "ts_utc": ts,
                        "text": t.format(n=a["aliases"][0]), "likes": float(rng.integers(0, 60)),
                        "reposts": float(rng.integers(0, 8)), "views": float(rng.integers(20, 4000)),
                        "author": f"user{rng.integers(1, 400)}",
                        "followers": float(rng.integers(0, 20000)) if src == "telegram" else None,
                        "is_holder": bool(src == "naver" and rng.random() < 0.3),
                    })
    return finalize_posts(rows)


def demo_news(assets: list[dict], today: pd.Timestamp, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    heads = [("{n} reports solid quarterly results, analysts raise targets", 1),
             ("{n} faces regulatory probe, shares slump", -1),
             ("{n} announces new product line", 0), ("Analysts split on {n} outlook after rally", 0)]
    rows = []
    for a in assets:
        for k in range(int(rng.integers(3, 7))):
            h, _ = heads[int(rng.integers(0, len(heads)))]
            ts = today.tz_localize("UTC") - pd.Timedelta(days=float(rng.uniform(0, 9)))
            rows.append({"exchange": a["exchange"], "ticker": a["ticker"], "title": h.format(n=a["name"]),
                         "url": f"https://example.com/demo/{a['ticker']}/{k}", "ts_utc": ts,
                         "text": h.format(n=a["name"]), "source_domain": "example.com"})
    return pd.DataFrame(rows)
