"""Per-ticker extraction: price, sentiment, direction, crowd position, levels and a few extra signals."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .features import post_weight
from .levels import support_resistance
from .sentiment import label

LONG_PHRASES = re.compile(r"(?:i bought|i'm long|im long|holding|added more|buying the dip|買咗|買入|持有|加倉|보유|매수했|물타기|존버)", re.I)
SHORT_PHRASES = re.compile(r"(?:i sold|i'm short|im short|shorting|cut loss|沽咗|沽空|止蝕|割肉|공매도했|손절했|매도했)", re.I)


def _recency(ts: pd.Series, now: pd.Timestamp, half_life_days: float) -> np.ndarray:
    age = (now - ts).dt.total_seconds().values / 86400
    return 0.5 ** (np.clip(age, 0, None) / half_life_days)


def _wavg(values: pd.Series, weights: np.ndarray) -> float:
    return float(np.average(values, weights=weights)) if len(values) and weights.sum() > 0 else 0.0


def build_signals(assets: list[dict], prices: dict[str, pd.DataFrame], posts: pd.DataFrame,
                  news: pd.DataFrame, forecast: pd.DataFrame, cfg: dict, now: pd.Timestamp) -> pd.DataFrame:
    sc = cfg["signals"]
    rows = []
    for a in assets:
        px = prices.get(a["ticker"])
        if px is None:
            continue
        p = posts[posts["ticker"] == a["ticker"]].copy()
        n = news[news["ticker"] == a["ticker"]].copy() if len(news) else news
        price = float(px["close"].iloc[-1])
        ret_1 = float(px["close"].pct_change().iloc[-1])
        ret_3 = float(px["close"].pct_change(3).iloc[-1])

        social = news_s = 0.0
        top_post, top_src = "", ""
        bull = bear = holders = 0.0
        long_n = short_n = 0
        surge = 1.0
        by_src: dict[str, int] = {}
        if len(p):
            w = post_weight(p).values * _recency(p["ts_utc"], now, sc["half_life_days"])
            social = _wavg(p["sentiment"], w)
            bull, bear = float((p["sentiment"] > 0.1).mean()), float((p["sentiment"] < -0.1).mean())
            holders = float(p["is_holder"].fillna(False).astype(bool).mean())
            long_n = int(p["text"].str.contains(LONG_PHRASES).sum())
            short_n = int(p["text"].str.contains(SHORT_PHRASES).sum())
            by_src = p.groupby("source").size().to_dict()
            best = p.iloc[int(np.argmax(post_weight(p).values))]
            top_post, top_src = best["text"].replace("\n", " ")[:150], best["source"]
            day = p["ts_utc"].dt.tz_convert(a["tz"]).dt.date
            daily = day.value_counts().sort_index()
            surge = float(daily.iloc[-1] / max(daily.iloc[:-1].mean(), 1)) if len(daily) > 1 else 1.0
        if len(n):
            wn = _recency(n["ts_utc"], now, sc["half_life_days"])
            news_s = _wavg(n["sentiment"], wn)

        combined = sc["social_weight"] * social + sc["news_weight"] * news_s if len(n) else social
        direction = label(combined, sc["direction_threshold"])
        sign = {"bullish": 1, "bearish": -1, "neutral": 0}[direction]

        f = forecast[forecast["ticker"] == a["ticker"]]
        pred_ret = float(f["pred_ret"].iloc[0]) if len(f) else 0.0
        pred_price = float(f["pred_price"].iloc[0]) if len(f) else price

        agree = sum(int(np.sign(x) == sign) for x in [social, news_s if len(n) else social, pred_ret]) if sign else 0
        if sign == 1 and pred_ret > 0:
            position = "Long"
        elif sign == -1 and pred_ret < 0:
            position = "Short"
        else:
            position = "Flat"

        note = ""
        if direction == "bullish" and ret_3 < -0.02:
            note = "Crowd is bullish while price fell over three days"
        elif direction == "bearish" and ret_3 > 0.02:
            note = "Crowd is bearish while price rose over three days (squeeze watch)"
        elif surge >= 2:
            note = f"Mentions running {surge:.1f}x the earlier daily average"

        lv = support_resistance(px)
        rows.append({
            "exchange": a["exchange"], "ticker": a["ticker"], "name": a["name"], "currency": a["currency"],
            "price": price, "ret_1d": ret_1, "ret_3d": ret_3,
            "mentions": int(len(p)), "mentions_by_source": by_src, "news_n": int(len(n)),
            "social_score": social, "news_score": news_s, "combined_score": combined,
            "direction": direction, "bull_share": bull, "bear_share": bear,
            "holder_share": holders, "self_reported_long": long_n, "self_reported_short": short_n,
            "position": position, "conviction": agree, "hype_ratio": surge, "note": note,
            "pred_ret": pred_ret, "pred_price": pred_price,
            "top_post": top_post, "top_post_source": top_src,
            "top_headline": (n.sort_values("ts_utc").iloc[-1]["title"] if len(n) else ""),
            **{k: lv[k] for k in ["s1", "s2", "r1", "r2", "s1_touches", "r1_touches", "atr14"]},
        })
    df = pd.DataFrame(rows)
    return df
