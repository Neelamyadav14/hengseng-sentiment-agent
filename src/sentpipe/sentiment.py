"""Sentiment scoring for English, Korean and Chinese (Cantonese written form) text.

Two engines share one interface:
  lexicon  fast, free, no key, transparent. A baseline, not state of the art.
  llm      asks an Anthropic model for a score per text, falls back to lexicon on any error.
"""
from __future__ import annotations

import json
import logging
import os
import re

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

POS_EN = ["bullish", "buy", "long", "rally", "surge", "soar", "beat", "beats", "upgrade", "strong",
          "breakout", "moon", "profit", "gain", "gains", "record high", "outperform", "growth", "rebound", "upside"]
NEG_EN = ["bearish", "sell", "short", "crash", "plunge", "miss", "misses", "downgrade", "weak", "dump",
          "loss", "losses", "drop", "decline", "lawsuit", "fraud", "underperform", "slump", "downside", "probe"]
POS_KO = ["상승", "매수", "호재", "급등", "반등", "존버", "대박", "신고가", "가즈아", "강세", "수익", "돌파", "기대"]
NEG_KO = ["하락", "매도", "악재", "급락", "손절", "폭락", "공매도", "탈출", "약세", "손실", "물렸", "망했", "우려"]
POS_ZH = ["升", "大升", "睇好", "買入", "利好", "飆", "反彈", "突破", "新高", "賺", "看好", "买入", "涨", "暴涨", "上漲", "增長", "回升"]
NEG_ZH = ["跌", "大跌", "睇淡", "沽", "沽空", "利空", "暴跌", "蝕", "輸", "割", "見頂", "崩", "套牢", "看空", "卖出", "亏", "下跌", "虧損"]

NEGATORS_EN = re.compile(r"\b(not|no|never|isn't|aren't|won't|don't|doesn't|cannot|can't)\s+(\w+\s+)?$", re.I)


def _count_en(text: str, words: list[str]) -> tuple[int, int]:
    """Count hits, flipping a hit to the opposite side when it follows a negator."""
    direct = flipped = 0
    for w in words:
        for m in re.finditer(rf"\b{re.escape(w)}\b", text, flags=re.I):
            prefix = text[max(0, m.start() - 14): m.start()]
            if NEGATORS_EN.search(prefix):
                flipped += 1
            else:
                direct += 1
    return direct, flipped


def lexicon_score(text: str) -> float:
    """Score in [-1, 1]. Positive means bullish tone."""
    if not text:
        return 0.0
    t = text.lower()
    pos = neg = 0
    p, pf = _count_en(t, POS_EN)
    n, nf = _count_en(t, NEG_EN)
    pos += p + nf
    neg += n + pf
    for w in POS_KO + POS_ZH:
        pos += t.count(w.lower())
    for w in NEG_KO + NEG_ZH:
        neg += t.count(w.lower())
    return float((pos - neg) / (pos + neg + 1.0))


def label(score: float, thr: float = 0.10) -> str:
    return "bullish" if score > thr else "bearish" if score < -thr else "neutral"


class LLMScorer:
    """Batch scorer using the Anthropic API. Imported lazily so the base install stays light."""

    def __init__(self, model: str, batch_size: int = 25):
        import anthropic  # noqa: WPS433

        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.model = model
        self.batch_size = batch_size

    def _score_batch(self, texts: list[str]) -> list[float]:
        numbered = "\n".join(f"{i}. {t[:300].replace(chr(10), ' ')}" for i, t in enumerate(texts))
        prompt = (
            "Rate the investor sentiment of each numbered text about a listed stock, from -1 (very bearish) "
            "to +1 (very bullish). Texts may be English, Korean or Chinese. "
            f"Reply with only a JSON array of exactly {len(texts)} numbers.\n\n{numbered}"
        )
        msg = self.client.messages.create(
            model=self.model, max_tokens=600, messages=[{"role": "user", "content": prompt}]
        )
        raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        arr = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
        if len(arr) != len(texts):
            raise ValueError("length mismatch")
        return [float(np.clip(x, -1, 1)) for x in arr]

    def score(self, texts: list[str]) -> list[float]:
        out: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i: i + self.batch_size]
            try:
                out.extend(self._score_batch(chunk))
            except Exception as exc:  # noqa: BLE001 - any failure degrades to the baseline
                log.warning("LLM scoring failed (%s); using lexicon for this batch", exc)
                out.extend(lexicon_score(t) for t in chunk)
        return out


def score_texts(texts: list[str], cfg: dict) -> list[float]:
    engine = cfg.get("sentiment", {}).get("engine", "lexicon")
    if engine == "llm" and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            scorer = LLMScorer(cfg["sentiment"]["llm_model"], cfg["sentiment"].get("llm_batch_size", 25))
            return scorer.score(texts)
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM engine unavailable (%s); using lexicon", exc)
    elif engine == "llm":
        log.warning("sentiment.engine is llm but ANTHROPIC_API_KEY is not set; using lexicon")
    return [lexicon_score(t) for t in texts]


def add_sentiment(df: pd.DataFrame, cfg: dict, text_col: str = "text") -> pd.DataFrame:
    df = df.copy()
    df["sentiment"] = score_texts(df[text_col].tolist(), cfg) if len(df) else []
    return df
