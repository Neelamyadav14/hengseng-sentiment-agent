"""Shared helpers: unified post schema, tolerant field picking, asset matching."""
from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

POST_COLUMNS = [
    "exchange", "ticker", "source", "post_id", "ts_utc", "text",
    "likes", "reposts", "views", "author", "followers", "is_holder",
]


def empty_posts() -> pd.DataFrame:
    return pd.DataFrame(columns=POST_COLUMNS)


def iter_assets(cfg: dict) -> list[dict]:
    """Flatten config into a list of asset dicts that carry exchange metadata."""
    out = []
    for ex_name, ex in cfg["exchanges"].items():
        for a in ex["assets"]:
            out.append({**a, "exchange": ex_name, "tz": ex["timezone"], "currency": ex["currency"]})
    return out


def pick(row: dict, keys: Iterable[str], default: Any = None) -> Any:
    """Return the first non-empty value among candidate keys (case-insensitive).

    Actor output schemas differ and change over time, so every adapter reads
    fields through this helper instead of hard-coding one name.
    """
    lowered = {str(k).lower(): v for k, v in row.items()}
    for k in keys:
        v = lowered.get(k.lower())
        if v is not None and v != "":
            return v
    return default


def to_utc(value: Any) -> pd.Timestamp:
    """Parse ISO strings, epoch seconds or epoch milliseconds into a UTC timestamp."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    if isinstance(value, (int, float, np.integer, np.floating)):
        unit = "ms" if abs(float(value)) > 1e11 else "s"
        return pd.to_datetime(value, unit=unit, utc=True, errors="coerce")
    return pd.to_datetime(value, utc=True, errors="coerce")


def to_num(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _alias_pattern(alias: str) -> re.Pattern:
    # Digits-only aliases (stock codes) must not match inside longer numbers.
    if alias.isdigit():
        return re.compile(rf"(?<!\d){re.escape(alias)}(?!\d)")
    if re.search(r"[A-Za-z]", alias) and alias.isascii():
        return re.compile(rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])", re.IGNORECASE)
    return re.compile(re.escape(alias))


def match_assets(text: str, assets: list[dict]) -> list[dict]:
    """Which configured assets does this text talk about?"""
    hits = []
    for a in assets:
        if any(_alias_pattern(al).search(text) for al in a["aliases"]):
            hits.append(a)
    return hits


def finalize_posts(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return empty_posts()
    df = pd.DataFrame(rows)
    for c in POST_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[POST_COLUMNS].copy()
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts_utc", "text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["source", "ticker", "post_id"], keep="first")
    return df.reset_index(drop=True)
