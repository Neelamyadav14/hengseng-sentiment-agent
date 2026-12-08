"""Recent news per asset through the Exa search API (https://exa.ai)."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

log = logging.getLogger(__name__)
EXA_URL = "https://api.exa.ai/search"
NEWS_COLUMNS = ["exchange", "ticker", "title", "url", "ts_utc", "text", "source_domain"]


def search_news(api_key: str, asset: dict, days: int, num_results: int, max_chars: int,
                category: str = "news", retries: int = 3) -> list[dict]:
    start = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    body = {
        "query": f"{asset['name']} stock news",
        "type": "auto",
        "category": category,
        "numResults": num_results,
        "startPublishedDate": start,
        "contents": {"text": {"maxCharacters": max_chars}},
    }
    headers = {"x-api-key": api_key, "Content-Type": "application/json"}
    for attempt in range(retries):
        try:
            r = requests.post(EXA_URL, json=body, headers=headers, timeout=40)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json().get("results", [])
        except requests.RequestException as exc:
            log.warning("Exa error for %s (attempt %d): %s", asset["ticker"], attempt + 1, exc)
            time.sleep(2 ** attempt)
    return []


def fetch_news(api_key: str, assets: list[dict], cfg: dict) -> pd.DataFrame:
    e = cfg["exa"]
    rows = []
    for a in assets:
        for res in search_news(api_key, a, cfg["lookback_days"], e["num_results"], e["max_characters"], e["category"]):
            url = res.get("url", "")
            rows.append({
                "exchange": a["exchange"], "ticker": a["ticker"], "title": res.get("title") or "",
                "url": url, "ts_utc": pd.to_datetime(res.get("publishedDate"), utc=True, errors="coerce"),
                "text": res.get("text") or "", "source_domain": url.split("/")[2] if url.count("/") >= 2 else "",
            })
    df = pd.DataFrame(rows, columns=NEWS_COLUMNS)
    df = df.dropna(subset=["ts_utc"]).drop_duplicates(subset=["ticker", "url"])
    return df.reset_index(drop=True)
